"""Tests for confidence gating in the generic judgment layer (design 04).

Gating is opt-in and fully off by default: with no threshold configured, no
confidence is validated, no gate decision is emitted, and behavior is
identical to the ungated path. These tests port the former JevSensor/
JevGoalStrategy gating suites onto JudgmentSensor/JudgmentGoalStrategy
(driven by FakeJudge, plus JevJudge integration at the end).
"""

from __future__ import annotations

import dataclasses
import logging
import math

import pytest

import goapauto
from goapauto import GateDecision
from goapauto.models.goal import Goal
from goapauto.models.judgment import (
    ChoiceAnswer,
    ChoiceQuestion,
    FloatAnswer,
    JudgmentError,
    JudgmentGoalStrategy,
    JudgmentResponse,
    JudgmentSensor,
    NoulQuestion,
    ScoreQuestion,
    TokenUsage,
)
from goapauto.models.worldstate import WorldState

QUESTIONS = {
    "danger": NoulQuestion(instructions="Is there immediate danger?"),
    "threat": ChoiceQuestion(
        instructions="What is the threat doing?",
        choices=("hunting", "resting"),
        descriptions={"hunting": "actively hunting", "resting": "at rest"},
    ),
    "hunger": ScoreQuestion(
        instructions="How hungry is the agent?",
        min_value=0.0,
        max_value=2.0,
        rubric="0 not hungry, 1 hungry, 2 starving",
    ),
}
MAPPING = {"danger": "danger", "threat": "threat", "hunger": "hunger"}


def _answers(
    *,
    threat_confidence=0.9,
    hunger_confidence=0.95,
    threat_choice="hunting",
    danger_noul=0.87,
):
    return {
        "danger": FloatAnswer(danger_noul, None),
        "threat": ChoiceAnswer(threat_choice, threat_confidence),
        "hunger": FloatAnswer(0.62, hunger_confidence),
    }


def _response(**kwargs):
    return JudgmentResponse(
        answers=_answers(**kwargs),
        backend="fake",
        usage=TokenUsage(input_tokens=10, output_tokens=5),
    )


class _ScriptedJudge:
    """Judge stub replaying scripted answers/exceptions in order."""

    backend = "fake"

    def __init__(self, script):
        self._script = list(script)
        self.calls = []

    def judge(self, state, questions):
        self.calls.append((state, questions))
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def close(self):
        pass


def _sensor(judge, **kwargs):
    return JudgmentSensor(
        judge,
        observe=lambda: {"x": 1},
        questions=QUESTIONS,
        mapping=MAPPING,
        **kwargs,
    )


def _goals():
    return [
        Goal(name="Flee", target_state={"threat": "gone"}, priority=2),
        Goal(name="Eat", target_state={"hunger": 0.0}, priority=1),
        Goal(name="Sleep", target_state={"energy": 1.0}, priority=3),
    ]


def _strategy_response(pick="Sleep", confidence=0.9):
    return JudgmentResponse(
        answers={"goal": ChoiceAnswer(pick, confidence)},
        backend="fake",
        usage=TokenUsage(input_tokens=10, output_tokens=5),
    )


def _strategy(judge, **kwargs):
    return JudgmentGoalStrategy(judge, **kwargs)


class TestGateDecision:
    def test_valid_combinations_construct(self):
        GateDecision("threat", "threat", 0.42, 0.8, "blocked", "low_confidence", "drop")
        GateDecision("threat", "threat", 0.9, 0.8, "proceed", "passed", None)
        GateDecision(
            "danger", "danger", None, 0.8, "proceed", "absent_confidence", None
        )
        GateDecision("goal", None, 0.2, 0.8, "blocked", "low_confidence", "priority")

    def test_frozen(self):
        decision = GateDecision("threat", "threat", 0.9, 0.8, "proceed", "passed", None)
        with pytest.raises(dataclasses.FrozenInstanceError):
            decision.decision = "blocked"  # type: ignore[misc]

    @pytest.mark.parametrize(
        "decision,reason,fallback,confidence,threshold",
        [
            ("blocked", "passed", "drop", 0.4, 0.8),
            ("proceed", "low_confidence", None, 0.4, 0.8),
            ("blocked", "low_confidence", None, 0.4, 0.8),
            ("proceed", "passed", "drop", 0.9, 0.8),
            ("proceed", "absent_confidence", None, 0.5, 0.8),
            ("proceed", "passed", None, None, 0.8),
            ("proceed", "passed", None, 0.9, 1.5),
            ("proceed", "passed", None, 1.5, 0.8),
        ],
    )
    def test_invariants_rejected(
        self, decision, reason, fallback, confidence, threshold
    ):
        with pytest.raises(ValueError):
            GateDecision("q", "k", confidence, threshold, decision, reason, fallback)


class TestThresholdValidation:
    @pytest.mark.parametrize("bad", [-0.1, 1.1, math.nan, "high"])
    def test_sensor_rejects_bad_global_threshold(self, bad):
        with pytest.raises(ValueError, match="confidence_threshold"):
            _sensor(_ScriptedJudge([]), confidence_threshold=bad)

    @pytest.mark.parametrize("bad", [-0.1, 1.1, math.nan])
    def test_strategy_rejects_bad_threshold(self, bad):
        with pytest.raises(ValueError, match="confidence_threshold"):
            _strategy(_ScriptedJudge([]), confidence_threshold=bad)

    def test_sensor_rejects_bad_per_question_value(self):
        with pytest.raises(ValueError, match="confidence_thresholds"):
            _sensor(_ScriptedJudge([]), confidence_thresholds={"threat": 1.5})

    def test_sensor_rejects_none_per_question_value(self):
        with pytest.raises(ValueError, match="got None"):
            _sensor(_ScriptedJudge([]), confidence_thresholds={"threat": None})

    def test_sensor_rejects_unknown_per_question_key(self):
        with pytest.raises(ValueError, match="question name"):
            _sensor(_ScriptedJudge([]), confidence_thresholds={"nope": 0.5})

    def test_sensor_rejects_threshold_for_unmapped_question(self):
        with pytest.raises(ValueError, match="question name"):
            JudgmentSensor(
                _ScriptedJudge([]),
                observe=lambda: {},
                questions=QUESTIONS,
                mapping={"danger": "danger", "hunger": "hunger"},
                confidence_thresholds={"threat": 0.5},
            )

    def test_strategy_rejects_bad_fallback_policy(self):
        with pytest.raises(ValueError, match="fallback_policy"):
            _strategy(_ScriptedJudge([]), fallback_policy="random")

    def test_boundary_thresholds_accepted(self):
        _sensor(_ScriptedJudge([]), confidence_threshold=0.0)
        _sensor(_ScriptedJudge([]), confidence_threshold=1.0)
        _strategy(_ScriptedJudge([]), confidence_threshold=0.0)
        _strategy(_ScriptedJudge([]), confidence_threshold=1.0)


class TestGatingOff:
    def test_nan_confidence_passes_silently_when_off(self):
        judge = _ScriptedJudge([_response(threat_confidence=math.nan)])
        sensor = _sensor(judge)
        assert sensor.sense() == {"danger": 0.87, "threat": "hunting", "hunger": 0.62}
        assert sensor.stats().errors == 0

    def test_off_telemetry_has_no_gate_fields(self):
        records = []
        sensor = _sensor(_ScriptedJudge([_response()]), telemetry=records.append)
        sensor.sense()
        (record,) = records
        assert record.gate_decisions == ()
        assert record.gated_questions == ()
        assert record.unknown_confidence_questions == ()
        assert record.gating_enabled is False
        assert record.fully_gated is False
        assert record.gated is False
        assert record.confidence_absent is False
        assert record.pick_label is None
        assert record.label_matched is True
        assert record.fallback_reason is None
        assert sensor.stats().gated == 0

    def test_off_diagnostics(self):
        diagnostics = _sensor(_ScriptedJudge([])).diagnostics()
        assert {
            "gating_enabled": False,
            "effective_thresholds": {},
            "gated_questions_last_call": [],
            "fully_gated_last_call": False,
            "gated_total": 0,
        }.items() <= diagnostics.items()

    def test_strategy_nan_pick_honored_when_off(self):
        judge = _ScriptedJudge([_strategy_response(pick="Sleep", confidence=math.nan)])
        strategy = _strategy(judge)
        goals = _goals()
        assert strategy.select(goals, WorldState(hunger=0.9)) is goals[2]
        assert strategy.stats().gated == 0


class TestFirstCallFailure:
    def test_first_call_retryable_failure_returns_empty(self):
        # No successful instant yet: the failure serve finds no cache to
        # absorb into and sense() degrades to an empty report.
        def responder(state, questions):
            raise JudgmentError("down", backend="fake", retryable=True)

        from goapauto.testing import FakeJudge

        sensor = _sensor(FakeJudge(responder=responder))
        assert sensor.sense() == {}
        assert sensor.stats().errors == 1
        assert sensor.stats().stale_cache_hits == 0


class TestSensorGating:
    def test_below_threshold_dropped_others_pass(self):
        records = []
        judge = _ScriptedJudge([_response(threat_confidence=0.2)])
        sensor = _sensor(judge, confidence_threshold=0.8, telemetry=records.append)
        assert sensor.sense() == {"danger": 0.87, "hunger": 0.62}
        (record,) = records
        assert [d.question for d in record.gate_decisions] == [
            "danger",
            "threat",
            "hunger",
        ]
        blocked = [d for d in record.gate_decisions if d.decision == "blocked"]
        assert len(blocked) == 1
        (decision,) = blocked
        assert (
            decision.question,
            decision.key,
            decision.confidence,
            decision.threshold,
            decision.reason,
            decision.fallback,
        ) == ("threat", "threat", 0.2, 0.8, "low_confidence", "drop")
        assert record.gated_questions == ("threat",)
        assert record.unknown_confidence_questions == ("danger",)
        assert record.gating_enabled is True
        assert record.fully_gated is False
        assert sensor.stats().gated == 1

    def test_boundary_confidence_equal_to_threshold_passes(self):
        sensor = _sensor(
            _ScriptedJudge([_response(threat_confidence=0.8)]),
            confidence_threshold=0.8,
        )
        assert sensor.sense()["threat"] == "hunting"
        assert sensor.stats().gated == 0

    def test_per_question_threshold_wins_over_global(self):
        sensor = _sensor(
            _ScriptedJudge([_response(threat_confidence=0.7, hunger_confidence=0.7)]),
            confidence_threshold=0.9,
            confidence_thresholds={"threat": 0.5},
        )
        result = sensor.sense()
        assert result["threat"] == "hunting"
        assert "hunger" not in result

    def test_per_question_only_threshold(self):
        records = []
        sensor = _sensor(
            _ScriptedJudge([_response(threat_confidence=0.2, hunger_confidence=0.2)]),
            confidence_thresholds={"threat": 0.8},
            telemetry=records.append,
        )
        result = sensor.sense()
        assert "threat" not in result
        assert result["hunger"] == 0.62
        (record,) = records
        assert [d.question for d in record.gate_decisions] == ["threat"]
        assert sensor.diagnostics()["effective_thresholds"] == {"threat": 0.8}

    def test_zero_threshold_gates_nothing_but_enables(self):
        records = []
        sensor = _sensor(
            _ScriptedJudge([_response(threat_confidence=0.0)]),
            confidence_threshold=0.0,
            telemetry=records.append,
        )
        assert sensor.sense() == {"danger": 0.87, "threat": "hunting", "hunger": 0.62}
        (record,) = records
        assert record.gating_enabled is True
        assert len(record.gate_decisions) == 3
        assert all(d.decision == "proceed" for d in record.gate_decisions)
        assert sensor.stats().gated == 0

    def test_fully_gated_returns_empty_and_advances_success(self, caplog):
        questions = {"threat": QUESTIONS["threat"], "hunger": QUESTIONS["hunger"]}
        records = []
        judge = _ScriptedJudge(
            [_response(threat_confidence=0.1, hunger_confidence=0.1)]
        )
        sensor = JudgmentSensor(
            judge,
            observe=lambda: {"x": 1},
            questions=questions,
            mapping={"threat": "threat", "hunger": "hunger"},
            confidence_threshold=0.8,
            telemetry=records.append,
        )
        assert sensor.sense() == {}
        (record,) = records
        assert record.fully_gated is True
        assert record.gated_questions == ("threat", "hunger")
        assert sensor.stats().gated == 2
        assert sensor.diagnostics()["fully_gated_last_call"] is True
        # Success time advanced: the next failing call takes the stale-cache
        # path (warning), not the dead-cache path (error).
        judge._script.append(JudgmentError("boom", backend="fake", retryable=True))
        with caplog.at_level(logging.WARNING, logger="goapauto.models.judgment"):
            assert sensor.sense() == {}
        assert "reusing stale cache" in caplog.text

    def test_gated_key_keeps_cached_value(self):
        observations = [{"x": 1}, {"x": 2}, {"x": 3}]
        judge = _ScriptedJudge(
            [
                _response(threat_confidence=0.9),
                _response(threat_confidence=0.1, threat_choice="resting"),
                JudgmentError("provider down", backend="fake", retryable=True),
            ]
        )
        sensor = JudgmentSensor(
            judge,
            observe=lambda: observations.pop(0),
            questions=QUESTIONS,
            mapping=MAPPING,
            confidence_threshold=0.8,
        )
        assert sensor.sense() == {"danger": 0.87, "threat": "hunting", "hunger": 0.62}
        assert sensor.sense() == {"danger": 0.87, "hunger": 0.62}
        assert sensor._cache._entries["threat"][0] == "hunting"
        assert sensor.stats().gated == 1
        assert sensor.sense() == {"danger": 0.87, "threat": "hunting", "hunger": 0.62}

    def test_corrupt_confidence_raises_and_records(self):
        records = []
        sensor = _sensor(
            _ScriptedJudge([_response(threat_confidence=math.nan)]),
            confidence_threshold=0.8,
            telemetry=records.append,
        )
        with pytest.raises(JudgmentError, match="not a float in"):
            sensor.sense()
        (record,) = records
        assert record.error == "JudgmentError"
        assert record.gate_decisions == ()
        assert record.gating_enabled is True
        assert record.staleness == "dead"
        assert record.input_tokens == 10
        assert sensor.stats().errors == 1
        assert sensor.stats().gated == 0

    def test_mixed_blocked_then_corrupt_erases_partial_decisions(self):
        # Pinned as intended (matches the former JevSensor _last_gate
        # reset): a corrupt confidence mid-call discards decisions
        # already made in the same call from telemetry and counters.
        records = []
        judge = _ScriptedJudge(
            [_response(threat_confidence=0.1, hunger_confidence=math.nan)]
        )
        sensor = _sensor(judge, confidence_threshold=0.8, telemetry=records.append)
        with pytest.raises(JudgmentError, match="not a float in"):
            sensor.sense()
        (record,) = records
        assert record.gate_decisions == ()
        assert record.gated_questions == ()
        assert sensor.stats().gated == 0
        assert sensor.diagnostics()["gated_questions_last_call"] == []
        assert sensor.diagnostics()["gated_total"] == 0

    def test_corrupt_confidence_direct_extract_raises(self):
        sensor = _sensor(_ScriptedJudge([]), confidence_threshold=0.8)
        response = JudgmentResponse(
            answers=_answers(threat_confidence=2.0), backend="fake"
        )
        with pytest.raises(JudgmentError):
            sensor._extract(response, QUESTIONS)

    def test_aggregated_log_line(self, caplog):
        sensor = _sensor(
            _ScriptedJudge([_response(threat_confidence=0.2)]),
            confidence_threshold=0.8,
        )
        with caplog.at_level(logging.INFO, logger="goapauto.models.judgment"):
            sensor.sense()
        assert "blocked=['threat' (confidence=0.2 < threshold=0.8)]" in caplog.text
        assert "absent_confidence=['danger']" in caplog.text

    def test_diagnostics(self):
        observations = [{"x": 1}, {"x": 2}]
        judge = _ScriptedJudge(
            [
                _response(threat_confidence=0.2),
                _response(threat_confidence=0.9),
            ]
        )
        sensor = JudgmentSensor(
            judge,
            observe=lambda: observations.pop(0),
            questions=QUESTIONS,
            mapping=MAPPING,
            confidence_threshold=0.8,
            confidence_thresholds={"hunger": 0.5},
        )
        sensor.sense()
        diagnostics = sensor.diagnostics()
        assert {
            "gating_enabled": True,
            "effective_thresholds": {"danger": 0.8, "threat": 0.8, "hunger": 0.5},
            "gated_questions_last_call": ["threat"],
            "fully_gated_last_call": False,
            "gated_total": 1,
        }.items() <= diagnostics.items()
        sensor.sense()
        assert sensor.diagnostics()["gated_questions_last_call"] == []
        assert sensor.diagnostics()["gated_total"] == 1

    def test_error_path_resets_last_gate_info(self):
        observations = [{"x": 1}, {"x": 2}]
        judge = _ScriptedJudge(
            [
                _response(threat_confidence=0.2),
                JudgmentError("down", backend="fake", retryable=True),
            ]
        )
        sensor = JudgmentSensor(
            judge,
            observe=lambda: observations.pop(0),
            questions=QUESTIONS,
            mapping=MAPPING,
            confidence_threshold=0.8,
        )
        sensor.sense()
        assert sensor.diagnostics()["gated_questions_last_call"] == ["threat"]
        sensor.sense()
        assert sensor.diagnostics()["gated_questions_last_call"] == []
        assert sensor.diagnostics()["gating_enabled"] is True


class TestStrategyGating:
    def test_low_confidence_pick_falls_back_first(self):
        records = []
        judge = _ScriptedJudge([_strategy_response(pick="Sleep", confidence=0.2)])
        strategy = _strategy(judge, confidence_threshold=0.8, telemetry=records.append)
        goals = _goals()
        assert strategy.select(goals, WorldState(hunger=0.9)) is goals[0]
        (record,) = records
        assert record.gated is True
        assert record.fallback_reason == "low_confidence"
        assert record.pick_label == "Sleep"
        assert record.label_matched is True
        assert record.gating_enabled is True
        assert len(record.gate_decisions) == 1
        (decision,) = record.gate_decisions
        assert (
            decision.question,
            decision.key,
            decision.confidence,
            decision.threshold,
            decision.decision,
            decision.reason,
            decision.fallback,
        ) == ("goal", None, 0.2, 0.8, "blocked", "low_confidence", "first")
        assert strategy.stats().gated == 1

    def test_boundary_confidence_equal_to_threshold_honored(self):
        judge = _ScriptedJudge([_strategy_response(pick="Sleep", confidence=0.8)])
        strategy = _strategy(judge, confidence_threshold=0.8)
        goals = _goals()
        assert strategy.select(goals, WorldState()) is goals[2]
        assert strategy.stats().gated == 0

    def test_priority_fallback_policy(self):
        judge = _ScriptedJudge([_strategy_response(pick="Sleep", confidence=0.1)])
        strategy = _strategy(
            judge, confidence_threshold=0.8, fallback_policy="priority"
        )
        goals = _goals()
        assert strategy.select(goals, WorldState()) is goals[1]

    def test_priority_fallback_tie_keeps_list_order(self):
        goals = [
            Goal(name="A", target_state={"x": 1}, priority=1),
            Goal(name="B", target_state={"y": 1}, priority=1),
        ]
        judge = _ScriptedJudge([_strategy_response(pick="B", confidence=0.1)])
        strategy = _strategy(
            judge, confidence_threshold=0.8, fallback_policy="priority"
        )
        assert strategy.select(goals, WorldState()) is goals[0]

    def test_priority_fallback_on_provider_error(self):
        judge = _ScriptedJudge([JudgmentError("down", backend="fake", retryable=True)])
        strategy = _strategy(
            judge, confidence_threshold=0.8, fallback_policy="priority"
        )
        goals = _goals()
        assert strategy.select(goals, WorldState()) is goals[1]

    def test_low_confidence_unknown_label(self):
        records = []
        judge = _ScriptedJudge([_strategy_response(pick="Ghost", confidence=0.1)])
        strategy = _strategy(judge, confidence_threshold=0.8, telemetry=records.append)
        goals = _goals()
        assert strategy.select(goals, WorldState()) is goals[0]
        (record,) = records
        assert record.fallback_reason == "low_confidence"
        assert record.label_matched is False
        assert record.pick_label == "Ghost"

    def test_unknown_label_high_confidence(self):
        records = []
        judge = _ScriptedJudge([_strategy_response(pick="Ghost", confidence=0.9)])
        strategy = _strategy(judge, confidence_threshold=0.8, telemetry=records.append)
        goals = _goals()
        assert strategy.select(goals, WorldState()) is goals[0]
        (record,) = records
        assert record.fallback_reason == "unknown_label"
        assert record.label_matched is False
        assert record.gated is False
        assert record.gate_decisions[0].decision == "proceed"

    def test_error_path_telemetry(self):
        records = []
        judge = _ScriptedJudge([JudgmentError("down", backend="fake", retryable=True)])
        strategy = _strategy(judge, confidence_threshold=0.8, telemetry=records.append)
        goals = _goals()
        assert strategy.select(goals, WorldState()) is goals[0]
        (record,) = records
        assert record.error == "JudgmentError"
        assert record.fallback_reason == "error"
        assert record.pick_label is None
        assert record.label_matched is True
        assert record.gate_decisions == ()
        assert record.gated is False
        assert strategy.stats().gated == 0

    def test_absent_confidence_proceeds_flagged(self):
        records = []
        judge = _ScriptedJudge([_strategy_response(pick="Sleep", confidence=None)])
        strategy = _strategy(judge, confidence_threshold=0.8, telemetry=records.append)
        goals = _goals()
        assert strategy.select(goals, WorldState()) is goals[2]
        (record,) = records
        assert record.confidence_absent is True
        assert record.gated is False
        (decision,) = record.gate_decisions
        assert (decision.decision, decision.reason, decision.confidence) == (
            "proceed",
            "absent_confidence",
            None,
        )

    def test_corrupt_confidence_raises_after_recording(self):
        records = []
        judge = _ScriptedJudge([_strategy_response(pick="Sleep", confidence=math.nan)])
        strategy = _strategy(judge, confidence_threshold=0.8, telemetry=records.append)
        goals = _goals()
        with pytest.raises(JudgmentError, match="not a float in"):
            strategy.select(goals, WorldState())
        (record,) = records
        assert record.error == "JudgmentError"
        assert record.fallback_reason == "error"
        assert record.gate_decisions == ()
        assert record.input_tokens == 10
        assert strategy.stats().errors == 1
        assert strategy.stats().gated == 0

    def test_corrupt_confidence_record_carries_model(self):
        records = []
        response = JudgmentResponse(
            answers={"goal": ChoiceAnswer("Sleep", math.nan)},
            backend="fake",
            model="m1",
            usage=TokenUsage(input_tokens=10, output_tokens=5),
        )
        judge = _ScriptedJudge([response])
        strategy = _strategy(judge, confidence_threshold=0.8, telemetry=records.append)
        with pytest.raises(JudgmentError, match="not a float in"):
            strategy.select(_goals(), WorldState())
        (record,) = records
        assert record.model == "m1"
        assert record.input_tokens == 10

    def test_error_path_telemetry_ungated_records_error_fallback(self):
        records = []
        judge = _ScriptedJudge([JudgmentError("down", backend="fake", retryable=True)])
        strategy = _strategy(judge, telemetry=records.append)
        goals = _goals()
        assert strategy.select(goals, WorldState()) is goals[0]
        (record,) = records
        assert record.error == "JudgmentError"
        assert record.fallback_reason == "error"
        assert record.gating_enabled is False

    def test_strategy_block_log_line(self, caplog):
        judge = _ScriptedJudge([_strategy_response(pick="Sleep", confidence=0.2)])
        strategy = _strategy(
            judge, confidence_threshold=0.8, fallback_policy="priority"
        )
        strategy.select(_goals(), WorldState())
        assert (
            "blocked low-confidence pick 'Sleep' "
            "(confidence=0.200 < threshold=0.800)" in caplog.text
        )
        assert "falling back via 'priority' policy" in caplog.text

    def test_gating_off_records_pick_facts(self):
        records = []
        judge = _ScriptedJudge([_strategy_response(pick="Eat", confidence=0.9)])
        strategy = _strategy(judge, telemetry=records.append)
        goals = _goals()
        assert strategy.select(goals, WorldState()) is goals[1]
        (record,) = records
        assert record.gate_decisions == ()
        assert record.gating_enabled is False
        assert record.pick_label == "Eat"
        assert record.label_matched is True
        assert record.fallback_reason is None


class TestExports:
    def test_gate_decision_exported_from_judgment(self):
        import goapauto.models.judgment as judgment_module

        assert goapauto.GateDecision is judgment_module.GateDecision
        assert "GateDecision" in goapauto.__all__
        assert "GateDecision" in judgment_module.__all__

    def test_removed_jev_names_not_exported(self):
        for name in (
            "JevSensor",
            "JevGoalStrategy",
            "JevCallRecord",
            "JevStats",
            "shared_client",
        ):
            assert name not in goapauto.__all__
            with pytest.raises(AttributeError):
                getattr(goapauto, name)


class TestJevJudgeGatingIntegration:
    def test_low_confidence_choice_dropped_through_jevjudge(self):
        from typesafe_sdk import ChoiceAnswer as SdkChoiceAnswer

        from goapauto.models.jev import JevJudge
        from goapauto.testing import FakeTypeSafeClient

        client = FakeTypeSafeClient(
            answers={
                "danger": 0.87,
                "threat": SdkChoiceAnswer(
                    choice="hunting", confidence=0.2, probabilities={"hunting": 1.0}
                ),
                "hunger": 1.0,
            }
        )
        sensor = JudgmentSensor(
            JevJudge(client),
            observe=lambda: {"x": 1},
            questions=QUESTIONS,
            mapping=MAPPING,
            confidence_threshold=0.8,
        )
        result = sensor.sense()
        assert "threat" not in result
        assert result["danger"] == pytest.approx(0.87)
        assert sensor.stats().gated == 1

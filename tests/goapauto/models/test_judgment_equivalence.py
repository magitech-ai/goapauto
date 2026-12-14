"""Differential fuzz harness: JudgmentSensor default-mode equivalence.

Retained half of the former test_caching_equivalence suite: the frozen
0.5.0 JudgmentSensor transcription still runs lockstep against the live
implementation under identical seeded scripts (changing/unchanging
observations, success/retryable/non-retryable failures, scripted time
including the min_interval > max_stale skip-path edge). Asserted
identical: sense()/judge() outcomes, stats counters (calls/errors/
stale_cache_hits subset), telemetry record subset, and backend call log.

The JevSensor half of the original suite was deleted with JevSensor
itself (Judge-seam unification, 0.8.0); JudgmentSensor semantics are
canonical, so this half remains a valid oracle.
"""

from __future__ import annotations

import random
import time
from collections import deque
from typing import Any

import pytest

from goapauto.models.judgment import (
    FloatAnswer,
    JudgmentError,
    JudgmentResponse,
    JudgmentSensor,
    NoulQuestion,
    TokenUsage,
)


class _FrozenJudgment050:
    """Vendored transcription of 05's JudgmentSensor judge path.

    Transcribed from ``src/goapauto/models/judgment.py`` at the pre-02
    commit: ``_should_resense`` / ``_judge_observation`` / ``_absorb`` /
    ``_stale_values`` with the ``Judge`` backend fused into a ``backend``
    callable returning the extracted value dict or raising ``JudgmentError``.
    """

    def __init__(
        self,
        backend,
        min_interval: float = 0.0,
        resense_on_change: bool = True,
        max_stale: float = 30.0,
        fail_loud: bool = True,
    ) -> None:
        if max_stale < 0:
            raise ValueError("max_stale must be non-negative.")
        self._backend = backend
        self._min_interval = min_interval
        self._resense_on_change = resense_on_change
        self._max_stale = max_stale
        self._fail_loud = fail_loud
        self._cached: dict[str, Any] | None = None
        self._last_observation: dict[str, Any] | None = None
        self._last_call = 0.0
        self._last_success = 0.0
        self._calls = 0
        self._errors = 0
        self._stale_cache_hits = 0
        self.records: list[tuple] = []

    def sense(self, observation: dict[str, Any]) -> dict[str, Any]:
        if self._should_resense(observation):
            self._last_call = time.monotonic()
            return self._judge_observation(observation)
        return self._cached if self._cached is not None else {}

    def judge(self, observation: dict[str, Any]) -> dict[str, Any]:
        self._last_call = time.monotonic()
        return self._judge_observation(observation)

    def stats(self) -> tuple:
        return (self._calls, self._errors, self._stale_cache_hits)

    def _should_resense(self, observation: dict[str, Any]) -> bool:
        if self._last_observation is None:
            return True
        if self._resense_on_change and observation != self._last_observation:
            return True
        return (time.monotonic() - self._last_call) >= self._min_interval

    def _judge_observation(self, observation: dict[str, Any]) -> dict[str, Any]:
        self._calls += 1
        start = time.monotonic()
        try:
            values = self._backend(observation)
        except JudgmentError as exc:
            latency_ms = (time.monotonic() - start) * 1000.0
            self._errors += 1
            if not exc.retryable and self._fail_loud:
                self._record(latency_ms, exc, stale_cache_hit=False)
                raise
            stale = self._absorb(exc)
            self._record(latency_ms, exc, stale_cache_hit=stale is not None)
            return stale if stale is not None else {}
        latency_ms = (time.monotonic() - start) * 1000.0
        self._last_observation = dict(observation)
        self._last_success = time.monotonic()
        self._cached = dict(values)
        self._record(latency_ms, None, stale_cache_hit=False)
        return dict(self._cached)

    def _absorb(self, exc: JudgmentError) -> dict[str, Any] | None:
        if exc.retryable:
            stale = self._stale_values()
            if stale is not None:
                self._stale_cache_hits += 1
                return stale
            return None
        stale = self._stale_values()
        if stale is not None:
            self._stale_cache_hits += 1
        return stale

    def _stale_values(self) -> dict[str, Any] | None:
        if self._cached is None or self._max_stale <= 0:
            return None
        if time.monotonic() - self._last_success <= self._max_stale:
            return self._cached
        return None

    def _record(
        self,
        latency_ms: float,
        error: JudgmentError | None,
        stale_cache_hit: bool,
    ) -> None:
        self.records.append(
            (
                "sensor",
                "scripted",
                latency_ms,
                1 if error is None else None,
                1 if error is None else None,
                type(error).__name__ if error is not None else None,
                stale_cache_hit,
            )
        )


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    return now


class _ScriptedJudge:
    backend = "scripted"

    def __init__(self, script: deque) -> None:
        self._script = script
        self.calls: list[dict[str, Any]] = []

    def judge(self, state: Any, questions: Any) -> JudgmentResponse:
        self.calls.append(dict(state))
        behavior, values = self._script.popleft()
        if behavior == "ok":
            return JudgmentResponse(
                answers={name: FloatAnswer(values[name]) for name in questions},
                backend=self.backend,
                usage=TokenUsage(input_tokens=1, output_tokens=1),
            )
        raise JudgmentError(
            "boom", backend=self.backend, retryable=behavior == "retryable"
        )

    def close(self) -> None:
        pass


_OBSERVATIONS = [
    {},
    {"x": 1},
    {"x": 1, "y": [1, 2]},
    {"x": 2},
    {"s": "abc"},
    {"nested": {"a": [1, {"b": 2}]}},
]


_TIME_STEPS = [0.0, 0.1, 0.5, 2.0, 7.0, 35.0, 100.0]


_JUDGE_BEHAVIORS = ["ok"] * 6 + ["retryable"] * 2 + ["non_retryable"] * 2


_JUDGE_CONFIGS = [
    {},
    {"min_interval": 60.0, "max_stale": 30.0},
    {"max_stale": 0.0},
]


_SCENARIOS = 24


_STEPS = 15


def _fuzz_script(seed: int, behaviors: list[str], start: float):
    rng = random.Random(seed)
    script = []
    now = start
    for _ in range(_STEPS):
        now += rng.choice(_TIME_STEPS)
        observation = dict(rng.choice(_OBSERVATIONS))
        behavior = rng.choice(behaviors)
        values = {
            "danger": rng.random(),
            "threat": rng.choice(["hunting", "sleeping"]),
            "hunger": rng.random() * 2.0,
            "a": rng.random(),
            "b": rng.random(),
        }
        use_judge = rng.random() < 0.15
        script.append((now, observation, behavior, values, use_judge))
    return script


def test_judgment_default_mode_matches_frozen_05(clock):
    """JudgmentSensor with defaults is observationally identical to 05."""
    for config_index, config in enumerate(_JUDGE_CONFIGS):
        for start_index, start in enumerate((1000.0, 5.0)):
            for seed in range(_SCENARIOS):
                script = _fuzz_script(
                    config_index * 100000 + start_index * 10000 + seed,
                    _JUDGE_BEHAVIORS,
                    start,
                )
                new = _run_judgment_new(config, script, clock)
                ref = _run_judgment_frozen(config, script, clock)
                assert new["outcomes"] == ref["outcomes"], (config, seed, start)
                assert _judgment_stats_tuple(new["stats"]) == ref["stats"], (
                    config,
                    seed,
                    start,
                )
                assert _judgment_records(new["records"]) == ref["records"], (
                    config,
                    seed,
                    start,
                )
                assert new["backend_calls"] == ref["backend_calls"], (
                    config,
                    seed,
                    start,
                )


def _run_judgment_new(config, script, clock):
    script_queue: deque = deque(
        (behavior, values) for _, _, behavior, values, _ in script
    )
    backend = _ScriptedJudge(script_queue)
    records: list = []
    cell: list[dict[str, Any]] = [{}]
    sensor = JudgmentSensor(
        judge=backend,
        observe=lambda: dict(cell[0]),
        questions={
            "a": NoulQuestion(instructions="a?"),
            "b": NoulQuestion(instructions="b?"),
        },
        telemetry=records.append,
        **config,
    )
    outcomes: list[tuple] = []
    for now, observation, _, _, use_judge in script:
        clock[0] = now
        cell[0] = observation
        try:
            if use_judge:
                outcomes.append(("ok", sensor.judge(dict(observation))))
            else:
                outcomes.append(("ok", sensor.sense()))
        except Exception as exc:  # noqa: BLE001
            outcomes.append(("raise", type(exc).__name__))
    return {
        "outcomes": outcomes,
        "stats": sensor.stats(),
        "records": records,
        "backend_calls": list(backend.calls),
    }


def _run_judgment_frozen(config, script, clock):
    script_queue: deque = deque(
        (behavior, values) for _, _, behavior, values, _ in script
    )
    frozen_calls: list[dict[str, Any]] = []

    def backend(observation):
        frozen_calls.append(dict(observation))
        behavior, values = script_queue.popleft()
        if behavior == "ok":
            return {"a": values["a"], "b": values["b"]}
        raise JudgmentError(
            "boom", backend="scripted", retryable=behavior == "retryable"
        )

    sensor = _FrozenJudgment050(backend, **config)
    outcomes: list[tuple] = []
    for now, observation, _, _, use_judge in script:
        clock[0] = now
        call = sensor.judge if use_judge else sensor.sense
        try:
            outcomes.append(("ok", call(dict(observation))))
        except Exception as exc:  # noqa: BLE001
            outcomes.append(("raise", type(exc).__name__))
    return {
        "outcomes": outcomes,
        "stats": sensor.stats(),
        "records": sensor.records,
        "backend_calls": frozen_calls,
    }


def _judgment_stats_tuple(stats) -> tuple:
    return (stats.calls, stats.errors, stats.stale_cache_hits)


def _judgment_records(records) -> list[tuple]:
    return [
        (
            r.source,
            r.backend,
            r.latency_ms,
            r.input_tokens,
            r.output_tokens,
            r.error,
            r.stale_cache_hit,
        )
        for r in records
    ]

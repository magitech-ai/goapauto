"""Provider-independent judgment interface.

This module is the stable core of the judgment layer: questions, answers,
and the ``Judge`` protocol that every backend (Jev, a fake, a rule engine,
anything) implements. ``JudgmentSensor`` and ``JudgmentGoalStrategy`` are the
generic, backend-agnostic policy layers -- they validate answers, keep
telemetry, and absorb or propagate failures. They never import a provider.

Not thread-safe: ``JudgmentSensor`` mutates its cache without locking, same
as every other sensor in this package.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from goapauto.models.caching import (
    CachePolicy,
    SensorHealth,
    SensorReport,
    Staleness,
    StalePolicy,
    ValueMeta,
    _contains_nan,
    _PerKeyCache,
)
from goapauto.models.goal import Goal
from goapauto.models.goal_arbitrator import PriorityGoalStrategy
from goapauto.models.sensors import Sensor
from goapauto.models.worldstate import WorldState

logger = logging.getLogger(__name__)

__all__ = [
    "NoulQuestion",
    "ChoiceQuestion",
    "ScoreQuestion",
    "Question",
    "FloatAnswer",
    "ChoiceAnswer",
    "Answer",
    "TokenUsage",
    "JudgmentResponse",
    "Judge",
    "JudgmentError",
    "GateDecision",
    "JudgmentCallRecord",
    "JudgmentStats",
    "JudgmentSensor",
    "JudgmentGoalStrategy",
]


@dataclass(frozen=True)
class NoulQuestion:
    """A yes/no question answered with a float in [0, 1].

    ``metadata`` is a backend-namespaced side-channel (e.g. ``"jev.question"``);
    generic layers never interpret it and pass it through untouched.
    """

    instructions: str
    metadata: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class ChoiceQuestion:
    """Pick one label from ``choices``.

    ``metadata`` is a backend-namespaced side-channel (e.g. ``"jev.question"``);
    generic layers never interpret it and pass it through untouched.
    """

    instructions: str
    choices: tuple[str, ...]
    descriptions: Mapping[str, str] | None = None
    metadata: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "choices", tuple(self.choices))
        if not self.choices or any(not label for label in self.choices):
            raise ValueError("ChoiceQuestion needs non-empty choice labels.")
        if len(set(self.choices)) != len(self.choices):
            raise ValueError("ChoiceQuestion needs unique choice labels.")


@dataclass(frozen=True)
class ScoreQuestion:
    """A float score inside ``[min_value, max_value]``.

    ``metadata`` is a backend-namespaced side-channel (e.g. ``"jev.question"``);
    generic layers never interpret it and pass it through untouched.
    """

    instructions: str
    min_value: float = 0.0
    max_value: float = 1.0
    rubric: str | None = None
    metadata: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.min_value >= self.max_value:
            raise ValueError(
                "ScoreQuestion needs min_value < max_value, "
                f"got {self.min_value} >= {self.max_value}."
            )


Question = NoulQuestion | ChoiceQuestion | ScoreQuestion
"""Any question a judge can be asked."""


@dataclass(frozen=True)
class FloatAnswer:
    """A float answer, with optional confidence in [0, 1]."""

    value: float
    confidence: float | None = None


@dataclass(frozen=True)
class ChoiceAnswer:
    """A choice answer, with optional confidence in [0, 1]."""

    value: str
    confidence: float | None = None


Answer = FloatAnswer | ChoiceAnswer
"""Any answer a judge can return."""


@dataclass(frozen=True)
class TokenUsage:
    """Token counts for one judgment call, when the backend reports them."""

    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True)
class JudgmentResponse:
    """One backend's answers, keyed by question name."""

    answers: Mapping[str, Answer]
    backend: str
    model: str | None = None
    latency_ms: float | None = None
    usage: TokenUsage | None = None


@runtime_checkable
class Judge(Protocol):
    """Anything that can answer judgment questions.

    ``judge`` is synchronous: a hung backend blocks the sense→plan pipeline
    for its full transport timeout. There is no in-flight hook in Phase 1;
    ``latency_ms`` on the telemetry record is post-call attribution only.
    The protocol guarantees nothing about caching — a bare ``judge`` call
    always goes to the backend; ``JudgmentSensor`` adds the caching layer.
    """

    backend: str

    def judge(
        self, state: Mapping[str, Any], questions: Mapping[str, Question]
    ) -> JudgmentResponse:
        """Answer ``questions`` about ``state``."""
        ...

    def close(self) -> None:
        """Release any resources held by this judge."""
        ...


class JudgmentError(Exception):
    """A judgment call failed. ``retryable`` has no default: callers must say."""

    def __init__(self, message: str, *, backend: str, retryable: bool) -> None:
        super().__init__(message)
        self.backend = backend
        self.retryable = retryable


@dataclass(frozen=True)
class GateDecision:
    """One confidence-gate outcome for a single question (sensor) or pick.

    ``decision`` is ``"proceed"`` or ``"blocked"``; ``reason`` explains why
    (``"passed"`` | ``"low_confidence"`` | ``"absent_confidence"``);
    ``fallback`` names what happened instead of trusting the value
    (``"drop"`` for a dropped sensor update, ``"first"``/``"priority"``
    for a strategy fallback, ``None`` when the value was trusted).
    Invariants are enforced at construction: blocked iff low_confidence,
    fallback set iff blocked, confidence None iff absent_confidence.
    """

    question: str
    key: str | None
    confidence: float | None
    threshold: float
    decision: Literal["proceed", "blocked"]
    reason: Literal["passed", "low_confidence", "absent_confidence"]
    fallback: Literal["drop", "first", "priority"] | None

    def __post_init__(self) -> None:
        if (self.decision == "blocked") != (self.reason == "low_confidence"):
            raise ValueError(
                "GateDecision invariant violated: decision='blocked' iff "
                f"reason='low_confidence' (got {self.decision!r}, {self.reason!r})."
            )
        if (self.fallback is None) != (self.decision == "proceed"):
            raise ValueError(
                "GateDecision invariant violated: fallback is None iff "
                f"decision='proceed' (got {self.fallback!r}, {self.decision!r})."
            )
        if (self.confidence is None) != (self.reason == "absent_confidence"):
            raise ValueError(
                "GateDecision invariant violated: confidence is None iff "
                f"reason='absent_confidence' (got {self.confidence!r}, "
                f"{self.reason!r})."
            )
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(
                f"GateDecision threshold must be in [0.0, 1.0], got {self.threshold!r}."
            )
        if self.confidence is not None and not 0.0 <= self.confidence <= 1.0:
            raise ValueError(
                "GateDecision confidence must be in [0.0, 1.0], "
                f"got {self.confidence!r}."
            )


@dataclass(frozen=True)
class _GateInfo:
    """Internal carrier: one call's gate outcomes, shared by sensor/strategy."""

    decisions: tuple[GateDecision, ...] = ()
    gating_enabled: bool = False
    blocked_questions: tuple[str, ...] = ()
    unknown_confidence_questions: tuple[str, ...] = ()
    fully_gated: bool = False
    gated_pick: bool = False
    confidence_absent: bool = False
    pick_label: str | None = None
    label_matched: bool = True
    fallback_reason: Literal["error", "unknown_label", "low_confidence"] | None = None


def _validate_threshold(value: float, name: str) -> float:
    """Fail-fast threshold check: a float in [0.0, 1.0]; NaN fails the range."""
    if not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a float in [0.0, 1.0], got {value!r}.")
    return value


def _worst_band_value(meta: Mapping[str, ValueMeta]) -> str:
    """Worst staleness band in a served report, as a telemetry value."""
    rank = {Staleness.FRESH: 0, Staleness.STALE: 1, Staleness.DEAD: 2}
    worst_rank = 0
    for entry in meta.values():
        band_rank = rank[entry.staleness]
        if band_rank > worst_rank:
            worst_rank = band_rank
    return ("fresh", "stale", "dead")[worst_rank]


# Sentinel returned by gating validation for a dropped (below-threshold) answer.
_GATED = object()


@dataclass(frozen=True)
class JudgmentCallRecord:
    """Telemetry for one attempted judgment call.

    Gate fields describe confidence gating for this call: sensor records
    carry ``gate_decisions`` per mapped question; strategy records carry
    the single-pick outcome (``gated``, ``confidence_absent``,
    ``pick_label``, ``label_matched``, ``fallback_reason``).
    """

    source: str
    backend: str
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    error: str | None = None
    stale_cache_hit: bool = False
    gate_decisions: tuple[GateDecision, ...] = ()
    gated_questions: tuple[str, ...] = ()
    unknown_confidence_questions: tuple[str, ...] = ()
    gating_enabled: bool = False
    fully_gated: bool = False
    gated: bool = False
    confidence_absent: bool = False
    pick_label: str | None = None
    label_matched: bool = True
    fallback_reason: Literal["error", "unknown_label", "low_confidence"] | None = None
    staleness: str = "fresh"
    model: str | None = None


@dataclass(frozen=True)
class JudgmentStats:
    """Aggregate counters for a sensor or strategy."""

    calls: int = 0
    errors: int = 0
    stale_cache_hits: int = 0
    total_latency_ms: float = 0.0
    gated: int = 0


def _json_safe(value: Any) -> Any:
    """Convert target-state values into JSON-compatible content."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if callable(value):
        return getattr(value, "__name__", repr(value))
    if isinstance(value, dict):
        return {str(key): _json_safe(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(val) for val in value]
    return str(value)


class JudgmentSensor(Sensor):
    """Sense the world through any ``Judge`` backend.

    Cache behavior mirrors the frozen 0.5.0 behavior exactly: the first call
    judges; a changed observation (when ``resense_on_change``) or an elapsed
    ``min_interval`` re-judges; ``min_interval=0`` re-judges every call; the
    cache updates atomically after success; ``sense()`` and ``judge()`` share
    one cache. Not thread-safe.

    ``stale_after`` opts into the per-key staleness ladder (design 02 §3.1)
    instead of the legacy whole-cache cliff: keys age through FRESH/STALE/DEAD
    and ``stale_policy`` decides whether STALE keys are kept flagged or
    dropped. ``None`` (the default) keeps the 0.5.0 behavior exactly.
    ``sense_detailed()``, ``health()``, ``diagnostics()`` and
    ``last_report()`` expose the per-key provenance; ``name`` labels the
    sensor in reports; ``observation_fingerprint`` is an optional
    change-detector used instead of raw observation comparison.

    Confidence gating is opt-in: ``confidence_threshold`` (all questions)
    and/or ``confidence_thresholds`` (per question name) drop answers
    whose reported confidence falls below the effective threshold from
    the update (their cached entries keep the previous value and age).
    Answers with no reported confidence — including every ``NoulQuestion``
    answer — always proceed and are flagged ``absent_confidence`` in
    telemetry. Corrupt confidences (NaN, outside [0, 1], not a number)
    fail loud, but only for questions a threshold actually applies to;
    ungated confidences are never read or validated.
    """

    def __init__(
        self,
        judge: Judge,
        observe: Callable[[], Mapping[str, Any]],
        questions: Mapping[str, Question],
        mapping: Mapping[str, str] | None = None,
        min_interval: float = 0.0,
        resense_on_change: bool = True,
        max_stale: float = 30.0,
        telemetry: Callable[[JudgmentCallRecord], None] | None = None,
        stale_after: float | None = None,
        stale_policy: StalePolicy = StalePolicy.KEEP_FLAGGED,
        name: str | None = None,
        observation_fingerprint: Callable[[Mapping[str, Any]], Any] | None = None,
        confidence_threshold: float | None = None,
        confidence_thresholds: dict[str, float] | None = None,
    ) -> None:
        # Assigned before the question loop below reuses ``name`` as a loop
        # variable; the parameter must not be shadowed.
        self.name = name
        if judge is None:
            raise TypeError(
                "JudgmentSensor needs a judge; core has no default backend."
            )
        if not questions:
            raise ValueError("JudgmentSensor needs at least one question.")
        for name, question in questions.items():
            if not isinstance(question, (NoulQuestion, ChoiceQuestion, ScoreQuestion)):
                raise TypeError(
                    f"Question {name!r} has unknown type "
                    f"{type(question).__name__!r}; expected NoulQuestion, "
                    "ChoiceQuestion, or ScoreQuestion."
                )
        resolved = dict(mapping) if mapping else {name: name for name in questions}
        unknown = sorted(set(resolved) - set(questions))
        if unknown:
            raise ValueError(f"Mapping refers to unknown questions: {unknown}.")
        # Validated last, as before: a bad max_stale raises only after the
        # judge/questions/mapping checks above.
        policy = CachePolicy(
            stale_after=stale_after,
            max_stale=max_stale,
            stale_policy=stale_policy,
        )
        # Confidence gating is opt-in: no threshold anywhere means the
        # gate never runs and confidence is never read or validated.
        self._confidence_threshold = (
            _validate_threshold(confidence_threshold, "confidence_threshold")
            if confidence_threshold is not None
            else None
        )
        per_question: dict[str, float] = {}
        if confidence_thresholds:
            for qname, value in confidence_thresholds.items():
                if qname not in resolved:
                    raise ValueError(
                        f"Confidence threshold for unknown question {qname!r}: "
                        "thresholds are keyed by question name (the keys of "
                        "`questions`), not by mapped state key."
                    )
                if value is None:
                    raise ValueError(
                        f"Confidence threshold for question {qname!r} must be a "
                        "float in [0.0, 1.0], got None."
                    )
                per_question[qname] = _validate_threshold(
                    value, f"confidence_thresholds[{qname!r}]"
                )
        self._confidence_thresholds = per_question
        effective: dict[str, float] = {}
        for qname in resolved:
            if qname in per_question:
                effective[qname] = per_question[qname]
            elif self._confidence_threshold is not None:
                effective[qname] = self._confidence_threshold
        self._effective_thresholds = effective
        self._gating_enabled = bool(effective)
        self._last_gate = _GateInfo(gating_enabled=self._gating_enabled)
        self._judge = judge
        self._observe = observe
        self._questions = dict(questions)
        self._mapping = resolved
        self._max_stale = max_stale
        self._policy = policy
        self._min_interval = min_interval
        self._resense_on_change = resense_on_change
        self._telemetry = telemetry
        # Shared per-key cache engine (design 02 §3.3): successful reads
        # refresh the keys they report; absent keys keep value and age.
        self._cache = _PerKeyCache(policy)
        self._last_observation: Mapping[str, Any] | None = None
        self._last_call = 0.0
        self._last_report: SensorReport | None = None
        self._last_error: str | None = None
        self._observation_fingerprint = observation_fingerprint
        self._fingerprint: Any = None
        self._has_fingerprint = False
        self._stats = JudgmentStats()

    def sense(self) -> dict[str, float | str]:
        """Observe, then judge only when the cache policy requires it.

        Shares cache state with ``judge()`` — do not mix them on one instance.
        """
        return self._sense_report().values

    def sense_detailed(self) -> SensorReport:
        """Like :meth:`sense`, with per-key age and staleness metadata."""
        return self._sense_report()

    def last_report(self) -> SensorReport | None:
        """Most recent report, or None before the first report-producing call."""
        return self._last_report

    def health(self) -> SensorHealth:
        """Current band/health view over the cache; never raises."""
        return self._cache.health(
            self.name or type(self).__name__, self._last_error, time.monotonic()
        )

    def diagnostics(self) -> dict[str, Any]:
        """Queryable sensor summary for hosts; never raises.

        Merges the caching diagnostics (``data_age_seconds``, ``staleness``,
        ``dead_keys``, ``worst_staleness``) with the confidence-gating
        summary (``gating_enabled``, ``effective_thresholds``,
        ``gated_questions_last_call``, ``fully_gated_last_call``,
        ``gated_total``). Before the first report only the gating keys
        appear — there is no cache data yet.
        """
        merged: dict[str, Any] = {
            "gating_enabled": self._gating_enabled,
            "effective_thresholds": dict(self._effective_thresholds),
            "gated_questions_last_call": list(self._last_gate.blocked_questions),
            "fully_gated_last_call": self._last_gate.fully_gated,
            "gated_total": self._stats.gated,
        }
        if isinstance(self._last_report, SensorReport):
            merged.update(self._cache.diagnostics(self._last_report, time.monotonic()))
        return merged

    def _sense_report(self) -> SensorReport:
        observation = self._observe()
        if self._should_resense(observation):
            self._last_call = time.monotonic()
            return self._judge_report(observation)
        return self._skip_report()

    def judge(self, observation: Mapping[str, Any]) -> dict[str, float | str]:
        """Judge an explicit observation, bypassing the resense check.

        Shares cache state with ``sense()`` — do not mix them on one instance.
        """
        self._last_call = time.monotonic()
        return self._judge_report(observation).values

    def backend_name(self) -> str:
        return getattr(self._judge, "backend", "unknown") or "unknown"

    def stats(self) -> JudgmentStats:
        return JudgmentStats(
            calls=self._stats.calls,
            errors=self._stats.errors,
            stale_cache_hits=self._stats.stale_cache_hits,
            total_latency_ms=self._stats.total_latency_ms,
            gated=self._stats.gated,
        )

    def close(self) -> None:
        self._judge.close()

    def _should_resense(self, observation: Mapping[str, Any]) -> bool:
        if self._last_observation is None:
            return True
        if self._resense_on_change:
            if self._observation_fingerprint is not None:
                # Change detection via fingerprint. The previous fingerprint
                # is computed on demand from the last observation: it is
                # never consulted on the very first sense, so a raising
                # fingerprint only breaks the call that actually compares.
                current_fp = self._observation_fingerprint(observation)
                previous_fp = (
                    self._fingerprint
                    if self._has_fingerprint
                    else self._observation_fingerprint(self._last_observation)
                )
                self._fingerprint = current_fp
                self._has_fingerprint = True
                changed = current_fp != previous_fp
                if changed:
                    return True
            if self._observation_fingerprint is None:
                changed = (
                    _contains_nan(observation)
                    or _contains_nan(self._last_observation)
                    or observation != self._last_observation
                )
                if changed:
                    return True
        return (time.monotonic() - self._last_call) >= self._min_interval

    def _judge_report(self, observation: Mapping[str, Any]) -> SensorReport:
        name = self.name or type(self).__name__
        self._stats = JudgmentStats(
            calls=self._stats.calls + 1,
            errors=self._stats.errors,
            stale_cache_hits=self._stats.stale_cache_hits,
            total_latency_ms=self._stats.total_latency_ms,
            gated=self._stats.gated,
        )
        start = time.monotonic()
        gate = _GateInfo(gating_enabled=self._gating_enabled)
        response: JudgmentResponse | None = None
        try:
            response = self._judge.judge(dict(observation), dict(self._questions))
            values, gate = self._extract(response, dict(self._questions))
            self._last_gate = gate
        except JudgmentError as exc:
            latency_ms = (time.monotonic() - start) * 1000.0
            self._stats = JudgmentStats(
                calls=self._stats.calls,
                errors=self._stats.errors + 1,
                stale_cache_hits=self._stats.stale_cache_hits,
                total_latency_ms=self._stats.total_latency_ms,
                gated=self._stats.gated,
            )
            self._last_error = type(exc).__name__
            self._last_gate = gate
            error_usage = response.usage if response is not None else None
            error_model = response.model if response is not None else None
            if not exc.retryable:
                self._record_telemetry(
                    latency_ms,
                    exc,
                    stale_cache_hit=False,
                    usage=error_usage,
                    gate=gate,
                    staleness="dead",
                    model=error_model,
                )
                raise
            report = self._absorb_report(exc, name)
            self._record_telemetry(
                latency_ms,
                exc,
                stale_cache_hit=report is not None,
                usage=error_usage,
                gate=gate,
                staleness=_worst_band_value(report.meta) if report else "dead",
                model=error_model,
            )
            if report is None:
                report = SensorReport(values={}, meta={}, sensor=name)
            self._last_report = report
            return report
        latency_ms = (time.monotonic() - start) * 1000.0
        now = time.monotonic()
        # Gated (below-threshold) keys are absent from `values`, so their
        # cached entries keep the previous value and age (per-key merge).
        self._cache.write(values, now)
        self._last_observation = dict(observation)
        self._last_error = None
        self._record_telemetry(
            latency_ms,
            None,
            stale_cache_hit=False,
            usage=response.usage,
            gate=gate,
            staleness="fresh",
            model=response.model,
        )
        values_out, meta = self._cache.serve(
            now, live_keys=values.keys(), source=name, only_live_keys=True
        )
        report = SensorReport(values=values_out, meta=meta, sensor=name)
        self._last_report = report
        return report

    def _skip_report(self) -> SensorReport:
        """Skip-path serve: nothing due, replay the cache without an age check."""
        name = self.name or type(self).__name__
        values, meta = self._cache.serve(
            time.monotonic(), live_keys=(), source=name, skip_age_check=True
        )
        report = SensorReport(values=values, meta=meta, sensor=name)
        self._last_report = report
        return report

    def _absorb_report(self, exc: JudgmentError, name: str) -> SensorReport | None:
        """Degrade a retryable JudgmentError to a cached report or None.

        Non-retryable errors raise before this is reached.
        """
        now = time.monotonic()
        report = self._serve_failure(now, name)
        if report is not None:
            logger.warning(
                "Judgment failed with retryable error; reusing stale cache: %s",
                exc,
            )
            self._stats = JudgmentStats(
                calls=self._stats.calls,
                errors=self._stats.errors,
                stale_cache_hits=self._stats.stale_cache_hits + 1,
                total_latency_ms=self._stats.total_latency_ms,
                gated=self._stats.gated,
            )
            return report
        logger.error("Judgment failed with retryable error; no stale cache: %s", exc)
        return None

    def _serve_failure(self, now: float, name: str) -> SensorReport | None:
        """Failure-path serve: cached view within policy, else None."""
        if self._policy.stale_after is None:
            # 05's `_stale_values`, via the shared per-key store: the
            # whole-cache age gate against the last successful instant.
            if self._policy.max_stale <= 0:
                return None
            last_success = self._cache.last_success_instant()
            if last_success is None:
                return None
            if now - last_success > self._policy.max_stale:
                return None
            values, meta = self._cache.serve(
                now, live_keys=(), source=name, skip_age_check=True
            )
            return SensorReport(values=values, meta=meta, sensor=name)
        values, meta = self._cache.serve(now, live_keys=(), source=name)
        if not values:
            return None
        return SensorReport(values=values, meta=meta, sensor=name)

    def _extract(
        self, response: JudgmentResponse, questions: Mapping[str, Question]
    ) -> tuple[dict[str, float | str], _GateInfo]:
        """Map answers onto state keys, dropping gated (below-threshold) ones.

        With no effective threshold for a question, its confidence is
        never read or validated and no gate decision is recorded.
        """
        missing = sorted(set(questions) - set(response.answers))
        if missing:
            raise JudgmentError(
                f"Missing answers for questions: {missing}.",
                backend=response.backend,
                retryable=False,
            )
        extra = sorted(set(response.answers) - set(questions))
        if extra:
            logger.warning("Ignoring unexpected answers for questions: %s.", extra)
        values: dict[str, float | str] = {}
        decisions: list[GateDecision] = []
        blocked: list[str] = []
        unknown: list[str] = []
        for name, state_key in self._mapping.items():
            answer = response.answers[name]
            validated, decision = self._validate(
                name,
                state_key,
                self._questions[name],
                answer,
                response.backend,
                self._effective_thresholds.get(name),
            )
            if decision is not None:
                decisions.append(decision)
                if decision.decision == "blocked":
                    blocked.append(name)
                elif decision.reason == "absent_confidence":
                    unknown.append(name)
            if validated is not _GATED:
                values[state_key] = validated
        if decisions:
            logger.info(
                "Gating low-confidence judgments: blocked=[%s]; absent_confidence=%s",
                ", ".join(
                    f"{d.question!r} (confidence={d.confidence} "
                    f"< threshold={d.threshold})"
                    for d in decisions
                    if d.decision == "blocked"
                ),
                unknown,
            )
        gate = _GateInfo(
            decisions=tuple(decisions),
            gating_enabled=self._gating_enabled,
            blocked_questions=tuple(blocked),
            unknown_confidence_questions=tuple(unknown),
            fully_gated=self._gating_enabled and len(blocked) == len(self._mapping),
        )
        return values, gate

    def _validate(
        self,
        name: str,
        state_key: str,
        question: Question,
        answer: Answer,
        backend: str,
        threshold: float | None,
    ) -> tuple[Any, GateDecision | None]:
        """Validate one answer; returns ``(value_or__GATED, decision_or_None)``."""
        if isinstance(question, ChoiceQuestion):
            if not isinstance(answer, ChoiceAnswer):
                raise JudgmentError(
                    f"Wrong answer type for question {name!r}: expected "
                    f"ChoiceAnswer, got {type(answer).__name__}.",
                    backend=backend,
                    retryable=False,
                )
            if answer.value not in question.choices:
                raise JudgmentError(
                    f"Answer {answer.value!r} for question {name!r} not in "
                    f"choices {list(question.choices)}.",
                    backend=backend,
                    retryable=False,
                )
            proceed, decision = self._gate_decision(
                name, state_key, question, answer.confidence, threshold, backend
            )
            return (answer.value if proceed else _GATED), decision
        if not isinstance(answer, FloatAnswer):
            raise JudgmentError(
                f"Wrong answer type for question {name!r}: expected "
                f"FloatAnswer, got {type(answer).__name__}.",
                backend=backend,
                retryable=False,
            )
        value = answer.value
        if not isinstance(value, (int, float)):
            raise JudgmentError(
                f"Answer value {value!r} for question {name!r} is not a number.",
                backend=backend,
                retryable=False,
            )
        low, high = (
            (0.0, 1.0)
            if isinstance(question, NoulQuestion)
            else (
                question.min_value,
                question.max_value,
            )
        )
        if not low <= value <= high:
            raise JudgmentError(
                f"Answer value {value!r} for question {name!r} out of "
                f"range [{low}, {high}]; values are never clamped.",
                backend=backend,
                retryable=False,
            )
        proceed, decision = self._gate_decision(
            name, state_key, question, answer.confidence, threshold, backend
        )
        return (value if proceed else _GATED), decision

    @staticmethod
    def _gate_decision(
        name: str,
        state_key: str,
        question: Question,
        confidence: float | None,
        threshold: float | None,
        backend: str,
    ) -> tuple[bool, GateDecision | None]:
        """Gate one answer's confidence; ``(proceed, decision)``.

        No threshold -> ``(True, None)`` and the confidence is not even
        validated. Noul answers never carry confidence: absent ->
        proceed, flagged. Corrupt confidence (only reachable when a
        threshold applies) fails loud and is never counted as gated.
        """
        if threshold is None:
            return True, None
        effective = None if isinstance(question, NoulQuestion) else confidence
        if effective is None:
            return True, GateDecision(
                name, state_key, None, threshold, "proceed", "absent_confidence", None
            )
        if not isinstance(effective, (int, float)) or not 0.0 <= effective <= 1.0:
            raise JudgmentError(
                f"Confidence {effective!r} for question {name!r} is not a float "
                "in [0.0, 1.0]; the judgment data is corrupt.",
                backend=backend,
                retryable=False,
            )
        if effective < threshold:
            return False, GateDecision(
                name,
                state_key,
                effective,
                threshold,
                "blocked",
                "low_confidence",
                "drop",
            )
        return True, GateDecision(
            name, state_key, effective, threshold, "proceed", "passed", None
        )

    def _record_telemetry(
        self,
        latency_ms: float,
        error: JudgmentError | None,
        stale_cache_hit: bool,
        usage: TokenUsage | None = None,
        gate: _GateInfo | None = None,
        staleness: str = "fresh",
        model: str | None = None,
    ) -> None:
        gate = gate if gate is not None else _GateInfo()
        self._stats = JudgmentStats(
            calls=self._stats.calls,
            errors=self._stats.errors,
            stale_cache_hits=self._stats.stale_cache_hits,
            total_latency_ms=self._stats.total_latency_ms + latency_ms,
            gated=self._stats.gated + len(gate.blocked_questions),
        )
        record = JudgmentCallRecord(
            source="sensor",
            backend=self.backend_name(),
            latency_ms=latency_ms,
            input_tokens=usage.input_tokens if usage is not None else None,
            output_tokens=usage.output_tokens if usage is not None else None,
            error=_error_name(error),
            stale_cache_hit=stale_cache_hit,
            gate_decisions=gate.decisions,
            gated_questions=gate.blocked_questions,
            unknown_confidence_questions=gate.unknown_confidence_questions,
            gating_enabled=gate.gating_enabled,
            fully_gated=gate.fully_gated,
            staleness=staleness,
            model=model,
        )
        self._emit_telemetry(record)

    def _emit_telemetry(self, record: JudgmentCallRecord) -> None:
        if self._telemetry is None:
            return
        try:
            self._telemetry(record)
        except Exception:
            logger.exception("Telemetry callback failed; continuing.")


def _error_name(error: JudgmentError | None) -> str | None:
    if error is None:
        return None
    cause = error.__cause__
    return type(cause).__name__ if cause is not None else type(error).__name__


class JudgmentGoalStrategy:
    """Pick a goal by asking any ``Judge`` backend one Choice question.

    Retryable failures warn and fall back per ``fallback_policy``;
    non-retryable failures re-raise ``JudgmentError``.

    Confidence gating is opt-in via ``confidence_threshold``: a pick
    reported below the threshold is not trusted and the strategy falls
    back instead. Corrupt confidences fail loud, but only when a
    threshold is set; ungated confidences are never validated. A pick
    with no reported confidence proceeds and is flagged
    ``absent_confidence`` in telemetry.
    """

    def __init__(
        self,
        judge: Judge,
        instructions: str = "Which goal should the agent pursue next?",
        telemetry: Callable[[JudgmentCallRecord], None] | None = None,
        confidence_threshold: float | None = None,
        fallback_policy: Literal["first", "priority"] = "first",
    ) -> None:
        if judge is None:
            raise TypeError(
                "JudgmentGoalStrategy needs a judge; core has no default backend."
            )
        self._judge = judge
        self._instructions = instructions
        self._telemetry = telemetry
        self._confidence_threshold = (
            _validate_threshold(confidence_threshold, "confidence_threshold")
            if confidence_threshold is not None
            else None
        )
        if fallback_policy not in ("first", "priority"):
            raise ValueError(
                "fallback_policy must be 'first' or 'priority', "
                f"got {fallback_policy!r}."
            )
        self._fallback_policy = fallback_policy
        self._stats = JudgmentStats()

    def select(self, goals: list[Goal], state: WorldState) -> Goal | None:
        if not goals:
            return None
        labels = [
            goal.name if goal.name is not None else str(goal.target_state)
            for goal in goals
        ]
        duplicates = sorted({label for label in labels if labels.count(label) > 1})
        if duplicates:
            raise ValueError(
                f"JudgmentGoalStrategy needs unique goal names: {duplicates}."
            )
        self._stats = JudgmentStats(
            calls=self._stats.calls + 1,
            errors=self._stats.errors,
            stale_cache_hits=self._stats.stale_cache_hits,
            total_latency_ms=self._stats.total_latency_ms,
            gated=self._stats.gated,
        )
        start = time.monotonic()
        response: JudgmentResponse | None = None
        try:
            question = ChoiceQuestion(
                instructions=self._instructions,
                choices=tuple(labels),
                descriptions={
                    label: json.dumps(
                        {
                            "target_state": _json_safe(goal.target_state),
                            "priority": goal.priority,
                        },
                        sort_keys=True,
                    )
                    for label, goal in zip(labels, goals, strict=True)
                },
            )
            judge_state = {
                "world_state": state.to_dict(),
                "goals": [
                    {"name": label, "target_state": _json_safe(goal.target_state)}
                    for label, goal in zip(labels, goals, strict=True)
                ],
            }
            response = self._judge.judge(judge_state, {"goal": question})
            label, confidence = self._extract_pick(response)
            if self._confidence_threshold is not None and confidence is not None:
                if not isinstance(confidence, (int, float)) or not (
                    0.0 <= confidence <= 1.0
                ):
                    raise JudgmentError(
                        f"Confidence {confidence!r} for question 'goal' is not "
                        "a float in [0.0, 1.0]; the judgment data is corrupt.",
                        backend=response.backend,
                        retryable=False,
                    )
        except JudgmentError as exc:
            latency_ms = (time.monotonic() - start) * 1000.0
            self._stats = JudgmentStats(
                calls=self._stats.calls,
                errors=self._stats.errors + 1,
                stale_cache_hits=self._stats.stale_cache_hits,
                total_latency_ms=self._stats.total_latency_ms,
                gated=self._stats.gated,
            )
            self._record_telemetry(
                latency_ms,
                exc,
                usage=response.usage if response is not None else None,
                gate=_GateInfo(
                    gating_enabled=self._confidence_threshold is not None,
                    fallback_reason="error",
                ),
                model=response.model if response is not None else None,
            )
            if exc.retryable:
                logger.warning(
                    "Goal judgment failed with retryable error; "
                    "falling back via %r policy: %s",
                    self._fallback_policy,
                    exc,
                )
                return self._fallback(goals, state)
            raise
        latency_ms = (time.monotonic() - start) * 1000.0
        label_matched = label in labels
        threshold = self._confidence_threshold
        if threshold is None:
            gate = _GateInfo(
                pick_label=label,
                label_matched=label_matched,
                fallback_reason=None if label_matched else "unknown_label",
            )
        elif confidence is None:
            gate = _GateInfo(
                decisions=(
                    GateDecision(
                        question="goal",
                        key=None,
                        confidence=None,
                        threshold=threshold,
                        decision="proceed",
                        reason="absent_confidence",
                        fallback=None,
                    ),
                ),
                gating_enabled=True,
                confidence_absent=True,
                pick_label=label,
                label_matched=label_matched,
                fallback_reason=None if label_matched else "unknown_label",
            )
        elif confidence < threshold:
            gate = _GateInfo(
                decisions=(
                    GateDecision(
                        question="goal",
                        key=None,
                        confidence=confidence,
                        threshold=threshold,
                        decision="blocked",
                        reason="low_confidence",
                        fallback=self._fallback_policy,
                    ),
                ),
                gating_enabled=True,
                blocked_questions=("goal",),
                gated_pick=True,
                pick_label=label,
                label_matched=label_matched,
                fallback_reason="low_confidence",
            )
        else:
            gate = _GateInfo(
                decisions=(
                    GateDecision(
                        question="goal",
                        key=None,
                        confidence=confidence,
                        threshold=threshold,
                        decision="proceed",
                        reason="passed",
                        fallback=None,
                    ),
                ),
                gating_enabled=True,
                pick_label=label,
                label_matched=label_matched,
                fallback_reason=None if label_matched else "unknown_label",
            )
        self._record_telemetry(
            latency_ms, None, usage=response.usage, gate=gate, model=response.model
        )
        if gate.gated_pick:
            logger.warning(
                "Goal judgment blocked low-confidence pick %r "
                "(confidence=%.3f < threshold=%.3f); falling back via %r policy",
                label,
                confidence,
                threshold,
                self._fallback_policy,
            )
            return self._fallback(goals, state)
        if not label_matched:
            logger.warning(
                "Judge selected unknown goal %r; falling back via %r policy.",
                label,
                self._fallback_policy,
            )
            return self._fallback(goals, state)
        return goals[labels.index(label)]

    def backend_name(self) -> str:
        return getattr(self._judge, "backend", "unknown") or "unknown"

    def stats(self) -> JudgmentStats:
        return JudgmentStats(
            calls=self._stats.calls,
            errors=self._stats.errors,
            stale_cache_hits=self._stats.stale_cache_hits,
            total_latency_ms=self._stats.total_latency_ms,
            gated=self._stats.gated,
        )

    def close(self) -> None:
        self._judge.close()

    def _fallback(self, goals: list[Goal], state: WorldState) -> Goal | None:
        """Static fallback when the model pick cannot be trusted.

        ``"first"`` is the historical default; ``"priority"`` delegates
        to ``PriorityGoalStrategy`` (stable ``min``: priority ties
        resolve to the earliest goal in list order).
        """
        if self._fallback_policy == "priority":
            return PriorityGoalStrategy().select(goals, state)
        return goals[0]

    @staticmethod
    def _extract_pick(response: JudgmentResponse) -> tuple[str, float | None]:
        try:
            answer = response.answers["goal"]
        except KeyError:
            raise JudgmentError(
                "Missing answer for question 'goal'.",
                backend=response.backend,
                retryable=False,
            ) from None
        if not isinstance(answer, ChoiceAnswer):
            raise JudgmentError(
                "Wrong answer type for goal question: expected ChoiceAnswer, "
                f"got {type(answer).__name__}.",
                backend=response.backend,
                retryable=False,
            )
        return answer.value, answer.confidence

    def _record_telemetry(
        self,
        latency_ms: float,
        error: JudgmentError | None,
        usage: TokenUsage | None = None,
        gate: _GateInfo | None = None,
        model: str | None = None,
    ) -> None:
        gate = gate if gate is not None else _GateInfo()
        self._stats = JudgmentStats(
            calls=self._stats.calls,
            errors=self._stats.errors,
            stale_cache_hits=self._stats.stale_cache_hits,
            total_latency_ms=self._stats.total_latency_ms + latency_ms,
            gated=self._stats.gated + len(gate.blocked_questions),
        )
        if self._telemetry is None:
            return
        record = JudgmentCallRecord(
            source="strategy",
            backend=self.backend_name(),
            latency_ms=latency_ms,
            input_tokens=usage.input_tokens if usage is not None else None,
            output_tokens=usage.output_tokens if usage is not None else None,
            error=_error_name(error),
            gate_decisions=gate.decisions,
            gated_questions=gate.blocked_questions,
            unknown_confidence_questions=gate.unknown_confidence_questions,
            gating_enabled=gate.gating_enabled,
            fully_gated=gate.fully_gated,
            gated=gate.gated_pick,
            confidence_absent=gate.confidence_absent,
            pick_label=gate.pick_label,
            label_matched=gate.label_matched,
            fallback_reason=gate.fallback_reason,
            model=model,
        )
        try:
            self._telemetry(record)
        except Exception:
            logger.exception("Telemetry callback failed; continuing.")

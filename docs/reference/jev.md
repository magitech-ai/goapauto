# TypeSafe Judgments

`JevJudge` is the [TypeSafe](https://typesafe.ai) System One backend for the
provider-independent `Judge` interface: it translates core questions
(`NoulQuestion`, `ChoiceQuestion`, `ScoreQuestion`) to SDK questions and
typed answers back, and maps SDK failures to `JudgmentError` with a
`retryable` verdict. Wire it into `JudgmentSensor` for perception and
`JudgmentGoalStrategy` for goal selection — one judge instance (one
client) can serve both. It lives behind the optional `jev` extra:

```bash
uv add "goapauto[jev]"
```

Without the extra, importing `goapauto` still works — only the `Jev*`
symbols (resolved lazily) raise a helpful error telling you to install it.

```python
from goapauto import (
    Goal,
    GoalArbitrator,
    JevJudge,
    JudgmentGoalStrategy,
    JudgmentSensor,
    NoulQuestion,
    SensorManager,
    WorldState,
)

judge = JevJudge()  # defaults to TypeSafeClient(timeout=30.0)
sensor = JudgmentSensor(
    judge,
    observe=lambda: {"enemies_nearby": 3, "health": 20},
    questions={
        "danger": NoulQuestion(instructions="Is the agent in immediate danger?"),
    },
    min_interval=5.0,
)
state = WorldState()
SensorManager(sensors=[sensor]).update_state(state)
print(state.danger)  # e.g. 0.87

arbitrator = GoalArbitrator(
    goals=[Goal(target_state={"fed": True}, name="Eat")],
    strategy=JudgmentGoalStrategy(judge),
)
```

Both need a TypeSafe API key (`TYPESAFE_API_KEY`). On failure they degrade
gracefully: the sensor reuses its last judgments within `max_stale`, the
strategy falls back per its `fallback_policy`.

## Question translation

Core questions are translated mechanically: `NoulQuestion` → `Noul`,
`ChoiceQuestion` → `Choice` (criteria from `descriptions`, else the label
itself), `ScoreQuestion` → `Score` over a canonical rung ladder spanning
`[min_value, max_value]`, with rung indices mapped linearly back. To send
an exact SDK question object instead, carry it in
`metadata={"jev.question": <Noul|Choice|Score>}` — it is forwarded
verbatim.

## Confidence gating

Gating lives in the generic judgment layer, not in `JevJudge`:
`JudgmentSensor` accepts `confidence_threshold` /
`confidence_thresholds` and `JudgmentGoalStrategy` accepts
`confidence_threshold` / `fallback_policy`. Below-threshold answers are
dropped (sensor) or cause a fallback pick (strategy); see the
[strategy](judgment.md) reference for the full contract. `JevJudge`
carries reported confidences through unchecked.

## Injecting observations

`JudgmentSensor.sense()` pulls an observation through the `observe`
callback. When the host builds observations on its own thread (a game
loop holding DB access, say) and hands the snapshot to a worker thread
that owns the judge, use `judge(observation)` instead — same cache,
staleness, and telemetry, but the observation is supplied by the caller.
`sense()` and `judge()` share cache state, so don't mix them on one
sensor.

## Client ownership

`JevJudge(client=...)` with an explicit client keeps its caller-owned
lifecycle; only the defaulted client is owned (and closed) by the judge.
Share one judge between a sensor and a strategy to use one connection
pool and one timeout config.

## Telemetry

Pass `telemetry=` a callback receiving a `JudgmentCallRecord` per
attempted call (source, backend, model, latency, token usage, error,
stale-cache hit, gate outcomes), or poll `stats()` for aggregate
counters (`JudgmentStats`, including `gated` and `total_latency_ms`).

## Offline testing

`goapauto.testing.FakeTypeSafeClient` answers with canned values — no
key, no network — as the client under `JevJudge(client=...)`;
`goapauto.testing.FakeJudge` answers at the `Judge` level directly. See
`examples/jev_reference.py` for the canonical loop.

::: goapauto.models.jev.JevJudge
    options:
        show_root_heading: true
        show_source: false
        show_bases: false
        inherited_members: false

::: goapauto.models.jev.JevClient
    options:
        show_root_heading: true
        show_source: false
        show_bases: false
        inherited_members: false

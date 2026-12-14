# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.9.0] - 2026-12-14

### Added

- **add decision-edge tracking to ReplanPolicy**
- **add stable object identity to WorldState**
- **collapse hook registration into HooksModule, remove dead get_search_graph duplicate**

### Fixed

- **address review findings — remove dead code, fix observer leak, tighten typing**

### Changed

- **deepen Sensor interface with rich base class**

## [0.8.0] - 2026-12-13

### Fixed

- **address review round 1 findings**

### Changed

- **remove JevSensor/JevGoalStrategy, gating moves generic**

## [0.7.0] - 2026-12-13

### Added

- **Title: feat(providers): add FunctionActionProvider wrapping a callable**

### Fixed

- **grant tag job actions:write and stop release checkout discarding generated notes**
- **address review findings on twin collapse**

### Changed

- **wording nits from review round 2**
- **purge audited duplicate async twin tests**
- **collapse sync/async twins into generator cores**
- **seed root GLOSSARY.md with goapauto domain terms**
- **seed OKF decision-record bundle and docs/adr mirror**
- **format Agent skills block per setup-agents-home-skills**
- **fix inaccuracies across README and reference docs**
- **add Action Providers reference page**
- **add __repr__ test for FunctionActionProvider**
- **Run the setup skill: issue tracker, triage labels, domain docs**
- **add Magitech Spark brand header (#80)**
- **bump mypy from 2.3.1 to 2.4.1 (#67)**
- **bump ruff from 0.16.8 to 0.17.6 (#72)**
- **bump pydantic from 2.13.5 to 2.14.4 (#68)**
- **make the first-failure log-path tests clock-deterministic (#82)**
- **bump typesafe-sdk from 0.7.0 to 0.7.5 (#66)**
- **bump pytest-mock from 3.15.1 to 3.17.0 (#69)**
- **enroll goapauto in home-swe-home dark software factory (Shadow Mode) (#79)**
- **add environment: pypi to release job for PyPI trusted publishing**

## [0.6.2] - 2026-11-25

### Fixed

- **upgrade certifi and urllib3 to resolve security vulnerabilities**
- **update LICENSE copyright holder to magitech-ai**
- **satisfy mdformat on CHANGELOG and ruff 0.16.8 in examples**

### Changed

- **align goapauto with magitech-ai standards**
- **bump ruff from 0.16.7 to 0.16.8**

## [0.6.1] - 2026-09-21

## [0.6.0] - 2026-09-21

### Changed

- **make timing-sensitive tests deterministic on coarse clocks**
- **mark 01-04 designs as implemented in 0.6.0**

## [Unreleased]

### Added

- **01 runtime and replan budgets** — `generate_plan`, `continue_plan`, and
    `async_generate_plan` accept `time_budget` (wall-clock deadline checked each
    expansion iteration; on exhaustion the search stops with
    `PlanStats.budget_exhausted=True` and the `on_budget_exhausted` hook fires).
    New `ReplanPolicy` (`ReplanReason`, `ReplanDecision`) with fixed evaluation
    order, suppression order (circuit-breaker then per-tick cap), and
    `on_replan`/`on_replan_skipped` hooks. Opt-in: budgets default to `None`
    (unbounded), `ReplanPolicy` is a separate component the host wires in.
- **02 sensor caching and stale-data behavior** — new `caching.py` with
    `CachePolicy`, `Staleness` ladder (FRESH/STALE/DEAD), `CachingSensor`
    wrapper, and per-key TTL merge. `JevSensor` and `JudgmentSensor` accept
    opt-in `stale_after`/`max_stale`. Default mode is observationally identical
    to 0.5.0 (proven by the differential fuzz harness in
    `test_caching_equivalence.py`).
- **03 cooperative action interruption** — new `execution.py` with the
    `PlanExecution` handle: `interrupt(reason, source=...)` honored at action
    boundaries (no mid-action preemption), `PlanInterruptedError` (not a
    `PlanExecutionError` subclass, so existing handlers never swallow it),
    `on_execution_interrupted` hook, and `Planner.begin_execution(...)`.
- **04 confidence gating (opt-in, off by default)** — `GateDecision`,
    per-question `confidence_thresholds` on `JevSensor`, strategy-level gating
    with `fallback_policy` on `JevGoalStrategy`, fail-loud
    `_CorruptConfidenceError` (corrupt confidence is re-raised, never clamped),
    10 new `JevCallRecord` gate fields, `JevStats.gated`, and a 5-key gating
    `diagnostics()` payload. With gating off, no confidence data is read.
- **05 provider-independent judgment interface** — `Judge` protocol,
    `JevJudge`, `JudgmentSensor`, `JudgmentGoalStrategy`,
    `JudgmentCallRecord`/`JudgmentStats`, `FakeJudge`, and
    `JudgmentError(message, backend=..., retryable=...)`. `JevSensor` and
    `JevGoalStrategy` keep their existing behavior; the interface is additive.
- **06 why-diagnostics inspector** — new `AgentInspector` in
    `goapauto.utils`: subscribes to planner and replan hooks, ingests Jev
    telemetry, answers "why this goal/plan/action?" via tick snapshots and
    diffs, stop-reason derivation, per-action cost walks, bounded retention,
    and Markdown + JSONL export.

### Changed

- `JevSensor.diagnostics()` returns the union of 04's gating keys and 02's
    cache keys (single mapping for 06's consumption).
- `JevCallRecord` carries 04's 10 gate fields with 02's `staleness` appended
    after them.

### Stable (unchanged)

- `JevSensor.judge`, `shared_client`, and `FakeTypeSafeClient` behavior is
    unchanged.
- Default-mode `JevSensor.sense()` return contract is unchanged (fresh
    updates on success; cached replay on failure within `max_stale`).
- Planner search semantics are unchanged when no `time_budget` is passed.

## [0.5.0] - 2026-09-20

### Added

- **judge(), telemetry, FakeTypeSafeClient, shared_client, optional jev extra**

### Changed

- **mdformat RELEASE_NOTES.md (escape < in version spec)**
- **mdformat CHANGELOG.md (escape < in version spec)**
- **delegate to shared reusable workflow**

## [0.4.0] - 2026-09-19

### Added

- **require SDK question objects, drop raw-dict support in Jev API**
- **integrate typesafe-sdk for Jev models**
- **load TypeSafe key from repo-root .env**
- **add Jev-powered example scripts**
- **add TypeSafe judgment sensors and goal strategy**

### Fixed

- **ship all 7 planner hazard fixes per spec**
- **resolve confirmed bugs from deep-dive audit**

### Changed

- **auto-push version tag after green CI on main**
- **bump GitHub Actions to Node 24 runtimes**
- **bump ruff from 0.16.1 to 0.16.7**
- **bump pydantic from 2.13.4 to 2.13.5**
- **bump mypy from 2.3.0 to 2.3.1**
- **bump mdformat-mkdocs from 5.2.1 to 5.3.0**
- **update uv-build requirement from \<0.12.0,>=0.8.8 to >=0.8.8,\<0.13.0**
- **cover Windows console no-op branch on all platforms**
- **3.12-only CI matrix and Linux-runnable console setup tests**
- **implement ActionProvider protocol for StaticActionProvider**

## [0.3.1] - 2026-09-14

### Changed

- **relax Python pin to >=3.12**

## [0.3.0] - 2026-08-01

### Added

- **implement action description, plan execution helpers, and operator serialization (#44, #45, #46)**

### Changed

- **format documentation with mdformat**
- **add mdformat-front-matters and .github/scripts/ to lint scope**

## [0.2.7] - 2026-08-01

### Fixed

- **ensure release notes end with trailing newline for mdformat**

### Changed

- **clean up lint in release notes generator**

## [0.2.6] - 2026-08-01

### Fixed

- **stop rebinding sys.stdout on import and correct schedule timing**

### Changed

- **format AGENTS.md via mdformat-front-matters plugin**
- **add .agents protocol AGENTS.md at project root**
- **expand suite to 100% coverage with unit and integration tests**
- **enforce 100% coverage with pytest-cov**

## [0.2.5] - 2026-08-01

### Fixed

- **track deepest expanded node depth in search graph metadata**

### Changed

- **sync lockfile to version 0.2.5**
- **automate changelog and release notes generation**
- **auto-generate API reference with mkdocstrings**

## [0.2.2] - 2026-08-01

### Fixed

- **Planner**: `max_depth` is now honored in both sync and async planning, limiting search depth via `Node.depth()` instead of being ignored.
- **Planner**: `PlanStats.total_cost` is now computed as the sum of action costs during plan reconstruction.
- **Actions**: `Action.apply`/`async_apply` treat missing `WorldState` attributes as `0`, so `Increment`/`Decrement` effects create attributes instead of raising `AttributeError`.
- **Actions**: `Set`, `Increment`, `Decrement`, `Equal`, `NotEqual`, `GreaterThan`, and `LessThan` now accept positional arguments as documented.

### Changed

- **Tooling**: Replaced `black`/`isort` with `ruff`, and added `mypy` and `mdformat` as dev dependencies. Updated pre-commit hooks and CI accordingly.

## [0.2.1] - 2026-01-25

### Added

- **Actions API**: `Actions.add_actions` and `Planner` now natively support `Action` objects in addition to 4-tuples.
- **Tests**: Additional test coverage for mixed-format action collections in `test_actions.py`.

### Changed

- **Polish**: Removed unused imports and variables in `example1.py` and `example2.py`.

### Fixed

- **CI/CD**: Resolved documentation deployment failures by adding `mkdocs` and related packages to dev dependencies in `pyproject.toml`.

## [0.2.0] - 2026-01-25

### Added

- **Visualization**: `SearchTreeVisualizer` to export planning trees to Mermaid diagrams or Graphviz DOT format.
- **Sensors**: `Sensor` and `SensorManager` abstractions for dynamic environment perception and state updates.
- **Arbitration**: `GoalArbitrator` to handle multiple goals and select the highest priority one dynamically.
- **Testing**: Comprehensive Pytest suite (`tests/`) covering all core modules with high coverage.

### Changed

- **Strict API**: Enforced keyword-only arguments for `WorldState`, `Goal`, `Predicate`, and `Effect` models.
- **PlanResult**: Refactored `generate_plan` return type from tuple to `PlanResult` NamedTuple for better type safety.
- **Planner Hooks**: Added event hooks (`on_node_expanded`, `on_plan_found`, etc.) to the `Planner` for extensibility.
- **Async Support**: Full `async` support for actions and planning via `async_generate_plan`.

### Fixed

- Fixed `AttributeError` in examples by standardizing `PlanResult`.
- Resolved import errors and strict typing issues in `test_phase3.py`.
- Corrected validation logic for `Goal.target_state` to forbid empty targets.

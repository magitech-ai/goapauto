"""Shared seam scenarios for the collapsed sync/async generator cores.

Each scenario runs through both public drivers (sync and async) and
asserts identical observable outcomes: resulting state, plan, hook
sequence, and error surface. The generator cores are private and
crossed only at the public seam -- except the two pump-contract tests
at the end, which drive ``_drive_sync``/``_drive_async`` directly with
a fake catching core.
"""

import pytest

from goapauto import (
    Action,
    Goal,
    PlanExecutionError,
    Planner,
    PlanResult,
    WorldState,
)
from goapauto.models.actions import Increment, Unset
from goapauto.models.execution import (
    PlanInterruptedError,
    _drive_async,
    _drive_sync,
)

SEARCH_ACTIONS = [
    ("pickup_key", {"key_available": True}, {"has_key": True}, 2.0),
    ("open_door", {"has_key": True, "is_open": False}, {"is_open": True}, 1.0),
    ("unlock_window", {"has_key": True}, {"is_open": True}, 5.0),
]

CONTINUE_ACTIONS = [
    ("step_a", {"start": True}, {"a_done": True}, 1.0),
    ("step_b", {"a_done": True}, {"b_done": True}, 1.0),
    ("step_c", {"b_done": True}, {"goal_reached": True}, 1.0),
]


def _record_hooks(planner: Planner) -> list[str]:
    events: list[str] = []
    for event in (
        "on_action_start",
        "on_action_complete",
        "on_action_failed",
        "on_execution_failed",
        "on_execution_complete",
    ):
        planner.register_hook(event, lambda _event=event, **_kw: events.append(_event))
    return events


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_search_same_plan_both_modes(mode: str):
    planner = Planner(actions_list=SEARCH_ACTIONS, verbose=False)
    state = WorldState(key_available=True, has_key=False, is_open=False)
    goal = Goal(target_state={"is_open": True})
    if mode == "sync":
        result = planner.generate_plan(state, goal)
    else:
        result = await planner.async_generate_plan(state, goal)
    assert result.plan == ["pickup_key", "open_door"]
    assert result.total_cost == 3.0


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_execute_same_state_and_hooks_both_modes(mode: str):
    planner = Planner(
        actions_list=[
            ("open_door", {"has_key": True}, {"is_open": True}, 1.0),
            ("enter", {"is_open": True}, {"inside": True}, 1.0),
        ],
        verbose=False,
    )
    events = _record_hooks(planner)
    initial = WorldState(has_key=True, is_open=False, inside=False)
    if mode == "sync":
        final = planner.execute_plan(initial, ["open_door", "enter"])
    else:
        final = await planner.async_execute_plan(initial, ["open_door", "enter"])
    assert final.is_open is True
    assert final.inside is True
    # Input state is never mutated by execution.
    assert initial.is_open is False
    assert events == [
        "on_action_start",
        "on_action_complete",
        "on_action_start",
        "on_action_complete",
        "on_execution_complete",
    ]


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_execute_empty_plan_both_modes(mode: str):
    planner = Planner(actions_list=SEARCH_ACTIONS, verbose=False)
    initial = WorldState(key_available=True)
    if mode == "sync":
        final = planner.execute_plan(initial, [])
    else:
        final = await planner.async_execute_plan(initial, [])
    assert final.key_available is True
    assert final is not initial


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_continue_same_remaining_plan_both_modes(mode: str):
    planner = Planner(actions_list=CONTINUE_ACTIONS, verbose=False)
    # Checkpoint state is BEFORE step_a's effects, so the fresh optimal
    # plan is [step_a, step_b, step_c] and prefix-stripping is what
    # removes step_a. (From an a_done=True state the fresh plan already
    # starts at step_b and stripping would be a no-op.)
    state = WorldState(start=True, a_done=False, b_done=False, goal_reached=False)
    goal = Goal(target_state={"goal_reached": True})
    if mode == "sync":
        result = planner.continue_plan(state, goal, executed_actions=["step_a"])
    else:
        result = await planner.async_continue_plan(
            state, goal, executed_actions=["step_a"]
        )
    assert result.plan == ["step_b", "step_c"]


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_continue_already_satisfied_both_modes(mode: str):
    planner = Planner(actions_list=CONTINUE_ACTIONS, verbose=False)
    state = WorldState(start=True, a_done=True, b_done=True, goal_reached=True)
    goal = Goal(target_state={"goal_reached": True})
    if mode == "sync":
        result = planner.continue_plan(state, goal, executed_actions=["step_a"])
    else:
        result = await planner.async_continue_plan(
            state, goal, executed_actions=["step_a"]
        )
    assert result.plan == []


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_continue_no_plan_both_modes(mode: str):
    planner = Planner(actions_list=CONTINUE_ACTIONS, verbose=False)
    state = WorldState(start=False, a_done=False, b_done=False, goal_reached=False)
    goal = Goal(target_state={"goal_reached": True})
    if mode == "sync":
        result = planner.continue_plan(state, goal, executed_actions=[])
    else:
        result = await planner.async_continue_plan(state, goal, executed_actions=[])
    assert result.plan is None


async def test_apply_same_effects_both_modes():
    action = Action(
        name="work",
        preconditions={},
        effects={
            "wood": Increment(5),
            "gold": lambda v: v * 2,
            "flag": True,
            "temp": Unset(),
        },
        cost=1.0,
    )
    state = WorldState(wood=0, gold=3, temp=1, flag=False)
    sync_result = action.apply(state)
    async_result = await action.async_apply(state)
    for result in (sync_result, async_result):
        assert result.wood == 5
        assert result.gold == 6
        assert result.flag is True
        assert not hasattr(result, "temp")
    assert sync_result.to_dict() == async_result.to_dict()
    # Input untouched in both modes.
    assert state.wood == 0
    assert state.temp == 1


async def test_sync_apply_coroutine_effect_fails_loud():
    async def bonus(current):
        return current + 10

    action = Action(
        name="bonus_action",
        preconditions={},
        effects={"score": bonus},
        cost=1.0,
    )
    state = WorldState(score=1)
    with pytest.raises(TypeError, match="cannot be used in synchronous apply"):
        action.apply(state)
    result = await action.async_apply(state)
    assert result.score == 11


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_type_error_handler_suppresses_failure_hooks_both_modes(mode: str):
    """Unified rule: TypeError suppresses failure hooks in both modes."""
    planner = Planner(actions_list=[("boom", {}, {"done": True}, 1.0)], verbose=False)
    events = _record_hooks(planner)

    def raise_type_error(state, action):
        raise TypeError("boom")

    async def raise_type_error_async(state, action):
        raise TypeError("boom")

    planner.register_execution_handler(
        "boom", raise_type_error if mode == "sync" else raise_type_error_async
    )
    initial = WorldState(done=False)
    with pytest.raises(TypeError, match="boom"):
        if mode == "sync":
            planner.execute_plan(initial, ["boom"])
        else:
            await planner.async_execute_plan(initial, ["boom"])
    assert events == ["on_action_start"]


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_runtime_error_handler_fires_failure_hooks_both_modes(mode: str):
    planner = Planner(actions_list=[("boom", {}, {"done": True}, 1.0)], verbose=False)
    events = _record_hooks(planner)

    def raise_runtime(state, action):
        raise RuntimeError("boom")

    async def raise_runtime_async(state, action):
        raise RuntimeError("boom")

    planner.register_execution_handler(
        "boom", raise_runtime if mode == "sync" else raise_runtime_async
    )
    initial = WorldState(done=False)
    with pytest.raises(RuntimeError, match="boom"):
        if mode == "sync":
            planner.execute_plan(initial, ["boom"])
        else:
            await planner.async_execute_plan(initial, ["boom"])
    assert events == [
        "on_action_start",
        "on_action_failed",
        "on_execution_failed",
    ]


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_keyboard_interrupt_propagates_without_failure_hooks(mode: str):
    planner = Planner(actions_list=[("boom", {}, {"done": True}, 1.0)], verbose=False)
    events = _record_hooks(planner)

    def raise_keyboard(state, action):
        raise KeyboardInterrupt

    async def raise_keyboard_async(state, action):
        raise KeyboardInterrupt

    planner.register_execution_handler(
        "boom", raise_keyboard if mode == "sync" else raise_keyboard_async
    )
    initial = WorldState(done=False)
    with pytest.raises(KeyboardInterrupt):
        if mode == "sync":
            planner.execute_plan(initial, ["boom"])
        else:
            await planner.async_execute_plan(initial, ["boom"])
    assert "on_action_failed" not in events
    assert "on_execution_failed" not in events


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_interrupt_before_first_action_both_modes(mode: str):
    planner = Planner(actions_list=CONTINUE_ACTIONS, verbose=False)
    initial = WorldState(start=True, a_done=False, b_done=False, goal_reached=False)
    execution = planner.begin_execution(initial, ["step_a", "step_b", "step_c"])
    assert execution.interrupt("halt", source="manual") is True
    with pytest.raises(PlanInterruptedError) as caught:
        if mode == "sync":
            execution.run()
        else:
            await execution.arun()
    error = caught.value
    assert error.executed_actions == []
    assert error.remaining_actions == ["step_a", "step_b", "step_c"]
    assert error.reason == "halt"
    assert error.source == "manual"
    assert execution.is_interrupted is True


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_interrupt_after_first_action_both_modes(mode: str):
    planner = Planner(actions_list=CONTINUE_ACTIONS, verbose=False)
    initial = WorldState(start=True, a_done=False, b_done=False, goal_reached=False)
    execution = planner.begin_execution(initial, ["step_a", "step_b", "step_c"])

    def interrupt_after_first(*, action, state):
        execution.interrupt("enough", source="manual")

    planner.register_hook("on_action_complete", interrupt_after_first)
    with pytest.raises(PlanInterruptedError) as caught:
        if mode == "sync":
            execution.run()
        else:
            await execution.arun()
    error = caught.value
    assert error.executed_actions == ["step_a"]
    assert error.remaining_actions == ["step_b", "step_c"]
    assert error.next_action == "step_b"
    assert error.state.a_done is True
    assert error.state_diff["a_done"] == (False, True)


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_generate_already_satisfied_both_modes(mode: str):
    planner = Planner(actions_list=[], verbose=False)
    state = WorldState(done=True)
    goal = Goal(target_state={"done": True})
    if mode == "sync":
        result = planner.generate_plan(state, goal)
    else:
        result = await planner.async_generate_plan(state, goal)
    assert result.plan == []
    assert "already satisfied" in result.message


async def test_async_handler_via_async_execute_plan():
    planner = Planner(
        actions_list=[("step", {"start": True}, {"end": True}, 1.0)],
        verbose=False,
    )

    async def async_handler(state, action):
        new_state = state.copy(deep=True)
        new_state.end = True
        return new_state

    planner.register_execution_handler("step", async_handler)
    final = await planner.async_execute_plan(WorldState(start=True), ["step"])
    assert final.end is True
    with pytest.raises(PlanExecutionError):
        await planner.async_execute_plan(WorldState(start=False), ["step"])


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_budget_exhaustion_both_modes(mode: str):
    planner = Planner(
        actions_list=[("inc", {}, {"x": Increment(amount=1)}, 1.0)],
        verbose=False,
    )
    if mode == "sync":
        result = planner.generate_plan(WorldState(x=0), {"x": 200}, time_budget=1e-6)
    else:
        result = await planner.async_generate_plan(
            WorldState(x=0), {"x": 200}, time_budget=1e-6
        )
    assert result.plan is None
    assert "budget" in result.message.lower()
    assert planner.stats.budget_exhausted is True
    assert planner.stats.budget_limit == 1e-6


async def test_apply_error_paths_both_modes():
    needs_key = Action(
        name="needs_key", preconditions={"has_key": True}, effects={}, cost=1.0
    )
    with pytest.raises(ValueError, match="not applicable"):
        needs_key.apply(WorldState(has_key=False))
    with pytest.raises(ValueError, match="not applicable"):
        await needs_key.async_apply(WorldState(has_key=False))

    def broken_sync(value):
        raise RuntimeError("sync boom")

    async def broken_async(value):
        raise RuntimeError("async boom")

    with pytest.raises(RuntimeError, match="sync boom"):
        Action(
            name="bad_sync", preconditions={}, effects={"x": broken_sync}, cost=1.0
        ).apply(WorldState(x=1))
    with pytest.raises(RuntimeError, match="async boom"):
        await Action(
            name="bad_async", preconditions={}, effects={"x": broken_async}, cost=1.0
        ).async_apply(WorldState(x=1))

    ghost = Action(name="ghost", preconditions={}, effects={"ghost": Unset()}, cost=1.0)
    for result in (
        ghost.apply(WorldState(other=1)),
        await ghost.async_apply(WorldState(other=1)),
    ):
        assert result.other == 1
        assert not hasattr(result, "ghost")


@pytest.mark.parametrize("mode", ["run", "arun"])
async def test_plan_execution_error_handler_skips_failure_hooks(mode: str):
    planner = Planner(actions_list=[("boom", {}, {"done": True}, 1.0)], verbose=False)
    events = _record_hooks(planner)

    def handler(state, action):
        raise PlanExecutionError("handler-level failure")

    async def handler_async(state, action):
        raise PlanExecutionError("handler-level failure")

    planner.register_execution_handler(
        "boom", handler if mode == "run" else handler_async
    )
    execution = planner.begin_execution(WorldState(done=False), ["boom"])
    with pytest.raises(PlanExecutionError):
        if mode == "run":
            execution.run()
        else:
            await execution.arun()
    assert "on_action_failed" not in events
    assert "on_execution_failed" not in events
    assert execution.is_complete is False


def test_sync_handler_stop_iteration_propagates_without_failure_hooks():
    """Declared difference: sync StopIteration from a handler propagates
    as StopIteration and does not fire failure hooks (former inline
    loops fired them). Plain ``def`` test: inside a coroutine frame
    PEP 479 would transform the propagated StopIteration."""
    planner = Planner(actions_list=[("boom", {}, {"done": True}, 1.0)], verbose=False)
    events = _record_hooks(planner)

    def handler(state, action):
        raise StopIteration

    planner.register_execution_handler("boom", handler)
    with pytest.raises(StopIteration):
        planner.execute_plan(WorldState(done=False), ["boom"])
    assert events == ["on_action_start"]


def test_sync_effect_stop_iteration_surfaces_as_runtime_error():
    """PEP 479: a sync effect raising StopIteration inside the apply
    generator core surfaces as RuntimeError, in both drivers' homes."""

    def bad_effect(value):
        raise StopIteration

    action = Action(name="bad", preconditions={}, effects={"x": bad_effect}, cost=1.0)
    with pytest.raises(RuntimeError, match="generator raised StopIteration"):
        action.apply(WorldState(x=1))


async def test_async_execute_validation_errors_at_await_time():
    # Each coroutine is created OUTSIDE the raises block: creation must
    # not raise, awaiting must. That pins call-time vs await-time.
    planner = Planner(
        actions_list=[("step", {"start": True}, {"end": True}, 1.0)],
        verbose=False,
    )
    coro = planner.async_execute_plan("not-a-state", ["step"])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be a WorldState"):
        await coro
    coro = planner.async_execute_plan(
        WorldState(), PlanResult(plan=None, message="None plan")
    )
    with pytest.raises(ValueError, match="contains no valid plan"):
        await coro
    coro = planner.async_execute_plan(WorldState(), "invalid-type")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be a list"):
        await coro
    coro = planner.async_execute_plan(WorldState(), [999])  # type: ignore[list-item]
    with pytest.raises(TypeError, match="must be an Action or action name"):
        await coro
    coro = planner.async_execute_plan(WorldState(), ["unknown_step"])
    with pytest.raises(KeyError, match="not found"):
        await coro


async def test_arun_post_loop_interrupt():
    planner = Planner(actions_list=CONTINUE_ACTIONS, verbose=False)
    completed: list[str] = []
    planner.register_hook(
        "on_execution_complete", lambda **_kw: completed.append("complete")
    )
    initial = WorldState(start=True, a_done=False, b_done=False, goal_reached=False)
    execution = planner.begin_execution(initial, ["step_a", "step_b", "step_c"])

    def on_complete(*, action, state):
        if action.name == "step_c":
            execution.interrupt("done early", source="sensor")

    planner.register_hook("on_action_complete", on_complete)
    with pytest.raises(PlanInterruptedError) as caught:
        await execution.arun()
    assert caught.value.remaining_actions == []
    assert caught.value.next_action is None
    assert completed == []
    assert execution.is_interrupted is True


async def test_async_continue_budget_and_all_executed():
    planner = Planner(actions_list=CONTINUE_ACTIONS, verbose=False)
    goal = Goal(target_state={"goal_reached": True})
    starved = WorldState(start=True, a_done=False, b_done=False, goal_reached=False)
    result = await planner.async_continue_plan(
        starved, goal, executed_actions=[], time_budget=1e-6
    )
    assert result.plan is None
    assert "budget" in result.message.lower()
    assert planner.stats.budget_exhausted is True

    fresh = WorldState(start=True, a_done=False, b_done=False, goal_reached=False)
    result = await planner.async_continue_plan(
        fresh, goal, executed_actions=["step_a", "step_b", "step_c"]
    )
    assert result.plan == []
    assert "complete the plan" in result.message


async def test_async_validation_runs_before_header(capsys):
    planner = Planner(actions_list=[("a", {}, {"x": 1}, 1.0)], verbose=True)
    with pytest.raises(ValueError):
        await planner.async_generate_plan(
            WorldState(), {"x": 1}, time_budget=float("nan")
        )
    assert "GOAL-ORIENTED ACTION PLANNING" not in capsys.readouterr().out


@pytest.mark.parametrize("mode", ["run", "arun"])
async def test_run_arun_unknown_and_inapplicable_terminal_states(mode: str):
    planner = Planner(actions_list=CONTINUE_ACTIONS, verbose=False)
    initial = WorldState(start=True, a_done=False, b_done=False, goal_reached=False)

    unknown = planner.begin_execution(initial, ["nope"])
    with pytest.raises(KeyError):
        if mode == "run":
            unknown.run()
        else:
            await unknown.arun()
    assert unknown.is_interrupted is False
    assert unknown.is_complete is False

    failed: list[str] = []
    planner.register_hook("on_execution_failed", lambda **_kw: failed.append("failed"))
    inapplicable = planner.begin_execution(initial, ["step_b"])
    with pytest.raises(PlanExecutionError):
        if mode == "run":
            inapplicable.run()
        else:
            await inapplicable.arun()
    assert failed == ["failed"]
    assert inapplicable.is_interrupted is False
    assert inapplicable.is_complete is False


def test_drive_sync_core_catching_and_returning():
    """Pump contract: a core that catches a performer exception and
    returns hands its return value back through the pump."""

    def catching_gen():
        try:
            yield "request"
        except ValueError:
            return "caught"
        yield "unreachable"

    def perform(request):
        raise ValueError("boom")

    assert _drive_sync(catching_gen(), perform) == "caught"


async def test_drive_async_core_catching_and_returning():
    def catching_gen():
        try:
            yield "request"
        except ValueError:
            return "caught"
        yield "unreachable"

    async def perform(request):
        raise ValueError("boom")

    assert await _drive_async(catching_gen(), perform) == "caught"

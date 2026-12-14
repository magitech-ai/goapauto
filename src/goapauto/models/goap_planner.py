from __future__ import annotations

import heapq
import inspect
import io
import itertools
import logging
import math
import os
import sys
import time
from collections.abc import Callable, Generator
from dataclasses import dataclass
from typing import (
    Any,
    NamedTuple,
    TypeVar,
)

from goapauto.models.action_provider import ActionProvider, StaticActionProvider
from goapauto.models.actions import Action, Actions
from goapauto.models.execution import (
    PlanExecution,
    _ActionStep,
    _drive_async,
    _drive_sync,
)
from goapauto.models.goal import Goal
from goapauto.models.hooks import EdgeData, HooksModule, NodeData
from goapauto.models.node import Node
from goapauto.models.worldstate import WorldState


# Set up console for Windows to support Unicode
def _configure_windows_console() -> None:
    """Reconfigure stdout for UTF-8 output on Windows.

    No-op on other platforms. Mutates the existing stream instead of
    rebinding ``sys.stdout`` so pytest capture and other frameworks keep a
    valid reference. Tolerates streams that cannot be reconfigured.
    """
    if os.name != "nt":
        return
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="ignore")  # type: ignore[union-attr]
    except (AttributeError, io.UnsupportedOperation, ValueError):
        # stdout may be a StringIO, already closed, or not reconfigure-able.
        pass


_configure_windows_console()


def safe_print(*args, **kwargs):
    """Safely print text that might contain Unicode characters."""
    try:
        print(*args, **kwargs)
    except UnicodeEncodeError:
        # Fallback for environments that can't handle certain Unicode chars
        cleaned = [str(arg).encode("ascii", "replace").decode("ascii") for arg in args]
        print(*cleaned, **{k: v for k, v in kwargs.items() if k != "end"})


logger = logging.getLogger(__name__)
T = TypeVar("T", bound="Planner")

# Type aliases for better readability
Plan = list[str]


@dataclass
class ScheduleStep:
    """A single step in a temporal schedule."""

    action: str
    start_time: float
    end_time: float
    cost: float


@dataclass
class Schedule:
    """Temporal schedule for a plan with action start/end times."""

    steps: list[ScheduleStep]
    makespan: float
    total_cost: float

    def to_list(self) -> list[dict]:
        """Convert to list of dicts for serialization."""
        return [
            {
                "action": step.action,
                "start_time": step.start_time,
                "end_time": step.end_time,
                "duration": step.end_time - step.start_time,
                "cost": step.cost,
            }
            for step in self.steps
        ]


class PlanExecutionError(ValueError):
    """Exception raised when plan execution fails (e.g. precondition not met)."""

    pass


class PlanResult(NamedTuple):
    """Result of a planning operation."""

    plan: Plan | None
    message: str
    schedule: Schedule | None = None
    makespan: float | None = None
    total_cost: float = 0.0


StateKey = int  # Hash of a WorldState
HeuristicFn = Callable[[WorldState, Goal | dict[str, Any]], float]


@dataclass
class PlanStats:
    """Statistics about the planning process."""

    nodes_expanded: int = 0
    nodes_visited: int = 0
    plan_length: int = 0
    total_cost: float = 0.0
    execution_time: float = 0.0
    budget_exhausted: bool = False
    budget_limit: float | None = None


def _validate_time_budget(time_budget: float | None) -> None:
    """Validate a per-call planning time budget, fail-loud.

    Shared by the planner entry points and ReplanPolicy (which validates
    eagerly at construction). ``None`` means unlimited; ``+inf`` is allowed
    and behaves as unlimited.
    """
    if time_budget is None:
        return
    if isinstance(time_budget, bool) or not isinstance(time_budget, (int, float)):
        raise TypeError(
            "time_budget must be a number of seconds or None, "
            f"got {type(time_budget).__name__}"
        )
    if math.isnan(time_budget) or time_budget <= 0:
        raise ValueError(f"time_budget must be positive, got {time_budget}")


class Planner:
    """Goal-Oriented Action Planner (GOAP) implementation using A* search.

    This class implements a planning system that finds a sequence of actions to
    achieve a goal state from an initial state, using A* search with a heuristic.

    The default search is Dijkstra's algorithm (h=0): always admissible, so
    the first plan found is optimal. Pass ``heuristic_fn`` for guided (but
    only optimal if admissible) search.

    Planning errors propagate to the caller -- invalid inputs, broken
    predicates, failing providers, and broken hooks raise instead of
    returning an empty result. A ``PlanResult`` with ``plan=None`` means
    "no plan found", not "an error occurred".

    Thread safety: not thread-safe. Use one Planner per thread; do not share
    it across threads without external synchronization.

    Attributes:
        providers: List of ActionProvider instances
        max_iterations: Maximum number of iterations before giving up
        stats: Statistics about the last planning operation
        verbose: Whether to print progress to stdout
    """

    def __init__(
        self,
        actions_list: list[tuple[str, dict[str, Any], dict[str, Any], float]]
        | None = None,
        providers: list[ActionProvider] | None = None,
        max_iterations: int = 1000,
        heuristic_fn: HeuristicFn | None = None,
        verbose: bool = True,
        logger: logging.Logger | None = None,
        cost_weights: dict[str, float] | list[float] | None = None,
    ) -> None:
        """Initialize the planner with optional actions, providers, and config.

        Args:
            actions_list: Optional list of action tuples (name, preconditions, effects, cost)
            providers: Optional list of ActionProvider instances
            max_iterations: Maximum number of iterations for the search algorithm
            heuristic_fn: Optional default heuristic function. When omitted the
                search runs Dijkstra's algorithm (h=0), which is always
                optimal; a custom function must be admissible to keep that
                guarantee.
            verbose: Whether to print progress messages to stdout (default True)
            logger: Optional custom logger instance (uses module logger if None)
            cost_weights: Optional weights for multi-dimensional costs.
                If dict: keys match action cost dict keys (e.g., {"time": 1.0, "energy": 0.5})
                If list: weights correspond to cost list indices
                If None: actions must use scalar costs
        """
        self.providers = list(providers) if providers is not None else []
        if actions_list:
            static_actions = Actions()
            static_actions.add_actions(actions_list)
            self.providers.append(StaticActionProvider(static_actions))

        self.max_iterations = max_iterations
        self.stats = PlanStats()
        self.heuristic_fn = heuristic_fn
        self.verbose = verbose
        self._logger = logger if logger is not None else logging.getLogger(__name__)
        self.cost_weights = cost_weights

        # Hooks and search graph module
        self._hooks = HooksModule()

        self.execution_handlers: dict[str, Callable[..., Any]] = {}

        # Search graph tracking (for visualization/debugging)
        # Now managed by _hooks module

    def _get_scalar_cost(self, action: Action) -> float:
        """Compute scalar cost from action's potentially multi-dimensional cost.

        If cost_weights is set, computes weighted sum. Otherwise returns scalar cost.
        """
        cost = action.cost
        if self.cost_weights is None:
            # Scalar cost - return as-is (convert to float)
            if isinstance(cost, (int, float)):
                return float(cost)
            raise ValueError(
                "Action has multi-dimensional cost but no cost_weights provided"
            )

        if isinstance(cost, (int, float)):
            # Scalar cost with weights - just return it (weights not applicable)
            return float(cost)

        if isinstance(cost, dict) and isinstance(self.cost_weights, dict):
            # Both are dicts - compute weighted sum
            total = 0.0
            for key, value in cost.items():
                weight = self.cost_weights.get(key, 0.0)
                total += float(value) * weight
            return total

        if isinstance(cost, list) and isinstance(self.cost_weights, list):
            # Both are lists - compute dot product
            if len(cost) != len(self.cost_weights):
                raise ValueError(
                    "Cost list and cost_weights list must have same length"
                )
            return sum(
                float(c) * w for c, w in zip(cost, self.cost_weights, strict=True)
            )

        raise ValueError("Incompatible cost and cost_weights types")

    def _log(self, level: int, msg: str, *args, **kwargs) -> None:
        """Log a message if verbose, always log to logger."""
        if self._logger:
            self._logger.log(level, msg, *args, **kwargs)
        if self.verbose:
            safe_print(msg, *args, **kwargs)

    def register_hook(
        self, event: str, callback: Callable[..., Any], required: bool = True
    ) -> bool:
        """Register a callback for a specific planner event.

        Args:
            event: One of 'on_node_expanded', 'on_plan_found', 'on_search_failed',
                'on_budget_exhausted', 'on_action_start', 'on_action_complete',
                'on_action_failed', 'on_execution_complete', 'on_execution_failed',
                'on_execution_interrupted'
            callback: The function to call when the event occurs
            required: If True (default), raise on unknown event. If False, silently
                ignore unknown events (useful for conditional registration).

        Returns:
            True if registered, False if ignored (when required=False and event unknown).
        """
        return self._hooks.register_hook(event, callback, required=required)

    def trigger_hook(self, event: str, *args: Any, **kwargs: Any) -> None:
        """Trigger a hook event manually.

        Args:
            event: Event name to trigger
            *args: Positional arguments passed to callbacks
            **kwargs: Keyword arguments passed to callbacks

        Hook errors propagate to the caller -- a broken hook fails loudly
        instead of being silently swallowed.
        """
        self._hooks.trigger_hook(event, *args, **kwargs)

    def register_execution_handler(
        self, action_name: str, handler: Callable[..., Any]
    ) -> None:
        """Register a custom execution handler for an action.

        Args:
            action_name: The name of the action to handle
            handler: Callable that takes (current_state, action) and returns updated WorldState
        """
        if not isinstance(action_name, str) or not action_name.strip():
            raise ValueError("Action name must be a non-empty string")
        if not callable(handler):
            raise TypeError("Handler must be callable")
        self.execution_handlers[action_name] = handler

    @property
    def hooks(self) -> dict[str, list[Callable[..., Any]]]:
        """Access to the underlying hooks dict for backward compatibility."""
        return self._hooks.hooks

    @property
    def hooks_module(self) -> HooksModule:
        """Access to the underlying hooks module."""
        return self._hooks

    def _get_action_by_name(
        self, action_name: str, state: WorldState, goal: Goal | None = None
    ) -> Action | None:
        """Look up an action by name across all registered ActionProviders for a given state."""
        for provider in self.providers:
            actions = provider.provide_actions(state, goal)
            for action in actions:
                if action.name == action_name:
                    return action
        return None

    def get_action(
        self, name: str, state: WorldState, *, goal: Goal | None = None
    ) -> Action | None:
        """Look up an action by name across all registered ActionProviders.

        Public form of the provider lookup the planner uses internally.
        Re-queries providers on every call, so dynamic (e.g. model-backed)
        providers are always fresh -- with expensive providers that is a
        provider call per invocation.

        Args:
            name: The action name to look up
            state: The WorldState context for dynamic providers
            goal: Optional Goal context for dynamic providers

        Returns:
            The matching Action, or None if no provider offers that name.
        """
        return self._get_action_by_name(name, state, goal)

    def _perform_action_sync(
        self, action: Action, state: WorldState, *, async_handler_message: str
    ) -> WorldState:
        """Apply one action synchronously: registered handler, else ``action.apply``."""
        if action.name in self.execution_handlers:
            handler = self.execution_handlers[action.name]
            if inspect.iscoroutinefunction(handler):
                raise TypeError(async_handler_message)
            return handler(state, action)
        return action.apply(state)

    async def _perform_action_async(
        self, action: Action, state: WorldState
    ) -> WorldState:
        """Apply one action asynchronously, awaiting coroutine handlers."""
        if action.name in self.execution_handlers:
            handler = self.execution_handlers[action.name]
            if inspect.iscoroutinefunction(handler):
                return await handler(state, action)
            return handler(state, action)
        return await action.async_apply(state)

    @staticmethod
    def _normalize_plan_steps(
        plan: Plan | list[Action] | PlanResult,
    ) -> list[str | Action]:
        """Unwrap a plan argument to a step list, exactly as the twin loops did."""
        if hasattr(plan, "plan") and hasattr(plan, "message"):
            p_plan = plan.plan
            if p_plan is None:
                raise ValueError("PlanResult contains no valid plan to execute.")
            return list(p_plan)
        elif isinstance(plan, list):
            return list(plan)
        elif isinstance(plan, tuple):
            return list(plan)
        else:
            raise TypeError(
                "plan must be a list of action names/Action objects or a PlanResult"
            )

    def _execute_gen(
        self,
        initial_state: WorldState,
        plan: Plan | list[Action] | PlanResult,
        goal: Goal | None = None,
    ) -> Generator[_ActionStep, Any, WorldState]:
        """The one plan-execution loop, as a generator core.

        Yields each action application to the sync or async driver.
        Failure-hook semantics live here, once: hooks are suppressed
        for ``TypeError`` and ``PlanExecutionError`` in both modes.
        """
        if not isinstance(initial_state, WorldState):
            raise TypeError("initial_state must be a WorldState instance")

        steps = self._normalize_plan_steps(plan)
        current_state = initial_state.copy(deep=True)

        for step in steps:
            action: Action | None = None
            if isinstance(step, Action):
                action = step
            elif isinstance(step, str):
                action = self._get_action_by_name(step, current_state, goal)
                if action is None:
                    raise KeyError(
                        f"Action '{step}' not found in registered providers."
                    )
            else:
                raise TypeError(
                    f"Plan step must be an Action or action name string, got {type(step)}"
                )

            if not action.is_applicable(current_state):
                self._trigger_hook(
                    "on_action_failed", action=action, state=current_state
                )
                self._trigger_hook(
                    "on_execution_failed", action=action, state=current_state
                )
                raise PlanExecutionError(
                    f"Action '{action.name}' is not applicable to current state."
                )

            self._trigger_hook("on_action_start", action=action, state=current_state)

            try:
                current_state = yield _ActionStep(action, current_state)
            except Exception as e:
                if not isinstance(e, (TypeError, PlanExecutionError)):
                    self._trigger_hook(
                        "on_action_failed", action=action, state=current_state
                    )
                    self._trigger_hook(
                        "on_execution_failed", action=action, state=current_state
                    )
                raise

            self._trigger_hook("on_action_complete", action=action, state=current_state)

        self._trigger_hook("on_execution_complete", state=current_state)
        return current_state

    def execute_plan(
        self,
        initial_state: WorldState,
        plan: Plan | list[Action] | PlanResult,
        goal: Goal | None = None,
    ) -> WorldState:
        """Execute a sequence of actions on the initial state and return the final state.

        Args:
            initial_state: Starting WorldState
            plan: Sequence of action names, Action objects, or a PlanResult
            goal: Optional Goal context for dynamic action providers

        Returns:
            WorldState after executing all plan steps

        Raises:
            TypeError: If initial_state/plan has an invalid type or an async handler is used
            ValueError: If PlanResult.plan is None
            KeyError: If an action name is not found in registered providers
            PlanExecutionError: If an action's preconditions are not met
        """

        def perform(step: _ActionStep) -> WorldState:
            return self._perform_action_sync(
                step.action,
                step.state,
                async_handler_message=(
                    f"Async execution handler for action '{step.action.name}' cannot be used in "
                    "synchronous execute_plan. Use async_execute_plan instead."
                ),
            )

        return _drive_sync(self._execute_gen(initial_state, plan, goal), perform)

    async def async_execute_plan(
        self,
        initial_state: WorldState,
        plan: Plan | list[Action] | PlanResult,
        goal: Goal | None = None,
    ) -> WorldState:
        """Asynchronously execute a sequence of actions on the initial state.

        Args:
            initial_state: Starting WorldState
            plan: Sequence of action names, Action objects, or a PlanResult
            goal: Optional Goal context for dynamic action providers

        Returns:
            WorldState after executing all plan steps

        Raises:
            TypeError: If initial_state/plan has an invalid type
            ValueError: If PlanResult.plan is None
            KeyError: If an action name is not found in registered providers
            PlanExecutionError: If an action's preconditions are not met
        """

        async def perform(step: _ActionStep) -> WorldState:
            return await self._perform_action_async(step.action, step.state)

        return await _drive_async(self._execute_gen(initial_state, plan, goal), perform)

    def begin_execution(
        self,
        initial_state: WorldState,
        plan: Plan | list[Action] | PlanResult,
        goal: Goal | None = None,
    ) -> PlanExecution:
        """Begin an interruptible execution of a plan, returning a handle.

        The handle (:class:`goapauto.models.execution.PlanExecution`) lets
        callers interrupt the in-flight run between actions via
        ``execution.interrupt(reason, source=...)`` -- from another thread, a
        hook, or a watchdog. Run it with ``execution.run()`` /
        ``execution.arun()``; an honored interrupt raises
        :class:`goapauto.models.execution.PlanInterruptedError` carrying the
        partial state, executed/remaining actions, and the reason.

        Container/step *type* validation happens eagerly here (fail fast);
        action-name resolution stays lazy per step because providers are
        state-dependent. Steps are normalized to action-name strings at
        ``begin_execution`` time. The deep copy of ``initial_state`` happens
        at ``run()``/``arun()`` start, not here -- parity with
        ``execute_plan`` (same TOCTOU contract).

        Args:
            initial_state: Starting WorldState
            plan: Sequence of action names, Action objects, or a PlanResult
            goal: Optional Goal context for dynamic action providers

        Returns:
            A PlanExecution handle for the normalized plan

        Raises:
            TypeError: If initial_state/plan has an invalid type
            ValueError: If PlanResult.plan is None
        """
        if not isinstance(initial_state, WorldState):
            raise TypeError("initial_state must be a WorldState instance")

        raw_steps = self._normalize_plan_steps(plan)

        names: list[str] = []
        for step in raw_steps:
            if isinstance(step, Action):
                names.append(step.name)
            elif isinstance(step, str):
                names.append(step)
            else:
                raise TypeError(
                    f"Plan step must be an Action or action name string, got {type(step)}"
                )

        return PlanExecution(self, initial_state, names, goal)

    def _trigger_hook(self, event: str, *args: Any, **kwargs: Any) -> None:
        """Trigger all registered callbacks for an event.

        Hook errors propagate to the caller -- a broken hook fails loudly
        instead of being silently swallowed.
        """
        self._hooks.trigger_hook(event, *args, **kwargs)

    def _display_statistics(self) -> None:
        """Display planning statistics in a consistent format."""
        if not hasattr(self, "stats") or not self.stats:
            return

        stats = self.stats
        self._log(logging.INFO, "\n" + "=" * 50)
        self._log(logging.INFO, "PLANNING STATISTICS")
        self._log(logging.INFO, "=" * 50)
        self._log(logging.INFO, f"- Nodes expanded: {stats.nodes_expanded}")
        self._log(logging.INFO, f"- Nodes visited: {stats.nodes_visited}")
        self._log(logging.INFO, f"- Plan length: {stats.plan_length}")
        self._log(logging.INFO, f"- Total cost: {stats.total_cost:.2f}")
        self._log(logging.INFO, f"- Execution time: {stats.execution_time:.4f} seconds")
        self._log(logging.INFO, "=" * 50 + "\n")

    def _prepare_plan(
        self,
        world_state: dict[str, Any] | WorldState,
        goal: dict[str, Any] | Goal,
        max_depth: int | None,
        heuristic_fn: HeuristicFn | None,
        time_budget: float | None,
    ) -> tuple[WorldState, Goal, HeuristicFn | None, float]:
        """Shared planning preamble: validate budget, header, stats, convert.

        Returns ``(world_state, goal, h_fn, start_time)`` with inputs
        converted to ``WorldState``/``Goal``. The already-satisfied
        shortcut and the ``deadline`` computation stay with each caller,
        in the original order (deadline after the shortcut).
        """
        _validate_time_budget(time_budget)

        self._print_header(goal)
        start_time = time.time()
        self.stats = PlanStats()
        self.stats.budget_limit = time_budget
        h_fn = heuristic_fn or self.heuristic_fn

        world_state, goal = self._validate_and_convert(world_state, goal, max_depth)
        return world_state, goal, h_fn, start_time

    def generate_plan(
        self,
        world_state: dict[str, Any] | WorldState,
        goal: dict[str, Any] | Goal,
        max_depth: int | None = None,
        heuristic_fn: HeuristicFn | None = None,
        time_budget: float | None = None,
    ) -> PlanResult:
        """Generate a plan to achieve the given goal.

        Args:
            world_state: The current state of the world
            goal: The goal to achieve
            max_depth: Optional maximum depth for the search
            heuristic_fn: Optional custom heuristic function for this plan.
                When omitted the search runs Dijkstra's algorithm (h=0).
            time_budget: Optional wall-clock budget in seconds for the search.
                When the deadline passes the search stops and the result
                reports the miss explicitly (``plan`` is None,
                ``stats.budget_exhausted`` is True) instead of hanging the
                tick. ``None`` (default) means unlimited -- the search
                behaves exactly as before.

        Returns:
            PlanResult. ``plan`` is None when no plan was found.

        Raises:
            TypeError: If the inputs have invalid types.
            ValueError: If the inputs are invalid.
            Exception: Any error from predicates, providers, or hooks
                propagates -- planning fails loudly instead of returning
                an empty result.
        """
        world_state, goal, h_fn, start_time = self._prepare_plan(
            world_state, goal, max_depth, heuristic_fn, time_budget
        )

        if goal.is_satisfied(world_state):
            self.stats.execution_time = time.time() - start_time
            return PlanResult(plan=[], message="✅ Goal is already satisfied!")

        deadline = time.monotonic() + time_budget if time_budget is not None else None

        plan, schedule = self._find_plan(world_state, goal, max_depth, h_fn, deadline)
        return self._finalize_plan_generation(plan, schedule, start_time)

    def continue_plan(
        self,
        world_state: dict[str, Any] | WorldState,
        goal: dict[str, Any] | Goal,
        executed_actions: list[str],
        max_depth: int | None = None,
        heuristic_fn: HeuristicFn | None = None,
        time_budget: float | None = None,
    ) -> PlanResult:
        """Continue planning from a checkpoint after executing some actions.

        This allows incremental replanning by reusing the already-executed actions
        and finding the remainder of the plan from the current state.

        Args:
            world_state: The current state of the world (after executing actions)
            goal: The goal to achieve
            executed_actions: List of action names that have already been executed
            max_depth: Optional maximum depth for the search
            heuristic_fn: Optional custom heuristic function for this plan
            time_budget: Optional wall-clock budget in seconds for the search.
                Behaves exactly as in :meth:`generate_plan`.

        Returns:
            PlanResult with the remaining plan steps

        Raises:
            TypeError: If the inputs have invalid types.
            ValueError: If the inputs are invalid.
            Exception: Any error from predicates, providers, or hooks
                propagates -- planning fails loudly instead of returning
                an empty result.
        """
        world_state, goal, h_fn, start_time = self._prepare_plan(
            world_state, goal, max_depth, heuristic_fn, time_budget
        )

        if goal.is_satisfied(world_state):
            self.stats.execution_time = time.time() - start_time
            return PlanResult(plan=[], message="✅ Goal is already satisfied!")

        deadline = time.monotonic() + time_budget if time_budget is not None else None

        # Find plan from current state
        plan, schedule = self._find_plan(world_state, goal, max_depth, h_fn, deadline)
        return self._finish_continue_plan(plan, executed_actions, start_time)

    async def async_generate_plan(
        self,
        world_state: dict[str, Any] | WorldState,
        goal: dict[str, Any] | Goal,
        max_depth: int | None = None,
        heuristic_fn: HeuristicFn | None = None,
        time_budget: float | None = None,
    ) -> PlanResult:
        """Asynchronously generate a plan.

        Args:
            world_state: The current state of the world
            goal: The goal to achieve
            max_depth: Optional maximum depth for the search
            heuristic_fn: Optional custom heuristic function for this plan
            time_budget: Optional wall-clock budget in seconds for the search.
                Behaves exactly as in :meth:`generate_plan`.

        Raises:
            TypeError: If the inputs have invalid types.
            ValueError: If the inputs are invalid.
            Exception: Any error from predicates, providers, or hooks
                propagates -- planning fails loudly instead of returning
                an empty result.
        """
        world_state, goal, h_fn, start_time = self._prepare_plan(
            world_state, goal, max_depth, heuristic_fn, time_budget
        )

        if goal.is_satisfied(world_state):
            self.stats.execution_time = time.time() - start_time
            return PlanResult(plan=[], message="✅ Goal is already satisfied!")

        deadline = time.monotonic() + time_budget if time_budget is not None else None

        plan, schedule = await self._async_find_plan(
            world_state, goal, max_depth, h_fn, deadline
        )
        return self._finalize_plan_generation(plan, schedule, start_time)

    def _finish_continue_plan(
        self, plan: Plan | None, executed_actions: list[str], start_time: float
    ) -> PlanResult:
        """Strip the executed prefix and finalize a continued plan.

        Shared by :meth:`continue_plan` and :meth:`async_continue_plan`.
        The schedule of the fresh plan is deliberately not carried over:
        the remaining steps are returned without one, as before.
        """
        if not plan:
            return self._finalize_plan_generation([], None, start_time)

        # Filter out already executed actions from the beginning of the plan.
        # Only a leading run matching the executed sequence in order is
        # stripped: executed actions that are not a prefix of the fresh
        # plan are left alone so needed later steps are never dropped.
        remaining_plan = list(plan)
        for executed_name in executed_actions:
            if remaining_plan and remaining_plan[0] == executed_name:
                remaining_plan.pop(0)
            else:
                break

        if not remaining_plan:
            self.stats.execution_time = time.time() - start_time
            return PlanResult(
                plan=[],
                message="✅ All executed actions complete the plan!",
                schedule=None,
            )

        self.stats.plan_length = len(remaining_plan)
        self.stats.execution_time = time.time() - start_time

        self._log(logging.INFO, "\n" + "=" * 50)
        self._log(logging.INFO, "CONTINUED PLAN GENERATION COMPLETE")
        self._log(logging.INFO, "=" * 50)

        self._log(
            logging.INFO,
            f"\n[SUCCESS] Found remaining plan with {len(remaining_plan)} actions",
        )
        self._log(logging.INFO, "\nPLAN STEPS:")
        for i, action_name in enumerate(remaining_plan, 1):
            self._log(logging.INFO, f"  {i}. {action_name}")
        self._display_statistics()
        self._trigger_hook("on_plan_found", plan=remaining_plan, stats=self.stats)

        return PlanResult(
            plan=remaining_plan,
            message=f"[SUCCESS] Found remaining plan with {len(remaining_plan)} actions",
        )

    async def async_continue_plan(
        self,
        world_state: dict[str, Any] | WorldState,
        goal: dict[str, Any] | Goal,
        executed_actions: list[str],
        max_depth: int | None = None,
        heuristic_fn: HeuristicFn | None = None,
        time_budget: float | None = None,
    ) -> PlanResult:
        """Asynchronously continue planning from a checkpoint.

        Async twin of :meth:`continue_plan`: same prefix stripping and
        finalization, with the search driven through the async search
        driver so coroutine effects are awaited during planning.

        Args:
            world_state: The current state of the world (after executing actions)
            goal: The goal to achieve
            executed_actions: List of action names that have already been executed
            max_depth: Optional maximum depth for the search
            heuristic_fn: Optional custom heuristic function for this plan
            time_budget: Optional wall-clock budget in seconds for the search.
                Behaves exactly as in :meth:`generate_plan`.

        Returns:
            PlanResult with the remaining plan steps

        Raises:
            TypeError: If the inputs have invalid types.
            ValueError: If the inputs are invalid.
            Exception: Any error from predicates, providers, or hooks
                propagates -- planning fails loudly instead of returning
                an empty result.
        """
        world_state, goal, h_fn, start_time = self._prepare_plan(
            world_state, goal, max_depth, heuristic_fn, time_budget
        )

        if goal.is_satisfied(world_state):
            self.stats.execution_time = time.time() - start_time
            return PlanResult(plan=[], message="✅ Goal is already satisfied!")

        deadline = time.monotonic() + time_budget if time_budget is not None else None

        # Find plan from current state
        plan, schedule = await self._async_find_plan(
            world_state, goal, max_depth, h_fn, deadline
        )
        return self._finish_continue_plan(plan, executed_actions, start_time)

    def _print_header(self, goal: Goal | dict[str, Any]) -> None:
        """Print planning header information."""
        self._log(logging.INFO, "\n" + "=" * 50)
        self._log(logging.INFO, "GOAL-ORIENTED ACTION PLANNING")
        self._log(logging.INFO, "=" * 50)
        name = getattr(goal, "name", str(goal))
        target = getattr(goal, "target_state", goal)
        self._log(logging.INFO, f"\nGOAL: {name}")
        self._log(logging.INFO, f"TARGET STATE: {target}\n")

    def _validate_and_convert(
        self, world_state: Any, goal: Any, max_depth: int | None
    ) -> tuple[WorldState, Goal]:
        """Validate inputs and convert to proper types."""
        if not isinstance(world_state, (dict, WorldState)):
            raise TypeError(
                f"world_state must be a dict or WorldState, got {type(world_state)}"
            )
        if not isinstance(goal, (dict, Goal, WorldState)):
            raise TypeError(
                f"goal must be a dict, Goal, or WorldState, got {type(goal)}"
            )
        if max_depth is not None and max_depth <= 0:
            raise ValueError(f"max_depth must be positive, got {max_depth}")

        if isinstance(world_state, dict):
            world_state = WorldState(**world_state)
        if isinstance(goal, dict):
            goal = Goal(target_state=goal)
        elif isinstance(goal, WorldState):
            goal = Goal(target_state=goal.get_state())

        return world_state, goal

    def _finalize_plan_generation(
        self, plan: Plan | None, schedule: Schedule | None, start_time: float
    ) -> PlanResult:
        """Finalize stats and print result message."""
        import time

        self.stats.plan_length = len(plan) if plan else 0
        self.stats.execution_time = time.time() - start_time

        self._log(logging.INFO, "\n" + "=" * 50)
        self._log(logging.INFO, "PLAN GENERATION COMPLETE")
        self._log(logging.INFO, "=" * 50)

        if plan:
            message = f"[SUCCESS] Found plan with {len(plan)} actions"
            self._log(logging.INFO, f"\n{message}")
            self._log(logging.INFO, "\nPLAN STEPS:")
            for i, action_name in enumerate(plan, 1):
                self._log(logging.INFO, f"  {i}. {action_name}")
            if self.verbose:
                self._display_statistics()
            self._trigger_hook("on_plan_found", plan=plan, stats=self.stats)
            return PlanResult(
                plan=plan,
                message=message,
                schedule=schedule,
                total_cost=schedule.total_cost if schedule else self.stats.total_cost,
            )

        if self.stats.budget_exhausted:
            # The deadline stopped the search: an explicit miss, not "unsolvable".
            # on_search_failed fires too (migration note in the docs): a timeout
            # is discriminable from genuine failure via stats.budget_exhausted.
            # budget_exhausted is only set under a live deadline, so a limit
            # was recorded for this call.
            assert self.stats.budget_limit is not None
            message = (
                "⌛ Time budget exhausted "
                f"({self.stats.budget_limit:.3f}s) before a plan was found."
            )
        else:
            message = "❌ No valid plan found to achieve the goal."
        self._log(logging.INFO, f"\n{message}")
        self._display_statistics()
        self._trigger_hook("on_search_failed", stats=self.stats)
        if self.stats.budget_exhausted:
            self._trigger_hook("on_budget_exhausted", stats=self.stats)
        return PlanResult(plan=None, message=message)

    def _get_all_available_actions(
        self, state: WorldState, goal: Goal | None = None
    ) -> list[Action]:
        """Query all providers for available actions.

        Provider errors propagate to the caller -- a broken provider fails
        loudly instead of being silently skipped.
        """
        all_actions = []
        for provider in self.providers:
            all_actions.extend(provider.provide_actions(state, goal))
        return all_actions

    def _search_gen(
        self,
        world_state: WorldState,
        goal: Goal,
        max_depth: int | None,
        heuristic_fn: HeuristicFn | None,
        deadline: float | None = None,
    ) -> Generator[_ActionStep, Any, tuple[Plan, Schedule | None]]:
        """The one A* search loop, as a generator core.

        Yields each action application to the sync or async driver;
        the driver sends the resulting state back in.

        Args:
            deadline: Optional ``time.monotonic()`` timestamp; when set, the
                search aborts at loop boundaries (before each pop and after
                each action expansion) once the deadline has passed, sets
                ``stats.budget_exhausted``, and returns no plan. ``None``
                disables the checks entirely.
        """
        # Clear previous search graph
        self._hooks._reset_graph()

        start_node = Node(world_state, None, goal, heuristic_fn=heuristic_fn)
        start_id = id(start_node)
        graph = self._hooks._ensure_graph()
        graph.add_node(
            NodeData(
                id=start_id,
                state=start_node.state.get_state(),
                g=start_node.g_score,
                h=start_node.h_score,
                f=start_node.f_score,
                parent=None,
                action=None,
                depth=0,
            )
        )
        graph.metadata.expanded_count = 0
        graph.metadata.visited_count = 0
        graph.metadata.max_depth_reached = 0
        frontier: list[tuple[float, int, Node]] = []
        # Monotonic tiebreak: entries with equal f-score expand in insertion
        # order, so repeated searches return identical plans. (id(node) was
        # nondeterministic: freed addresses get reused across runs.)
        tiebreak = itertools.count()
        heapq.heappush(frontier, (start_node.f_score, next(tiebreak), start_node))

        g_scores: dict[StateKey, float] = {hash(world_state): 0}
        iteration = 0

        while frontier and iteration < self.max_iterations:
            # Wall-clock bound, checked before the count bound so a tie
            # inside one iteration deterministically reports the budget.
            if deadline is not None and time.monotonic() >= deadline:
                self.stats.budget_exhausted = True
                return [], None
            iteration += 1
            self.stats.nodes_visited += 1
            graph.metadata.visited_count += 1
            _, _, current_node = heapq.heappop(frontier)

            if goal.is_satisfied(current_node.state):
                plan, schedule = self._reconstruct_plan(current_node)
                return plan, schedule

            current_state_key = hash(current_node.state)
            if current_node.g_score > g_scores.get(current_state_key, float("inf")):
                continue

            # Phase 2: Use ActionProviders
            self._trigger_hook("on_node_expanded", node=current_node)
            for action in self._get_all_available_actions(current_node.state, goal):
                if not action.is_applicable(current_node.state):
                    continue

                self.stats.nodes_expanded += 1
                graph.metadata.expanded_count += 1
                new_state = yield _ActionStep(action, current_node.state)
                # A single slow expansion can overrun the budget on its own;
                # the post-apply check keeps the bound meaningful there too.
                if deadline is not None and time.monotonic() >= deadline:
                    self.stats.budget_exhausted = True
                    return [], None
                new_state_key = hash(new_state)
                action_cost = self._get_scalar_cost(action)
                tentative_g_score = current_node.g_score + action_cost

                if tentative_g_score >= g_scores.get(new_state_key, float("inf")):
                    continue

                new_node = Node(
                    new_state, current_node, goal, action, heuristic_fn=heuristic_fn
                )
                new_node.g_score = tentative_g_score
                # Node.__init__ computed f from its own g-score estimate; the
                # planner's weighted scalar cost above replaces it, so f must
                # be recomputed to keep heap ordering correct.
                new_node.f_score = new_node.g_score + new_node.h_score

                # Respect the max_depth limit for nodes added to the frontier
                if max_depth is not None and new_node.depth() > max_depth:
                    continue

                g_scores[new_state_key] = tentative_g_score
                heapq.heappush(frontier, (new_node.f_score, next(tiebreak), new_node))

                # Track in search graph
                new_id = id(new_node)
                graph = self._hooks._ensure_graph()
                graph.metadata.max_depth_reached = max(
                    graph.metadata.max_depth_reached, new_node.depth()
                )
                graph.add_node(
                    NodeData(
                        id=new_id,
                        state=new_node.state.get_state(),
                        g=new_node.g_score,
                        h=new_node.h_score,
                        f=new_node.f_score,
                        parent=id(current_node),
                        action=action.name,
                        depth=new_node.depth(),
                    )
                )
                graph.add_edge(
                    EdgeData(
                        from_id=id(current_node),
                        to_id=new_id,
                        action=action.name,
                        cost=action_cost,
                    )
                )

        return [], None

    def _find_plan(
        self,
        world_state: WorldState,
        goal: Goal,
        max_depth: int | None,
        heuristic_fn: HeuristicFn | None,
        deadline: float | None = None,
    ) -> tuple[Plan, Schedule | None]:
        """Sync driver for :meth:`_search_gen`; see its ``deadline`` semantics."""
        logger.info("Planning to achieve goal: %s", goal)

        def perform(step: _ActionStep) -> WorldState:
            return step.action.apply(step.state)

        return _drive_sync(
            self._search_gen(world_state, goal, max_depth, heuristic_fn, deadline),
            perform,
        )

    async def _async_find_plan(
        self,
        world_state: WorldState,
        goal: Goal,
        max_depth: int | None,
        heuristic_fn: HeuristicFn | None,
        deadline: float | None = None,
    ) -> tuple[Plan, Schedule | None]:
        """Async driver for :meth:`_search_gen`; same ``deadline`` semantics."""
        logger.info("Async planning to achieve goal: %s", goal)

        async def perform(step: _ActionStep) -> WorldState:
            return await step.action.async_apply(step.state)

        return await _drive_async(
            self._search_gen(world_state, goal, max_depth, heuristic_fn, deadline),
            perform,
        )

    def _reconstruct_plan(self, node: Node) -> tuple[Plan, Schedule | None]:
        """Reconstruct the plan and schedule from the goal node back to the start."""
        plan: Plan = []
        schedule_steps: list[tuple[str, float, float]] = []
        total_cost = 0.0
        current = node

        while current.parent is not None and current.action is not None:
            plan.insert(0, current.action.name)
            action_cost = self._get_scalar_cost(current.action)
            total_cost += action_cost

            # Collect (name, duration, cost) in execution order (start -> end)
            if current.action.duration is not None:
                schedule_steps.insert(
                    0,
                    (current.action.name, current.action.duration, action_cost),
                )

            current = current.parent

        self.stats.total_cost = total_cost

        # Create schedule if any actions have duration
        schedule = None
        if schedule_steps:
            steps: list[ScheduleStep] = []
            current_time = 0.0
            for name, duration, action_cost in schedule_steps:
                steps.append(
                    ScheduleStep(
                        action=name,
                        start_time=current_time,
                        end_time=current_time + duration,
                        cost=action_cost,
                    )
                )
                current_time += duration
            makespan = max(step.end_time for step in steps)
            schedule = Schedule(steps=steps, makespan=makespan, total_cost=total_cost)

        return plan, schedule

    def get_search_graph(self) -> dict[str, Any]:
        """Return the search graph from the last planning operation.

        Returns:
            Dictionary containing nodes and edges of the search graph:
            {
                "nodes": {node_id: {id, state, g, h, f, parent, action}},
                "edges": [{"from", "to", "action", "cost"}],
                "metadata": {expanded_count, visited_count, max_depth_reached}
            }
        """
        return self._hooks.get_search_graph()

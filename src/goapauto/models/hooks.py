"""Hooks and search graph module.

Provides typed event system and search graph tracking for the Planner.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    pass


# =============================================================================
# Event payload TypedDicts
# =============================================================================


class PlanFoundPayload:
    """Payload for on_plan_found event."""

    plan: list[str]
    per_action_costs: list[float | None]
    total_cost: float
    nodes_expanded: int
    nodes_visited: int
    plan_length: int
    execution_time: float
    stop_reason: str
    budget_exhausted: bool
    search_summary: dict[str, Any]


class PlanFailedPayload:
    """Payload for on_search_failed event."""

    plan: list[str]
    per_action_costs: list[float | None]
    total_cost: float
    nodes_expanded: int
    nodes_visited: int
    plan_length: int
    execution_time: float
    stop_reason: str
    budget_exhausted: bool
    search_summary: dict[str, Any]


class ActionStartedPayload:
    """Payload for on_action_start event."""

    action: str
    goal: str | None


class ActionCompletedPayload:
    """Payload for on_action_complete event."""

    action: str
    goal: str | None


class ActionFailedPayload:
    """Payload for on_action_failed event."""

    action: str
    state: Any
    execution_failed: bool


class ExecutionFailedPayload:
    """Payload for on_execution_failed event."""

    action: str
    state: Any


class ExecutionInterruptedPayload:
    """Payload for on_execution_interrupted event."""

    reason: str
    source: str
    state: Any
    executed_actions: list[str]
    remaining_actions: list[str]
    step_index: int
    plan_length: int
    state_diff: dict[str, tuple[Any, Any]]
    interrupted_at: float
    next_action: str | None


class ReplanPayload:
    """Payload for on_replan event."""

    reason: str
    detail: dict[str, Any] | None
    plan: list[str] | None


class ReplanThrottledPayload:
    """Payload for on_replan_throttled event."""

    reason: str
    decision: bool
    trigger: str | None
    last_replan_tick: int | str | None
    cooldown_remaining_ms: float | None
    sensor_age: float | None


class BudgetExhaustedPayload:
    """Payload for on_budget_exhausted event."""

    budget_name: str
    limit: float | None
    consumed: float
    unit: str
    phase: str
    goal: str | None
    action: str | None


# =============================================================================
# Search Graph Types
# =============================================================================


@dataclass(frozen=True)
class NodeData:
    """Search graph node data."""

    id: int
    state: dict[str, Any]
    g: float
    h: float
    f: float
    parent: int | None
    action: str | None
    depth: int


@dataclass(frozen=True)
class EdgeData:
    """Search graph edge data."""

    from_id: int
    to_id: int
    action: str
    cost: float


@dataclass
class GraphMetadata:
    """Search graph metadata."""

    expanded_count: int = 0
    visited_count: int = 0
    max_depth_reached: int = 0


@dataclass
class SearchGraph:
    """Search graph with nodes, edges, and metadata."""

    nodes: dict[int, NodeData] = field(default_factory=dict)
    edges: list[EdgeData] = field(default_factory=list)
    metadata: GraphMetadata = field(default_factory=lambda: GraphMetadata(0, 0, 0))

    def add_node(self, node: NodeData) -> None:
        self.nodes[node.id] = node
        self.metadata.max_depth_reached = max(
            self.metadata.max_depth_reached, node.depth
        )

    def add_edge(self, edge: EdgeData) -> None:
        self.edges.append(edge)

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": {
                nid: {
                    "id": n.id,
                    "state": n.state,
                    "g": n.g,
                    "h": n.h,
                    "f": n.f,
                    "parent": n.parent,
                    "action": n.action,
                }
                for nid, n in self.nodes.items()
            },
            "edges": [
                {
                    "from": e.from_id,
                    "to": e.to_id,
                    "action": e.action,
                    "cost": e.cost,
                }
                for e in self.edges
            ],
            "metadata": {
                "expanded_count": self.metadata.expanded_count,
                "visited_count": self.metadata.visited_count,
                "max_depth_reached": self.metadata.max_depth_reached,
            },
        }


# =============================================================================
# Hooks Module
# =============================================================================


class HooksModule:
    """Hooks and search graph module for Planner.

    Manages hook registration, triggering, and search graph tracking.
    """

    def __init__(self) -> None:
        self.hooks: dict[str, list[Callable[..., Any]]] = {
            "on_node_expanded": [],
            "on_plan_found": [],
            "on_search_failed": [],
            "on_budget_exhausted": [],
            "on_action_start": [],
            "on_action_complete": [],
            "on_action_failed": [],
            "on_execution_failed": [],
            "on_execution_complete": [],
            "on_execution_interrupted": [],
        }
        self._search_graph: SearchGraph | None = None
        self._graph_enabled: bool = False
        self._graph_observers: int = 0
        self._seq: int = 0

    # ---------------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------------

    def register_hook(
        self, event: str, callback: Callable[..., Any], required: bool = True
    ) -> bool:
        """Register a callback for a hook event.

        Args:
            event: Hook event name
            callback: Callback function
            required: If True, raise on unknown event. If False, silently ignore.

        Returns:
            True if registered, False if ignored (required=False and unknown event).
        """
        if event not in self.hooks:
            if required:
                raise ValueError(f"Unknown event hook: {event}")
            return False
        self.hooks[event].append(callback)

        # Track graph observers for lazy graph building
        if event in (
            "on_node_expanded",
            "on_plan_found",
            "on_search_failed",
            "on_budget_exhausted",
        ):
            self._graph_observers += 1
            if self._graph_observers == 1:
                self._graph_enabled = True

        return True

    def unregister_hook(self, event: str, callback: Callable[..., Any]) -> bool:
        """Unregister a hook callback.

        Returns True if callback was found and removed.
        """
        if event not in self.hooks:
            return False
        self.hooks[event] = [cb for cb in self.hooks[event] if cb is not callback]

        if event in (
            "on_node_expanded",
            "on_plan_found",
            "on_search_failed",
            "on_budget_exhausted",
        ):
            self._graph_observers -= 1
            if self._graph_observers == 0:
                self._graph_enabled = False

        return True

    def trigger_hook(self, event: str, *args: Any, **kwargs: Any) -> None:
        """Trigger all callbacks for an event.

        Hook errors propagate to caller (fail loud).
        """
        if event not in self.hooks:
            return
        for callback in self.hooks.get(event, []):
            callback(*args, **kwargs)

    # Dict-like interface for backward compatibility with tests
    def __getitem__(self, event: str) -> list[Callable[..., Any]]:
        return self.hooks[event]

    def __setitem__(self, event: str, value: list[Callable[..., Any]]) -> None:
        self.hooks[event] = value

    def __delitem__(self, event: str) -> None:
        del self.hooks[event]

    def __iter__(self):
        return iter(self.hooks)

    def __contains__(self, event: str) -> bool:
        return event in self.hooks

    def items(self) -> list[tuple[str, list[Callable[..., Any]]]]:
        return list(self.hooks.items())

    def attach_observer(self) -> None:
        """Called by Inspector.attach() to enable graph building."""
        self._graph_observers += 1
        if self._graph_observers == 1:
            self._graph_enabled = True

    def detach_observer(self) -> None:
        """Called by Inspector.detach() to disable graph building."""
        self._graph_observers = max(0, self._graph_observers - 1)
        if self._graph_observers == 0:
            self._graph_enabled = False

    def get_search_graph(self) -> dict[str, Any]:
        """Get the search graph from the last search.

        Returns empty dict if graph not built.
        """
        graph = self._ensure_graph()
        return graph.to_dict()

    # ---------------------------------------------------------------------
    # Internal graph management
    # ---------------------------------------------------------------------

    def _ensure_graph(self) -> SearchGraph:
        if self._search_graph is None:
            self._search_graph = SearchGraph()
        return self._search_graph

    def _reset_graph(self) -> None:
        self._search_graph = SearchGraph()


# =============================================================================
# Compatibility exports
# =============================================================================

__all__ = [
    "HooksModule",
    "SearchGraph",
    "NodeData",
    "EdgeData",
    "GraphMetadata",
]

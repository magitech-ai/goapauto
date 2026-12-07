# Action Providers API Reference

Action providers dynamically supply the actions available to the planner for a
given world state and goal. They are the extension point that lets the planner
query state- or goal-dependent action sets instead of relying on a fixed
collection.

## The Protocol

::: goapauto.models.action_provider.ActionProvider
    options:
        show_root_heading: true
        show_source: false
        show_bases: false
        inherited_members: false

## FunctionActionProvider

`FunctionActionProvider` wraps a plain callable so you don't have to write a
one-off `ActionProvider` class when available actions depend on the current
state or goal. The planner calls the wrapped function on every search step, so
it should be cheap and should not rely on being called only once.

The function receives exactly the arguments the protocol receives:
`(state, goal)`. It may return a list of :class:`Action` objects, an
:class:`Actions` collection, a single :class:`Action`, or `None` (meaning no
actions). Anything else raises :class:`TypeError` loudly, matching the planner's
rule that broken providers fail instead of being silently skipped. Exceptions
raised by the function itself also propagate to the caller.

::: goapauto.models.action_provider.FunctionActionProvider
    options:
        show_root_heading: true
        show_source: false
        show_bases: false
        inherited_members: false

## StaticActionProvider

`StaticActionProvider` wraps a static :class:`Actions` collection and ignores
both state and goal, returning the same actions on every call.

::: goapauto.models.action_provider.StaticActionProvider
    options:
        show_root_heading: true
        show_source: false
        show_bases: false
        inherited_members: false

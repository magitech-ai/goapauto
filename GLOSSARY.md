# goapauto

Goal-Oriented Action Planning for Python game AI and planning problems: A\* search over state-dependent actions, with sensors, goal arbitration, temporal scheduling, and judgments.

## Language

**WorldState**:
The agent's current belief about the world, readable by attribute or dictionary key.
_Avoid_: state, context, blackboard, memory

**Action**:
An atomic behavior the agent can take, defined by preconditions, effects, cost, and optional duration.
_Avoid_: operation, step, command, behavior

**Goal**:
A target state with a priority and optional name that the planner tries to achieve.
_Avoid_: objective, target, intent

**Planner**:
The A\* search engine that finds an action sequence from a start state to a goal.
_Avoid_: solver, searcher, pathfinder, strategist

**ActionProvider**:
A component that dynamically supplies the actions available for a given state and goal.
_Avoid_: action factory, policy, resolver

**StaticActionProvider**:
An action provider wrapping a fixed collection of actions, ignoring state and goal.
_Avoid_: (none)

**FunctionActionProvider**:
An action provider wrapping a callable that returns actions based on state and goal.
_Avoid_: dynamic action factory, action resolver

**Sensor**:
A component that observes the environment and updates WorldState.
_Avoid_: observer, monitor, perceiver

**SensorManager**:
Aggregates sensors and applies their observations to a WorldState.
_Avoid_: perception pipeline, sensor registry

**GoalArbitrator**:
Selects the highest-priority unsatisfied goal from a list.
_Avoid_: goal selector, strategist, arbitrator (generic)

**Judge**:
Answers fuzzy questions about the world, such as whether the agent is in danger.
_Avoid_: classifier, model, predictor

**NoulQuestion**:
A yes/no question answered with a calibrated probability.
_Avoid_: boolean question

**ScoreQuestion**:
A question answered with a numeric value inside a declared range.
_Avoid_: rating question

**ChoiceQuestion**:
A question answered by picking one label from a fixed set of choices.
_Avoid_: multiple-choice question

**GateDecision**:
The outcome of confidence gating for one question or goal pick: proceed or blocked, why, and what fell back instead.
_Avoid_: gate result, confidence verdict

**JevJudge**:
A Judge backend over TypeSafe Jev, translating core questions to SDK questions and typed answers back.
_Avoid_: (none)

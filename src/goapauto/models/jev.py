from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

try:
    from typesafe_sdk import (
        Choice,
        Noul,
        Score,
        ScoreAnswer,
        SystemOneResponse,
        TypeSafeAPIConnectionError,
        TypeSafeAPIError,
        TypeSafeAPIResponseValidationError,
        TypeSafeAPITimeoutError,
        TypeSafeAuthenticationError,
        TypeSafeBadRequestError,
        TypeSafeClient,
        TypeSafeError,
        TypeSafeInternalServerError,
        TypeSafeNotFoundError,
        TypeSafePermissionDeniedError,
        TypeSafeRateLimitError,
        TypeSafeUnprocessableEntityError,
    )
except ImportError as exc:
    raise ImportError(
        'goapauto Jev support requires the "jev" extra: uv add "goapauto[jev]"'
    ) from exc

from goapauto.models.judgment import (
    Answer,
    ChoiceAnswer,
    ChoiceQuestion,
    FloatAnswer,
    JudgmentError,
    JudgmentResponse,
    NoulQuestion,
    Question,
    ScoreQuestion,
    TokenUsage,
)

__all__ = [
    "JevJudge",
    "JevClient",
    "TypeSafeClient",
    "TypeSafeError",
]


class JevClient(Protocol):
    """Minimal client surface the Jev classes need.

    ``TypeSafeClient`` satisfies this, as does ``FakeTypeSafeClient`` from
    ``goapauto.testing``. Implement ``system_one`` and ``close`` to plug in
    a custom transport.
    """

    def system_one(
        self, state: Any, questions: Any, **kwargs: Any
    ) -> SystemOneResponse:
        """Answer named questions about state."""
        ...

    def close(self) -> None:
        """Release any resources held by the client."""
        ...


def _require_response(response: object) -> SystemOneResponse:
    """Return the SDK response, rejecting anything else.

    The SDK's ``system_one`` always returns a validated ``SystemOneResponse``;
    anything else means the client was miswired. Raw dict responses are not
    supported.
    """
    if not isinstance(response, SystemOneResponse):
        raise TypeError(
            f"Expected SystemOneResponse, got {type(response).__name__!r}; "
            "raw dict responses are not supported."
        )
    return response


class JevJudge:
    """A ``Judge`` backend over a ``TypeSafeClient`` (the Jev provider).

    Translates the provider-independent questions of
    ``goapauto.models.judgment`` to SDK questions and back. A core question
    whose ``metadata`` carries the exact SDK question under ``"jev.question"``
    is forwarded verbatim; the rest are converted mechanically
    (``ScoreQuestion`` via the canonical rung ladder below).

    Client ownership: a client passed in stays caller-owned; the
    default client is owned here and closed idempotently. No exception
    named ``TypeSafeError`` ever crosses ``judge``: provider failures
    and bad answers surface as ``JudgmentError`` chained from the
    original. Reported confidences are carried through unchecked --
    range validation and gating are the consumer's policy (see
    ``JudgmentSensor``), applied only where a threshold applies.
    """

    backend = "jev"

    def __init__(self, client: JevClient | None = None) -> None:
        self._client = client if client is not None else TypeSafeClient(timeout=30.0)
        self._owned = client is None
        self._closed = False

    def judge(
        self, state: Mapping[str, Any], questions: Mapping[str, Question]
    ) -> JudgmentResponse:
        if not questions:
            raise JudgmentError(
                "JevJudge needs at least one question.",
                backend=self.backend,
                retryable=False,
            )
        sdk_questions = {
            name: self._translate_question(question)
            for name, question in questions.items()
        }
        try:
            sdk_response = self._client.system_one(dict(state), sdk_questions)
        except TypeSafeError as exc:
            raise JudgmentError(
                str(exc), backend=self.backend, retryable=_retryable(exc)
            ) from exc
        response = _require_response(sdk_response)
        try:
            return self._translate_response(response, questions, sdk_questions)
        except TypeSafeError as exc:
            raise JudgmentError(
                str(exc), backend=self.backend, retryable=False
            ) from exc

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._owned:
            self._client.close()

    @staticmethod
    def _translate_question(question: Question) -> Noul | Choice | Score:
        metadata = question.metadata
        if metadata is not None:
            verbatim = metadata.get("jev.question")
            if verbatim is not None:
                return verbatim
        if isinstance(question, NoulQuestion):
            return Noul(instructions=question.instructions)
        if isinstance(question, ChoiceQuestion):
            descriptions = question.descriptions
            criteria = {
                label: (
                    descriptions[label]
                    if descriptions and label in descriptions
                    else label
                )
                for label in question.choices
            }
            return Choice(instructions=question.instructions, criteria=criteria)
        return _score_question(question)

    def _translate_response(
        self,
        response: SystemOneResponse,
        questions: Mapping[str, Question],
        sdk_questions: Mapping[str, Noul | Choice | Score],
    ) -> JudgmentResponse:
        answers = {
            name: self._translate_answer(name, question, response, sdk_questions[name])
            for name, question in questions.items()
        }
        usage = response.usage
        return JudgmentResponse(
            answers=answers,
            backend=self.backend,
            model=response.model,
            usage=TokenUsage(
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
            ),
        )

    @staticmethod
    def _translate_answer(
        name: str,
        question: Question,
        response: SystemOneResponse,
        sdk_question: Noul | Choice | Score,
    ) -> Answer:
        try:
            if isinstance(question, NoulQuestion):
                value = response.nouls[name].noul
                _check_range(name, value, 0.0, 1.0)
                return FloatAnswer(value, None)
            if isinstance(question, ChoiceQuestion):
                answer = response.choices[name]
                return ChoiceAnswer(answer.choice, answer.confidence)
            sdk_answer = response.scores[name]
            return _score_answer(name, question, sdk_question, sdk_answer)
        except KeyError as exc:
            raise TypeSafeError(f"Missing answer for question {name!r}") from exc


def _score_question(question: ScoreQuestion) -> Score:
    """Derive the canonical SDK rung ladder for a core ``ScoreQuestion``."""
    span = question.max_value - question.min_value
    rungs = max(2, round(span) + 1)
    values = [question.min_value + span * index / (rungs - 1) for index in range(rungs)]
    instructions = question.instructions
    if question.rubric:
        instructions = f"{instructions}\nRubric: {question.rubric}"
    return Score(instructions=instructions, criteria=[f"{value:g}" for value in values])


def _score_answer(
    name: str,
    question: ScoreQuestion,
    sdk_question: Noul | Choice | Score,
    sdk_answer: ScoreAnswer,
) -> FloatAnswer:
    """Map an SDK score rung index linearly into the core interval."""
    criteria = sdk_question.criteria if isinstance(sdk_question, Score) else []
    rung_count = len(criteria or [])
    index = sdk_answer.score
    if not isinstance(index, (int, float)) or not 0 <= index <= rung_count - 1:
        raise JudgmentError(
            f"Score answer for question {name!r} has invalid rung index {index!r}.",
            backend="jev",
            retryable=False,
        )
    if rung_count < 2:
        value = question.min_value
    else:
        value = question.min_value + (
            question.max_value - question.min_value
        ) * index / (rung_count - 1)
    return FloatAnswer(value, sdk_answer.confidence)


def _check_range(name: str, value: float, low: float, high: float) -> None:
    if not isinstance(value, (int, float)) or not low <= value <= high:
        raise JudgmentError(
            f"Answer value {value!r} for question {name!r} out of "
            f"range [{low}, {high}]; values are never clamped.",
            backend="jev",
            retryable=False,
        )


def _retryable(error: TypeSafeError) -> bool:
    """Whether a Jev failure is worth retrying. Most-specific checks first."""
    if isinstance(error, TypeSafeRateLimitError):
        return True
    if isinstance(error, (TypeSafeAPITimeoutError, TypeSafeAPIConnectionError)):
        return True
    if isinstance(error, TypeSafeInternalServerError):
        return True
    if isinstance(error, TypeSafeAPIResponseValidationError):
        return False
    if isinstance(
        error,
        (
            TypeSafeAuthenticationError,
            TypeSafePermissionDeniedError,
            TypeSafeBadRequestError,
            TypeSafeNotFoundError,
            TypeSafeUnprocessableEntityError,
        ),
    ):
        return False
    if isinstance(error, TypeSafeAPIError):
        return error.status in (408, 429) or error.status >= 500
    return False

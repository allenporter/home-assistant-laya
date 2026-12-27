"""AI Task entity for Laya."""

from __future__ import annotations

import math
from typing import Any, override

from homeassistant.components import ai_task
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.device_registry import DeviceEntryType, DeviceInfo
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.json import json_dumps

from .const import DOMAIN
from .models import LayaConfigEntry
from .speculative.models import ChoiceAnswer as LayaChoiceAnswer
from .speculative.models import ChoiceQuestion as LayaChoiceQuestion
from .speculative.models import NoulAnswer as LayaNoulAnswer
from .speculative.models import NoulQuestion as LayaNoulQuestion
from .speculative.models import Question as LayaQuestion
from .speculative.models import ScoreAnswer as LayaScoreAnswer
from .speculative.models import ScoreQuestion as LayaScoreQuestion
from .speculative.scoring.engine import DecisionEngine


def _is_valid_probability(value: float) -> bool:
    """Return True if value is a finite probability in [0.0, 1.0]."""
    return math.isfinite(value) and 0.0 <= value <= 1.0


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: LayaConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up AI Task entities."""
    data = config_entry.runtime_data
    async_add_entities([LayaAITaskEntity(config_entry, data.engine)])


def _convert_questions(
    questions: dict[str, ai_task.EvaluationQuestion],
) -> dict[str, LayaQuestion]:
    """Convert Home Assistant evaluation questions to Laya question models."""
    converted: dict[str, LayaQuestion] = {}
    for question_id, question in questions.items():
        if question["type"] == "noul":
            converted[question_id] = LayaNoulQuestion(
                instructions=question["instructions"],
            )
        elif question["type"] == "choice":
            converted[question_id] = LayaChoiceQuestion(
                instructions=question["instructions"],
                criteria=dict(question["criteria"]),
            )
        elif question["type"] == "score":
            converted[question_id] = LayaScoreQuestion(
                instructions=question["instructions"],
                criteria=list(question["criteria"]),
            )
        else:
            raise HomeAssistantError(
                f"Unsupported evaluation question type for {question_id}"
            )
    return converted


class LayaAITaskEntity(ai_task.AITaskEntity):
    """Laya AI Task entity supporting decision evaluation."""

    _attr_has_entity_name = True
    _attr_name = None
    _attr_supported_features = ai_task.AITaskEntityFeature.EVALUATE

    def __init__(
        self,
        entry: LayaConfigEntry,
        engine: DecisionEngine,
    ) -> None:
        """Initialize LayaAITaskEntity."""
        self._engine = engine
        self._attr_unique_id = entry.entry_id
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
            name=entry.title,
            manufacturer="Convai Innovations",
            model="Laya",
            entry_type=DeviceEntryType.SERVICE,
        )

    @override
    async def _async_evaluate(
        self, task: ai_task.EvaluationTask
    ) -> ai_task.EvaluationTaskResult:
        """Evaluate typed decision questions using the local Laya engine."""
        if task.attachments:
            raise HomeAssistantError("Attachments are not supported by Laya")
        if task.state is None:
            raise HomeAssistantError("State is required for evaluation")

        state: dict[str, Any] | str
        if isinstance(task.state, (dict, str)):
            state = task.state
        else:
            try:
                state = json_dumps(task.state)
            except (TypeError, ValueError) as err:
                raise HomeAssistantError(
                    f"Unable to serialize evaluation state: {err}"
                ) from err

        laya_questions = _convert_questions(task.questions)

        try:
            result = await self._engine.async_predict(state, laya_questions)
        except HomeAssistantError:
            raise
        except Exception as err:
            raise HomeAssistantError(f"Error during evaluation: {err}") from err

        answers: dict[str, ai_task.EvaluationAnswer] = {}
        for question_id, question in task.questions.items():
            ans = result.answers.get(question_id)
            if ans is None:
                raise HomeAssistantError(f"Laya returned no answer for {question_id}")

            if question["type"] == "noul" and isinstance(ans, LayaNoulAnswer):
                if not _is_valid_probability(ans.noul):
                    raise HomeAssistantError(
                        f"Laya returned an invalid probability for {question_id}"
                    )
                answers[question_id] = ai_task.NoulAnswer(noul=ans.noul)
            elif question["type"] == "choice" and isinstance(ans, LayaChoiceAnswer):
                if (
                    ans.choice not in question["criteria"]
                    or ans.probabilities.keys() != question["criteria"].keys()
                    or not all(
                        _is_valid_probability(p) for p in ans.probabilities.values()
                    )
                    or ans.probabilities[ans.choice] != max(ans.probabilities.values())
                ):
                    raise HomeAssistantError(
                        f"Laya returned an invalid choice for {question_id}"
                    )
                answers[question_id] = ai_task.ChoiceAnswer(
                    choice=ans.choice,
                    probabilities=dict(ans.probabilities),
                )
            elif question["type"] == "score" and isinstance(ans, LayaScoreAnswer):
                num_levels = len(question["criteria"])
                expected_keys = {str(i) for i in range(num_levels)}
                if (
                    ans.probabilities.keys() != expected_keys
                    or not all(
                        _is_valid_probability(p) for p in ans.probabilities.values()
                    )
                    or not math.isfinite(ans.score)
                    or not (0.0 <= ans.score <= num_levels - 1)
                ):
                    raise HomeAssistantError(
                        f"Laya returned invalid score levels for {question_id}"
                    )
                answers[question_id] = ai_task.ScoreAnswer(
                    score=ans.score,
                    probabilities=[
                        ans.probabilities[str(i)] for i in range(num_levels)
                    ],
                )
            else:
                raise HomeAssistantError(
                    f"Laya returned a mismatched answer type for "
                    f"{question['type']} question {question_id}"
                )

        return ai_task.EvaluationTaskResult(answers=answers)

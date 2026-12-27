"""Tests for the Laya AI Task entity."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest
from homeassistant.components import ai_task
from homeassistant.components.conversation import Attachment
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError, ServiceValidationError
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from pytest_homeassistant.common import MockConfigEntry

from custom_components.laya.ai_task import _convert_questions
from custom_components.laya.const import CONF_DEVICE, DOMAIN
from custom_components.laya.engine import LocalLayaEngine, async_unload_all_models
from custom_components.laya.speculative.models import (
    ChoiceAnswer,
    ChoiceQuestion,
    NoulAnswer,
    NoulQuestion,
    ScoreAnswer,
    ScoreQuestion,
)
from custom_components.laya.speculative.scoring.engine import PredictionResult
from custom_components.laya.speculative.testing.engine import FakeDecisionEngine


async def _setup_laya_entry(hass: HomeAssistant) -> tuple[MockConfigEntry, str]:
    """Set up a Laya config entry and return it along with its AI task entity_id."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Laya",
        data={CONF_DEVICE: "cpu"},
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    ent_reg = er.async_get(hass)
    entity_id = ent_reg.async_get_entity_id(ai_task.DOMAIN, DOMAIN, entry.entry_id)
    assert entity_id is not None
    return entry, entity_id


async def test_ai_task_entity_features_and_device(hass: HomeAssistant) -> None:
    """Test AI task entity is registered with EVALUATE feature and device info."""
    entry, entity_id = await _setup_laya_entry(hass)

    state = hass.states.get(entity_id)
    assert state is not None
    assert (
        state.attributes["supported_features"] == ai_task.AITaskEntityFeature.EVALUATE
    )

    ent_reg = er.async_get(hass)
    ent_entry = ent_reg.async_get(entity_id)
    assert ent_entry is not None
    assert ent_entry.device_id is not None

    dev_reg = dr.async_get(hass)
    device = dev_reg.async_get(ent_entry.device_id)
    assert device is not None
    assert (DOMAIN, entry.entry_id) in device.identifiers
    assert device.name == "Laya"


async def test_evaluate_all_question_types(hass: HomeAssistant) -> None:
    """Test evaluating noul, choice, and score questions via ai_task.async_evaluate."""
    entry, entity_id = await _setup_laya_entry(hass)

    engine: FakeDecisionEngine = entry.runtime_data.engine
    engine.queue_result(
        PredictionResult(
            answers={
                "delivery": NoulAnswer(noul=0.97, confidence=0.94),
                "location": ChoiceAnswer(
                    choice="front_door",
                    confidence=0.92,
                    probabilities={
                        "front_door": 0.92,
                        "mailbox": 0.03,
                        "other": 0.05,
                    },
                ),
                "attention": ScoreAnswer(
                    score=0.15,
                    confidence=0.88,
                    probabilities={"2": 0.05, "0": 0.90, "1": 0.05},
                ),
            }
        )
    )

    result = await ai_task.async_evaluate(
        hass,
        task_name="Evaluate delivery message",
        entity_id=entity_id,
        state="Your package was left at the front door.",
        questions={
            "delivery": {
                "type": "noul",
                "instructions": "Is a package being delivered?",
            },
            "location": {
                "type": "choice",
                "instructions": "Where was the package left?",
                "criteria": {
                    "front_door": "At the front door or porch",
                    "mailbox": "Inside the mailbox",
                    "other": "Somewhere else",
                },
            },
            "attention": {
                "type": "score",
                "instructions": "How soon does this message need attention?",
                "criteria": [
                    "Informational; no action requested",
                    "Action requested without a deadline",
                    "Action requested before a deadline today",
                ],
            },
        },
    )

    assert result == ai_task.EvaluationTaskResult(
        answers={
            "delivery": ai_task.NoulAnswer(noul=0.97),
            "location": ai_task.ChoiceAnswer(
                choice="front_door",
                probabilities={"front_door": 0.92, "mailbox": 0.03, "other": 0.05},
            ),
            "attention": ai_task.ScoreAnswer(
                score=0.15,
                probabilities=[0.90, 0.05, 0.05],
            ),
        }
    )

    assert len(engine.calls) == 1
    call = engine.calls[0]
    assert call["state"] == "Your package was left at the front door."
    assert isinstance(call["questions"]["delivery"], NoulQuestion)
    assert isinstance(call["questions"]["location"], ChoiceQuestion)
    assert isinstance(call["questions"]["attention"], ScoreQuestion)


async def test_evaluate_end_to_end_with_local_engine(
    hass: HomeAssistant,
    mock_model: MagicMock,
) -> None:
    """Test end-to-end wire serialization/deserialization through LocalLayaEngine."""
    await async_unload_all_models()
    mock_model.predict.return_value = {
        "model": "laya-rl-agent",
        "answers": {
            "delivery": {"type": "noul", "noul": 0.96, "confidence": 0.96},
            "location": {
                "type": "choice",
                "choice": "porch",
                "probabilities": {"porch": 0.88, "mailbox": 0.12},
                "confidence": 0.85,
            },
            "urgency": {
                "type": "score",
                "score": 1.2,
                "probabilities": {"0": 0.1, "1": 0.6, "2": 0.3},
                "legend": {"0": "Low", "1": "Medium", "2": "High"},
                "confidence": 0.7,
            },
        },
    }

    try:
        with patch("custom_components.laya.LocalLayaEngine", LocalLayaEngine):
            entry, entity_id = await _setup_laya_entry(hass)
            result = await ai_task.async_evaluate(
                hass,
                task_name="E2E delivery check",
                entity_id=entity_id,
                state={"message": "Delivered to porch"},
                questions={
                    "delivery": {
                        "type": "noul",
                        "instructions": "Was a package delivered?",
                    },
                    "location": {
                        "type": "choice",
                        "instructions": "Where is the package?",
                        "criteria": {"porch": "On the porch", "mailbox": "In mailbox"},
                    },
                    "urgency": {
                        "type": "score",
                        "instructions": "How urgent?",
                        "criteria": ["Low", "Medium", "High"],
                    },
                },
            )

            assert result == ai_task.EvaluationTaskResult(
                answers={
                    "delivery": ai_task.NoulAnswer(noul=0.96),
                    "location": ai_task.ChoiceAnswer(
                        choice="porch",
                        probabilities={"porch": 0.88, "mailbox": 0.12},
                    ),
                    "urgency": ai_task.ScoreAnswer(
                        score=1.2,
                        probabilities=[0.1, 0.6, 0.3],
                    ),
                }
            )
            mock_model.predict.assert_called_once_with(
                {"message": "Delivered to porch"},
                {
                    "delivery": {
                        "type": "noul",
                        "instructions": "Was a package delivered?",
                    },
                    "location": {
                        "type": "choice",
                        "instructions": "Where is the package?",
                        "criteria": {"porch": "On the porch", "mailbox": "In mailbox"},
                    },
                    "urgency": {
                        "type": "score",
                        "instructions": "How urgent?",
                        "criteria": ["Low", "Medium", "High"],
                    },
                },
            )
            assert await hass.config_entries.async_unload(entry.entry_id)
    finally:
        await async_unload_all_models()


async def test_evaluate_local_engine_missing_noul_value_raises(
    hass: HomeAssistant,
    mock_model: MagicMock,
) -> None:
    """Test LocalLayaEngine does not silently default missing noul/score keys to 0.0."""
    await async_unload_all_models()
    mock_model.predict.return_value = {
        "model": "laya-rl-agent",
        "answers": {
            "delivery": {"type": "noul", "confidence": 0.5},
        },
    }

    try:
        with patch("custom_components.laya.LocalLayaEngine", LocalLayaEngine):
            entry, entity_id = await _setup_laya_entry(hass)
            with pytest.raises(HomeAssistantError, match="no answer for delivery"):
                await ai_task.async_evaluate(
                    hass,
                    task_name="Missing noul key",
                    entity_id=entity_id,
                    state="test",
                    questions={
                        "delivery": {
                            "type": "noul",
                            "instructions": "Delivered?",
                        }
                    },
                )
            assert await hass.config_entries.async_unload(entry.entry_id)
    finally:
        await async_unload_all_models()


async def test_evaluate_service_call_with_dict_and_list_state(
    hass: HomeAssistant,
) -> None:
    """Test calling ai_task.evaluate service with dict and non-dict JSON state."""
    entry, entity_id = await _setup_laya_entry(hass)
    engine: FakeDecisionEngine = entry.runtime_data.engine

    engine.queue_result(PredictionResult(answers={"is_open": NoulAnswer(noul=0.85)}))
    response = await hass.services.async_call(
        ai_task.DOMAIN,
        "evaluate",
        {
            "task_name": "Check garage",
            "entity_id": entity_id,
            "state": {"door": "open", "minutes": 15},
            "questions": {
                "is_open": {
                    "type": "noul",
                    "instructions": "Is the door open too long?",
                }
            },
        },
        blocking=True,
        return_response=True,
    )
    assert response == {
        "answers": {
            "is_open": {
                "type": "noul",
                "noul": 0.85,
            }
        }
    }
    assert engine.calls[0]["state"] == {"door": "open", "minutes": 15}

    engine.queue_result(PredictionResult(answers={"has_alert": NoulAnswer(noul=0.12)}))
    await ai_task.async_evaluate(
        hass,
        task_name="Check events",
        entity_id=entity_id,
        state=["motion_detected", "door_closed"],
        questions={
            "has_alert": {
                "type": "noul",
                "instructions": "Is there an alert?",
            }
        },
    )
    assert engine.calls[1]["state"] == '["motion_detected","door_closed"]'


async def test_evaluate_rejects_attachments(hass: HomeAssistant) -> None:
    """Test attachments are rejected via ai_task.async_evaluate and direct entity calls."""
    _, entity_id = await _setup_laya_entry(hass)

    with pytest.raises(ServiceValidationError):
        await ai_task.async_evaluate(
            hass,
            task_name="Check camera",
            entity_id=entity_id,
            state="Front door",
            attachments=[
                {
                    "media_content_id": "media-source://media_source/local/test.jpg",
                    "media_content_type": "image/jpeg",
                }
            ],
            questions={
                "package": {
                    "type": "noul",
                    "instructions": "Is there a package?",
                }
            },
        )

    entity = hass.data[ai_task.DATA_COMPONENT].get_entity(entity_id)
    assert entity is not None
    with pytest.raises(HomeAssistantError, match="Attachments are not supported"):
        await entity.internal_async_evaluate(
            ai_task.EvaluationTask(
                name="Direct attachment call",
                state="Front door",
                attachments=[
                    Attachment(
                        media_content_id="media-source://media_source/local/test.jpg",
                        mime_type="image/jpeg",
                        path=Path("/tmp/test.jpg"),
                    )
                ],
                questions={"q1": {"type": "noul", "instructions": "Yes?"}},
            )
        )


async def test_evaluate_direct_none_state_and_non_serializable_state(
    hass: HomeAssistant,
) -> None:
    """Test None state and non-JSON-serializable state raise HomeAssistantError."""
    _, entity_id = await _setup_laya_entry(hass)
    entity = hass.data[ai_task.DATA_COMPONENT].get_entity(entity_id)
    assert entity is not None

    with pytest.raises(HomeAssistantError, match="State is required"):
        await entity.internal_async_evaluate(
            ai_task.EvaluationTask(
                name="Missing state",
                state=None,
                questions={"q1": {"type": "noul", "instructions": "Yes?"}},
            )
        )

    with pytest.raises(
        HomeAssistantError, match="Unable to serialize evaluation state"
    ):
        await entity.internal_async_evaluate(
            ai_task.EvaluationTask(
                name="Non-serializable state",
                state=cast(Any, object()),
                questions={"q1": {"type": "noul", "instructions": "Yes?"}},
            )
        )


def test_convert_questions_unsupported_type() -> None:
    """Test _convert_questions rejects unknown question types."""
    with pytest.raises(
        HomeAssistantError, match="Unsupported evaluation question type"
    ):
        _convert_questions(cast(Any, {"q1": {"type": "unknown", "instructions": "?"}}))


@pytest.mark.parametrize(
    ("questions", "engine_answers", "error_match"),
    [
        (
            {"q1": {"type": "noul", "instructions": "Yes?"}},
            {},
            "no answer for q1",
        ),
        (
            {"q1": {"type": "noul", "instructions": "Yes?"}},
            {"q1": NoulAnswer(noul=1.5)},
            "invalid probability for q1",
        ),
        (
            {"q1": {"type": "noul", "instructions": "Yes?"}},
            {"q1": NoulAnswer(noul=math.nan)},
            "invalid probability for q1",
        ),
        (
            {
                "q1": {
                    "type": "choice",
                    "instructions": "Pick one",
                    "criteria": {"a": "Option A", "b": "Option B"},
                }
            },
            {
                "q1": ChoiceAnswer(
                    choice="invalid",
                    confidence=0.9,
                    probabilities={"a": 0.5, "b": 0.5},
                )
            },
            "invalid choice for q1",
        ),
        (
            {
                "q1": {
                    "type": "choice",
                    "instructions": "Pick one",
                    "criteria": {"a": "Option A", "b": "Option B"},
                }
            },
            {
                "q1": ChoiceAnswer(
                    choice="a",
                    confidence=0.9,
                    probabilities={"a": 0.9},
                )
            },
            "invalid choice for q1",
        ),
        (
            {
                "q1": {
                    "type": "choice",
                    "instructions": "Pick one",
                    "criteria": {"a": "Option A", "b": "Option B"},
                }
            },
            {
                "q1": ChoiceAnswer(
                    choice="a",
                    confidence=0.9,
                    probabilities={"a": 0.2, "b": 0.8},
                )
            },
            "invalid choice for q1",
        ),
        (
            {
                "q1": {
                    "type": "score",
                    "instructions": "Rate it",
                    "criteria": ["Low", "Medium", "High"],
                }
            },
            {
                "q1": ScoreAnswer(
                    score=1.0,
                    confidence=0.9,
                    probabilities={"0": 0.5, "1": 0.5},
                )
            },
            "invalid score levels for q1",
        ),
        (
            {
                "q1": {
                    "type": "score",
                    "instructions": "Rate it",
                    "criteria": ["Low", "Medium", "High"],
                }
            },
            {
                "q1": ScoreAnswer(
                    score=2.5,
                    confidence=0.9,
                    probabilities={"0": 0.1, "1": 0.2, "2": 0.7},
                )
            },
            "invalid score levels for q1",
        ),
        (
            {"q1": {"type": "noul", "instructions": "Yes?"}},
            {
                "q1": ChoiceAnswer(
                    choice="yes",
                    confidence=0.9,
                    probabilities={"yes": 0.9, "no": 0.1},
                )
            },
            "mismatched answer type",
        ),
    ],
)
async def test_evaluate_invalid_engine_responses(
    hass: HomeAssistant,
    questions: dict[str, Any],
    engine_answers: dict[str, Any],
    error_match: str,
) -> None:
    """Test invalid or incomplete engine responses raise HomeAssistantError."""
    entry, entity_id = await _setup_laya_entry(hass)
    engine: FakeDecisionEngine = entry.runtime_data.engine
    engine.queue_result(PredictionResult(answers=engine_answers))

    with pytest.raises(HomeAssistantError, match=error_match):
        await ai_task.async_evaluate(
            hass,
            task_name="Invalid response test",
            entity_id=entity_id,
            state="test state",
            questions=questions,
        )


async def test_evaluate_engine_exception(hass: HomeAssistant) -> None:
    """Test unexpected engine exceptions are wrapped in HomeAssistantError."""
    entry, entity_id = await _setup_laya_entry(hass)
    engine: FakeDecisionEngine = entry.runtime_data.engine

    with (
        patch.object(engine, "async_predict", side_effect=RuntimeError("model failed")),
        pytest.raises(
            HomeAssistantError, match="Error during evaluation: model failed"
        ),
    ):
        await ai_task.async_evaluate(
            hass,
            task_name="Failing evaluation",
            entity_id=entity_id,
            state="test state",
            questions={"q1": {"type": "noul", "instructions": "Yes?"}},
        )

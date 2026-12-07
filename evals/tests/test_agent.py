"""Check the recorded client boundary without making paid model requests."""

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from agentlane.models import ModelResponse
from evals.agent import ToolChoiceAgent


@pytest.mark.asyncio
async def test_records_actual_client_inputs_and_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    environment = MagicMock(spec=BaseEnvironment)
    environment.environment_dir = Path("evals/tasks/catalog-high-first/environment")
    environment.is_path_mounted.return_value = True
    client = MagicMock()
    response = ModelResponse.model_validate(
        dict(
            id="test-response",
            created=0,
            model="test-model",
            object="chat.completion",
            choices=[
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "fixture response"},
                }
            ],
        )
    )
    client.get_response = AsyncMock(return_value=response)
    factory = MagicMock(return_value=client)
    monkeypatch.setattr("evals.agent.Client", factory)
    monkeypatch.setenv("EVAL_TEST_KEY", "secret-that-must-not-be-recorded")
    monkeypatch.setenv("EVAL_TEST_BASE", "https://example.invalid/v1")

    agent = ToolChoiceAgent(
        logs_dir=tmp_path,
        model_name="openai/test-model",
        api_key_env="EVAL_TEST_KEY",
        api_base_env="EVAL_TEST_BASE",
    )
    await agent.run("Choose the high-effort model.", environment, AgentContext())

    request_text = (tmp_path / "request.json").read_text()
    request = json.loads(request_text)
    args, kwargs = client.get_response.call_args
    assert request["messages"] == args[0]
    assert request["tool_choice"] == kwargs["tools"].tool_choice == "auto"
    for saved, tool in zip(request["tools"], kwargs["tools"].tools, strict=True):
        assert saved == tool.schema
        assert saved["strict"] is tool.strict is True
    assert "secret-that-must-not-be-recorded" not in request_text
    assert "expected" not in request_text
    assert factory.call_args.args[0].base_url == "https://example.invalid/v1"
    assert factory.call_args.args[0].max_retries == 0
    assert factory.call_args.args[0].schema_validation_retries == 0
    assert json.loads((tmp_path / "response.json").read_text()) == response.model_dump()


@pytest.mark.asyncio
async def test_api_error_cannot_be_scored_as_abstention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    environment = MagicMock(spec=BaseEnvironment)
    environment.environment_dir = Path("evals/tasks/catalog-high-first/environment")
    client = MagicMock()
    client.get_response = AsyncMock(side_effect=RuntimeError("private-provider-detail"))
    monkeypatch.setattr("evals.agent.Client", MagicMock(return_value=client))
    monkeypatch.setenv("EVAL_TEST_KEY", "test-key")
    agent = ToolChoiceAgent(
        logs_dir=tmp_path, model_name="openai/test-model", api_key_env="EVAL_TEST_KEY"
    )

    with pytest.raises(
        RuntimeError, match="Model request failed: RuntimeError"
    ) as error:
        await agent.run("Hello", environment, AgentContext())

    assert "private-provider-detail" not in str(error.value)
    assert (tmp_path / "request.json").exists()
    assert not (tmp_path / "response.json").exists()

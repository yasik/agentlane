"""Harbor adapter for one model decision through the AgentLane client."""

import json
import os
from importlib.metadata import version
from pathlib import Path
from typing import Any

from agentlane_litellm import Client
from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from pydantic import BaseModel, ConfigDict

from agentlane.models import Config, MessageDict, ModelTracing, Tools, ToolSpec


class ToolDefinition(BaseModel):
    """Public tool data from a task fixture."""

    model_config = ConfigDict(extra="forbid")
    name: str
    description: str
    parameters: dict[str, Any]


class Case(BaseModel):
    """Model-visible input, kept separate from verifier expectations."""

    model_config = ConfigDict(extra="forbid")
    system: str
    tools: list[ToolDefinition]


class ToolChoiceAgent(BaseAgent):
    """Record one automatic tool-choice response without executing tools."""

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        *,
        api_key_env: str = "OPENAI_API_KEY",
        api_base_env: str | None = None,
        temperature: float = 0.3,
        max_tokens: int = 1200,
        **kwargs: Any,
    ) -> None:
        # Harbor's constructor leaves its extra keyword arguments untyped.
        super().__init__(  # pyright: ignore[reportUnknownMemberType]
            logs_dir=logs_dir, model_name=model_name, **kwargs
        )
        if not model_name:
            raise ValueError("Set the model with --model.")
        self._api_key_env = api_key_env
        self._api_base_env = api_base_env
        self._call_args = {"temperature": temperature, "max_tokens": max_tokens}

    @staticmethod
    def name() -> str:
        return "agentlane-tool-choice"

    def version(self) -> str:
        return version("agentlane")

    async def setup(self, environment: BaseEnvironment) -> None:
        await environment.upload_file(
            Path(__file__).with_name("verify.py"), "/verify.py"
        )

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        # Read public inputs only. Harbor copies hidden expectations for verification.
        case = Case.model_validate_json(
            (environment.environment_dir / "case.json").read_text()
        )
        messages: list[MessageDict] = [
            {"role": "system", "content": case.system},
            {"role": "user", "content": instruction},
        ]
        tools = Tools(
            tools=[
                ToolSpec(
                    name=tool.name,
                    description=tool.description,
                    args_model=BaseModel,
                    parameters_schema=tool.parameters,
                    strict=True,
                )
                for tool in case.tools
            ],
            tool_choice="auto",
            parallel_tool_calls=True,
        )

        # Persist the client boundary before inference. Never serialize credentials.
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        request = {
            "boundary": "agentlane.models.Model.get_response",
            "model": self.model_name,
            "messages": messages,
            "tools": [tool.schema for tool in tools.normalized_tools],
            "tool_choice": tools.tool_choice,
            "parallel_tool_calls": tools.parallel_tool_calls,
            **self._call_args,
            "max_retries": 0,
            "schema_validation_retries": 0,
            "timeout": 60,
            "api_key_env": self._api_key_env,
            "api_base_env": self._api_base_env,
            "versions": {
                package: version(package)
                for package in ("agentlane", "litellm", "harbor")
            },
        }
        (self.logs_dir / "request.json").write_text(
            json.dumps(request, indent=2) + "\n"
        )
        client = Client(
            Config(
                api_key=os.environ[self._api_key_env],
                model=self.model_name or "",
                base_url=os.environ[self._api_base_env] if self._api_base_env else None,
                max_retries=0,
                schema_validation_retries=0,
                timeout=60,
                tracing=ModelTracing.DISABLED,
            )
        )

        # API failures remain Harbor trial errors, not successful abstentions.
        try:
            response = await client.get_response(
                messages, tools=tools, extra_call_args=self._call_args
            )
        except Exception as exc:
            raise RuntimeError(f"Model request failed: {type(exc).__name__}") from None

        (self.logs_dir / "response.json").write_text(
            response.model_dump_json(indent=2) + "\n"
        )
        if response.usage:
            context.n_input_tokens = response.usage.prompt_tokens
            context.n_output_tokens = response.usage.completion_tokens

        # Docker mounts this path; other environments need an explicit upload.
        if not environment.is_path_mounted(self.environment_logs_dir, self.logs_dir):
            await environment.upload_dir(
                self.logs_dir, self.environment_logs_dir.as_posix()
            )

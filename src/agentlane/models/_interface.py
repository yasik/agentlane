import abc
import enum
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Collection,
    Mapping,
    Sequence,
)
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, fields, replace
from typing import Any, Literal, Self, cast

import httpx
from pydantic import BaseModel
from strenum import LowercaseStrEnum

from ..runtime import CancellationToken
from ..tracing import Span
from ._output_schema import OutputSchema
from ._rate_limiter import RateLimiter
from ._streaming import (
    ModelStreamEvent,
    ModelStreamEventKind,
    SteeringInput,
    SteeringReceipt,
)
from ._tool import Tool, ToolFunction, ToolSpec

type MessageDict = dict[str, Any]
"""Conversation message payload shared across client interfaces."""


class ToolChoice(LowercaseStrEnum):
    """Shared model tool-selection policies."""

    AUTO = "auto"
    """Lets the model choose whether to call a tool."""

    REQUIRED = "required"
    """Requires the model to call a tool before producing its answer."""

    NONE = "none"
    """Disables model tool calls for the request."""


class ModelTracing(enum.Enum):
    """The tracing mode for the LLM client."""

    DISABLED = 0
    """Tracing is disabled entirely."""

    ENABLED = 1
    """Tracing is enabled, and all data is included."""

    ENABLED_WITHOUT_DATA = 2
    """Tracing is enabled, but inputs/outputs are not included."""

    def is_disabled(self) -> bool:
        """Whether tracing is disabled."""
        return self == ModelTracing.DISABLED

    def include_data(self) -> bool:
        """Whether tracing includes data."""
        return self == ModelTracing.ENABLED


@dataclass(frozen=True)
class Config:
    """Common configuration for the LLM clients.

    This config is intentionally limited to control-plane and networking concerns
    shared across provider clients. Model-specific request parameters such as
    temperature, reasoning effort, cache retention, and provider-specific extras
    should be passed as client kwargs or per-call model args instead of being
    normalized into this shared config.

    Note on `enforce_structured_output` behavior:
    1. If `True`, the schema should not be included in the prompt. The client
       will enforce schema-constrained output via the model API (e.g., response
       format / structured output settings).
    2. `True` may not be compatible with certain model features (e.g., Anthropic
       extended thinking mode). In such cases, disable those features or set
       `enforce_structured_output=False`.
    3. If `False`, the schema must be passed in the prompt manually (e.g., as part
       of the system/user instructions) to guide the model toward the desired
       structure.
    """

    api_key: str
    """API key for the LLM client."""

    model: str
    """Model for the LLM client."""

    max_retries: int = 3
    """Maximum number of retries for the LLM client."""

    timeout: float | httpx.Timeout = 600
    """Timeout for the LLM client.

    Can be a float (seconds) or httpx.Timeout for granular control:
    - httpx.Timeout(600.0, connect=30.0) for 10min read, 30sec connect timeout
    """

    organization: str | None = None
    """Organization for the LLM client."""

    base_url: str | None = None
    """Base URL for the LLM client.

    For standard OpenAI: overrides the default API endpoint.
    For Azure: the Azure resource endpoint (e.g., `https://your-resource.openai.azure.com/`).
    For LiteLLM: forwarded as both `base_url` and `api_base`.
    """

    default_headers: dict[str, str] | None = None
    """Default headers for the LLM client."""

    vertex_project_id: str | None = None
    """Vertex AI project ID."""

    vertex_location: str | None = None
    """Vertex AI project location."""

    enforce_structured_output: bool = False
    """Whether to enforce JSON schema on the LLM response. If this is True,
    the response format should be explicitly set to expect structured deterministic
    output from the LLM."""

    tracing: ModelTracing = ModelTracing.DISABLED
    """The tracing mode for the LLM client."""

    schema_validation_retries: int = 3
    """Number of retries for JSON schema validation failures.

    This is separate from HTTP retries (429, 5xx) and controls how many times
    the client will retry when the model returns invalid JSON that doesn't
    match the expected schema. On retry, the client adds guidance to help
    the model self-correct.
    """

    rate_limiter: RateLimiter | None = None
    """Optional rate limiter to enforce usage limits across client instances.

    When provided, the rate limiter is shared across all client instances
    created from the same factory, enabling global rate limiting per model.
    """

    def with_options(self, options: Mapping[str, Any]) -> tuple[Self, dict[str, Any]]:
        """Apply the options that are settings of this configuration.

        Args:
            options: Settings of this configuration and other options, by name.

        Returns:
            The configuration with its new settings, and the options that are not
            settings of it, such as default arguments of the model call.
        """
        names = {config_field.name for config_field in fields(self)}
        settings = {name: options[name] for name in options if name in names}
        others = {name: options[name] for name in options if name not in names}

        return replace(self, **settings), others

    def to_trace_settings(self) -> dict[str, Any]:
        """Convert the configuration to trace settings."""
        trace_settings: dict[str, Any] = {}

        if self.base_url is not None:
            trace_settings["base_url"] = self.base_url
        trace_settings["timeout"] = self.timeout
        trace_settings["max_retries"] = self.max_retries
        if self.vertex_project_id is not None:
            trace_settings["vertex_project_id"] = self.vertex_project_id
        if self.vertex_location is not None:
            trace_settings["vertex_location"] = self.vertex_location
        if self.enforce_structured_output:
            trace_settings["enforce_structured_output"] = self.enforce_structured_output
        trace_settings["schema_validation_retries"] = self.schema_validation_retries
        return trace_settings


type ToolSource = ToolSpec[Any] | ToolFunction
"""Accepted tool input at the developer boundary.

`Tools(...)` accepts either a declarative `ToolSpec` (including executable
`Tool` values) or a normal typed Python callable. Plain callables are
normalized into native `Tool` instances once so the rest of the framework can
work with one canonical schema surface.
"""


@dataclass(frozen=True, slots=True)
class Tools:
    """Configuration for enabling tool calling on LLM requests."""

    tools: Sequence[ToolSource]
    """Collection of available tools that can be invoked by the model.

    Each item may be either a declarative `ToolSpec` or a typed Python
    callable. Plain callables are converted into `Tool.from_function(...)`
    during construction so application code can stay lightweight without
    widening the internal execution contract.
    """

    tool_choice: Literal["auto", "required", "none"] = ToolChoice.AUTO.value
    """Strategy that controls if and how the model may call tools."""

    parallel_tool_calls: bool = False
    """Whether the model is allowed to call tools in parallel."""

    tool_call_timeout: float | None = None
    """Timeout in seconds for individual tool calls.

    When set, the timeout applies to each attempt of a tool call.
    On timeout, retries up to tool_call_max_retries times when the tool permits
    timeout retries, then returns an error message to the LLM. A tool with
    retry_on_timeout=False, which includes every sync tool, returns the timeout
    error without retrying.
    """

    tool_call_max_retries: int = 3
    """Timeout retries when the tool permits them (default: 3 = 4 total attempts)."""

    tool_call_limits: Mapping[str, int] | None = None
    """Per-tool call limits.  Maps tool name to max allowed calls.

    When a tool's call count reaches its limit, the harness runner removes it
    from the next model request so the model cannot invoke it again. When all
    tools are exhausted, later requests keep an empty tool set with
    tool_choice="none". The remaining execution policy is retained.
    """

    max_tool_round_trips: int | None = None
    """Limit on LLM → tool → LLM cycles in one run. `None` means no limit.

    When reached, the harness runner sends an empty tool set with
    tool_choice="none" on the next request, so the model must answer without
    more tools. `Runner(max_turns=...)` also limits a run. Set a limit with
    tool_choice="required", because the model cannot answer before the limit.
    """

    _tools_by_name: dict[str, ToolSpec[Any]] = field(
        init=False, repr=False, compare=False
    )
    _executable_tools: tuple[Tool[Any, Any], ...] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Normalize plain callables into native `Tool` values once and index them."""
        normalized_tools: list[ToolSpec[Any]] = []
        by_name: dict[str, ToolSpec[Any]] = {}
        executable: list[Tool[Any, Any]] = []

        # Keep first-wins precedence on duplicate names, matching turn tool merges.
        for source in self.tools:
            tool: ToolSpec[Any] = (
                cast(ToolSpec[Any], source)  # type: ignore[redundant-cast]
                if isinstance(source, ToolSpec)
                else Tool.from_function(source)
            )
            normalized_tools.append(tool)
            name = tool.name
            if name not in by_name:
                by_name[name] = tool
            if isinstance(tool, Tool):
                executable.append(
                    cast(Tool[Any, Any], tool)  # type: ignore[redundant-cast]
                )

        object.__setattr__(self, "tools", tuple(normalized_tools))
        object.__setattr__(self, "_tools_by_name", by_name)
        object.__setattr__(self, "_executable_tools", tuple(executable))

    @property
    def normalized_tools(self) -> tuple[ToolSpec[Any], ...]:
        """Return the canonical tool schemas after construction-time normalization."""
        return cast(tuple[ToolSpec[Any], ...], self.tools)

    @property
    def executable_tools(self) -> tuple[Tool[Any, Any], ...]:
        """Return only executable native tools from the normalized tool set."""
        return self._executable_tools

    def tool(self, name: str) -> ToolSpec[Any] | None:
        """Return the normalized tool schema with `name`, or `None` if absent."""
        return self._tools_by_name.get(name)

    def executable_tool(self, name: str) -> Tool[Any, Any] | None:
        """Return the executable native tool with `name`, or `None` if absent."""
        tool = self._tools_by_name.get(name)
        if isinstance(tool, Tool):
            return cast(Tool[Any, Any], tool)  # type: ignore[redundant-cast]

        return None

    def with_tools(self, tools: Sequence[ToolSource]) -> Self:
        """Return the same settings with these tools."""
        return replace(self, tools=tools)

    def with_parallel_calls(self) -> Self:
        """Return the same tools, which the model can call in parallel."""
        return replace(self, parallel_tool_calls=True)

    def only(self, names: Collection[str]) -> Self:
        """Return the same settings with only the named tools."""
        return self.with_tools(
            [tool for tool in self.normalized_tools if tool.name in names]
        )

    def without(self, names: Collection[str]) -> Self:
        """Return the same settings without the named tools."""
        return self.with_tools(
            [tool for tool in self.normalized_tools if tool.name not in names]
        )

    def intersect(self, inherited: Self) -> Self:
        """Keep the tools of `inherited` that this configuration also permits.

        Disables tool use when either configuration sets `tool_choice="none"` or
        when no permitted tool remains.
        """
        if (
            self.tool_choice == ToolChoice.NONE.value
            or inherited.tool_choice == ToolChoice.NONE.value
        ):
            return self._without_tool_use()

        kept = [
            tool
            for tool in inherited.normalized_tools
            if tool.name in self._tools_by_name
        ]
        if not kept:
            return self._without_tool_use()

        return self.with_tools(kept)

    def after_calls(self, call_counts: Mapping[str, int], *, round_trips: int) -> Self:
        """Return the tools that a run can still use after these calls.

        Args:
            call_counts: Number of calls that the run made, by tool name.
            round_trips: Number of LLM → tool → LLM cycles that the run made.
        """
        if self.tool_choice == ToolChoice.NONE.value:
            return self

        # The model must answer without tools after the last round trip.
        if (
            self.max_tool_round_trips is not None
            and round_trips >= self.max_tool_round_trips
        ):
            return self._without_tool_use()

        # Remove the tools that have no calls left.
        exhausted = {
            name
            for name, limit in (self.tool_call_limits or {}).items()
            if call_counts.get(name, 0) >= limit
        }
        remaining = self.without(exhausted) if exhausted else self

        return remaining if remaining.tools else self._without_tool_use()

    def _without_tool_use(self) -> Self:
        return replace(self, tools=(), tool_choice=ToolChoice.NONE.value)

    def as_args(self) -> dict[str, Any]:
        """Render the configuration into the kwargs expected by LiteLLM."""

        tools_payload: list[dict[str, Any]] = []
        for tool in self.normalized_tools:
            output_schema = {
                "type": "function",
                "function": tool.schema,
            }
            tools_payload.append(output_schema)

        return {
            "tools": tools_payload,
            "tool_choice": self.tool_choice,
            "parallel_tool_calls": self.parallel_tool_calls,
        }


class Model[TResponse](abc.ABC):
    """The base interface for calling an LLM."""

    @asynccontextmanager
    async def open_run(self) -> AsyncGenerator[Self, None]:
        """Bind optional provider resources to one run; ordinary models reuse self."""
        yield self

    async def steer(self, input: SteeringInput) -> SteeringReceipt:
        """Submit input through an optional active provider control channel."""
        raise NotImplementedError("This model does not support live steering.")

    @property
    def requires_streaming(self) -> bool:
        """Whether this model needs events even for a terminal harness call."""
        return False

    @property
    def handles_retries(self) -> bool:
        """Whether this model owns retries and must not receive harness retries."""
        return False

    async def __call__(
        self,
        messages: list[MessageDict],
        extra_call_args: dict[str, Any] | None = None,
        schema: type[BaseModel] | OutputSchema[Any] | None = None,
        tools: Tools | None = None,
        cancellation_token: CancellationToken | None = None,
        parent_span: Span[Any] | None = None,
        **kwargs: Any,
    ) -> TResponse:
        """Get the response from the LLM."""
        return await self.get_response(
            messages,
            extra_call_args=extra_call_args,
            schema=schema,
            tools=tools,
            cancellation_token=cancellation_token,
            parent_span=parent_span,
            **kwargs,
        )

    @property
    def tracing(self) -> ModelTracing:
        """Tracing mode configured for this model (defaults to `DISABLED`).

        Concrete clients return the mode set on their `Config`.
        """
        return ModelTracing.DISABLED

    @abc.abstractmethod
    async def get_response(
        self,
        messages: list[MessageDict],
        extra_call_args: dict[str, Any] | None = None,
        schema: type[BaseModel] | OutputSchema[Any] | None = None,
        tools: Tools | None = None,
        cancellation_token: CancellationToken | None = None,
        parent_span: Span[Any] | None = None,
        **kwargs: Any,
    ) -> TResponse:
        """Get the response from the LLM.

        When `parent_span` is provided, it is a generation span already opened
        and owned by the caller (the harness runner); implementations record
        model metadata and usage onto it. When it is `None`, implementations
        open and own their own generation span.
        """
        raise NotImplementedError("get_response method must be implemented")

    def stream_response(
        self,
        messages: list[MessageDict],
        extra_call_args: dict[str, Any] | None = None,
        schema: type[BaseModel] | OutputSchema[Any] | None = None,
        tools: Tools | None = None,
        cancellation_token: CancellationToken | None = None,
        parent_span: Span[Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ModelStreamEvent]:
        """Return a stream of model events.

        The default implementation preserves backward compatibility for
        non-streaming model implementations by calling `get_response(...)` and
        emitting one terminal `COMPLETED` event. Concrete provider clients can
        override this with real streaming support.

        See `get_response` for `parent_span` semantics.
        """

        async def _fallback() -> AsyncIterator[ModelStreamEvent]:
            try:
                response = await self.get_response(
                    messages,
                    extra_call_args=extra_call_args,
                    schema=schema,
                    tools=tools,
                    cancellation_token=cancellation_token,
                    parent_span=parent_span,
                    **kwargs,
                )
            except Exception as error:
                yield ModelStreamEvent(
                    kind=ModelStreamEventKind.ERROR,
                    error=error,
                )
                raise

            yield ModelStreamEvent(
                kind=ModelStreamEventKind.COMPLETED,
                response=cast(Any, response),
            )

        return _fallback()


class Factory[TResponse](abc.ABC):
    """The base interface for creating an LLM client."""

    def __init__(self, default_config: Config):
        """Initialize the factory."""
        self._default_config = default_config

    @abc.abstractmethod
    def get_model_client(
        self, tracing: ModelTracing = ModelTracing.DISABLED, **kwargs: Any
    ) -> Model[TResponse]:
        """Get a client for the LLM.

        Args:
            tracing: The tracing mode to use for the client.
            kwargs: Additional keyword arguments to pass to the client. These will override
                the default configuration.
        """
        raise NotImplementedError("get_model_client method must be implemented")

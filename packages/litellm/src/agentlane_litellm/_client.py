# pylint: disable=R0917, C0301

import asyncio
import contextlib
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import fields, replace
from typing import Any, cast

import litellm
import structlog
from litellm import CustomStreamWrapper
from litellm.litellm_core_utils.get_llm_provider_logic import (
    declared_authenticating_provider,
    get_llm_provider,
)
from pydantic import BaseModel

from agentlane.models import (
    ESCAPE_SEQUENCE_RETRY_MESSAGE,
    SCHEMA_NORMALIZATION_ERROR,
    Config,
)
from agentlane.models import Factory as BaseFactory
from agentlane.models import (
    MessageDict,
    MessageRole,
    Model,
    ModelResponse,
    ModelStreamEvent,
    ModelStreamEventKind,
    ModelTracing,
    OutputSchema,
    RetryMetrics,
    ToolCall,
    Tools,
    has_escape_sequence_explosion,
    is_retryable_by_status_code,
    provider_messages,
    resolve_output_schema,
    retry_on_errors,
)
from agentlane.runtime import CancellationToken
from agentlane.tracing import Span, generation_span

from ._constants import NATIVE_RESPONSES_HISTORY_ERROR
from .types import (
    APIConnectionError,
    InternalServerError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
)

LOGGER = structlog.get_logger(log_tag="agentlane.litellm.client")

_REDACTED = "[redacted]"
_SENSITIVE_LOG_KEY_SEGMENTS = frozenset(
    {
        "access",
        "apikey",
        "auth",
        "authorization",
        "credential",
        "credentials",
        "cookie",
        "key",
        "password",
        "private",
        "secret",
        "token",
    }
)
_NON_SENSITIVE_LOG_KEY_SEGMENTS = frozenset({"cost"})


def _is_sensitive_log_key(key: object) -> bool:
    """Return whether a provider argument key can contain credentials."""
    normalized_key = str(key).lower().replace("-", "_")
    key_segments = frozenset(normalized_key.split("_"))
    if key_segments & _NON_SENSITIVE_LOG_KEY_SEGMENTS:
        return False

    return bool(key_segments & _SENSITIVE_LOG_KEY_SEGMENTS)


def _redact_sensitive_log_values(value: object) -> object:
    """Return a log-safe copy of a provider request value."""
    if isinstance(value, Mapping):
        mapping = cast(Mapping[object, object], value)
        redacted: dict[str, object] = {}
        for key, item in mapping.items():
            rendered_key = str(key)
            redacted[rendered_key] = (
                _REDACTED
                if _is_sensitive_log_key(key)
                else _redact_sensitive_log_values(item)
            )
        return redacted

    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        sequence = cast(Sequence[object], value)
        return [_redact_sensitive_log_values(item) for item in sequence]

    return value


_litellm_transport_configured = False


def _is_litellm_retryable(exception: BaseException) -> bool:
    """Determine if an exception from LiteLLM should trigger a retry.

    Checks for LiteLLM-specific exception types and falls back to
    HTTP status code checking.

    Args:
        exception: The exception to check.

    Returns:
        True if the exception should trigger a retry.
    """
    if isinstance(
        exception,
        (
            APIConnectionError,
            ServiceUnavailableError,
            InternalServerError,
            RateLimitError,
            Timeout,
        ),
    ):
        return True

    return is_retryable_by_status_code(exception)


type TResponseType = ModelResponse
"""Type alias for the return type of the LLM client.

This uses OpenAI's ChatCompletion type as our standard. LiteLLM returns
a structurally compatible response that can be used interchangeably.
"""

type ResponseFormat = dict[str, Any] | type[BaseModel]


async def _litellm_acompletion(**kwargs: Any) -> ModelResponse:
    """Call LiteLLM's async completion API with a typed return value."""
    acompletion: Any = getattr(litellm, "acompletion")  # noqa: B009
    return cast(ModelResponse, await acompletion(**kwargs))


async def _litellm_astream_completion(
    **kwargs: Any,
) -> ModelResponse | CustomStreamWrapper:
    """Call LiteLLM's async completion API in streaming mode."""
    acompletion: Any = getattr(litellm, "acompletion")  # noqa: B009
    return cast(ModelResponse | CustomStreamWrapper, await acompletion(**kwargs))


def _model_provider(arguments: dict[str, Any]) -> str:
    """Resolve routing without starting provider authentication."""
    model = arguments["model"]
    custom_provider = arguments.get("custom_llm_provider")

    # Completion resolves one alias before selecting a provider.
    if litellm.model_alias_map and model in litellm.model_alias_map:
        model = litellm.model_alias_map[model]

    # These providers start OAuth in the SDK resolver; metadata needs no login.
    declared = declared_authenticating_provider(model, custom_provider)
    if declared is not None:
        return declared

    return get_llm_provider(
        model=model,
        custom_llm_provider=custom_provider,
        api_base=arguments.get("api_base") or arguments.get("base_url"),
    )[1]


class Factory(BaseFactory[TResponseType]):
    """Factory for creating LLM clients of the same model class. All
    clients created using this factory will share the same common
    configuration."""

    def __init__(self, default_config: Config):
        """Initialize the factory."""
        self._default_config = default_config

    def get_model_client(
        self, tracing: ModelTracing = ModelTracing.DISABLED, **kwargs: Any
    ) -> Model[TResponseType]:
        """Get a client for the LLM.

        Args:
            tracing: The tracing mode to use for the client.
            kwargs: Additional keyword arguments to pass to the client. Any keys that
                match fields of ``Config`` will override the default config via dataclass
                replace; remaining keys are forwarded as default model-call args.
        """
        config = replace(self._default_config, tracing=tracing)

        if kwargs:
            config_field_names = {f.name for f in fields(Config)}
            config_overrides = {
                k: v for k, v in kwargs.items() if k in config_field_names
            }
            if config_overrides:
                config = replace(config, **config_overrides)
                # Remove config keys so only non-config extras are passed to the client
                kwargs = {
                    k: v for k, v in kwargs.items() if k not in config_field_names
                }

        return Client(config, **kwargs)


class Client(Model[TResponseType]):
    """
    A thread-safe reusable client wrapper for LiteLLM that allows setting the
    model and other key parameters once at initialization, instead of passing
    them on each call.

    The same parameters passed at the call time will take precedence over the
    parameters set at initialization.
    """

    def __init__(
        self,
        config: Config,
        **kwargs: Any,
    ) -> None:
        """Initialize the client with a specific model.

        Args:
            config: The configuration to use for the client
            kwargs: Default model-call arguments forwarded to LiteLLM.
        """
        # Disable aiohttp transport which leads to sessions being created for
        # each call and never closed properly.  Forces litellm to use httpx.
        global _litellm_transport_configured  # noqa: PLW0603
        if not _litellm_transport_configured:
            litellm.use_aiohttp_transport = False
            litellm.disable_aiohttp_transport = True
            _litellm_transport_configured = True

        if "temperature" in kwargs and "reasoning_effort" in kwargs:
            raise ValueError(
                "Either temperature or reasoning_effort must be provided, not both."
            )

        self._model = config.model
        self._enforce_structured_output = config.enforce_structured_output
        self._tracing = config.tracing
        self._trace_settings = config.to_trace_settings()
        self._rate_limiter = config.rate_limiter
        self._max_retries = config.max_retries
        self._schema_validation_retries = config.schema_validation_retries
        # Common parameters for both clients
        # Note: max_retries/num_retries=0 disables litellm's internal retry.
        # We handle retries ourselves via the retry_on_errors decorator.
        self._common_params = {
            "model": self._model,
            "api_key": config.api_key,
            "base_url": config.base_url,
            "timeout": config.timeout,
            "max_retries": 0,
            "num_retries": 0,
            "default_headers": config.default_headers,
            "api_base": config.base_url,
            **kwargs,
        }
        if config.vertex_project_id and config.vertex_location:
            self._common_params["vertex_project"] = config.vertex_project_id
            self._common_params["vertex_location"] = config.vertex_location

    @property
    def tracing(self) -> ModelTracing:
        """Return the tracing mode configured for this client."""
        return self._tracing

    async def get_response(
        self,
        messages: list[MessageDict],
        extra_call_args: dict[str, Any] | None = None,
        schema: type[BaseModel] | OutputSchema[Any] | None = None,
        tools: Tools | None = None,
        cancellation_token: CancellationToken | None = None,
        parent_span: Span[Any] | None = None,
        **_kwargs: Any,
    ) -> TResponseType:
        """Asynchronously call the LLM with cancellation, tooling, and schema support.

        When ``parent_span`` is provided, model metadata, usage, and I/O are
        recorded onto it directly and no new generation span is opened — so the
        caller (typically the harness runner) can keep that span open across
        subsequent tool dispatch and nest tool spans under it.
        """

        # Reject native replay data before a chat-only path can discard it.
        if any("openai_responses_input" in message for message in messages):
            raise ValueError(NATIVE_RESPONSES_HISTORY_ERROR)

        conversation: list[MessageDict] = [*messages]
        schema_retry_count = 0
        model = (extra_call_args or {}).get("model", self._common_params["model"])

        if parent_span is not None:
            parent_span.span_data.model = model
            parent_span.span_data.model_config = self._trace_settings
            span_ctx: contextlib.AbstractContextManager[Span[Any]] = (
                contextlib.nullcontext(parent_span)
            )
        else:
            span_ctx = generation_span(
                model=model,
                model_config=self._trace_settings,
                disabled=self._tracing.is_disabled(),
            )

        with span_ctx as span_generation:
            if self._tracing.include_data():
                span_generation.span_data.input = messages

            while True:
                call_args = self._build_call_args(
                    extra_call_args=extra_call_args,
                    schema=schema,
                    tools=tools,
                )

                LOGGER.debug(
                    "LLM call started",
                    messages=conversation,
                    call_args=_redact_sensitive_log_values(call_args),
                )

                result, retry_metrics = await self._execute_with_retry(
                    messages=conversation,
                    call_args=call_args,
                    cancellation_token=cancellation_token,
                )

                # Normalize provider-specific usage cost payloads immediately
                # so any downstream serialization path (logging/tracing/validation)
                # sees a scalar cost value.
                self._normalize_usage_cost(result)

                LOGGER.debug(
                    "LLM call finished",
                    result=result,
                    retry_metrics=retry_metrics,
                )

                # If the result is a ModelResponse, we extract the assistant message
                # and tool calls and extend the conversation
                assistant_message = self._extract_assistant_message(result)
                if assistant_message is not None:
                    conversation.append(assistant_message)

                model_response = self._to_model_response(result)

                tool_calls = self._extract_tool_calls(result)
                if tool_calls:
                    # Tool calls are returned as raw model output.
                    self._record_tracing_output(span_generation, result)
                    self._record_usage(span_generation, result, retry_metrics)

                    return model_response

                # Check for escape sequence explosion (e.g. Gemini combining char runs)
                if has_escape_sequence_explosion(model_response):
                    schema_retry_count += 1
                    if schema_retry_count <= self._schema_validation_retries:
                        # Remove the corrupted assistant message that was
                        # appended to avoid re-sending the escape
                        # sequence explosion to the model.
                        if (
                            conversation
                            and conversation[-1].get("role")
                            == MessageRole.ASSISTANT.value
                        ):
                            conversation.pop()

                        conversation.append(
                            {
                                "role": MessageRole.USER.value,
                                "content": ESCAPE_SEQUENCE_RETRY_MESSAGE,
                            }
                        )
                        continue

                # Validate structured output if schema is provided
                if schema is not None:
                    output_schema = resolve_output_schema(schema)
                    if output_schema is None:
                        raise ValueError(SCHEMA_NORMALIZATION_ERROR)

                    validation_result = output_schema.validate_response_with_retry(
                        response=model_response,
                        retry_count=schema_retry_count,
                        max_retries=self._schema_validation_retries,
                        enforce_structured_output=self._enforce_structured_output,
                    )

                    if validation_result.should_retry:
                        schema_retry_count += 1
                        conversation.append(
                            {
                                "role": MessageRole.USER.value,
                                "content": validation_result.error_message,
                            }
                        )
                        continue  # Retry with augmented conversation

                    # Fall through if valid or no more retries

                # We record the tracing output and usage and return the result
                self._record_tracing_output(span_generation, result)
                self._record_usage(span_generation, result, retry_metrics)

                return model_response

    def stream_response(
        self,
        messages: list[MessageDict],
        extra_call_args: dict[str, Any] | None = None,
        schema: type[BaseModel] | OutputSchema[Any] | None = None,
        tools: Tools | None = None,
        cancellation_token: CancellationToken | None = None,
        parent_span: Span[Any] | None = None,
        **_kwargs: Any,
    ) -> AsyncIterator[ModelStreamEvent]:
        """Return LiteLLM chunk streams as normalized model events.

        Retry behavior is scoped to stream setup only: transient errors that
        occur before the first chunk trigger the shared retry policy, while
        mid-stream failures surface as an ``ERROR`` event and a raised
        exception without retry.

        See :meth:`get_response` for ``parent_span`` semantics.
        """

        async def _stream() -> AsyncIterator[ModelStreamEvent]:
            # Reject native replay data before a chat-only path can discard it.
            if any("openai_responses_input" in message for message in messages):
                raise ValueError(NATIVE_RESPONSES_HISTORY_ERROR)

            trace_events: list[dict[str, Any]] = []
            model = (extra_call_args or {}).get("model", self._common_params["model"])

            if parent_span is not None:
                parent_span.span_data.model = model
                parent_span.span_data.model_config = self._trace_settings
                span_ctx: contextlib.AbstractContextManager[Span[Any]] = (
                    contextlib.nullcontext(parent_span)
                )
            else:
                span_ctx = generation_span(
                    model=model,
                    model_config=self._trace_settings,
                    disabled=self._tracing.is_disabled(),
                )

            with span_ctx as span_generation:
                if self._tracing.include_data():
                    span_generation.span_data.input = messages

                call_args = self._build_call_args(
                    extra_call_args=extra_call_args,
                    schema=schema,
                    tools=tools,
                )
                call_args["stream"] = True

                LOGGER.debug(
                    "LLM stream started",
                    messages=messages,
                    call_args=_redact_sensitive_log_values(call_args),
                )

                retry_metrics: RetryMetrics | None = None
                emitted_error = False

                # Keep one limiter slot for the full streamed generation, not
                # just the initial stream setup request. ``nullcontext`` keeps
                # a single code path when no limiter is configured.
                limiter_cm: Any = (
                    self._rate_limiter
                    if self._rate_limiter is not None
                    else contextlib.nullcontext()
                )

                try:
                    async with limiter_cm:
                        stream_result, retry_metrics = (
                            await self._execute_stream_with_retry(
                                messages=messages,
                                call_args=call_args,
                                cancellation_token=cancellation_token,
                            )
                        )
                        async for event in self._yield_stream_events(
                            stream_result=stream_result,
                            trace_events=trace_events,
                            span_generation=span_generation,
                            retry_metrics=retry_metrics,
                        ):
                            if event.kind == ModelStreamEventKind.ERROR:
                                emitted_error = True

                            yield event
                except Exception as error:
                    if not emitted_error:
                        error_event = ModelStreamEvent(
                            kind=ModelStreamEventKind.ERROR,
                            error=error,
                        )
                        self._append_trace_event(trace_events, error_event)
                        yield error_event

                    raise
                finally:
                    if self._tracing.include_data() and trace_events:
                        span_generation.span_data.events = trace_events

        return _stream()

    def get_model(self) -> str:
        """Get the model name."""
        return self._model

    def get_is_enforce_structured_output(self) -> bool:
        """Get the enforce_structured_output flag."""
        return self._enforce_structured_output

    def _build_call_args(
        self,
        extra_call_args: dict[str, Any] | None,
        schema: type[BaseModel] | OutputSchema[Any] | None,
        tools: Tools | None,
    ) -> dict[str, Any]:
        """Compose the kwargs for the LiteLLM call."""

        call_args: dict[str, Any] = {**self._common_params}

        if extra_call_args:
            # Output-limit aliases describe one setting. A per-call cap must
            # replace constructor defaults even when it uses a different alias.
            output_keys = ("max_tokens", "max_output_tokens", "max_completion_tokens")
            if any(extra_call_args.get(key) is not None for key in output_keys):
                for key in output_keys:
                    call_args.pop(key, None)
            call_args.update(extra_call_args)

        # A model choice must not redirect shared credentials or task content.
        # Keep this boundary even when the caller configured a fixed endpoint.
        if call_args["model"] != self._common_params["model"] and _model_provider(
            call_args
        ) != _model_provider(self._common_params):
            raise ValueError(
                "A model override must use the configured LiteLLM provider. "
                "Configure a separate client to use another provider."
            )

        # If max_retries is greater than 0, set it to 0
        # This is to disable retries for the LiteLLM call and
        # instead use the retry_on_errors decorator to handle retries.
        if "max_retries" in call_args and call_args["max_retries"] > 0:
            call_args["max_retries"] = 0
            call_args["num_retries"] = 0

        response_format = self._schema_response_format(schema)
        if response_format is not None:
            self._validate_response_format(response_format)
            call_args["response_format"] = response_format

        if tools is not None:
            call_args.update(tools.as_args())

        call_args["drop_params"] = True
        return call_args

    def _extract_assistant_message(self, result: ModelResponse) -> MessageDict | None:
        """Return the assistant message payload from the LLM response."""

        if not result.choices:
            return None

        choice0 = result.choices[0]
        message = getattr(choice0, "message", None)
        if not message:
            return None

        msg_dict: dict[str, Any] = message.model_dump(mode="json")
        return msg_dict

    def _extract_tool_calls(self, result: ModelResponse) -> list[ToolCall]:
        """Extract tool call objects from an LLM response choice."""

        if not result.choices:
            return []

        choice0 = result.choices[0]
        message = getattr(choice0, "message", None)
        if not message or not getattr(message, "tool_calls", None):
            return []

        # Adapt LiteLLM tool calls to our ToolCall type
        return [
            ToolCall.model_validate(tc.model_dump(mode="json"))
            for tc in message.tool_calls
        ]

    def _schema_response_format(
        self,
        schema: type[BaseModel] | OutputSchema[Any] | None,
    ) -> ResponseFormat | None:
        """Prepare the response format payload when JSON schema enforcement is on."""

        if schema is None or not self.get_is_enforce_structured_output():
            return None

        output_schema = resolve_output_schema(schema)

        if output_schema is None:
            return None
        return output_schema.response_format()

    async def _yield_stream_events(
        self,
        *,
        stream_result: ModelResponse | CustomStreamWrapper,
        trace_events: list[dict[str, Any]],
        span_generation: Span[Any],
        retry_metrics: RetryMetrics | None,
    ) -> AsyncIterator[ModelStreamEvent]:
        """Yield normalized events for one LiteLLM streaming request."""
        if isinstance(stream_result, ModelResponse):
            self._normalize_usage_cost(stream_result)
            completed_event = ModelStreamEvent(
                kind=ModelStreamEventKind.COMPLETED,
                raw=stream_result,
                provider_event_type="chat.completion",
                response=self._to_model_response(stream_result),
            )
            self._append_trace_event(trace_events, completed_event)
            self._record_tracing_output(span_generation, stream_result)
            self._record_usage(span_generation, stream_result, retry_metrics)
            if self._rate_limiter is not None and hasattr(
                self._rate_limiter, "record_usage"
            ):
                usage = getattr(stream_result, "usage", None)
                if usage is not None:
                    self._rate_limiter.record_usage(usage.total_tokens)
            yield completed_event
            return

        collected_chunks: list[ModelResponse] = []
        try:
            async for raw_chunk in stream_result:
                collected_chunks.append(cast(ModelResponse, raw_chunk))
                events = self._stream_events_from_chunk(cast(ModelResponse, raw_chunk))
                for event in events:
                    self._append_trace_event(trace_events, event)
                    yield event
        finally:
            await stream_result.aclose()

        if not collected_chunks:
            raise RuntimeError("LiteLLM stream ended without yielding any chunks.")

        # LiteLLM publishes chunk streams and provides the canonical builder for
        # reconstructing the final assistant message and tool calls from them.
        final_response = cast(
            ModelResponse | None,
            cast(Any, litellm).stream_chunk_builder(chunks=collected_chunks),
        )
        if final_response is None:
            raise RuntimeError("LiteLLM stream did not assemble into a final response.")

        last_hidden_params = getattr(collected_chunks[-1], "_hidden_params", None)
        if last_hidden_params is not None:
            cast(Any, final_response)._hidden_params = last_hidden_params

        self._normalize_usage_cost(final_response)
        model_response = self._to_model_response(final_response)
        completed_event = ModelStreamEvent(
            kind=ModelStreamEventKind.COMPLETED,
            raw=final_response,
            provider_event_type="chat.completion",
            response=model_response,
        )
        self._append_trace_event(trace_events, completed_event)
        self._record_tracing_output(span_generation, final_response)
        self._record_usage(span_generation, final_response, retry_metrics)

        if self._rate_limiter is not None and hasattr(
            self._rate_limiter, "record_usage"
        ):
            usage = getattr(final_response, "usage", None)
            if usage is not None:
                self._rate_limiter.record_usage(usage.total_tokens)

        yield completed_event

    def _stream_events_from_chunk(
        self,
        raw_chunk: ModelResponse,
    ) -> list[ModelStreamEvent]:
        """Convert one LiteLLM chunk into normalized stream events."""
        provider_event_type = cast(
            str,
            getattr(raw_chunk, "object", "chat.completion.chunk"),
        )

        if not getattr(raw_chunk, "choices", None):
            return [
                ModelStreamEvent(
                    kind=ModelStreamEventKind.PROVIDER,
                    raw=raw_chunk,
                    provider_event_type=provider_event_type,
                )
            ]

        choice0 = raw_chunk.choices[0]
        delta = getattr(choice0, "delta", None)
        if delta is None:
            return [
                ModelStreamEvent(
                    kind=ModelStreamEventKind.PROVIDER,
                    raw=raw_chunk,
                    provider_event_type=provider_event_type,
                )
            ]

        events: list[ModelStreamEvent] = []

        text = cast(str | None, getattr(delta, "content", None))
        if text:
            events.append(
                ModelStreamEvent(
                    kind=ModelStreamEventKind.TEXT_DELTA,
                    raw=raw_chunk,
                    provider_event_type=provider_event_type,
                    text=text,
                )
            )

        tool_calls = getattr(delta, "tool_calls", None)
        if tool_calls:
            for tool_call in cast(list[object], tool_calls):
                function_payload = getattr(tool_call, "function", None)
                arguments_delta = cast(
                    str | None,
                    getattr(function_payload, "arguments", None),
                )
                if not arguments_delta:
                    continue
                events.append(
                    ModelStreamEvent(
                        kind=ModelStreamEventKind.TOOL_CALL_ARGUMENTS_DELTA,
                        raw=raw_chunk,
                        provider_event_type=provider_event_type,
                        tool_call_id=cast(str | None, getattr(tool_call, "id", None)),
                        tool_call_index=cast(
                            int | None,
                            getattr(tool_call, "index", None),
                        ),
                        arguments_delta=arguments_delta,
                    )
                )

        reasoning_content = cast(str | None, getattr(delta, "reasoning_content", None))
        if reasoning_content:
            events.append(
                ModelStreamEvent(
                    kind=ModelStreamEventKind.REASONING,
                    raw=raw_chunk,
                    provider_event_type=provider_event_type,
                    reasoning=reasoning_content,
                )
            )

        thinking_blocks = getattr(delta, "thinking_blocks", None)
        if thinking_blocks:
            events.append(
                ModelStreamEvent(
                    kind=ModelStreamEventKind.REASONING,
                    raw=raw_chunk,
                    provider_event_type=provider_event_type,
                    reasoning=thinking_blocks,
                )
            )

        if events:
            return events

        return [
            ModelStreamEvent(
                kind=ModelStreamEventKind.PROVIDER,
                raw=raw_chunk,
                provider_event_type=provider_event_type,
            )
        ]

    async def _execute_with_retry(
        self,
        *,
        messages: list[MessageDict],
        call_args: dict[str, Any],
        cancellation_token: CancellationToken | None,
    ) -> tuple[TResponseType, RetryMetrics]:
        """Invoke LiteLLM with retry and optional cancellation support.

        Returns:
            A tuple of (response, retry_metrics).
        """

        @retry_on_errors(
            max_retries=self._max_retries, is_retryable=_is_litellm_retryable
        )
        async def _llm_call() -> TResponseType:
            # Use context manager to acquire and automatically release rate limiter
            if self._rate_limiter is not None:
                async with self._rate_limiter:
                    result = await _litellm_acompletion(
                        messages=provider_messages(messages),
                        **call_args,
                    )
                    # Record token usage for TPM limiters
                    if hasattr(self._rate_limiter, "record_usage"):
                        usage = getattr(result, "usage", None)
                        if usage:
                            self._rate_limiter.record_usage(usage.total_tokens)
                    return result

            return await _litellm_acompletion(
                messages=provider_messages(messages),
                **call_args,
            )

        if cancellation_token is None:
            retry_result = await _llm_call()
            return retry_result.result, retry_result.metrics

        future = asyncio.ensure_future(_llm_call())
        cancellation_token.link_future(future)
        retry_result = await future
        return retry_result.result, retry_result.metrics

    async def _execute_stream_with_retry(
        self,
        *,
        messages: list[MessageDict],
        call_args: dict[str, Any],
        cancellation_token: CancellationToken | None,
    ) -> tuple[ModelResponse | CustomStreamWrapper, RetryMetrics]:
        """Invoke LiteLLM streaming with retry on setup errors only."""

        @retry_on_errors(
            max_retries=self._max_retries, is_retryable=_is_litellm_retryable
        )
        async def _llm_call() -> ModelResponse | CustomStreamWrapper:
            return await _litellm_astream_completion(
                messages=provider_messages(messages),
                **call_args,
            )

        if cancellation_token is None:
            retry_result = await _llm_call()
            return retry_result.result, retry_result.metrics

        future = asyncio.ensure_future(_llm_call())
        cancellation_token.link_future(future)
        retry_result = await future
        return retry_result.result, retry_result.metrics

    @staticmethod
    def _normalize_usage_cost(resp: ModelResponse) -> None:
        """Normalize ``Usage.cost`` from dict to float.

        Some providers (e.g. Perplexity) populate ``Usage.cost`` with a dict
        instead of a float.  Normalising before Pydantic serialization prevents
        ``PydanticSerializationUnexpectedValue`` warnings during ``model_dump()``.
        """
        usage = getattr(resp, "usage", None)
        if usage is not None:
            cost = getattr(usage, "cost", None)
            if isinstance(cost, dict):
                cost_dict = cast(dict[str, Any], cost)
                total_cost = cost_dict.get("total_cost")
                usage.cost = (
                    total_cost if isinstance(total_cost, (int, float)) else None
                )

    def _record_tracing_output(
        self,
        span_generation: Span[Any],
        result: ModelResponse,
    ) -> None:
        """Persist the model output in tracing when enabled."""

        if not self._tracing.include_data():
            return

        output_data = [cast(dict[str, Any], cast(Any, result).model_dump(mode="json"))]
        span_generation.span_data.output = output_data

    def _append_trace_event(
        self,
        trace_events: list[dict[str, Any]],
        event: ModelStreamEvent,
    ) -> None:
        """Persist one serialized stream event when tracing includes payload data."""
        if not self._tracing.include_data():
            return
        trace_events.append(event.to_trace_dict())

    def _record_usage(
        self,
        span_generation: Span[Any],
        result: ModelResponse,
        retry_metrics: RetryMetrics | None = None,
    ) -> None:
        """Record token usage, cost, and retry information when available.

        Accumulates into ``span_generation.span_data.usage`` so a generation
        span shared across multiple model calls in one run captures every
        call's tokens/cost rather than only the last call.
        """
        existing_usage = getattr(span_generation.span_data, "usage", None)
        if not isinstance(existing_usage, dict):
            usage_dict: dict[str, Any] = {}
            span_generation.span_data.usage = usage_dict
        else:
            usage_dict = cast(dict[str, Any], existing_usage)

        usage = getattr(result, "usage", None)
        if usage is not None:
            usage_dict["input_tokens"] = (
                usage_dict.get("input_tokens", 0) + usage.prompt_tokens
            )
            usage_dict["output_tokens"] = (
                usage_dict.get("output_tokens", 0) + usage.completion_tokens
            )
            usage_dict["total_tokens"] = (
                usage_dict.get("total_tokens", 0) + usage.total_tokens
            )

        # Add retry metrics
        if retry_metrics is not None:
            usage_dict["attempts"] = (
                usage_dict.get("attempts", 0) + retry_metrics.attempts
            )
            usage_dict["retry_wait"] = (
                usage_dict.get("retry_wait", 0) + retry_metrics.retry_wait
            )
            usage_dict["backend_latency"] = (
                usage_dict.get("backend_latency", 0) + retry_metrics.backend_latency
            )

        if not hasattr(result, "_hidden_params"):
            return

        hidden_params = getattr(result, "_hidden_params", {})
        response_cost = (
            cast(dict[str, Any], hidden_params).get("response_cost")
            if isinstance(hidden_params, dict)
            else None
        )

        call_cost: float | None = None
        if isinstance(response_cost, dict):
            response_cost_dict = cast(dict[str, Any], response_cost)
            total_cost = response_cost_dict.get("total_cost")
            if isinstance(total_cost, (int, float)):
                call_cost = float(total_cost)
        elif isinstance(response_cost, (int, float)):
            call_cost = float(response_cost)
        else:
            usage_cost = getattr(usage, "cost", None) if usage is not None else None
            if isinstance(usage_cost, (int, float)):
                call_cost = float(usage_cost)

        if call_cost is not None:
            usage_dict["total_cost"] = usage_dict.get("total_cost", 0.0) + call_cost

    def _to_model_response(self, resp: ModelResponse) -> TResponseType:
        """Adapt LiteLLM response to our ModelResponse (OpenAI ChatCompletion).

        This ensures strict type conformance and catches any schema mismatches.
        """
        data = cast(dict[str, Any], cast(Any, resp).model_dump(mode="json"))

        # Some OpenRouter upstream providers return non-OpenAI service_tier strings
        # (for example "asap") that fail ChatCompletion's strict Literal validation.
        service_tier = data.get("service_tier")
        if service_tier is not None and service_tier not in {
            "auto",
            "default",
            "flex",
            "scale",
            "priority",
            "fast",
        }:
            data["service_tier"] = None

        return ModelResponse.model_validate(data)

    def _validate_response_format(self, response_format: ResponseFormat | None) -> None:
        """Validate the response format."""

        if response_format is None:
            raise TypeError(
                "response_format must be a dict or a Pydantic model when enforce_structured_output is True."
            )

        if not isinstance(response_format, dict):
            return

        # If the response format is a dict, validate its structure
        required_keys = {"type", "json_schema"}
        if not required_keys.issubset(response_format.keys()):
            raise ValueError(f"response_format must contain the keys: {required_keys}.")
        if response_format["type"] != "json_schema":
            raise ValueError(
                "The 'type' key in response_format must have the value 'json_schema'."
            )

        json_schema = response_format.get("json_schema")
        if not isinstance(json_schema, dict):
            raise TypeError("The 'json_schema' key in response_format must be a dict.")
        json_schema_dict = cast(dict[str, Any], json_schema)
        schema_keys = {"schema", "name", "strict"}
        if not schema_keys.issubset(json_schema_dict.keys()):
            raise ValueError(
                f"The 'json_schema' dict must contain the keys: {schema_keys}."
            )

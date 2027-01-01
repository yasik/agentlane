"""Native tool primitive shared by clients and the harness."""

import asyncio
import functools
import inspect
import json
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import asdict, dataclass, field, is_dataclass, replace
from typing import (
    Annotated,
    Any,
    Protocol,
    Self,
    cast,
    get_args,
    get_origin,
    get_type_hints,
    overload,
    runtime_checkable,
)

from pydantic import BaseModel, Field, ValidationError, create_model

from ..runtime import CancellationToken
from ._exceptions import ModelBehaviorError
from ._strict_schema import ensure_strict_json_schema

_FRAMEWORK_TOOL_PARAMETERS = frozenset(("cancellation_token", "context"))
"""Parameter names injected by the framework and excluded from tool schemas."""


def _empty_execution_metadata() -> dict[str, object]:
    """Return a typed empty metadata mapping for tool execution context."""
    return {}


@runtime_checkable
class RunStateView(Protocol):
    """Read-only view of the live run a tool is executing inside.

    Tools receive this through `ToolExecutionContext.run_state` so a handler
    can observe the run without an app-built side channel: which skills are
    active and what shim-owned state has accumulated. Read the view only:
    tools that need to persist state should do so through their own shim, not
    by mutating the run. To key a per-run store, use
    `ToolExecutionContext.run_id`.

    The harness `RunState` implements this protocol, so the view is the state
    of the run and not a copy. Only this type protects the state: no check at
    run time stops a write. This protocol lives in `models` so the tool
    primitive can carry it without depending on the harness package.
    """

    @property
    def shim_state(self) -> Mapping[str, object]:
        """Return the persisted shim-owned state for this run. Do not change it."""
        ...

    @property
    def active_skill_names(self) -> tuple[str, ...]:
        """Return the names of skills currently active for this run.

        Empty when no skills shim is installed or no skill is active. The
        skills shim populates the underlying state; this accessor exposes it
        without the tool reaching for a private state key.
        """
        ...


@dataclass(frozen=True, slots=True)
class ToolExecutionContext:
    """Framework correlation context for one tool execution.

    Carries correlation identity plus an optional view of the live run
    (`run_state`). `run_id` is the harness-stamped run identity: the task id of
    the agent that runs the tool, as a string. Use it to key a per-run store.
    """

    run_id: str | None = None
    """Stable run identity: the task id of the running agent, as a string."""

    agent_name: str | None = None
    """Name of the agent that issued this tool call."""

    tool_call_id: str | None = None
    """Identifier of the originating model tool call."""

    metadata: Mapping[str, object] = field(default_factory=_empty_execution_metadata)
    """Host-application correlation data; never framework-populated."""

    run_state: RunStateView | None = None
    """View of the live run, or `None` outside a runner loop. Do not change it."""

    def for_call(self, call_id: str) -> Self:
        """Return this context with the identifier of one tool call."""
        return replace(self, tool_call_id=call_id)


type ToolHandler[ArgsT: BaseModel, ResultT] = Callable[
    [ArgsT, CancellationToken, ToolExecutionContext],
    ResultT | Awaitable[ResultT],
]
"""Callable used to execute one tool invocation with framework context."""

type ToolFormatter[ResultT] = Callable[[ResultT], str]
"""Callable used to render a tool result back into the conversation."""

type ToolFunction = Callable[..., Any | Awaitable[Any]]
"""Developer-facing callable used to define a tool ergonomically."""


class ToolSpec[ArgsT: BaseModel]:
    """Declarative tool schema shared by model clients and the harness."""

    def __init__(
        self,
        *,
        name: str,
        description: str,
        args_model: type[ArgsT],
        parameters_schema: dict[str, Any] | None = None,
        strict: bool | None = None,
    ) -> None:
        """Initialize one model-visible tool schema.

        Args:
            name: Stable tool name exposed to the model.
            description: Human-readable tool description for the model.
            args_model: Pydantic arguments model used for validation.
            parameters_schema: Optional explicit parameters schema override.
            strict: Provider schema enforcement. None preserves adapter defaults.
                False keeps inferred optional fields and open objects unchanged.
        """
        self._name = name
        self._description = description
        self._args_model = args_model
        self._strict = strict
        if parameters_schema is not None:
            self._parameters_schema = parameters_schema
        elif strict is False:
            self._parameters_schema = args_model.model_json_schema()
        else:
            self._parameters_schema = ensure_strict_json_schema(
                args_model.model_json_schema()
            )

    @property
    def name(self) -> str:
        """Return the stable tool name exposed to the model."""
        return self._name

    @property
    def description(self) -> str:
        """Return the human-readable tool description for the model."""
        return self._description

    @property
    def strict(self) -> bool | None:
        """Return the provider schema enforcement setting."""
        return self._strict

    @property
    def schema(self) -> dict[str, Any]:
        """Return the model-facing function schema."""
        schema: dict[str, Any] = {
            "name": self._name,
            "description": self._description,
            "parameters": self._parameters_schema,
        }
        if self._strict is not None:
            schema["strict"] = self._strict
        return schema

    def args_type(self) -> type[ArgsT]:
        """Return the pydantic arguments model type for the tool."""
        return self._args_model

    def parse_arguments(self, arguments: str | None) -> ArgsT:
        """Validate the JSON arguments of one tool call.

        Args:
            arguments: Arguments as the model wrote them. An empty value means no
                arguments.

        Raises:
            ModelBehaviorError: If the tool cannot accept the arguments. The message
                is for the model, so that it can correct the call.
        """
        try:
            values = json.loads(arguments or "{}")
        except json.JSONDecodeError as exc:
            raise ModelBehaviorError(
                f"Invalid arguments for {self._name}. "
                f"Please call {self._name} with the required parameters."
            ) from exc

        try:
            return self.args_type().model_validate(values)
        except ValidationError as exc:
            raise ModelBehaviorError(
                f"Invalid arguments for {self._name}: {exc}. "
                f"Please retry with valid parameters."
            ) from exc


class Tool[ArgsT: BaseModel, ResultT](ToolSpec[ArgsT]):
    """Framework-native executable tool primitive."""

    def __init__(
        self,
        *,
        name: str,
        description: str,
        args_model: type[ArgsT],
        handler: ToolHandler[ArgsT, ResultT],
        formatter: ToolFormatter[ResultT] | None = None,
        parameters_schema: dict[str, Any] | None = None,
        strict: bool | None = None,
        retry_on_timeout: bool = True,
    ) -> None:
        """Initialize one callable tool definition.

        `retry_on_timeout` applies to async handlers only. It is always False
        for a sync handler, which runs in a worker thread.
        """
        super().__init__(
            name=name,
            description=description,
            args_model=args_model,
            parameters_schema=parameters_schema,
            strict=strict,
        )
        self._handler = handler
        self._formatter = formatter
        # A timeout cannot stop a worker thread. A retry of a sync handler could
        # overlap the first attempt and duplicate its side effects.
        self._retry_on_timeout = retry_on_timeout and _is_async_callable(handler)

    @staticmethod
    def from_function(
        func: ToolFunction,
        *,
        name: str | None = None,
        description: str | None = None,
        formatter: ToolFormatter[Any] | None = None,
        parameters_schema: dict[str, Any] | None = None,
        strict: bool | None = None,
        retry_on_timeout: bool = True,
    ) -> "Tool[BaseModel, Any]":
        """Create a tool directly from a normal typed Python callable.

        An async function runs on the event loop. A sync function runs in a
        worker thread, so it must be thread-safe.

        The function signature becomes the tool schema. Visible parameters must
        be type annotated. Parameters named `cancellation_token` and `context`
        are treated as framework-injected and are excluded from the tool
        schema. Parameter descriptions may be supplied with `Annotated[...,
        "description"]`.

        Args:
            func: Sync or async Python callable to expose as a tool.
            name: Optional tool name override. Defaults to the function name.
            description: Optional tool description override. Defaults to the
                first paragraph of the function docstring when present.
            formatter: Optional formatter for converting return values to text.
            parameters_schema: Optional explicit parameters schema override.
            strict: Provider schema enforcement; None preserves adapter defaults.
            retry_on_timeout: Allow the executor to retry an outer tool timeout.
                Set False when a repeat can duplicate a remote side effect.
                Always False for a sync function.
        """
        tool_name = name or _callable_name(func)
        tool_description = description or _callable_description(func, tool_name)
        signature = _typed_signature(func)
        args_model = _args_model_from_signature(tool_name, signature)
        parameter_names = tuple(
            parameter.name
            for parameter in signature.parameters.values()
            if parameter.name not in _FRAMEWORK_TOOL_PARAMETERS
        )
        has_cancellation_support = "cancellation_token" in signature.parameters
        has_context_support = "context" in signature.parameters

        async def inferred_handler(
            args: BaseModel,
            cancellation_token: CancellationToken,
            context: ToolExecutionContext,
        ) -> Any:
            kwargs = {name: getattr(args, name) for name in parameter_names}
            if has_cancellation_support:
                kwargs["cancellation_token"] = cancellation_token
            if has_context_support:
                kwargs["context"] = context

            return await _call_off_loop_if_sync(func, **kwargs)

        return Tool(
            name=tool_name,
            description=tool_description,
            args_model=args_model,
            handler=inferred_handler,
            formatter=formatter,
            parameters_schema=parameters_schema,
            strict=strict,
            # The inferred handler is async, so apply the sync rule to `func`.
            retry_on_timeout=retry_on_timeout and _is_async_callable(func),
        )

    @property
    def handler(self) -> ToolHandler[ArgsT, ResultT]:
        """Return the callable that executes this tool.

        Exposed so wrappers can compose the existing handler (for example to
        intercept arguments before execution) without reaching into private
        attributes. Use `with_handler` for the common wrapping case.
        """
        return self._handler

    @property
    def formatter(self) -> ToolFormatter[ResultT] | None:
        """Return the result formatter, or `None` when the default is used."""
        return self._formatter

    @property
    def retry_on_timeout(self) -> bool:
        """Return whether timeout retries are permitted for this tool."""
        return self._retry_on_timeout

    def _construction_kwargs(self) -> dict[str, Any]:
        """Return the full keyword set needed to rebuild this exact tool.

        Every `Tool.__init__` keyword maps to a resolved current value here,
        including the already-resolved `parameters_schema`. `replace` and
        `with_handler` rebuild through this single mapping so adding a new
        `Tool` field cannot be silently dropped by a copy: the
        `test_tool_replace` drift guard asserts these keys stay aligned with
        the constructor signature.
        """
        return {
            "name": self._name,
            "description": self._description,
            "args_model": self._args_model,
            "handler": self._handler,
            "formatter": self._formatter,
            # Forward the resolved schema, not None, so an explicit
            # parameters_schema override survives the copy unchanged.
            "parameters_schema": self._parameters_schema,
            "strict": self._strict,
            "retry_on_timeout": self._retry_on_timeout,
        }

    def replace(self, **overrides: Any) -> "Tool[Any, Any]":
        """Return a copy of this tool with selected fields overridden.

        All fields not named in `overrides` are preserved by construction
        from the live tool, so a future `Tool` field cannot be silently lost
        by callers that only meant to change one thing. This mirrors
        `dataclasses.replace` for the non-dataclass `Tool` primitive.

        Args:
            **overrides: Any subset of `Tool` constructor keyword arguments
                (`name`, `description`, `args_model`, `handler`,
                `formatter`, `parameters_schema`, `strict`,
                `retry_on_timeout`).

        Returns:
            A new `Tool` carrying the merged fields.

        Raises:
            TypeError: If an override names a non-constructor field.
        """
        kwargs = self._construction_kwargs()
        unknown = set(overrides) - set(kwargs)
        if unknown:
            raise TypeError(
                f"Tool.replace received unknown field(s): {', '.join(sorted(unknown))}."
            )
        kwargs.update(overrides)
        return Tool(**kwargs)

    def with_handler[NewResultT](
        self,
        wrapper: Callable[
            [ToolHandler[ArgsT, ResultT]], ToolHandler[ArgsT, NewResultT]
        ],
    ) -> "Tool[ArgsT, NewResultT]":
        """Return a copy whose handler is built from the current handler.

        The `wrapper` receives this tool's existing handler and returns a new
        handler, which is the standard shape for argument interception, result
        post-processing, sandboxing, or redaction. Every other field is
        preserved by construction.

        Args:
            wrapper: Callable that takes the original handler and returns the
                replacement handler.

        Returns:
            A new `Tool` whose handler is `wrapper(self.handler)` and whose
            remaining fields are copied unchanged.
        """
        wrapped = wrapper(self._handler)
        return cast("Tool[ArgsT, NewResultT]", self.replace(handler=wrapped))

    async def run(
        self,
        args: ArgsT,
        cancellation_token: CancellationToken,
        context: ToolExecutionContext | None = None,
    ) -> ResultT:
        """Execute the tool handler, using a worker thread for a sync handler.

        Args:
            args: Validated tool arguments.
            cancellation_token: Cooperative cancellation token.
            context: Optional framework correlation context for this tool call.

        Returns:
            ResultT: Tool execution result.
        """
        return await _call_off_loop_if_sync(
            self._handler,
            args,
            cancellation_token,
            context or ToolExecutionContext(),
        )

    def return_value_as_string(self, value: ResultT) -> str:
        """Render a tool result into the string returned to the model."""
        if self._formatter is not None:
            return self._formatter(value)
        return _default_tool_formatter(value)


type ToolDecorator = Callable[[ToolFunction], Tool[BaseModel, Any]]
"""Decorator that turns one typed Python callable into a native Tool."""


@overload
def as_tool(
    func: ToolFunction,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    formatter: ToolFormatter[Any] | None = None,
    parameters_schema: dict[str, Any] | None = None,
    strict: bool | None = None,
    retry_on_timeout: bool = True,
) -> Tool[BaseModel, Any]: ...


@overload
def as_tool(
    func: None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    formatter: ToolFormatter[Any] | None = None,
    parameters_schema: dict[str, Any] | None = None,
    strict: bool | None = None,
    retry_on_timeout: bool = True,
) -> ToolDecorator: ...


def as_tool(
    func: ToolFunction | None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    formatter: ToolFormatter[Any] | None = None,
    parameters_schema: dict[str, Any] | None = None,
    strict: bool | None = None,
    retry_on_timeout: bool = True,
) -> Tool[BaseModel, Any] | ToolDecorator:
    """Decorate one typed callable and return a native `Tool`.

    This is a thin wrapper around `Tool.from_function(...)`. Use it when the
    function is meant to exist only as a tool definition and you want that
    intent to be visible at the function declaration site.
    """
    if func is not None:
        return Tool.from_function(
            func,
            name=name,
            description=description,
            formatter=formatter,
            parameters_schema=parameters_schema,
            strict=strict,
            retry_on_timeout=retry_on_timeout,
        )

    def decorator(decorated: ToolFunction) -> Tool[BaseModel, Any]:
        return Tool.from_function(
            decorated,
            name=name,
            description=description,
            formatter=formatter,
            parameters_schema=parameters_schema,
            strict=strict,
            retry_on_timeout=retry_on_timeout,
        )

    return decorator


def _is_async_callable(func: Callable[..., Any]) -> bool:
    """Return whether calling `func` creates a coroutine without running it."""
    return inspect.iscoroutinefunction(func) or inspect.iscoroutinefunction(
        cast(Any, func).__call__
    )


async def _call_off_loop_if_sync[**ParamsT, ResultT](
    func: Callable[ParamsT, ResultT | Awaitable[ResultT]],
    *args: ParamsT.args,
    **kwargs: ParamsT.kwargs,
) -> ResultT:
    """Call `func` without blocking the event loop when it is a sync callable."""
    if _is_async_callable(func):
        result = func(*args, **kwargs)
    else:
        result = await asyncio.to_thread(func, *args, **kwargs)

    # A sync wrapper can also return a coroutine. Await it on the event loop.
    if inspect.isawaitable(result):
        return await result

    return result


def _default_tool_formatter(value: object) -> str:
    """Render common Python values into stable tool-output strings."""
    if isinstance(value, str):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump_json()
    if is_dataclass(value) and not isinstance(value, type):
        return json.dumps(asdict(value))
    try:
        return json.dumps(value)
    except TypeError:
        return str(value)


def _typed_signature(func: ToolFunction) -> inspect.Signature:
    """Return the callable signature with resolved type hints."""
    signature = inspect.signature(func)
    target = func.func if isinstance(func, functools.partial) else func
    globalns = getattr(target, "__globals__", {})
    type_hints = get_type_hints(target, globalns, include_extras=True)

    typed_parameters = [
        parameter.replace(
            annotation=type_hints.get(parameter.name, inspect.Signature.empty)
        )
        for parameter in signature.parameters.values()
    ]
    return signature.replace(parameters=typed_parameters)


def _callable_name(func: ToolFunction) -> str:
    """Return the default tool name for one callable."""
    target = func.func if isinstance(func, functools.partial) else func
    return getattr(target, "__name__", type(target).__name__)


def _callable_description(
    func: ToolFunction,
    tool_name: str,
) -> str:
    """Return the default tool description for one callable."""
    target = func.func if isinstance(func, functools.partial) else func
    docstring = inspect.getdoc(target)
    if docstring:
        return docstring.split("\n\n", maxsplit=1)[0].replace("\n", " ").strip()
    return f"Execute `{tool_name}`."


def _args_model_from_signature(
    tool_name: str,
    signature: inspect.Signature,
) -> type[BaseModel]:
    """Build a strict Pydantic args model from one callable signature."""
    field_definitions: dict[str, Any] = {}
    missing_annotations: list[str] = []

    for parameter in signature.parameters.values():
        if parameter.name in _FRAMEWORK_TOOL_PARAMETERS:
            continue

        if parameter.kind not in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            raise TypeError(
                "Tool.from_function does not support variadic parameters (`*args` or `**kwargs`)."
            )

        if parameter.annotation is inspect.Signature.empty:
            missing_annotations.append(parameter.name)
            continue

        field_definitions[parameter.name] = _field_definition(parameter)

    if missing_annotations:
        raise TypeError(
            "Tool.from_function requires type annotations for all exposed "
            f"parameters. Missing: {', '.join(missing_annotations)}."
        )

    model_name = _args_model_name(tool_name)
    return create_model(model_name, **field_definitions)


def _field_definition(parameter: inspect.Parameter) -> tuple[object, object]:
    """Build one Pydantic field definition from a function parameter."""
    description = _annotation_description(parameter.annotation)
    default_value: object
    if parameter.default is inspect.Signature.empty:
        default_value = ...
    else:
        default_value = parameter.default

    if description is None:
        return (parameter.annotation, default_value)

    return (parameter.annotation, Field(default_value, description=description))


def _annotation_description(annotation: object) -> str | None:
    """Extract a parameter description from `Annotated[..., '...']` metadata."""
    if get_origin(annotation) is not Annotated:
        return None

    for metadata in get_args(annotation)[1:]:
        if isinstance(metadata, str):
            return metadata
    return None


def _args_model_name(tool_name: str) -> str:
    """Return a stable generated args-model name from a tool name."""
    words = [word for word in re.split(r"[^0-9A-Za-z]+", tool_name) if word]
    if not words:
        return "ToolArgs"
    return "".join(word[:1].upper() + word[1:] for word in words) + "Args"

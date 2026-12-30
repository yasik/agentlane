import asyncio
from collections.abc import Mapping
from typing import Any

import pytest
from pydantic import BaseModel

from agentlane.harness import Agent, AgentDescriptor, Runner, RunState, ShimState
from agentlane.harness._run import RunHistoryItem
from agentlane.harness._tooling import merge_tools
from agentlane.harness.agents import DefaultAgent
from agentlane.harness.shims import (
    BoundShim,
    DelegatingShim,
    ExcludeToolsShim,
    LimitToolsShim,
    PreparedTurn,
    Shim,
    ShimBindingContext,
    ToolSourceBinding,
)
from agentlane.harness.shims._manager import BoundShimManager
from agentlane.messaging import AgentId
from agentlane.models import (
    MessageDict,
    Model,
    ModelResponse,
    Tool,
    ToolCall,
    ToolExecutionContext,
    Tools,
)
from agentlane.models.run import DefaultRunContext, RunContext
from agentlane.runtime import CancellationToken, SingleThreadedRuntimeEngine
from agentlane.tracing import Span

from .tools_test_utils import named_tool


def make_assistant_response(
    content: str | None,
    *,
    tool_calls: list[ToolCall] | None = None,
) -> ModelResponse:
    """Build one canonical assistant response for shim tests."""
    return ModelResponse.model_validate(
        {
            "id": "chatcmpl_shims",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-test",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": content,
                        "tool_calls": tool_calls,
                    },
                }
            ],
        }
    )


def _make_tool_call(
    *,
    tool_id: str,
    arguments: str,
    name: str,
) -> ToolCall:
    """Build one canonical tool call payload."""
    return ToolCall.model_validate(
        {
            "id": tool_id,
            "type": "function",
            "function": {
                "name": name,
                "arguments": arguments,
            },
        }
    )


class _SequenceModel(Model[ModelResponse]):
    def __init__(self, outcomes: list[ModelResponse]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[list[MessageDict]] = []
        self.call_options: list[dict[str, object]] = []

    async def get_response(
        self,
        messages: list[MessageDict],
        extra_call_args: dict[str, object] | None = None,
        schema: object | None = None,
        tools: object | None = None,
        cancellation_token: CancellationToken | None = None,
        parent_span: Span[Any] | None = None,
        **kwargs: object,
    ) -> ModelResponse:
        del cancellation_token
        self.calls.append([dict(message) for message in messages])
        self.call_options.append(
            {
                "extra_call_args": extra_call_args,
                "schema": schema,
                "tools": tools,
                "kwargs": dict(kwargs),
            }
        )
        if not self._outcomes:
            raise AssertionError("Expected one queued model response.")
        return self._outcomes.pop(0)


def _append_instruction(
    current: object,
    extra: str,
) -> str:
    """Append one line to string instructions."""
    if current is None:
        return extra
    if not isinstance(current, str):
        raise AssertionError("Test shim expects string instructions.")
    return f"{current}\n{extra}"


def _shim_counter_value(shim_state: Mapping[str, object], key: str) -> int:
    """Read one integer counter from shim state for tests."""
    value = shim_state.get(key, 0)
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    raise AssertionError(f"Expected integer shim state for `{key}`.")


class _AppendInstructionShim(Shim):
    def __init__(self, name: str, line: str) -> None:
        self._name = name
        self._line = line

    @property
    def name(self) -> str:
        return self._name

    async def prepare_turn(self, turn: PreparedTurn) -> None:
        turn.append_system_instruction(self._line, separator="\n")


class _RewriteLastUserMessageShim(Shim):
    @property
    def name(self) -> str:
        return "rewrite-last-user"

    async def transform_messages(
        self,
        turn: PreparedTurn,
        messages: list[MessageDict],
    ) -> list[MessageDict] | None:
        del turn
        rewritten = [dict(message) for message in messages]
        for message in reversed(rewritten):
            if message.get("role") != "user":
                continue
            content = message.get("content")
            if not isinstance(content, str):
                raise AssertionError("Expected string user content in the test.")
            message["content"] = f"{content} [rewritten]"
            return rewritten
        return rewritten


class _EchoArgs(BaseModel):
    text: str


async def _echo_from_shim(
    args: _EchoArgs,
    cancellation_token: CancellationToken,
    context: ToolExecutionContext,
) -> str:
    del context
    del cancellation_token
    return f"echo:{args.text}"


class _AddEchoToolShim(Shim):
    def __init__(self) -> None:
        self._tool: Tool[_EchoArgs, str] = Tool(
            name="echo_from_shim",
            description="Echo the provided text.",
            args_model=_EchoArgs,
            handler=_echo_from_shim,
        )

    @property
    def name(self) -> str:
        return "add-echo-tool"

    async def prepare_turn(self, turn: PreparedTurn) -> None:
        turn.replace_tools(merge_tools(turn.tools, (self._tool,)))


class _PersistCounterShim(Shim):
    @property
    def name(self) -> str:
        return "persist-counter"

    async def prepare_turn(self, turn: PreparedTurn) -> None:
        count = _shim_counter_value(turn.run_state.shim_state, "persist-counter")
        turn.set_system_instruction(
            _append_instruction("Base", f"persist-counter={count}")
        )

    async def on_model_response(
        self,
        turn: PreparedTurn,
        response: ModelResponse,
    ) -> None:
        del response
        count = _shim_counter_value(turn.run_state.shim_state, "persist-counter")
        turn.run_state.shim_state["persist-counter"] = count + 1


class _PrivateCounterBoundShim(BoundShim):
    def __init__(self) -> None:
        self._count = 0

    async def prepare_turn(self, turn: PreparedTurn) -> None:
        self._count += 1
        turn.set_system_instruction(
            _append_instruction("Base", f"private-count={self._count}")
        )


class _PrivateCounterShim(Shim):
    @property
    def name(self) -> str:
        return "private-counter"

    async def bind(self, context: ShimBindingContext) -> BoundShim:
        _ = context
        return _PrivateCounterBoundShim()


class _FailAfterMutationShim(Shim):
    @property
    def name(self) -> str:
        return "fail-after-mutation"

    async def prepare_turn(self, turn: PreparedTurn) -> None:
        if turn.turn_count >= 1:
            turn.run_state.shim_state["marker"] = "before-failure"
            raise RuntimeError("shim failure")


def test_default_agent_applies_shims_in_descriptor_order() -> None:
    async def scenario() -> None:
        model = _SequenceModel([make_assistant_response("done")])
        agent = DefaultAgent(
            descriptor=AgentDescriptor(
                name="Ordered",
                model=model,
                instructions="Base",
                shims=(
                    _AppendInstructionShim("first", "First line"),
                    _AppendInstructionShim("second", "Second line"),
                ),
            )
        )

        result = await agent.run("hello")

        assert result.final_output == "done"
        assert model.calls[0][0] == {
            "role": "system",
            "content": "Base\nFirst line\nSecond line",
        }

    asyncio.run(scenario())


def test_default_agent_shim_can_transform_messages() -> None:
    async def scenario() -> None:
        model = _SequenceModel([make_assistant_response("done")])
        agent = DefaultAgent(
            descriptor=AgentDescriptor(
                name="Rewrite",
                model=model,
                shims=(_RewriteLastUserMessageShim(),),
            )
        )

        await agent.run("hello")

        assert model.calls[0] == [
            {"role": "user", "content": "hello [rewritten]"},
        ]

    asyncio.run(scenario())


def test_prepared_turn_replace_history_keeps_the_items_in_its_own_list() -> None:
    replacement = {"role": "assistant", "content": "kept"}
    items: list[RunHistoryItem] = [replacement]
    state = RunState(
        instructions=None,
        history=[{"role": "user", "content": "old"}],
        responses=[],
    )
    turn = PreparedTurn(
        run_state=state,
        tools=None,
        model_args=None,
    )

    turn.replace_history(items)
    items.append({"role": "user", "content": "added to the list of the shim"})

    # An item does not change after it enters a conversation, so the turn shares it.
    assert turn.history == [replacement]
    assert turn.history[0] is replacement
    assert state.history == [{"role": "user", "content": "old"}]


def test_default_agent_shim_can_add_tools() -> None:
    async def scenario() -> None:
        model = _SequenceModel(
            [
                make_assistant_response(
                    None,
                    tool_calls=[
                        _make_tool_call(
                            tool_id="call_1",
                            name="echo_from_shim",
                            arguments='{"text":"hello"}',
                        )
                    ],
                ),
                make_assistant_response("tool complete"),
            ]
        )
        agent = DefaultAgent(
            descriptor=AgentDescriptor(
                name="ToolShim",
                model=model,
                shims=(_AddEchoToolShim(),),
            )
        )

        result = await agent.run("run the shim tool")

        assert result.final_output == "tool complete"
        first_tools = model.call_options[0]["tools"]
        if not isinstance(first_tools, Tools):
            raise AssertionError("Expected shim-added tools to be visible.")
        tool_names = [tool.name for tool in first_tools.normalized_tools]
        assert tool_names == ["echo_from_shim"]
        assert model.calls[1][-1] == {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "echo_from_shim",
            "content": "echo:hello",
        }

    asyncio.run(scenario())


def test_default_agent_shim_state_persists_across_runs() -> None:
    async def scenario() -> None:
        model = _SequenceModel(
            [
                make_assistant_response("first"),
                make_assistant_response("second"),
            ]
        )
        agent = DefaultAgent(
            descriptor=AgentDescriptor(
                name="Persist",
                model=model,
                instructions="Base",
                shims=(_PersistCounterShim(),),
            )
        )

        await agent.run("one")
        await agent.run("two")

        assert model.calls[0][0]["content"] == "Base\npersist-counter=0"
        assert model.calls[1][0]["content"] == "Base\npersist-counter=1"
        if agent.run_state is None:
            raise AssertionError("Expected persisted run state.")
        assert isinstance(agent.run_state.shim_state, ShimState)
        assert agent.run_state.shim_state == {"persist-counter": 2}

    asyncio.run(scenario())


def test_default_agent_bound_shims_are_isolated_per_agent_instance() -> None:
    async def scenario() -> None:
        shared_shim = _PrivateCounterShim()
        runtime = SingleThreadedRuntimeEngine()
        model_a = _SequenceModel(
            [
                make_assistant_response("a1"),
                make_assistant_response("a2"),
            ]
        )
        model_b = _SequenceModel([make_assistant_response("b1")])
        agent_a = Agent.bind(
            runtime,
            AgentId.from_values("shim-agent", "a"),
            runner=Runner(),
            descriptor=AgentDescriptor(
                name="AgentA",
                model=model_a,
                instructions="Base",
                shims=(shared_shim,),
            ),
        )
        agent_b = Agent.bind(
            runtime,
            AgentId.from_values("shim-agent", "b"),
            runner=Runner(),
            descriptor=AgentDescriptor(
                name="AgentB",
                model=model_b,
                instructions="Base",
                shims=(shared_shim,),
            ),
        )

        await agent_a.send_message("first", recipient=agent_a.id)
        await agent_b.send_message("first", recipient=agent_b.id)
        await agent_a.send_message("second", recipient=agent_a.id)

        assert model_a.calls[0][0]["content"] == "Base\nprivate-count=1"
        assert model_b.calls[0][0]["content"] == "Base\nprivate-count=1"
        assert model_a.calls[1][0]["content"] == "Base\nprivate-count=2"

    asyncio.run(scenario())


def test_default_agent_failed_shim_work_does_not_commit_state() -> None:
    async def scenario() -> None:
        model = _SequenceModel([make_assistant_response("unused")])
        agent = DefaultAgent(
            descriptor=AgentDescriptor(
                name="Failing",
                model=model,
                shims=(_FailAfterMutationShim(),),
            )
        )

        with_raised = False
        try:
            await agent.run("fail")
        except RuntimeError as exc:
            with_raised = True
            assert str(exc) == "DefaultAgent run failed: shim failure"

        assert with_raised
        assert agent.run_state is None

    asyncio.run(scenario())


@pytest.mark.asyncio
async def test_limit_tools_shim_does_not_reserve_blocked_names_or_leak_inheritance() -> (
    None
):
    seen_inherited: list[frozenset[str]] = []

    class UniqueSource(Shim):
        @property
        def name(self) -> str:
            return "source"

        async def prepare_turn(self, turn: PreparedTurn) -> None:
            turn.add_tools(
                (named_tool("allowed"), named_tool("blocked")),
                require_unique_names=True,
            )

        def inherit_tools(
            self, names: frozenset[str]
        ) -> tuple[ToolSourceBinding, ...] | None:
            seen_inherited.append(names)
            return ()

    class LaterSource(Shim):
        @property
        def name(self) -> str:
            return "later"

        async def prepare_turn(self, turn: PreparedTurn) -> None:
            turn.add_tools((named_tool("blocked"),), require_unique_names=True)

    engine = SingleThreadedRuntimeEngine()
    agent = Agent(
        engine,
        Runner(),
        bind_id=AgentId.from_values("limit-test", "1"),
        descriptor=AgentDescriptor(name="limit-test"),
    )
    limited = LimitToolsShim(UniqueSource(), ("allowed",))
    manager = await BoundShimManager.bind(
        shims=(limited, LaterSource()), context=ShimBindingContext(task=agent)
    )
    state = RunState(instructions="Base", history=[], responses=[])
    turn = PreparedTurn(run_state=state, tools=None, model_args=None)

    await manager.prepare_turn(turn)

    assert turn.tools is not None
    assert {tool.name for tool in turn.tools.normalized_tools} == {"allowed", "blocked"}
    assert limited.inherit_tools(frozenset({"allowed", "blocked"})) == ()
    assert manager.sessions[0].inherit_tools(frozenset({"allowed", "blocked"})) == ()
    assert seen_inherited == [frozenset({"allowed"}), frozenset({"allowed"})]


def test_shims_reject_bare_strings_and_dead_delegating_overrides() -> None:
    class DummyShim(Shim):
        @property
        def name(self) -> str:
            return "dummy"

    with pytest.raises(TypeError, match="not a string"):
        ExcludeToolsShim(names="bash")
    with pytest.raises(TypeError, match="not a string"):
        LimitToolsShim(DummyShim(), "bash")

    with pytest.raises(TypeError, match="without overriding `bind\\(\\)`"):

        class _DeadOverride(DelegatingShim):
            async def prepare_turn(self, turn: PreparedTurn) -> None:
                del turn

        del _DeadOverride


@pytest.mark.asyncio
async def test_bound_shim_manager_tracks_started_sessions_per_run_and_validates_lengths() -> (
    None
):
    ended: list[int] = []

    class TrackingShim(Shim):
        @property
        def name(self) -> str:
            return "track"

        async def on_run_end(
            self, result: Any, transient_state: RunContext[Any]
        ) -> None:
            del result
            ended.append(id(transient_state))

    with pytest.raises(ValueError, match="same length"):
        BoundShimManager((BoundShim(),), ())

    engine = SingleThreadedRuntimeEngine()
    agent = Agent(
        engine,
        Runner(),
        bind_id=AgentId.from_values("concurrent-runs", "1"),
        descriptor=AgentDescriptor(name="concurrent-runs"),
    )
    manager = await BoundShimManager.bind(
        shims=(TrackingShim(),), context=ShimBindingContext(task=agent)
    )
    state = RunState(instructions="Base", history=[], responses=[])
    t1, t2 = DefaultRunContext(), DefaultRunContext()

    await manager.on_run_start(state, t1)
    await manager.on_run_start(state, t2)
    await manager.on_run_end(None, t1)
    await manager.on_run_end(None, t2)

    assert ended == [id(t1), id(t2)]


def test_prepared_turn_exclusions_and_instruction_edge_cases() -> None:
    state = RunState(instructions="", history=[], responses=[])
    turn = PreparedTurn(run_state=state, tools=None, model_args=None)

    turn.exclude_tools(frozenset({"blocked"}))
    turn.add_tools((named_tool("blocked"), named_tool("ok")))
    assert turn.tools is not None
    assert [tool.name for tool in turn.tools.normalized_tools] == ["ok"]

    turn.append_system_instruction("")
    assert turn.instructions == ""
    turn.append_system_instruction("First")
    assert turn.instructions == "First"
    turn.append_system_instruction("")
    assert turn.instructions == "First"

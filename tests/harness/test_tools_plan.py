import asyncio
import json
from dataclasses import replace
from typing import Any, cast

import pytest

from agentlane.harness import (
    AgentDescriptor,
    AgentSnapshot,
    RunPlanItem,
    RunPlanUpdatedEvent,
)
from agentlane.harness.agents import DefaultAgent
from agentlane.harness.compaction import (
    CompactionShim,
    CompactionShimConfig,
    DefaultCompactor,
    DefaultCompactorConfig,
    render_request_messages,
)
from agentlane.harness.shims import PreparedTurn, ShimBindingContext
from agentlane.harness.tools import (
    PLAN_TOOL_NAME,
    PLAN_UPDATED_MESSAGE,
    HarnessToolsShim,
    PlanUpdate,
    plan_tool,
)
from agentlane.messaging import AgentId
from agentlane.models import (
    MessageDict,
    Model,
    ModelResponse,
    ModelStreamEvent,
    ModelStreamEventKind,
    get_content_or_none,
    is_internal_message,
)
from agentlane.models.run import DefaultRunContext
from agentlane.runtime import CancellationToken
from agentlane.tracing import Span

from .tools_test_utils import (
    SequenceModel,
    make_assistant_response,
    make_tool_call,
    run_state,
    run_tool,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("last_arguments", ["pending", "completed", "invalid-json"])
async def test_plan_representation_uses_final_invocation_within_message(
    last_arguments: str,
) -> None:
    shim = HarnessToolsShim((plan_tool(),))
    bound = await shim.bind(cast(ShimBindingContext, object()))
    state = run_state(turn_count=3)
    current = {"plan": [{"step": "Verify", "status": "pending"}]}
    final = (
        last_arguments
        if last_arguments == "invalid-json"
        else json.dumps({"plan": [{"step": "Verify", "status": last_arguments}]})
    )
    response = make_assistant_response(
        None,
        tool_calls=[
            make_tool_call(
                tool_id="first", name="write_plan", arguments=json.dumps(current)
            ),
            make_tool_call(tool_id="last", name="write_plan", arguments=final),
        ],
    )
    state.append_history_items([response])
    state.shim_state["harness-tools:plan"] = {"explanation": None, **current}
    turn = PreparedTurn(run_state=state, tools=None, model_args=None)

    await bound.prepare_turn(turn)

    expected = (
        tuple(render_request_messages(None, [response]))
        if last_arguments == "pending"
        else ()
    )
    assert turn.preserved_context[0].represented_by == expected


class _StreamingPlanModel(Model[ModelResponse]):
    """Minimal streamed model that replays scripted responses."""

    def __init__(self, outcomes: list[ModelResponse]) -> None:
        self._outcomes = list(outcomes)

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
        del messages, extra_call_args, schema, tools, cancellation_token, kwargs
        raise AssertionError("Plan run-event tests use streamed model calls.")

    def stream_response(
        self,
        messages: list[MessageDict],
        extra_call_args: dict[str, object] | None = None,
        schema: object | None = None,
        tools: object | None = None,
        cancellation_token: CancellationToken | None = None,
        parent_span: Span[Any] | None = None,
        **kwargs: object,
    ) -> Any:
        del messages, extra_call_args, schema, tools, cancellation_token, kwargs

        async def _stream() -> Any:
            response = self._outcomes.pop(0)
            content = get_content_or_none(response) or ""
            if content:
                yield ModelStreamEvent(
                    kind=ModelStreamEventKind.TEXT_DELTA,
                    text=content,
                )
            yield ModelStreamEvent(
                kind=ModelStreamEventKind.COMPLETED,
                response=response,
            )

        return _stream()


def test_plan_tool_public_constants_match_tool_definition() -> None:
    assert PLAN_TOOL_NAME == "write_plan"
    assert PLAN_UPDATED_MESSAGE == "Plan updated"
    assert plan_tool().tool.name == PLAN_TOOL_NAME


def test_plan_tool_success_returns_structured_plan_update() -> None:
    output = run_tool(
        plan_tool(),
        explanation="Track the implementation.",
        plan=[
            {"step": "Inspect implementation", "status": "completed"},
            {"step": "Add tests", "status": "in_progress"},
        ],
    )

    # Backward compatible: the value still equals the success message...
    assert output == PLAN_UPDATED_MESSAGE
    # ...and additionally carries the structured plan for typed events.
    assert isinstance(output, PlanUpdate)
    assert output.plan_explanation == "Track the implementation."
    assert output.plan_steps == (
        ("Inspect implementation", "completed"),
        ("Add tests", "in_progress"),
    )


def test_plan_tool_updates_plan_with_success_message() -> None:
    output = run_tool(
        plan_tool(),
        explanation="Track the implementation.",
        plan=[
            {"step": "Inspect implementation", "status": "completed"},
            {"step": "Add tests", "status": "in_progress"},
            {"step": "Update docs", "status": "pending"},
        ],
    )

    assert output == "Plan updated"


def test_plan_tool_accepts_pending_and_completed_plans() -> None:
    assert (
        run_tool(
            plan_tool(),
            plan=[{"step": "Start", "status": "pending"}],
        )
        == "Plan updated"
    )
    assert (
        run_tool(
            plan_tool(),
            plan=[{"step": "Finish", "status": "completed"}],
        )
        == "Plan updated"
    )


def test_plan_tool_rejects_empty_or_invalid_plans() -> None:
    definition = plan_tool()

    assert run_tool(definition, plan=[]) == "plan must contain at least one item"
    assert (
        run_tool(definition, plan=[{"step": "   ", "status": "pending"}])
        == "plan steps must not be empty"
    )
    assert (
        run_tool(
            definition,
            plan=[
                {"step": "Start", "status": "in_progress"},
                {"step": "Continue", "status": "in_progress"},
            ],
        )
        == "at most one plan step can be in_progress"
    )


def test_plan_tool_sanitizes_unexpected_error_text() -> None:
    def raise_unexpected_error(snapshot: dict[str, object]) -> None:
        del snapshot
        raise RuntimeError("Traceback (most recent call last): private details")

    output = run_tool(
        plan_tool(persist_to=raise_unexpected_error),
        plan=[{"step": "Start", "status": "pending"}],
    )

    assert output == "failed to update plan"


def test_plan_tool_persists_latest_plan_through_harness_tools_shim() -> None:
    async def scenario() -> None:
        shim = HarnessToolsShim((plan_tool(),))
        bound = await shim.bind(cast(ShimBindingContext, object()))
        state = run_state()
        await bound.on_run_start(state, DefaultRunContext())

        turn = PreparedTurn(run_state=state, tools=None, model_args=None)
        await bound.prepare_turn(turn)
        assert turn.tools is not None
        bound_plan = turn.tools.executable_tools[0]
        args_model = bound_plan.args_type()

        first = args_model(
            plan=[{"step": "Start", "status": "in_progress"}],
        )
        second = args_model(
            plan=[{"step": "Finish", "status": "completed"}],
        )

        await bound_plan.run(first, CancellationToken())
        assert state.shim_state["harness-tools:plan"] == {
            "explanation": None,
            "plan": [{"step": "Start", "status": "in_progress"}],
        }

        await bound_plan.run(second, CancellationToken())
        assert state.shim_state["harness-tools:plan"] == {
            "explanation": None,
            "plan": [{"step": "Finish", "status": "completed"}],
        }

    asyncio.run(scenario())


def test_plan_tool_runs_through_normal_runner_execution() -> None:
    async def scenario() -> None:
        model = SequenceModel(
            [
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        make_tool_call(
                            tool_id="call_1",
                            name="write_plan",
                            arguments=(
                                '{"plan":[{"step":"Create plan","status":"completed"}]}'
                            ),
                        )
                    ],
                ),
                make_assistant_response(content="done"),
            ]
        )
        agent = DefaultAgent(
            descriptor=AgentDescriptor(
                name="Planner",
                model=model,
                instructions="You create plans.",
                shims=(HarnessToolsShim((plan_tool(),)),),
            )
        )

        result = await agent.run("Plan this task.")

        assert result.final_output == "done"
        run_state = result.run_state
        if run_state is None:
            raise AssertionError("Expected DefaultAgent to return run state.")
        assert run_state.shim_state["harness-tools:plan"] == {
            "explanation": None,
            "plan": [{"step": "Create plan", "status": "completed"}],
        }
        assert any(
            isinstance(message, dict)
            and message["role"] == "tool"
            and message["name"] == "write_plan"
            and message["content"] == "Plan updated"
            for message in run_state.history
        )

    asyncio.run(scenario())


def test_plan_tool_emits_structured_plan_updated_run_event() -> None:
    async def scenario() -> None:
        model = _StreamingPlanModel(
            [
                make_assistant_response(
                    content=None,
                    tool_calls=[
                        make_tool_call(
                            tool_id="plan_call",
                            name=PLAN_TOOL_NAME,
                            arguments=(
                                '{"explanation":"kick off",'
                                '"plan":[{"step":"Inspect","status":"in_progress"},'
                                '{"step":"Ship","status":"pending"}]}'
                            ),
                        )
                    ],
                ),
                make_assistant_response(content="done"),
            ]
        )
        agent = DefaultAgent(
            descriptor=AgentDescriptor(
                name="Planner",
                model=model,
                instructions="You create plans.",
                shims=(HarnessToolsShim((plan_tool(),)),),
            )
        )

        stream = await agent.run_events("Plan this task.")
        plan_events = [
            event async for event in stream if isinstance(event, RunPlanUpdatedEvent)
        ]
        await stream.result()

        assert len(plan_events) == 1
        event = plan_events[0]
        assert event.tool_call.function.name == PLAN_TOOL_NAME
        assert event.explanation == "kick off"
        assert event.is_root is True
        assert event.parent_task_id is None
        assert event.plan == (
            RunPlanItem(step="Inspect", status="in_progress"),
            RunPlanItem(step="Ship", status="pending"),
        )

    asyncio.run(scenario())


def test_plan_tool_prompt_metadata_renders_through_shim() -> None:
    async def scenario() -> None:
        shim = HarnessToolsShim((plan_tool(),))
        bound = await shim.bind(cast(ShimBindingContext, object()))
        state = run_state()
        turn = PreparedTurn(
            run_state=state,
            tools=None,
            model_args=None,
        )

        await bound.prepare_turn(turn)
        await bound.prepare_request(turn)

        assert isinstance(turn.instructions, str)
        assert "- write_plan: Write or update the task plan" in turn.instructions
        assert (
            "Use `write_plan` to maintain a visible, step-by-step plan"
            in turn.instructions
        )
        assert turn.instructions.endswith("</default_tools>")

    asyncio.run(scenario())


def test_plan_preservation_during_compaction_after_json_restore_keeps_prefix() -> None:
    async def scenario() -> None:
        shim = HarnessToolsShim((plan_tool(),), name="planner")
        model = SequenceModel(
            [
                make_assistant_response(
                    None,
                    tool_calls=[
                        make_tool_call(
                            tool_id="plan",
                            name="write_plan",
                            arguments='{"plan":[{"step":"Verify changes","status":"in_progress"}]}',
                        )
                    ],
                ),
                make_assistant_response("working"),
            ]
        )
        agent = DefaultAgent(
            descriptor=AgentDescriptor(name="Planner", model=model, shims=(shim,))
        )
        await agent.run("Complete the task")
        state = agent.run_state
        assert state is not None
        assert not any(is_internal_message(item) for item in state.history)

        # Repeated history replacement must recover the latest exact plan from
        # the persisted native tool state, including after a new process binds.
        for _ in range(2):
            # The state of an agent does not change, so the long history is in a
            # new state. The snapshot below makes its own branch.
            state = replace(
                state,
                history=[{"role": "assistant", "content": "old evidence " * 3000}],
            )
            compaction = CompactionShim(
                CompactionShimConfig(context_window=32000, trigger_tokens=4000),
                DefaultCompactor(
                    DefaultCompactorConfig(
                        keep_recent_tokens=1,
                        keep_recent_messages=1,
                        summary_max_tokens=100,
                    )
                ),
            )
            snapshot = AgentSnapshot.capture(
                agent_id=AgentId.from_values("planner", "main"), run_state=state
            )
            state = AgentSnapshot.from_json(
                json.loads(snapshot.model_dump_json())
            ).to_run_state()
            resumed_model = SequenceModel(
                [
                    make_assistant_response("summary"),
                    make_assistant_response("continue"),
                    make_assistant_response("done"),
                ]
            )
            resumed = DefaultAgent(
                descriptor=AgentDescriptor(
                    name="Planner", model=resumed_model, shims=(compaction, shim)
                ),
                run_state=state,
            )
            await resumed.run("Continue")
            await resumed.run("Check the result")
            state = resumed.run_state
            assert state is not None
            recovered = [
                item
                for item in state.history
                if is_internal_message(item, origin="agentlane.compaction.context")
            ]
            assert len(recovered) == 1
            assert is_internal_message(
                recovered[0], origin="agentlane.compaction.context"
            )
            assert '"step": "Verify changes"' in str(recovered[0])
            assert (
                resumed_model.calls[2][: len(resumed_model.calls[1])]
                == resumed_model.calls[1]
            )

        # Sharing a shim definition must not transfer the parent's plan state.
        helper_model = SequenceModel([make_assistant_response("helper")])
        helper = DefaultAgent(
            descriptor=AgentDescriptor(name="Helper", model=helper_model, shims=(shim,))
        )
        await helper.run("Separate task")
        assert "Current task plan:" not in str(helper_model.calls)

    asyncio.run(scenario())


def test_plan_prepare_contributes_latest_state_without_changing_history() -> None:
    async def scenario() -> None:
        shim = HarnessToolsShim((plan_tool(),))
        bound = await shim.bind(cast(ShimBindingContext, object()))
        state = run_state(turn_count=3)
        state.append_history_items(
            [
                make_assistant_response(
                    None,
                    tool_calls=[
                        make_tool_call(
                            tool_id="old",
                            name="write_plan",
                            arguments='{"plan":[{"step":"Old step","status":"pending"}]}',
                        )
                    ],
                )
            ]
        )
        latest = {
            "explanation": "New requirement",
            "plan": [{"step": "New step", "status": "in_progress"}],
        }
        state.shim_state["harness-tools:plan"] = latest
        turn = PreparedTurn(run_state=state, tools=None, model_args=None)

        await bound.prepare_turn(turn)

        assert not any(is_internal_message(item) for item in state.history)
        assert len(turn.preserved_context) == 1
        recovered = turn.preserved_context[0]
        assert recovered.origin == "harness-tools:plan"
        assert recovered.represented_by == ()
        assert recovered.content == (
            "Current task plan (supersedes historical write_plan calls):\n"
            + json.dumps(latest, sort_keys=True)
        )
        assert (
            await bound.transform_messages(
                turn, render_request_messages(None, state.history)
            )
            is None
        )

    asyncio.run(scenario())

"""Tests for `ShimWrapper`, the delegate-by-default shim wrapper base.

Covers the reflection drift guards that prove `ShimWrapper` forwards every
public `Shim` callback with matching signatures, plus behavioral tests for
forwarding, overrides, per-run re-wrapping, and child inheritance re-wrapping.
"""

import asyncio
import inspect
from collections.abc import Sequence

from agentlane.harness import RunResult, RunState
from agentlane.harness.shims import PreparedTurn, Shim, ShimRun, ShimWrapper
from agentlane.messaging import AgentId
from agentlane.models import MessageDict, ModelResponse

from .test_shims import make_assistant_response
from .tools_test_utils import SequenceModel


def _public_callbacks(cls: type) -> set[str]:
    """Return the public callbacks/properties declared across `cls`'s MRO."""
    names: set[str] = set()
    for base in cls.__mro__:
        if base is object:
            continue
        for name, member in vars(base).items():
            if name.startswith("_"):
                continue
            if callable(member) or isinstance(member, property):
                names.add(name)
    return names


def _leaf_overrides(cls: type) -> set[str]:
    """Return public callbacks/properties declared on `cls` itself only."""
    names: set[str] = set()
    for name, member in vars(cls).items():
        if name.startswith("_"):
            continue
        if callable(member) or isinstance(member, property):
            names.add(name)
    return names


def test_shim_wrapper_covers_every_callback() -> None:
    """Every public `Shim` callback is forwarded by `ShimWrapper`."""
    framework_callbacks = _public_callbacks(Shim)
    delegated = _leaf_overrides(ShimWrapper)
    delegated.discard("inner")
    delegated.discard("with_inner")
    missing = sorted(framework_callbacks - delegated)
    assert missing == [], f"ShimWrapper does not forward: {missing}"


def test_shim_wrapper_forwarded_signatures_match_shim() -> None:
    """Forwarded callbacks keep the same signature as the `Shim` base."""
    for name in _public_callbacks(Shim):
        base_member = inspect.getattr_static(Shim, name)
        wrapper_member = inspect.getattr_static(ShimWrapper, name)
        if isinstance(base_member, property):
            continue
        assert inspect.signature(base_member) == inspect.signature(
            wrapper_member
        ), f"ShimWrapper.{name} signature drifted from Shim"


class _RecordingShim(Shim):
    """Inner shim that records every forwarded callback."""

    def __init__(self, *, spawn_session: bool = False) -> None:
        self.calls: list[str] = []
        self.transformed: list[MessageDict] | None = None
        self._spawn_session = spawn_session
        self.child_args: list[tuple[frozenset[str], bool]] = []

    @property
    def name(self) -> str:
        return "recording-inner"

    async def open_run(self, run: ShimRun) -> Shim:
        del run
        self.calls.append("open_run")
        if self._spawn_session:
            return _RecordingShim()
        return self

    async def on_run_end(self, result: RunResult | None) -> None:
        del result
        self.calls.append("on_run_end")

    async def on_input_messages(
        self, state: RunState, messages: Sequence[MessageDict]
    ) -> None:
        del state, messages
        self.calls.append("on_input_messages")

    async def prepare_turn(self, turn: PreparedTurn) -> None:
        del turn
        self.calls.append("prepare_turn")

    async def prepare_input(self, turn: PreparedTurn) -> None:
        del turn
        self.calls.append("prepare_input")

    async def prepare_request(self, turn: PreparedTurn) -> None:
        del turn
        self.calls.append("prepare_request")

    async def transform_messages(
        self,
        turn: PreparedTurn,
        messages: list[MessageDict],
    ) -> list[MessageDict] | None:
        del turn
        self.calls.append("transform_messages")
        self.transformed = [{"role": "user", "content": "from-inner"}]
        return self.transformed

    async def validate_request(
        self, turn: PreparedTurn, messages: list[MessageDict]
    ) -> None:
        del turn, messages
        self.calls.append("validate_request")

    async def on_model_response(
        self,
        turn: PreparedTurn,
        response: ModelResponse,
    ) -> None:
        del turn, response
        self.calls.append("on_model_response")

    def for_child(
        self, *, visible_tools: frozenset[str], inherit_all: bool
    ) -> Shim | None:
        self.calls.append("for_child")
        self.child_args.append((visible_tools, inherit_all))
        return self if visible_tools else None


def _make_shim_run() -> ShimRun:
    state = RunState(instructions="Base", history=[], responses=[])
    return ShimRun(
        agent_id=AgentId.from_values("wrapper-test", "1"),
        agent_name="wrapper-test",
        model=SequenceModel([]),
        state=state,
    )


def test_shim_wrapper_forwards_unoverridden_callbacks() -> None:
    """An un-overridden wrapper forwards every callback to its inner shim."""

    async def scenario() -> None:
        inner = _RecordingShim()
        wrapper = ShimWrapper(inner)
        run = _make_shim_run()
        turn = PreparedTurn(run_state=run.state, tools=None, model_args=None, run=run)
        response = make_assistant_response("done")

        assert wrapper.name == "recording-inner"
        assert wrapper.inner is inner

        active = await wrapper.open_run(run)
        assert active is wrapper
        await wrapper.on_input_messages(run.state, [])
        await wrapper.prepare_turn(turn)
        await wrapper.prepare_input(turn)
        await wrapper.prepare_request(turn)
        result = await wrapper.transform_messages(turn, [])
        await wrapper.validate_request(turn, [])
        await wrapper.on_model_response(turn, response)
        await wrapper.on_run_end(None)
        child = wrapper.for_child(visible_tools=frozenset({"t"}), inherit_all=False)
        omitted = wrapper.for_child(visible_tools=frozenset(), inherit_all=False)

        assert inner.calls == [
            "open_run",
            "on_input_messages",
            "prepare_turn",
            "prepare_input",
            "prepare_request",
            "transform_messages",
            "validate_request",
            "on_model_response",
            "on_run_end",
            "for_child",
            "for_child",
        ]
        assert result == inner.transformed
        assert isinstance(child, ShimWrapper) and child.inner is inner
        assert omitted is None

    asyncio.run(scenario())


def test_shim_wrapper_override_composes_and_rewraps_per_run_and_child() -> None:
    """Overriding one callback preserves wrapping across `open_run` and `for_child`."""

    class _CountingWrapper(ShimWrapper):
        def __init__(self, inner: Shim) -> None:
            super().__init__(inner)
            self.prepared = 0

        async def prepare_turn(self, turn: PreparedTurn) -> None:
            self.prepared += 1
            await super().prepare_turn(turn)

    async def scenario() -> None:
        inner = _RecordingShim(spawn_session=True)
        wrapper = _CountingWrapper(inner)
        run = _make_shim_run()
        turn = PreparedTurn(run_state=run.state, tools=None, model_args=None, run=run)

        active = await wrapper.open_run(run)
        assert isinstance(active, _CountingWrapper)
        assert active is not wrapper
        assert active.inner is not inner

        await active.prepare_turn(turn)
        await active.on_run_end(None)

        assert active.prepared == 1
        assert wrapper.prepared == 0
        assert isinstance(active.inner, _RecordingShim)
        assert active.inner.calls == ["prepare_turn", "on_run_end"]

        child = active.for_child(
            visible_tools=frozenset({"remote__read"}), inherit_all=False
        )
        assert isinstance(child, _CountingWrapper)
        assert child.inner is active.inner

    asyncio.run(scenario())

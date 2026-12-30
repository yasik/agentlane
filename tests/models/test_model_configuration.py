"""Methods that derive one model or tool configuration from another."""

import pytest
from pydantic import BaseModel

from agentlane.models import (
    Config,
    ModelBehaviorError,
    ModelTracing,
    Tool,
    Tools,
    ToolSpec,
)


class _Args(BaseModel):
    query: str


def _search(query: str) -> str:
    """Search for a text."""
    return query


def _tools(*names: str) -> Tools:
    return Tools(
        tools=[Tool.from_function(_search, name=name) for name in names],
        tool_choice="required",
        tool_call_timeout=5,
        tool_call_limits={"read": 2},
        max_tool_round_trips=4,
    )


def _names(tools: Tools) -> list[str]:
    return [tool.name for tool in tools.normalized_tools]


def test_a_different_tool_list_keeps_the_settings() -> None:
    tools = _tools("read", "write")

    assert _names(tools.only({"write", "unknown"})) == ["write"]
    assert tools.without({"write"}) == tools.only({"read"})
    assert tools.without({"write"}).tool_call_timeout == 5
    assert tools.with_parallel_calls().with_tools(tools.tools).parallel_tool_calls
    assert not tools.parallel_tool_calls


@pytest.mark.parametrize(
    "names, calls, round_trips, expected, choice",
    [
        (("read", "write"), {"read": 1}, 3, ["read", "write"], "required"),
        (("read", "write"), {"read": 2}, 3, ["write"], "required"),
        (("read",), {"read": 2}, 3, [], "none"),
        (("read", "write"), {}, 4, [], "none"),
        ((), {}, 0, [], "none"),
    ],
)
def test_a_run_keeps_the_tools_that_have_calls_left(
    names: tuple[str, ...],
    calls: dict[str, int],
    round_trips: int,
    expected: list[str],
    choice: str,
) -> None:
    remaining = _tools(*names).after_calls(calls, round_trips=round_trips)

    assert _names(remaining) == expected
    assert remaining.tool_choice == choice


@pytest.mark.parametrize("arguments", [None, "", "{", "[]", '{"query": 1}'])
def test_invalid_arguments_name_the_tool(arguments: str | None) -> None:
    tool = Tool.from_function(_search, name="search")

    with pytest.raises(ModelBehaviorError, match="^Invalid arguments for search"):
        tool.parse_arguments(arguments)


@pytest.mark.parametrize("arguments", [None, "", "{}"])
def test_a_tool_without_parameters_accepts_no_arguments(arguments: str | None) -> None:
    def now() -> str:
        """Return the time."""
        return "12:00"

    assert Tool.from_function(now).parse_arguments(arguments).model_dump() == {}


def test_a_tool_class_can_select_its_arguments_model() -> None:
    class Extended(_Args):
        limit: int

    class ExtendedTool(ToolSpec[_Args]):
        def args_type(self) -> type[_Args]:
            return Extended

    tool = ExtendedTool(name="find", description="Find.", args_model=_Args)

    assert isinstance(tool.parse_arguments('{"query":"x","limit":2}'), Extended)


def test_config_takes_its_settings_from_the_options() -> None:
    config = Config(api_key="key", model="first")

    changed, others = config.with_options(
        {"model": "second", "tracing": ModelTracing.ENABLED, "temperature": 0.5}
    )

    assert changed == Config(
        api_key="key", model="second", tracing=ModelTracing.ENABLED
    )
    assert others == {"temperature": 0.5}
    assert config.model == "first"

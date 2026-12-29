import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from pytest import MonkeyPatch

from agentlane.harness import (
    AgentDescriptor,
    AgentSnapshot,
    RunnerHooks,
    RunResult,
    RunState,
    ShimState,
    Task,
)
from agentlane.harness.agents import DefaultAgent
from agentlane.harness.compaction import (
    CompactionShim,
    CompactionShimConfig,
    DefaultCompactor,
    DefaultCompactorConfig,
    is_summary_item,
)
from agentlane.harness.shims import ExcludeToolsShim, PreparedTurn, Shim
from agentlane.harness.skills import (
    FilesystemSkillLoader,
    LoadedSkill,
    SkillCatalog,
    SkillLoader,
    SkillManifest,
    SkillResource,
    SkillsShim,
    discover_skill_catalog,
)
from agentlane.harness.skills._constraints import (
    SKILL_MAX_COMPATIBILITY_LENGTH,
    SKILL_MAX_DESCRIPTION_LENGTH,
    SKILL_MAX_FILE_LINES,
)
from agentlane.harness.skills._parser import parse_skill_file
from agentlane.harness.skills._prompt import (
    SkillsSystemPromptContext,
    render_loaded_skill,
    render_skills_system_prompt,
)
from agentlane.harness.skills._shim import ActivateSkillInput
from agentlane.harness.tools import (
    HarnessToolsShim,
    read_tool,
    write_tool,
)
from agentlane.messaging import AgentId
from agentlane.models import (
    MessageDict,
    Model,
    ModelResponse,
    ToolCall,
    Tools,
    is_internal_message,
)
from agentlane.runtime import CancellationToken
from agentlane.tracing import Span


def _make_tool_call(
    *,
    tool_id: str,
    arguments: str,
    name: str,
) -> ToolCall:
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


def _assistant_response(
    content: str | None,
    *,
    tool_calls: list[ToolCall] | None = None,
) -> ModelResponse:
    return ModelResponse.model_validate(
        {
            "id": "skills-response",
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


class _MemorySkillLoader(SkillLoader):
    def __init__(self, loaded_skill: LoadedSkill) -> None:
        self._loaded_skill = loaded_skill
        self.discover_calls = 0
        self.load_calls: list[str] = []

    async def discover(self) -> tuple[SkillManifest, ...]:
        self.discover_calls += 1
        return (self._loaded_skill.manifest,)

    async def load(self, name: str) -> LoadedSkill:
        self.load_calls.append(name)
        if name != self._loaded_skill.manifest.name:
            raise KeyError(name)
        return self._loaded_skill


class _EmptySkillLoader(SkillLoader):
    async def discover(self) -> tuple[SkillManifest, ...]:
        return ()

    async def load(self, name: str) -> LoadedSkill:
        raise KeyError(name)


class _SkillActivationRecordingHooks(RunnerHooks):
    def __init__(self) -> None:
        self.events: list[tuple[str, str]] = []

    async def on_agent_start(
        self,
        task: Task,
        state: RunState,
    ) -> None:
        del state
        self.events.append(("agent_start", getattr(task, "name", type(task).__name__)))

    async def on_tool_call_start(
        self,
        task: Task,
        tool_call: ToolCall,
    ) -> None:
        del task
        if tool_call.function.name != "activate_skill":
            return
        self.events.append(("tool_start", tool_call.function.arguments))

    async def on_tool_call_end(
        self,
        task: Task,
        tool_call: ToolCall,
        result: object,
    ) -> None:
        del task
        if tool_call.function.name != "activate_skill":
            return
        status = (
            "loaded"
            if isinstance(result, str) and "<skill_content" in result
            else "other"
        )
        self.events.append(("tool_end", status))

    async def on_agent_end(
        self,
        task: Task,
        result: RunResult | None,
    ) -> None:
        del task
        final_output = "" if result is None else str(result.final_output)
        self.events.append(("agent_end", final_output))


def _write_skill(
    *,
    root: Path,
    name: str,
    description: str,
    body: str,
    metadata: str | None = None,
    compatibility: str | None = None,
    tools: str | list[str] | None = None,
    disallowed_tools: str | list[str] | None = None,
) -> Path:
    skill_root = root / name
    skill_root.mkdir(parents=True)

    frontmatter_lines = [
        "---",
        f"name: {name}",
        f"description: {description}",
    ]
    if compatibility is not None:
        frontmatter_lines.append(f"compatibility: {compatibility}")
    if tools is not None:
        _append_frontmatter_tool_names(frontmatter_lines, key="tools", names=tools)
    if disallowed_tools is not None:
        _append_frontmatter_tool_names(
            frontmatter_lines,
            key="disallowedTools",
            names=disallowed_tools,
        )
    if metadata is not None:
        frontmatter_lines.extend(
            [
                "metadata:",
                f"  author: {metadata}",
            ]
        )
    frontmatter_lines.append("---")

    (skill_root / "SKILL.md").write_text(
        "\n".join(frontmatter_lines) + "\n\n" + body + "\n",
        encoding="utf-8",
    )
    return skill_root


def _append_frontmatter_tool_names(
    lines: list[str],
    *,
    key: str,
    names: str | list[str],
) -> None:
    """Append a scalar or YAML-list tool-name field to skill frontmatter."""
    if isinstance(names, str):
        lines.append(f"{key}: {names}")
        return

    lines.append(f"{key}:")
    for name in names:
        lines.append(f"  - {name}")


def _tool_option_names(tools: object) -> list[str]:
    if not isinstance(tools, Tools):
        raise AssertionError("Expected model-visible tools.")
    return [tool.name for tool in tools.normalized_tools]


def test_parse_skill_file_returns_manifest_and_body(tmp_path: Path) -> None:
    skill_root = _write_skill(
        root=tmp_path,
        name="refund-policy",
        description="Explain the refund policy when users ask about returns.",
        body="# Refund Policy\n\nUse this skill for return-window questions.",
        metadata="agentlane",
        compatibility="Requires local files only",
    )
    (skill_root / "references").mkdir()
    (skill_root / "references" / "policy.md").write_text(
        "Reference",
        encoding="utf-8",
    )

    parsed = parse_skill_file(skill_root / "SKILL.md")
    if parsed is None:
        raise AssertionError("Expected skill file to parse.")

    assert parsed.manifest.name == "refund-policy"
    assert parsed.manifest.description == (
        "Explain the refund policy when users ask about returns."
    )
    assert parsed.manifest.root == skill_root.resolve()
    assert parsed.manifest.skill_file == (skill_root / "SKILL.md").resolve()
    assert parsed.manifest.metadata == {"author": "agentlane"}
    assert parsed.manifest.compatibility == "Requires local files only"
    assert parsed.manifest.tools is None
    assert parsed.manifest.disallowed_tools == ()
    assert parsed.instructions == (
        "# Refund Policy\n\nUse this skill for return-window questions."
    )


def test_parse_skill_file_normalizes_tool_filters(
    tmp_path: Path,
) -> None:
    skill_root = _write_skill(
        root=tmp_path,
        name="workspace-editor",
        description="Edit workspace files.",
        body="# Workspace Editor",
        tools="read, write, patch",
        disallowed_tools=["bash", "grep", "read"],
    )

    parsed = parse_skill_file(skill_root / "SKILL.md")
    if parsed is None:
        raise AssertionError("Expected skill file to parse.")

    assert parsed.manifest.tools == ("read", "write", "patch")
    assert parsed.manifest.disallowed_tools == ("bash", "grep", "read")


def test_parse_skill_file_trims_oversize_fields_and_body(tmp_path: Path) -> None:
    description = "d" * (SKILL_MAX_DESCRIPTION_LENGTH + 25)
    compatibility = "c" * (SKILL_MAX_COMPATIBILITY_LENGTH + 25)
    body = "\n".join(f"line {index}" for index in range(SKILL_MAX_FILE_LINES - 10))

    skill_root = _write_skill(
        root=tmp_path,
        name="refund-policy",
        description=description,
        compatibility=compatibility,
        body=body,
    )

    parsed = parse_skill_file(skill_root / "SKILL.md")
    if parsed is None:
        raise AssertionError("Expected skill file to parse.")

    assert len(parsed.manifest.description) == SKILL_MAX_DESCRIPTION_LENGTH
    assert parsed.manifest.description == description[:SKILL_MAX_DESCRIPTION_LENGTH]
    if parsed.manifest.compatibility is None:
        raise AssertionError("Expected trimmed compatibility.")
    assert len(parsed.manifest.compatibility) == SKILL_MAX_COMPATIBILITY_LENGTH
    assert (
        parsed.manifest.compatibility == compatibility[:SKILL_MAX_COMPATIBILITY_LENGTH]
    )
    assert "line 0" in parsed.instructions
    assert f"line {SKILL_MAX_FILE_LINES - 11}" in parsed.instructions


def test_parse_skill_file_keeps_non_compliant_skill_name(tmp_path: Path) -> None:
    skill_root = _write_skill(
        root=tmp_path,
        name="refund--policy",
        description="Handle refund questions.",
        body="# Refund Policy",
    )

    parsed = parse_skill_file(skill_root / "SKILL.md")

    if parsed is None:
        raise AssertionError("Expected a non-compliant name to still parse.")
    assert parsed.manifest.name == "refund--policy"


def test_parse_skill_file_returns_none_for_missing_frontmatter(tmp_path: Path) -> None:
    skill_root = tmp_path / "refund-policy"
    skill_root.mkdir(parents=True)
    (skill_root / "SKILL.md").write_text("# Refund Policy\n", encoding="utf-8")

    assert parse_skill_file(skill_root / "SKILL.md") is None


def test_parse_skill_file_returns_none_for_non_mapping_frontmatter(
    tmp_path: Path,
) -> None:
    skill_root = tmp_path / "refund-policy"
    skill_root.mkdir(parents=True)
    (skill_root / "SKILL.md").write_text(
        "---\n- item\n---\n\n# Refund Policy\n",
        encoding="utf-8",
    )

    assert parse_skill_file(skill_root / "SKILL.md") is None


def test_parse_skill_file_returns_none_for_empty_required_fields(
    tmp_path: Path,
) -> None:
    skill_root = tmp_path / "refund-policy"
    skill_root.mkdir(parents=True)
    (skill_root / "SKILL.md").write_text(
        "---\nname: \ndescription: \n---\n\n# Refund Policy\n",
        encoding="utf-8",
    )

    assert parse_skill_file(skill_root / "SKILL.md") is None


def test_parse_skill_file_returns_none_when_file_exceeds_size_limit(
    tmp_path: Path,
) -> None:
    skill_root = tmp_path / "refund-policy"
    skill_root.mkdir(parents=True)
    body = "\n".join(f"line {index}" for index in range(SKILL_MAX_FILE_LINES + 50))
    (skill_root / "SKILL.md").write_text(
        (
            "---\n"
            "name: refund-policy\n"
            "description: Handle refund questions.\n"
            "---\n\n"
            f"{body}\n"
        ),
        encoding="utf-8",
    )

    assert parse_skill_file(skill_root / "SKILL.md") is None


def test_filesystem_skill_loader_loads_skill_by_manifest_name_when_directory_differs(
    tmp_path: Path,
) -> None:
    skill_root = tmp_path / "refund-policy-dir"
    skill_root.mkdir(parents=True)
    (skill_root / "SKILL.md").write_text(
        (
            "---\n"
            "name: refund-policy\n"
            "description: Handle refund questions.\n"
            "---\n\n"
            "# Refund Policy\n"
        ),
        encoding="utf-8",
    )

    loader = FilesystemSkillLoader(
        roots=(tmp_path,),
        include_default_roots=False,
    )

    async def scenario() -> None:
        manifests = await loader.discover()
        loaded = await loader.load("refund-policy")

        assert [manifest.name for manifest in manifests] == ["refund-policy"]
        assert loaded.manifest.name == "refund-policy"
        assert loaded.manifest.root == skill_root.resolve()

    asyncio.run(scenario())


def test_filesystem_skill_loader_discovers_valid_skills_and_lists_resources(
    tmp_path: Path,
) -> None:
    valid_root = _write_skill(
        root=tmp_path,
        name="refund-policy",
        description="Handle refund-policy questions.",
        body="# Refund Policy\n\nUse for returns.",
    )
    (valid_root / "scripts").mkdir()
    (valid_root / "scripts" / "run.py").write_text("print('ok')", encoding="utf-8")
    (valid_root / "references").mkdir()
    (valid_root / "references" / "policy.md").write_text("Policy", encoding="utf-8")
    (valid_root / "notes.txt").write_text("Notes", encoding="utf-8")

    invalid_root = tmp_path / "broken-skill"
    invalid_root.mkdir()
    (invalid_root / "SKILL.md").write_text(
        "---\ndescription: Missing name\n---\n\nBroken",
        encoding="utf-8",
    )

    loader = FilesystemSkillLoader(
        roots=(tmp_path,),
        include_default_roots=False,
    )

    async def scenario() -> None:
        manifests = await loader.discover()
        assert [manifest.name for manifest in manifests] == ["refund-policy"]

        loaded = await loader.load("refund-policy")
        assert loaded.manifest.root == valid_root.resolve()
        assert loaded.resources == (
            SkillResource(
                path="scripts/run.py",
            ),
            SkillResource(
                path="references/policy.md",
            ),
            SkillResource(
                path="notes.txt",
            ),
        )

    asyncio.run(scenario())


def test_filesystem_skill_loader_uses_default_roots(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    home_root = tmp_path / "home"
    cwd_root = tmp_path / "workspace"
    cwd_root.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home_root))
    monkeypatch.chdir(cwd_root)
    (cwd_root / ".agents" / "skills").mkdir(parents=True)
    (home_root / ".agents" / "skills").mkdir(parents=True)

    _write_skill(
        root=cwd_root / ".agents" / "skills",
        name="cwd-skill",
        description="Skill from cwd.",
        body="# CWD\n\nUse the cwd skill.",
    )
    _write_skill(
        root=home_root / ".agents" / "skills",
        name="home-skill",
        description="Skill from home.",
        body="# Home\n\nUse the home skill.",
    )

    loader = FilesystemSkillLoader()

    async def scenario() -> None:
        manifests = await loader.discover()
        assert [manifest.name for manifest in manifests] == [
            "cwd-skill",
            "home-skill",
        ]

    asyncio.run(scenario())


def test_skills_shim_activates_skill_from_custom_loader_and_deduplicates() -> None:
    loaded_skill = LoadedSkill(
        manifest=SkillManifest(
            name="refund-policy",
            description="Explain refund and return policy.",
            skill_file=Path("/skills/refund-policy/SKILL.md"),
            root=Path("/skills/refund-policy"),
        ),
        instructions="# Refund Policy\n\nUse this skill for refund questions.",
        resources=(
            SkillResource(
                path="references/policy.md",
            ),
        ),
    )
    loader = _MemorySkillLoader(loaded_skill)
    model = _SequenceModel(
        [
            _assistant_response(
                None,
                tool_calls=[
                    _make_tool_call(
                        tool_id="call_1",
                        name="activate_skill",
                        arguments=json.dumps({"name": "refund-policy"}),
                    )
                ],
            ),
            _assistant_response(
                None,
                tool_calls=[
                    _make_tool_call(
                        tool_id="call_2",
                        name="activate_skill",
                        arguments=json.dumps({"name": "refund-policy"}),
                    )
                ],
            ),
            _assistant_response("done"),
        ]
    )
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="Support",
            model=model,
            instructions="You are a support assistant.",
            shims=(SkillsShim(loader=loader),),
        )
    )

    async def scenario() -> None:
        result = await agent.run("Can I still return my order?")

        assert result.final_output == "done"
        assert loader.discover_calls == 1
        assert loader.load_calls == ["refund-policy"]

        first_call_tools = model.call_options[0]["tools"]
        if not isinstance(first_call_tools, Tools):
            raise AssertionError("Expected skills tool registration.")
        assert [tool.name for tool in first_call_tools.normalized_tools] == [
            "activate_skill"
        ]
        assert first_call_tools.normalized_tools[0].args_type() is ActivateSkillInput
        first_tool_schema = first_call_tools.normalized_tools[0].schema
        assert "enum" not in first_tool_schema["parameters"]["properties"]["name"]

        assert model.calls[0][0]["role"] == "system"
        system_prompt = str(model.calls[0][0]["content"])
        assert system_prompt.startswith("You are a support assistant.\n\n")
        assert "<skills_system>" in system_prompt
        assert (
            "You have access to the following skills that provide specialized instructions for specific tasks."
            in system_prompt
        )
        assert (
            "When a task matches a skill's description, call the activate_skill tool"
            in system_prompt
        )
        assert "with the skill's name to load its full instructions." in system_prompt
        assert (
            "Call activate_skill again if those instructions are missing and needed"
            in system_prompt
        )
        assert "continue using that existing skill content" in system_prompt
        assert "<available_skills>" in system_prompt
        assert "<name>refund-policy</name>" in system_prompt
        assert (
            "<description>Explain refund and return policy.</description>"
            in system_prompt
        )
        assert "<location>/skills/refund-policy/SKILL.md</location>" in system_prompt
        assert "</skills_system>" in system_prompt
        assert model.calls[0][1] == {
            "role": "user",
            "content": "Can I still return my order?",
        }

        assert model.calls[1][-1] == {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "activate_skill",
            "content": (
                '<skill_content name="refund-policy">\n'
                "# Refund Policy\n\n"
                "Use this skill for refund questions.\n"
                "\n"
                "Skill directory: /skills/refund-policy\n"
                "Resolve relative references in these instructions from the skill directory. "
                "Activating this skill does not change the file tools' working directory.\n"
                "Use read_path values below with the read tool. "
                "The path attribute is the skill-relative display path.\n"
                "\n"
                "<skill_resources>\n"
                '  <file path="references/policy.md" '
                'read_path="/skills/refund-policy/references/policy.md" />\n'
                "</skill_resources>\n"
                "</skill_content>"
            ),
        }
        assert model.calls[2][-1]["tool_call_id"] == "call_2"
        assert model.calls[2][-1]["name"] == "activate_skill"
        assert "Skill `refund-policy` is already active in this run." in str(
            model.calls[2][-1]["content"]
        )
        assert "Continue using the existing" in str(model.calls[2][-1]["content"])
        assert (
            "call `activate_skill` again only if its full instructions are missing"
            in str(model.calls[2][-1]["content"])
        )

        second_call_tools = model.call_options[1]["tools"]
        if not isinstance(second_call_tools, Tools):
            raise AssertionError("Expected cache-stable skills tool registration.")
        assert second_call_tools.normalized_tools[0].args_type() is ActivateSkillInput
        assert second_call_tools.normalized_tools[0].schema == first_tool_schema

        final_call_tools = model.call_options[2]["tools"]
        if not isinstance(final_call_tools, Tools):
            raise AssertionError("Expected cache-stable skills tool registration.")
        assert final_call_tools.normalized_tools[0].schema == first_tool_schema

        if agent.run_state is None:
            raise AssertionError("Expected persisted run state after completion.")
        assert isinstance(agent.run_state.shim_state, ShimState)
        assert agent.run_state.shim_state == {
            "skills:active-skill-names": ["refund-policy"],
        }

    asyncio.run(scenario())


def test_skills_shim_deduplicates_duplicate_activation_calls_in_same_batch() -> None:
    class SlowLoader(_MemorySkillLoader):
        async def load(self, name: str) -> LoadedSkill:
            await asyncio.sleep(0)

            return await super().load(name)

    loaded_skill = LoadedSkill(
        manifest=SkillManifest(
            name="refund-policy",
            description="Explain refund and return policy.",
            skill_file=Path("/skills/refund-policy/SKILL.md"),
            root=Path("/skills/refund-policy"),
        ),
        instructions="# Refund Policy\n\nUse this skill for refund questions.",
        resources=(),
    )
    loader = SlowLoader(loaded_skill)
    model = _SequenceModel(
        [
            _assistant_response(
                None,
                tool_calls=[
                    _make_tool_call(
                        tool_id="call_1",
                        name="activate_skill",
                        arguments=json.dumps({"name": "refund-policy"}),
                    ),
                    _make_tool_call(
                        tool_id="call_2",
                        name="activate_skill",
                        arguments=json.dumps({"name": "refund-policy"}),
                    ),
                ],
            ),
            _assistant_response("done"),
        ]
    )
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="Support",
            model=model,
            instructions="You are a support assistant.",
            tools=Tools(tools=[], parallel_tool_calls=True),
            shims=(SkillsShim(loader=loader),),
        )
    )

    async def scenario() -> None:
        result = await agent.run("Can I still return my order?")

        assert result.final_output == "done"
        assert loader.load_calls == ["refund-policy"]
        assert model.calls[1][-2]["name"] == "activate_skill"
        assert "<skill_content" in str(model.calls[1][-2]["content"])
        assert model.calls[1][-1] == {
            "role": "tool",
            "tool_call_id": "call_2",
            "name": "activate_skill",
            "content": (
                "Skill `refund-policy` is already active in this run. "
                "Continue using the existing "
                '`<skill_content name="refund-policy">`; call `activate_skill` '
                "again only if its full instructions are missing "
                "from context and needed for the task."
            ),
        }
        assert isinstance(model.call_options[1]["tools"], Tools)

    asyncio.run(scenario())


def test_skills_shim_tools_frontmatter_replaces_visible_tool_pool(
    tmp_path: Path,
) -> None:
    loaded_skill = LoadedSkill(
        manifest=SkillManifest(
            name="workspace-reader",
            description="Read workspace files.",
            skill_file=Path("/skills/workspace-reader/SKILL.md"),
            root=Path("/skills/workspace-reader"),
            tools=("read",),
        ),
        instructions="# Workspace Reader",
        resources=(),
    )
    loader = _MemorySkillLoader(loaded_skill)
    model = _SequenceModel(
        [
            _assistant_response(
                None,
                tool_calls=[
                    _make_tool_call(
                        tool_id="call_1",
                        name="activate_skill",
                        arguments=json.dumps({"name": "workspace-reader"}),
                    )
                ],
            ),
            _assistant_response("done"),
        ]
    )
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="Support",
            model=model,
            instructions="You are a support assistant.",
            shims=(
                HarnessToolsShim(
                    (
                        read_tool(cwd=tmp_path),
                        write_tool(cwd=tmp_path),
                    )
                ),
                SkillsShim(loader=loader),
            ),
        )
    )

    async def scenario() -> None:
        result = await agent.run("Inspect the workspace.")

        assert result.final_output == "done"
        assert _tool_option_names(model.call_options[0]["tools"]) == [
            "read",
            "write",
            "activate_skill",
        ]
        assert _tool_option_names(model.call_options[1]["tools"]) == ["read"]

    asyncio.run(scenario())


def test_skills_shim_disallowed_tools_frontmatter_subtracts_visible_tools(
    tmp_path: Path,
) -> None:
    loaded_skill = LoadedSkill(
        manifest=SkillManifest(
            name="workspace-reader",
            description="Read workspace files.",
            skill_file=Path("/skills/workspace-reader/SKILL.md"),
            root=Path("/skills/workspace-reader"),
            disallowed_tools=("write",),
        ),
        instructions="# Workspace Reader",
        resources=(),
    )
    loader = _MemorySkillLoader(loaded_skill)
    model = _SequenceModel(
        [
            _assistant_response(
                None,
                tool_calls=[
                    _make_tool_call(
                        tool_id="call_1",
                        name="activate_skill",
                        arguments=json.dumps({"name": "workspace-reader"}),
                    )
                ],
            ),
            _assistant_response("done"),
        ]
    )
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="Support",
            model=model,
            instructions="You are a support assistant.",
            shims=(
                HarnessToolsShim(
                    (
                        read_tool(cwd=tmp_path),
                        write_tool(cwd=tmp_path),
                    )
                ),
                SkillsShim(loader=loader),
            ),
        )
    )

    async def scenario() -> None:
        result = await agent.run("Inspect the workspace.")

        assert result.final_output == "done"
        assert _tool_option_names(model.call_options[1]["tools"]) == [
            "read",
            "activate_skill",
        ]

    asyncio.run(scenario())


def test_skills_shim_disallowed_tools_are_deny_first(
    tmp_path: Path,
) -> None:
    loaded_skill = LoadedSkill(
        manifest=SkillManifest(
            name="workspace-reader",
            description="Read workspace files.",
            skill_file=Path("/skills/workspace-reader/SKILL.md"),
            root=Path("/skills/workspace-reader"),
            tools=("read", "write", "activate_skill"),
            disallowed_tools=("write", "activate_skill"),
        ),
        instructions="# Workspace Reader",
        resources=(),
    )
    loader = _MemorySkillLoader(loaded_skill)
    model = _SequenceModel(
        [
            _assistant_response(
                None,
                tool_calls=[
                    _make_tool_call(
                        tool_id="call_1",
                        name="activate_skill",
                        arguments=json.dumps({"name": "workspace-reader"}),
                    )
                ],
            ),
            _assistant_response("done"),
        ]
    )
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="Support",
            model=model,
            instructions="You are a support assistant.",
            shims=(
                HarnessToolsShim(
                    (
                        read_tool(cwd=tmp_path),
                        write_tool(cwd=tmp_path),
                    )
                ),
                SkillsShim(loader=loader),
            ),
        )
    )

    async def scenario() -> None:
        result = await agent.run("Inspect the workspace.")

        assert result.final_output == "done"
        assert _tool_option_names(model.call_options[1]["tools"]) == ["read"]

    asyncio.run(scenario())


def test_skills_shim_activation_is_visible_to_runner_hooks() -> None:
    loaded_skill = LoadedSkill(
        manifest=SkillManifest(
            name="refund-policy",
            description="Explain refund and return policy.",
            skill_file=Path("/skills/refund-policy/SKILL.md"),
            root=Path("/skills/refund-policy"),
        ),
        instructions="# Refund Policy\n\nUse this skill for refund questions.",
        resources=(),
    )
    loader = _MemorySkillLoader(loaded_skill)
    model = _SequenceModel(
        [
            _assistant_response(
                None,
                tool_calls=[
                    _make_tool_call(
                        tool_id="call_1",
                        name="activate_skill",
                        arguments=json.dumps({"name": "refund-policy"}),
                    )
                ],
            ),
            _assistant_response("done"),
        ]
    )
    hooks = _SkillActivationRecordingHooks()
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="Support",
            model=model,
            instructions="You are a support assistant.",
            shims=(SkillsShim(loader=loader),),
        ),
        hooks=hooks,
    )

    async def scenario() -> None:
        result = await agent.run("Can I still return my order?")

        assert result.final_output == "done"
        assert hooks.events == [
            ("agent_start", "Support"),
            ("tool_start", '{"name": "refund-policy"}'),
            ("tool_end", "loaded"),
            ("agent_end", "done"),
        ]

    asyncio.run(scenario())


def test_skills_shim_uses_custom_system_prompt() -> None:
    loaded_skill = LoadedSkill(
        manifest=SkillManifest(
            name="refund-policy",
            description="Explain refund and return policy.",
            skill_file=Path("/skills/refund-policy/SKILL.md"),
            root=Path("/skills/refund-policy"),
        ),
        instructions="# Refund Policy",
        resources=(),
    )
    loader = _MemorySkillLoader(loaded_skill)
    model = _SequenceModel([_assistant_response("done")])
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="Support",
            model=model,
            instructions="You are a support assistant.",
            shims=(
                SkillsShim(
                    loader=loader,
                    system_prompt="Use skills when they match the request.",
                ),
            ),
        )
    )

    async def scenario() -> None:
        result = await agent.run("Hello")

        assert result.final_output == "done"
        assert model.calls[0][0]["role"] == "system"
        assert str(model.calls[0][0]["content"]).startswith(
            "You are a support assistant.\n\nUse skills when they match the request."
        )

    asyncio.run(scenario())


def test_skills_shim_omits_prompt_and_tool_when_no_skills_are_discovered() -> None:
    model = _SequenceModel([_assistant_response("done")])
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="Support",
            model=model,
            instructions="You are a support assistant.",
            shims=(SkillsShim(loader=_EmptySkillLoader()),),
        )
    )

    async def scenario() -> None:
        result = await agent.run("Hello")

        assert result.final_output == "done"
        assert model.calls[0] == [
            {
                "role": "system",
                "content": "You are a support assistant.",
            },
            {
                "role": "user",
                "content": "Hello",
            },
        ]
        assert model.call_options[0]["tools"] is None

    asyncio.run(scenario())


def _make_manifest(name: str, description: str = "Test skill.") -> SkillManifest:
    return SkillManifest(
        name=name,
        description=description,
        skill_file=Path(f"/skills/{name}/SKILL.md"),
        root=Path(f"/skills/{name}"),
    )


def test_skill_catalog_get_returns_manifest_for_known_name() -> None:
    manifest = _make_manifest("refund-policy")
    catalog = SkillCatalog(manifests=[manifest], loader=_EmptySkillLoader())

    assert catalog.get("refund-policy") is manifest


def test_skill_catalog_get_returns_none_for_unknown_name() -> None:
    manifest = _make_manifest("refund-policy")
    catalog = SkillCatalog(manifests=[manifest], loader=_EmptySkillLoader())

    assert catalog.get("unknown") is None


def test_skill_catalog_has_returns_true_for_known_and_false_for_unknown() -> None:
    manifest = _make_manifest("refund-policy")
    catalog = SkillCatalog(manifests=[manifest], loader=_EmptySkillLoader())

    assert catalog.has("refund-policy") is True
    assert catalog.has("unknown") is False


def test_skill_catalog_names_returns_stable_order() -> None:
    manifests = [
        _make_manifest("alpha"),
        _make_manifest("beta"),
        _make_manifest("gamma"),
    ]
    catalog = SkillCatalog(manifests=manifests, loader=_EmptySkillLoader())

    assert catalog.names() == ("alpha", "beta", "gamma")


def test_skill_catalog_iter_and_len() -> None:
    manifests = [_make_manifest("a"), _make_manifest("b")]
    catalog = SkillCatalog(manifests=manifests, loader=_EmptySkillLoader())

    assert len(catalog) == 2
    assert list(catalog) == manifests


def test_skill_catalog_empty() -> None:
    catalog = SkillCatalog(manifests=[], loader=_EmptySkillLoader())

    assert len(catalog) == 0
    assert catalog.names() == ()
    assert list(catalog) == []
    assert catalog.get("anything") is None
    assert catalog.has("anything") is False


def test_skill_catalog_load_raises_key_error_for_unknown_name() -> None:
    manifest = _make_manifest("refund-policy")
    catalog = SkillCatalog(manifests=[manifest], loader=_EmptySkillLoader())

    with pytest.raises(KeyError):
        asyncio.run(catalog.load("unknown"))


def test_skill_catalog_load_delegates_to_loader() -> None:
    loaded_skill = LoadedSkill(
        manifest=_make_manifest("refund-policy"),
        instructions="# Refund Policy",
        resources=(),
    )
    loader = _MemorySkillLoader(loaded_skill)
    catalog = SkillCatalog(manifests=[loaded_skill.manifest], loader=loader)

    result = asyncio.run(catalog.load("refund-policy"))

    assert result is loaded_skill
    assert loader.load_calls == ["refund-policy"]


def test_render_skills_system_prompt_includes_skill_metadata() -> None:
    manifests = (
        _make_manifest("refund-policy", "Handle refund questions."),
        _make_manifest("shipping-info", "Provide shipping details."),
    )
    context = SkillsSystemPromptContext(tool_name="activate_skill", skills=manifests)
    result = render_skills_system_prompt(
        template=(
            "<skills>{% for skill in skills %}"
            "<skill><name>{{ skill.name }}</name></skill>"
            "{% endfor %}</skills>"
        ),
        context=context,
    )

    assert "<name>refund-policy</name>" in result
    assert "<name>shipping-info</name>" in result


def test_render_loaded_skill_includes_instructions_and_resources() -> None:
    loaded_skill = LoadedSkill(
        manifest=_make_manifest("refund-policy"),
        instructions="# Refund Policy\n\nFollow these steps.",
        resources=(
            SkillResource(path="scripts/run.py"),
            SkillResource(path="references/policy.md"),
        ),
    )
    result = render_loaded_skill(loaded_skill)

    assert '<skill_content name="refund-policy">' in result
    assert "# Refund Policy" in result
    assert "Follow these steps." in result
    assert "Skill directory: /skills/refund-policy" in result
    assert (
        '<file path="scripts/run.py" '
        'read_path="/skills/refund-policy/scripts/run.py" />'
    ) in result
    assert (
        '<file path="references/policy.md" '
        'read_path="/skills/refund-policy/references/policy.md" />'
    ) in result
    assert "</skill_content>" in result


def test_render_loaded_skill_with_empty_resources() -> None:
    loaded_skill = LoadedSkill(
        manifest=_make_manifest("simple-skill"),
        instructions="Just do the thing.",
        resources=(),
    )
    result = render_loaded_skill(loaded_skill)

    assert '<skill_content name="simple-skill">' in result
    assert "Just do the thing." in result
    assert "<skill_resources>" in result


def test_filesystem_skill_loader_load_raises_key_error_for_unknown_name(
    tmp_path: Path,
) -> None:
    _write_skill(
        root=tmp_path,
        name="refund-policy",
        description="Handle refund questions.",
        body="# Refund Policy",
    )
    loader = FilesystemSkillLoader(roots=(tmp_path,), include_default_roots=False)

    async def scenario() -> None:
        await loader.discover()
        with pytest.raises(KeyError):
            await loader.load("nonexistent-skill")

    asyncio.run(scenario())


def test_filesystem_skill_loader_load_uses_cache_from_discover(
    tmp_path: Path,
) -> None:
    _write_skill(
        root=tmp_path,
        name="refund-policy",
        description="Handle refund questions.",
        body="# Refund Policy",
    )
    loader = FilesystemSkillLoader(roots=(tmp_path,), include_default_roots=False)

    async def scenario() -> None:
        manifests = await loader.discover()
        assert len(manifests) == 1

        loaded = await loader.load("refund-policy")
        assert loaded.manifest.name == "refund-policy"
        assert loaded.instructions == "# Refund Policy"

    asyncio.run(scenario())


class _MultiSkillLoader(SkillLoader):
    """Loader that exposes multiple skills for multi-activation tests."""

    def __init__(self, skills: list[LoadedSkill]) -> None:
        self._skills = {skill.manifest.name: skill for skill in skills}
        self.load_calls: list[str] = []

    async def discover(self) -> tuple[SkillManifest, ...]:
        return tuple(skill.manifest for skill in self._skills.values())

    async def load(self, name: str) -> LoadedSkill:
        self.load_calls.append(name)
        if name not in self._skills:
            raise KeyError(name)
        return self._skills[name]


def test_skills_shim_activates_multiple_different_skills_in_one_run() -> None:
    skill_a = LoadedSkill(
        manifest=SkillManifest(
            name="refund-policy",
            description="Handle refunds.",
            skill_file=Path("/skills/refund-policy/SKILL.md"),
            root=Path("/skills/refund-policy"),
        ),
        instructions="# Refund instructions",
        resources=(),
    )
    skill_b = LoadedSkill(
        manifest=SkillManifest(
            name="shipping-info",
            description="Handle shipping.",
            skill_file=Path("/skills/shipping-info/SKILL.md"),
            root=Path("/skills/shipping-info"),
        ),
        instructions="# Shipping instructions",
        resources=(),
    )
    loader = _MultiSkillLoader([skill_a, skill_b])
    model = _SequenceModel(
        [
            _assistant_response(
                None,
                tool_calls=[
                    _make_tool_call(
                        tool_id="call_1",
                        name="activate_skill",
                        arguments=json.dumps({"name": "refund-policy"}),
                    )
                ],
            ),
            _assistant_response(
                None,
                tool_calls=[
                    _make_tool_call(
                        tool_id="call_2",
                        name="activate_skill",
                        arguments=json.dumps({"name": "shipping-info"}),
                    )
                ],
            ),
            _assistant_response("done"),
        ]
    )
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="Support",
            model=model,
            instructions="You are a support assistant.",
            shims=(SkillsShim(loader=loader),),
        )
    )

    async def scenario() -> None:
        result = await agent.run("Help me with my order")

        assert result.final_output == "done"
        assert loader.load_calls == ["refund-policy", "shipping-info"]

        first_call_tools = model.call_options[0]["tools"]
        if not isinstance(first_call_tools, Tools):
            raise AssertionError("Expected skills tool registration.")
        first_tool_schema = first_call_tools.normalized_tools[0].schema
        assert "enum" not in first_tool_schema["parameters"]["properties"]["name"]
        assert first_call_tools.normalized_tools[0].args_type() is ActivateSkillInput

        first_activation = model.calls[1][-1]
        assert first_activation["name"] == "activate_skill"
        assert "# Refund instructions" in str(first_activation["content"])

        second_call_tools = model.call_options[1]["tools"]
        if not isinstance(second_call_tools, Tools):
            raise AssertionError("Expected cache-stable skills tool registration.")
        assert second_call_tools.normalized_tools[0].args_type() is ActivateSkillInput
        assert second_call_tools.normalized_tools[0].schema == first_tool_schema

        second_activation = model.calls[2][-1]
        assert second_activation["name"] == "activate_skill"
        assert "# Shipping instructions" in str(second_activation["content"])
        final_call_tools = model.call_options[2]["tools"]
        if not isinstance(final_call_tools, Tools):
            raise AssertionError("Expected cache-stable skills tool registration.")
        assert final_call_tools.normalized_tools[0].schema == first_tool_schema

        if agent.run_state is None:
            raise AssertionError("Expected persisted run state after completion.")
        assert isinstance(agent.run_state.shim_state, ShimState)
        assert agent.run_state.shim_state == {
            "skills:active-skill-names": ["refund-policy", "shipping-info"],
        }

    asyncio.run(scenario())


def test_skills_shim_returns_already_active_when_other_skills_remain() -> None:
    skill_a = LoadedSkill(
        manifest=SkillManifest(
            name="refund-policy",
            description="Handle refunds.",
            skill_file=Path("/skills/refund-policy/SKILL.md"),
            root=Path("/skills/refund-policy"),
        ),
        instructions="# Refund instructions",
        resources=(),
    )
    skill_b = LoadedSkill(
        manifest=SkillManifest(
            name="shipping-info",
            description="Handle shipping.",
            skill_file=Path("/skills/shipping-info/SKILL.md"),
            root=Path("/skills/shipping-info"),
        ),
        instructions="# Shipping instructions",
        resources=(),
    )
    loader = _MultiSkillLoader([skill_a, skill_b])
    model = _SequenceModel(
        [
            _assistant_response(
                None,
                tool_calls=[
                    _make_tool_call(
                        tool_id="call_1",
                        name="activate_skill",
                        arguments=json.dumps({"name": "refund-policy"}),
                    )
                ],
            ),
            _assistant_response(
                None,
                tool_calls=[
                    _make_tool_call(
                        tool_id="call_2",
                        name="activate_skill",
                        arguments=json.dumps({"name": "refund-policy"}),
                    )
                ],
            ),
            _assistant_response("done"),
        ]
    )
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="Support",
            model=model,
            instructions="You are a support assistant.",
            shims=(SkillsShim(loader=loader),),
        )
    )

    async def scenario() -> None:
        result = await agent.run("Help me with my order")

        assert result.final_output == "done"
        assert loader.load_calls == ["refund-policy"]

        first_call_tools = model.call_options[0]["tools"]
        if not isinstance(first_call_tools, Tools):
            raise AssertionError("Expected skills tool registration.")
        first_tool_schema = first_call_tools.normalized_tools[0].schema

        second_call_tools = model.call_options[1]["tools"]
        if not isinstance(second_call_tools, Tools):
            raise AssertionError("Expected cache-stable skills tool registration.")
        assert second_call_tools.normalized_tools[0].args_type() is ActivateSkillInput
        assert second_call_tools.normalized_tools[0].schema == first_tool_schema

        repeated_activation_result = model.calls[2][-1]
        assert repeated_activation_result["name"] == "activate_skill"
        assert repeated_activation_result["tool_call_id"] == "call_2"
        assert "Skill `refund-policy` is already active in this run." in str(
            repeated_activation_result["content"]
        )
        assert (
            "call `activate_skill` again only if its full instructions are missing"
            in str(repeated_activation_result["content"])
        )

        if agent.run_state is None:
            raise AssertionError("Expected persisted run state after completion.")
        assert agent.run_state.shim_state == {
            "skills:active-skill-names": ["refund-policy"],
        }

    asyncio.run(scenario())


def test_discover_skill_catalog_returns_shared_catalog(tmp_path: Path) -> None:
    _write_skill(
        root=tmp_path,
        name="refund-policy",
        description="Handle refund questions.",
        body="# Refund Policy",
    )
    loader = FilesystemSkillLoader(roots=(tmp_path,), include_default_roots=False)

    async def scenario() -> None:
        catalog = await discover_skill_catalog(loader)

        assert isinstance(catalog, SkillCatalog)
        assert catalog.names() == ("refund-policy",)
        manifest = catalog.get("refund-policy")
        assert manifest is not None
        assert manifest.root == (tmp_path / "refund-policy").resolve()
        loaded = await catalog.load("refund-policy")
        assert loaded.instructions == "# Refund Policy"

    asyncio.run(scenario())


def test_skills_shim_reuses_shared_catalog_without_rediscovery() -> None:
    loaded_skill = LoadedSkill(
        manifest=_make_manifest("refund-policy"),
        instructions="# Refund Policy",
        resources=(),
    )
    loader = _MemorySkillLoader(loaded_skill)
    model = _SequenceModel([_assistant_response("done")])

    async def scenario() -> None:
        catalog = await discover_skill_catalog(loader)
        assert loader.discover_calls == 1

        agent = DefaultAgent(
            descriptor=AgentDescriptor(
                name="Support",
                model=model,
                instructions="You are a support assistant.",
                shims=(SkillsShim(catalog=catalog),),
            )
        )
        result = await agent.run("Hello")

        assert result.final_output == "done"
        # The shim consumes the shared catalog and does not discover again.
        assert loader.discover_calls == 1
        system_prompt = str(model.calls[0][0]["content"])
        assert "<name>refund-policy</name>" in system_prompt

    asyncio.run(scenario())


def test_skills_shim_rejects_loader_and_catalog_together() -> None:
    catalog = SkillCatalog(manifests=[], loader=_EmptySkillLoader())

    with pytest.raises(ValueError, match="loader or catalog, not both"):
        SkillsShim(loader=_EmptySkillLoader(), catalog=catalog)


def test_skills_shim_active_skill_names_reads_persisted_state() -> None:
    skill_a = LoadedSkill(
        manifest=_make_manifest("refund-policy"),
        instructions="# Refund instructions",
        resources=(),
    )
    skill_b = LoadedSkill(
        manifest=_make_manifest("shipping-info"),
        instructions="# Shipping instructions",
        resources=(),
    )
    loader = _MultiSkillLoader([skill_a, skill_b])
    model = _SequenceModel(
        [
            _assistant_response(
                None,
                tool_calls=[
                    _make_tool_call(
                        tool_id="call_1",
                        name="activate_skill",
                        arguments=json.dumps({"name": "refund-policy"}),
                    )
                ],
            ),
            _assistant_response(
                None,
                tool_calls=[
                    _make_tool_call(
                        tool_id="call_2",
                        name="activate_skill",
                        arguments=json.dumps({"name": "shipping-info"}),
                    )
                ],
            ),
            _assistant_response("done"),
        ]
    )
    shim = SkillsShim(loader=loader)
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="Support",
            model=model,
            instructions="You are a support assistant.",
            shims=(shim,),
        )
    )

    async def scenario() -> None:
        await agent.run("Help me with my order")

        assert agent.run_state is not None
        assert shim.active_skill_names(agent.run_state) == (
            "refund-policy",
            "shipping-info",
        )

    asyncio.run(scenario())


def test_skills_shim_active_skill_names_empty_before_activation() -> None:
    shim = SkillsShim(loader=_EmptySkillLoader())
    state = RunState(instructions=None, history=[], responses=[])

    assert shim.active_skill_names(state) == ()


def test_skills_shim_active_skill_names_honors_custom_shim_name() -> None:
    state = RunState(instructions=None, history=[], responses=[])
    state.shim_state["docs:active-skill-names"] = ["report-generator"]
    shim = SkillsShim(loader=_EmptySkillLoader(), name="docs")

    assert shim.active_skill_names(state) == ("report-generator",)


@pytest.mark.parametrize("skills_first", [False, True])
def test_active_skill_reloads_on_demand_after_compaction_and_json_restore(
    skills_first: bool,
) -> None:
    async def scenario() -> None:
        loaded = LoadedSkill(
            manifest=SkillManifest(
                name="report",
                description="Write reports.",
                skill_file=Path("/skills/report/SKILL.md"),
                root=Path("/skills/report"),
            ),
            instructions="First read all evidence.\n"
            + "Keep every instruction.\n" * 100,
            resources=(SkillResource(path="references/format.md"),),
        )
        loader = _MemorySkillLoader(loaded)
        shim = SkillsShim(loader=loader, name="report-skills")
        activation = _assistant_response(
            None,
            tool_calls=[
                _make_tool_call(
                    tool_id="activate",
                    arguments='{"name":"report"}',
                    name="activate_skill",
                ),
                _make_tool_call(
                    tool_id="duplicate",
                    arguments='{"name":"report"}',
                    name="activate_skill",
                ),
            ],
        )
        model = _SequenceModel([activation, _assistant_response("working")])
        agent = DefaultAgent(
            descriptor=AgentDescriptor(name="Writer", model=model, shims=(shim,))
        )
        await agent.run("Write a report")
        state = agent.run_state
        assert state is not None
        assert loader.load_calls == ["report"]
        payload = render_loaded_skill(loaded)
        compaction = CompactionShim(
            CompactionShimConfig(context_window=50_000, trigger_tokens=10_000),
            DefaultCompactor(
                DefaultCompactorConfig(
                    keep_recent_tokens=1, keep_recent_messages=1, summary_max_tokens=100
                )
            ),
        )
        shims = (shim, compaction) if skills_first else (compaction, shim)

        for cycle in range(2):
            # A committed state does not change, so the test continues on a branch.
            state = state.branch()
            state.append_history_items(
                [{"role": "assistant", "content": "evidence " * 10_000}]
            )
            snapshot = AgentSnapshot.capture(
                agent_id=AgentId.from_values("writer", "main"), run_state=state
            )
            state = AgentSnapshot.from_json(
                json.loads(snapshot.model_dump_json())
            ).to_run_state()
            resumed_model = _SequenceModel(
                [
                    _assistant_response(
                        "Task progress; use the report skill when needed."
                    ),
                    _assistant_response("Continue without the skill."),
                    activation,
                    _assistant_response("done"),
                    _assistant_response("checked"),
                ]
            )
            resumed = DefaultAgent(
                descriptor=AgentDescriptor(
                    name="Writer", model=resumed_model, shims=shims
                ),
                run_state=state,
            )
            await resumed.run("Continue")
            state = resumed.run_state
            assert state is not None
            summaries = [item for item in state.history if is_summary_item(item)]
            assert len(summaries) == 1
            assert is_internal_message(summaries[0])
            summary = str(summaries[0])
            assert "<previously_used_skills>" not in summary
            assert "Write reports." not in summary
            assert "/skills/report" not in summary
            assert all(
                payload not in str(message.get("content", ""))
                for message in resumed_model.calls[1]
            )
            assert loader.load_calls == ["report"] * (cycle + 1)
            assert str(state.instructions).count("<name>report</name>") == 1

            # Activation reloads the full payload once, despite two calls in one
            # response. A later ordinary turn keeps the existing request prefix.
            await resumed.run("Use the report skill again")
            await resumed.run("Check the result")
            state = resumed.run_state
            assert state is not None
            assert shim.active_skill_names(state) == ("report",)
            assert loader.load_calls == ["report"] * (cycle + 2)
            assert (
                sum(
                    str(message.get("content", "")).count(payload)
                    for message in resumed_model.calls[3]
                )
                == 1
            )
            assert (
                resumed_model.calls[4][: len(resumed_model.calls[3])]
                == resumed_model.calls[3]
            )
            assert not any(
                is_internal_message(item) and not is_summary_item(item)
                for item in state.history
            )

        helper_model = _SequenceModel([_assistant_response("helper")])
        helper = DefaultAgent(
            descriptor=AgentDescriptor(name="Helper", model=helper_model, shims=shims)
        )
        await helper.run("Separate task")
        assert payload not in str(helper_model.calls)
        assert "<previously_used_skills>" not in str(helper_model.calls)

    asyncio.run(scenario())


@pytest.mark.parametrize("use_skill_system_prompt", [False, True])
def test_active_skill_in_system_instructions_is_not_loaded_twice(
    use_skill_system_prompt: bool,
) -> None:
    async def scenario() -> None:
        loaded = LoadedSkill(
            manifest=SkillManifest(
                name="report",
                description="Write reports.",
                skill_file=Path("/skills/report/SKILL.md"),
                root=Path("/skills/report"),
            ),
            instructions="Read the evidence before writing.",
            resources=(),
        )
        payload = render_loaded_skill(loaded)
        system_prompt = f"Help the user.\n\n{payload}\n\nCite the evidence."
        state = RunState(
            instructions="Help the user." if use_skill_system_prompt else system_prompt,
            history=[],
            responses=[],
            turn_count=0 if use_skill_system_prompt else 3,
        )
        state.shim_state["skills:active-skill-names"] = ["report"]
        snapshot = AgentSnapshot.capture(
            agent_id=AgentId.from_values("writer", "main"), run_state=state
        )
        state = AgentSnapshot.from_json(
            json.loads(snapshot.model_dump_json())
        ).to_run_state()
        model = _SequenceModel(
            [
                _assistant_response("continue"),
                _assistant_response(
                    None,
                    tool_calls=[
                        _make_tool_call(
                            tool_id="preloaded",
                            name="activate_skill",
                            arguments='{"name":"report"}',
                        )
                    ],
                ),
                _assistant_response("done"),
            ]
        )
        loader = _MemorySkillLoader(loaded)
        agent = DefaultAgent(
            descriptor=AgentDescriptor(
                name="Writer",
                model=model,
                shims=(
                    SkillsShim(
                        loader=loader,
                        system_prompt=(
                            system_prompt if use_skill_system_prompt else None
                        ),
                    ),
                ),
            ),
            run_state=state,
        )

        await agent.run("Continue")
        assert loader.load_calls == []
        await agent.run("Check")

        for messages in model.calls:
            assert (
                sum(
                    str(message.get("content", "")).count(payload)
                    for message in messages
                )
                == 1
            )
        assert not any(is_internal_message(item) for item in state.history)
        assert "already active" in str(model.calls[-1][-1]["content"])

    asyncio.run(scenario())


def test_missing_active_skill_does_not_inject_recovery_content() -> None:
    async def scenario() -> None:
        state = RunState(instructions="Help", history=[], responses=[])
        state.shim_state["skills:active-skill-names"] = ["removed"]
        model = _SequenceModel(
            [_assistant_response("continue"), _assistant_response("done")]
        )
        agent = DefaultAgent(
            descriptor=AgentDescriptor(
                name="Writer",
                model=model,
                shims=(SkillsShim(loader=_EmptySkillLoader()),),
            ),
            run_state=state,
        )
        await agent.run("Continue")
        await agent.run("Check")
        result_state = agent.run_state
        assert result_state is not None
        notices = [item for item in result_state.history if is_internal_message(item)]
        assert notices == []
        assert result_state.shim_state["skills:active-skill-names"] == ["removed"]
        assert model.calls[1][: len(model.calls[0])] == model.calls[0]

    asyncio.run(scenario())


def test_missing_large_active_skill_does_not_trigger_compaction_or_load() -> None:
    async def scenario() -> None:
        loaded = LoadedSkill(
            manifest=SkillManifest(
                name="large",
                description="Complete guidance.",
                skill_file=Path("/skills/large/SKILL.md"),
                root=Path("/skills/large"),
            ),
            instructions="x" * 180_000,
            resources=(),
        )
        state = RunState(
            instructions="Help",
            responses=[],
            turn_count=3,
            history=[
                {"role": "user", "content": "old " * 20_000},
                {"role": "assistant", "content": "working"},
            ],
        )
        state.shim_state["skills:active-skill-names"] = ["large"]
        loader = _MemorySkillLoader(loaded)
        model = _SequenceModel([_assistant_response("done")])
        agent = DefaultAgent(
            descriptor=AgentDescriptor(
                name="Writer",
                model=model,
                shims=(
                    SkillsShim(loader=loader),
                    CompactionShim(
                        CompactionShimConfig(
                            context_window=100_000, trigger_tokens=60_000
                        ),
                        DefaultCompactor(
                            DefaultCompactorConfig(
                                keep_recent_tokens=1,
                                keep_recent_messages=1,
                                summary_max_tokens=100,
                            )
                        ),
                    ),
                ),
            ),
            run_state=state,
        )

        await agent.run("Continue")

        assert len(model.calls) == 1
        assert loader.load_calls == []
        assert not any(is_summary_item(message) for message in model.calls[0])
        assert loaded.instructions not in str(model.calls[0])

    asyncio.run(scenario())


def test_skill_can_reload_when_final_transform_hides_its_instructions() -> None:
    class HideSkillContent(Shim):
        @property
        def name(self) -> str:
            return "hide-skill-content"

        async def transform_messages(
            self, turn: PreparedTurn, messages: list[MessageDict]
        ) -> list[MessageDict] | None:
            del turn

            return [
                (
                    {**message, "content": "Skill content omitted from this request."}
                    if message.get("role") == "tool"
                    and message.get("name") == "activate_skill"
                    else message
                )
                for message in messages
            ]

    async def scenario() -> None:
        loaded = LoadedSkill(
            manifest=_make_manifest("report"),
            instructions="Use evidence.",
            resources=(),
        )
        loader = _MemorySkillLoader(loaded)
        activation = _assistant_response(
            None,
            tool_calls=[
                _make_tool_call(
                    tool_id="activate",
                    name="activate_skill",
                    arguments='{"name":"report"}',
                )
            ],
        )
        model = _SequenceModel([activation, activation, _assistant_response("done")])
        agent = DefaultAgent(
            descriptor=AgentDescriptor(
                name="Writer",
                model=model,
                shims=(SkillsShim(loader=loader), HideSkillContent()),
            )
        )
        await agent.run("Write a report")
        state = agent.run_state
        assert state is not None
        payload = render_loaded_skill(loaded)

        # Both requested loads reach authoritative history even though the
        # transform removes each payload before the next model call.
        assert (
            sum(
                isinstance(item, dict) and item.get("content") == payload
                for item in state.history
            )
            == 2
        )
        assert loader.load_calls == ["report"]
        assert all(
            payload not in str(message.get("content", ""))
            for message in model.calls[-1]
        )

    asyncio.run(scenario())


def test_skill_load_failure_does_not_block_a_later_activation() -> None:
    class FailingOnceLoader(_MemorySkillLoader):
        async def load(self, name: str) -> LoadedSkill:
            if not self.load_calls:
                self.load_calls.append(name)
                raise OSError("Skill source temporarily unavailable")

            return await super().load(name)

    async def scenario() -> None:
        loaded = LoadedSkill(
            manifest=_make_manifest("report"),
            instructions="Use evidence.",
            resources=(),
        )
        loader = FailingOnceLoader(loaded)
        activation = _assistant_response(
            None,
            tool_calls=[
                _make_tool_call(
                    tool_id="activate",
                    name="activate_skill",
                    arguments='{"name":"report"}',
                )
            ],
        )
        model = _SequenceModel([activation, activation, _assistant_response("done")])
        shim = SkillsShim(loader=loader)
        agent = DefaultAgent(
            descriptor=AgentDescriptor(name="Writer", model=model, shims=(shim,))
        )
        await agent.run("Write a report")

        # The failed load returns a sanitized tool result, so the model can retry
        # in the same run.
        assert (
            model.calls[1][-1].get("content") == "Error: Tool 'activate_skill' failed."
        )

        state = agent.run_state
        assert state is not None
        assert shim.active_skill_names(state) == ("report",)
        assert loader.load_calls == ["report", "report"]
        assert any(
            message.get("content") == render_loaded_skill(loaded)
            for message in model.calls[-1]
        )

    asyncio.run(scenario())


def test_active_skill_tool_policy_survives_missing_instructions(tmp_path: Path) -> None:
    async def scenario() -> None:
        loaded = LoadedSkill(
            manifest=SkillManifest(
                name="reader",
                description="Read documents.",
                skill_file=Path("/skills/reader/SKILL.md"),
                root=Path("/skills/reader"),
                tools=("read", "activate_skill"),
                disallowed_tools=("write",),
            ),
            instructions="Read evidence before answering.",
            resources=(),
        )
        state = RunState(instructions="Help", history=[], responses=[], turn_count=3)
        state.shim_state["skills:active-skill-names"] = ["reader"]
        model = _SequenceModel(
            [
                _assistant_response(
                    None,
                    tool_calls=[
                        _make_tool_call(
                            tool_id="reload",
                            name="activate_skill",
                            arguments='{"name":"reader"}',
                        )
                    ],
                ),
                _assistant_response("done"),
            ]
        )
        agent = DefaultAgent(
            descriptor=AgentDescriptor(
                name="Reader",
                model=model,
                shims=(
                    HarnessToolsShim(
                        (read_tool(cwd=tmp_path), write_tool(cwd=tmp_path))
                    ),
                    SkillsShim(loader=_MemorySkillLoader(loaded)),
                ),
            ),
            run_state=state,
        )
        await agent.run("Read the documents")
        assert all(
            _tool_option_names(options["tools"]) == ["read", "activate_skill"]
            for options in model.call_options
        )
        assert any(
            message.get("content") == render_loaded_skill(loaded)
            for message in model.calls[-1]
        )

    asyncio.run(scenario())


def test_skills_shim_does_not_describe_skills_without_its_tool() -> None:
    skill = LoadedSkill(
        manifest=SkillManifest(
            name="refund-policy",
            description="Refund rules.",
            skill_file=Path("/skills/refund-policy/SKILL.md"),
            root=Path("/skills/refund-policy"),
        ),
        instructions="Check the date.",
        resources=(),
    )
    model = _SequenceModel([_assistant_response("done")])

    # The second shim removes the tool after the skills shim added it.
    agent = DefaultAgent(
        descriptor=AgentDescriptor(
            name="Support",
            model=model,
            instructions="You are a support assistant.",
            shims=(
                SkillsShim(loader=_MemorySkillLoader(skill)),
                ExcludeToolsShim(names=["activate_skill"]),
            ),
        )
    )
    asyncio.run(agent.run("Hello."))

    assert model.calls[0][0]["content"] == "You are a support assistant."

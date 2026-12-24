import asyncio
from pathlib import Path

import pytest

from agentlane.harness.tools import (
    AllOfToolPermissionPolicy,
    PathRule,
    PathRulesToolPermissionPolicy,
    PathScopeToolPermissionPolicy,
    SideEffectApprovalToolPermissionPolicy,
    ToolOperation,
    ToolPermissionDecision,
    ToolPermissionGrant,
    ToolPermissionGrantPolicy,
    ToolPermissionOutcome,
    ToolPermissionRequest,
    WorkspaceToolPermissionPolicy,
    evaluate_tool_permission,
    find_tool,
    format_tool_permission_result,
    grep_tool,
    parse_tool_permission_grants,
    workspace_tool_policy,
)
from agentlane.models import ToolExecutionContext

from .tools_test_utils import run_tool


def _request(
    *,
    tool_name: str = "read",
    operation: ToolOperation = ToolOperation.READ_FILE,
    cwd: Path,
    path: Path | None = None,
    command: str | None = None,
) -> ToolPermissionRequest:
    return ToolPermissionRequest(
        tool_name=tool_name,
        operation=operation,
        cwd=cwd,
        path=path,
        command=command,
    )


def test_workspace_permission_policy_allows_paths_inside_root(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = workspace / "notes.txt"
    target.write_text("notes", encoding="utf-8")
    policy = WorkspaceToolPermissionPolicy(workspace)

    decision = policy.check(_request(cwd=workspace, path=target))

    assert decision.outcome == ToolPermissionOutcome.ALLOW


def test_evaluate_tool_permission_applies_explicit_context(
    tmp_path: Path,
) -> None:
    seen: list[ToolPermissionRequest] = []

    class RecordingPolicy:
        def check(
            self,
            request: ToolPermissionRequest,
        ) -> ToolPermissionDecision:
            seen.append(request)
            return ToolPermissionDecision.allow()

    error = asyncio.run(
        evaluate_tool_permission(
            _request(cwd=tmp_path, path=tmp_path / "notes.txt"),
            policy=RecordingPolicy(),
            context=ToolExecutionContext(
                run_id="assistant-agent:session-1",
                agent_name="Reviewer",
                tool_call_id="call_1",
                metadata={"surface": "cli"},
            ),
        )
    )

    assert error is None
    assert seen[0].run_id == "assistant-agent:session-1"
    assert seen[0].agent_name == "Reviewer"
    assert seen[0].tool_call_id == "call_1"
    assert seen[0].metadata == {"surface": "cli"}


def test_evaluate_tool_permission_preserves_explicit_request_fields(
    tmp_path: Path,
) -> None:
    seen: list[ToolPermissionRequest] = []

    class RecordingPolicy:
        def check(
            self,
            request: ToolPermissionRequest,
        ) -> ToolPermissionDecision:
            seen.append(request)
            return ToolPermissionDecision.allow()

    error = asyncio.run(
        evaluate_tool_permission(
            ToolPermissionRequest(
                tool_name="read",
                operation=ToolOperation.READ_FILE,
                cwd=tmp_path,
                path=tmp_path / "notes.txt",
                run_id="explicit-run",
                metadata={"surface": "app"},
            ),
            policy=RecordingPolicy(),
            context=ToolExecutionContext(
                run_id="context-run",
                agent_name="Reviewer",
                tool_call_id="call_1",
                metadata={"surface": "cli"},
            ),
        )
    )

    assert error is None
    assert seen[0] == ToolPermissionRequest(
        tool_name="read",
        operation=ToolOperation.READ_FILE,
        cwd=tmp_path,
        path=tmp_path / "notes.txt",
        run_id="explicit-run",
        agent_name="Reviewer",
        tool_call_id="call_1",
        metadata={"surface": "app"},
    )


def test_evaluate_tool_permission_merges_request_and_context_metadata(
    tmp_path: Path,
) -> None:
    seen: list[ToolPermissionRequest] = []

    class RecordingPolicy:
        def check(
            self,
            request: ToolPermissionRequest,
        ) -> ToolPermissionDecision:
            seen.append(request)
            return ToolPermissionDecision.allow()

    error = asyncio.run(
        evaluate_tool_permission(
            ToolPermissionRequest(
                tool_name="read",
                operation=ToolOperation.READ_FILE,
                cwd=tmp_path,
                path=tmp_path / "notes.txt",
                metadata={"actor": "skill-x", "surface": "tool"},
            ),
            policy=RecordingPolicy(),
            context=ToolExecutionContext(
                run_id="context-run",
                agent_name="Reviewer",
                tool_call_id="call_1",
                metadata={"surface": "cli", "session": "local"},
            ),
        )
    )

    assert error is None
    assert seen[0].metadata == {
        "actor": "skill-x",
        "surface": "tool",
        "session": "local",
    }


def test_workspace_permission_policy_denies_paths_outside_root(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside.txt"
    workspace.mkdir()
    outside.write_text("secret", encoding="utf-8")
    policy = WorkspaceToolPermissionPolicy(workspace)

    decision = policy.check(_request(cwd=workspace, path=outside))

    assert decision.outcome == ToolPermissionOutcome.DENY


def test_workspace_permission_policy_denies_symlink_escape(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    link = workspace / "outside-link"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")
    policy = WorkspaceToolPermissionPolicy(workspace)

    decision = policy.check(_request(cwd=workspace, path=link / "secret.txt"))

    assert decision.outcome == ToolPermissionOutcome.DENY


def test_workspace_permission_policy_can_restrict_operations(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    policy = WorkspaceToolPermissionPolicy(
        workspace,
        allowed_operations=(ToolOperation.READ_FILE,),
    )

    decision = policy.check(
        _request(
            tool_name="write",
            operation=ToolOperation.CREATE_FILE,
            cwd=workspace,
            path=workspace / "notes.txt",
        )
    )

    assert decision.outcome == ToolPermissionOutcome.DENY


def test_workspace_permission_policy_denies_command_without_explicit_grant(
    tmp_path: Path,
) -> None:
    policy = WorkspaceToolPermissionPolicy(tmp_path)

    decision = policy.check(
        _request(
            tool_name="bash",
            operation=ToolOperation.EXECUTE_COMMAND,
            cwd=tmp_path,
        )
    )

    assert decision.outcome == ToolPermissionOutcome.DENY


def test_workspace_permission_policy_allows_command_with_explicit_grant(
    tmp_path: Path,
) -> None:
    policy = WorkspaceToolPermissionPolicy(
        tmp_path,
        allowed_operations=(ToolOperation.EXECUTE_COMMAND,),
    )

    decision = policy.check(
        _request(
            tool_name="bash",
            operation=ToolOperation.EXECUTE_COMMAND,
            cwd=tmp_path,
        )
    )

    assert decision.outcome == ToolPermissionOutcome.ALLOW


def test_path_scope_permission_policy_allows_workspace_and_outside_file(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    outside_file = tmp_path / "brief.md"
    workspace.mkdir()
    outside_file.write_text("review me", encoding="utf-8")
    policy = PathScopeToolPermissionPolicy((workspace, outside_file))

    workspace_decision = policy.check(
        _request(
            cwd=workspace,
            path=workspace / "notes.txt",
        )
    )
    outside_decision = policy.check(
        _request(
            cwd=workspace,
            path=outside_file,
        )
    )

    assert workspace_decision.outcome == ToolPermissionOutcome.ALLOW
    assert outside_decision.outcome == ToolPermissionOutcome.ALLOW


def test_path_scope_permission_policy_denies_unapproved_sibling_file(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    approved_file = tmp_path / "approved.md"
    sibling_file = tmp_path / "private.md"
    workspace.mkdir()
    approved_file.write_text("approved", encoding="utf-8")
    sibling_file.write_text("private", encoding="utf-8")
    policy = PathScopeToolPermissionPolicy((workspace, approved_file))

    decision = policy.check(
        _request(
            cwd=workspace,
            path=sibling_file,
        )
    )

    assert decision.outcome == ToolPermissionOutcome.DENY


def test_path_scope_permission_policy_allows_outside_directory_descendants(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    outside_dir = tmp_path / "approved"
    workspace.mkdir()
    outside_dir.mkdir()
    nested = outside_dir / "nested" / "brief.md"
    policy = PathScopeToolPermissionPolicy((workspace, outside_dir))

    decision = policy.check(
        _request(
            tool_name="write",
            operation=ToolOperation.CREATE_FILE,
            cwd=workspace,
            path=nested,
        )
    )

    assert decision.outcome == ToolPermissionOutcome.ALLOW


def test_path_scope_permission_policy_limits_existing_file_to_exact_path(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    outside_file = tmp_path / "approved.md"
    workspace.mkdir()
    outside_file.write_text("approved", encoding="utf-8")
    policy = PathScopeToolPermissionPolicy((workspace, outside_file))

    decision = policy.check(
        _request(
            cwd=workspace,
            path=outside_file / "nested.md",
        )
    )

    assert decision.outcome == ToolPermissionOutcome.DENY


def test_path_scope_permission_policy_allows_exact_non_existing_path(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    future_file = tmp_path / "approved.md"
    workspace.mkdir()
    policy = PathScopeToolPermissionPolicy((workspace, future_file))

    exact_decision = policy.check(
        _request(
            tool_name="write",
            operation=ToolOperation.CREATE_FILE,
            cwd=workspace,
            path=future_file,
        )
    )
    child_decision = policy.check(
        _request(
            tool_name="write",
            operation=ToolOperation.CREATE_FILE,
            cwd=workspace,
            path=future_file / "nested.md",
        )
    )

    assert exact_decision.outcome == ToolPermissionOutcome.ALLOW
    assert child_decision.outcome == ToolPermissionOutcome.DENY


def test_path_scope_permission_policy_empty_paths_denies_path_operations(
    tmp_path: Path,
) -> None:
    policy = PathScopeToolPermissionPolicy(())

    decision = policy.check(
        _request(
            cwd=tmp_path,
            path=tmp_path / "notes.txt",
        )
    )

    assert decision.outcome == ToolPermissionOutcome.DENY


def test_path_scope_permission_policy_can_restrict_operations(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    policy = PathScopeToolPermissionPolicy(
        (workspace,),
        allowed_operations=(ToolOperation.READ_FILE,),
    )

    decision = policy.check(
        _request(
            tool_name="write",
            operation=ToolOperation.CREATE_FILE,
            cwd=workspace,
            path=workspace / "notes.txt",
        )
    )

    assert decision.outcome == ToolPermissionOutcome.DENY


def test_path_scope_permission_policy_requires_explicit_command_grant(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    denied_policy = PathScopeToolPermissionPolicy((workspace,))
    allowed_policy = PathScopeToolPermissionPolicy(
        (workspace,),
        allowed_operations=(ToolOperation.EXECUTE_COMMAND,),
    )

    denied_decision = denied_policy.check(
        _request(
            tool_name="bash",
            operation=ToolOperation.EXECUTE_COMMAND,
            cwd=workspace,
        )
    )
    allowed_decision = allowed_policy.check(
        _request(
            tool_name="bash",
            operation=ToolOperation.EXECUTE_COMMAND,
            cwd=workspace,
        )
    )

    assert denied_decision.outcome == ToolPermissionOutcome.DENY
    assert allowed_decision.outcome == ToolPermissionOutcome.ALLOW


_READ = (ToolOperation.READ_FILE, ToolOperation.SEARCH_FILES)
_WRITE = (*_READ, ToolOperation.CREATE_FILE, ToolOperation.OVERWRITE_FILE)


def _peer_layout(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create shared data, two publication folders, and two scratch folders."""
    for folder in ("data", "published/peer-1", "published/peer-2"):
        (tmp_path / folder).mkdir(parents=True)
    for folder in ("scratch/peer-1", "scratch/peer-2"):
        (tmp_path / folder).mkdir(parents=True)

    return tmp_path / "data", tmp_path / "published", tmp_path / "scratch"


def _peer_rules(tmp_path: Path) -> PathRulesToolPermissionPolicy:
    data, published, scratch = _peer_layout(tmp_path)

    return PathRulesToolPermissionPolicy(
        [
            PathRule(data, _READ),
            PathRule(published, _READ),
            PathRule(published / "peer-1", _WRITE),
            PathRule(scratch / "peer-1", _WRITE),
        ]
    )


def test_path_rules_use_the_most_specific_rule(tmp_path: Path) -> None:
    policy = _peer_rules(tmp_path)
    published = tmp_path / "published"

    own = policy.check(
        _request(
            operation=ToolOperation.CREATE_FILE,
            cwd=tmp_path,
            path=published / "peer-1" / "report.md",
        )
    )
    other_write = policy.check(
        _request(
            operation=ToolOperation.CREATE_FILE,
            cwd=tmp_path,
            path=published / "peer-2" / "report.md",
        )
    )
    other_read = policy.check(
        _request(cwd=tmp_path, path=published / "peer-2" / "report.md")
    )

    assert own.outcome == ToolPermissionOutcome.ALLOW
    assert other_write.outcome == ToolPermissionOutcome.DENY
    assert other_read.outcome == ToolPermissionOutcome.ALLOW


def test_path_rules_deny_paths_that_no_rule_covers(tmp_path: Path) -> None:
    policy = _peer_rules(tmp_path)

    decision = policy.check(
        _request(cwd=tmp_path, path=tmp_path / "scratch" / "peer-2" / "notes.md")
    )

    assert decision.outcome == ToolPermissionOutcome.DENY


def test_path_rule_without_operations_denies_a_subtree(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    (workspace / "secrets").mkdir(parents=True)
    policy = PathRulesToolPermissionPolicy(
        [PathRule(workspace, _WRITE), PathRule(workspace / "secrets", ())]
    )

    inside = policy.check(_request(cwd=workspace, path=workspace / "notes.md"))
    secret = policy.check(
        _request(cwd=workspace, path=workspace / "secrets" / "key.txt")
    )

    assert inside.outcome == ToolPermissionOutcome.ALLOW
    assert secret.outcome == ToolPermissionOutcome.DENY


def test_path_rule_without_operations_closes_a_subtree_for_searches(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    for folder in ("notes", "secrets"):
        (workspace / folder).mkdir(parents=True)
        (workspace / folder / "file.txt").write_text(f"needle in {folder}\n")
    policy = PathRulesToolPermissionPolicy(
        [PathRule(workspace, _READ), PathRule(workspace / "secrets", ())]
    )
    grep = grep_tool(cwd=workspace, permissions=policy)
    find = find_tool(cwd=workspace, permissions=policy)

    # A search from the parent would read the closed folder too.
    for result in (
        run_tool(grep, pattern="needle", path="."),
        run_tool(find, pattern="**/*.txt", path="."),
    ):
        assert result.startswith("permission denied")
        assert "file.txt" not in result

    # The rest of the workspace stays searchable.
    assert "needle in notes" in run_tool(grep, pattern="needle", path="notes")


def test_path_rules_do_not_block_searches_for_missing_or_searchable_paths(
    tmp_path: Path,
) -> None:
    (tmp_path / "published" / "peer-1").mkdir(parents=True)
    policy = PathRulesToolPermissionPolicy(
        [
            PathRule(tmp_path, _READ),
            PathRule(tmp_path / "published" / "peer-1", _WRITE),
            PathRule(tmp_path / "missing", ()),
        ]
    )

    decision = policy.check(
        _request(operation=ToolOperation.SEARCH_FILES, cwd=tmp_path, path=tmp_path)
    )

    assert decision.outcome == ToolPermissionOutcome.ALLOW


@pytest.mark.parametrize("operations", [(), _READ, _WRITE])
def test_path_rule_for_a_missing_directory_is_not_opened_by_a_broader_rule(
    tmp_path: Path, operations: tuple[ToolOperation, ...]
) -> None:
    policy = PathRulesToolPermissionPolicy(
        [PathRule(tmp_path, _WRITE), PathRule(tmp_path / "future", operations)]
    )

    def create(path: Path) -> ToolPermissionOutcome:
        return policy.check(
            _request(operation=ToolOperation.CREATE_FILE, cwd=tmp_path, path=path)
        ).outcome

    # Only the exact path gets the operations of the rule.
    can_write = operations == _WRITE
    expected = ToolPermissionOutcome.ALLOW if can_write else ToolPermissionOutcome.DENY
    assert create(tmp_path / "future") == expected
    assert create(tmp_path / "future" / "sub" / "x.txt") == ToolPermissionOutcome.DENY

    # The rule covers the directory after it exists.
    (tmp_path / "future").mkdir()
    assert create(tmp_path / "future" / "sub" / "x.txt") == expected


def test_path_rules_follow_symlinks_to_the_target_rule(tmp_path: Path) -> None:
    policy = _peer_rules(tmp_path)
    link = tmp_path / "scratch" / "peer-1" / "data-link"
    link.symlink_to(tmp_path / "data", target_is_directory=True)

    # The link is inside writable scratch, but its target is read-only data.
    decision = policy.check(
        _request(
            operation=ToolOperation.OVERWRITE_FILE,
            cwd=tmp_path,
            path=link / "records.csv",
        )
    )

    assert decision.outcome == ToolPermissionOutcome.DENY


def test_path_rules_deny_non_path_operations_unless_allowed(tmp_path: Path) -> None:
    rules = [PathRule(tmp_path, _WRITE)]
    command = _request(
        tool_name="bash",
        operation=ToolOperation.EXECUTE_COMMAND,
        cwd=tmp_path,
        command="pytest",
    )

    denied = PathRulesToolPermissionPolicy(rules).check(command)
    allowed = PathRulesToolPermissionPolicy(
        rules,
        allowed_non_path_operations=(ToolOperation.EXECUTE_COMMAND,),
    ).check(command)

    assert denied.outcome == ToolPermissionOutcome.DENY
    assert allowed.outcome == ToolPermissionOutcome.ALLOW


def test_path_rules_combine_with_grants_and_approval(tmp_path: Path) -> None:
    data, work = tmp_path / "data", tmp_path / "work"
    data.mkdir()
    work.mkdir()

    # The combination documented in the permissions guide.
    policy = AllOfToolPermissionPolicy(
        [
            PathRulesToolPermissionPolicy(
                [
                    PathRule(data, [ToolOperation.READ_FILE]),
                    PathRule(
                        work, [ToolOperation.READ_FILE, ToolOperation.CREATE_FILE]
                    ),
                ],
                allowed_non_path_operations=[ToolOperation.EXECUTE_COMMAND],
            ),
            ToolPermissionGrantPolicy(
                [
                    ToolPermissionGrant.all_operations(name)
                    for name in ("read", "write", "bash")
                ]
            ),
            SideEffectApprovalToolPermissionPolicy([ToolOperation.EXECUTE_COMMAND]),
        ]
    )
    requests = {
        "read data": _request(cwd=work, path=data / "x"),
        "write data": _request(
            tool_name="write",
            operation=ToolOperation.CREATE_FILE,
            cwd=work,
            path=data / "x",
        ),
        "write work": _request(
            tool_name="write",
            operation=ToolOperation.CREATE_FILE,
            cwd=work,
            path=work / "x",
        ),
        "patch work": _request(
            tool_name="patch",
            operation=ToolOperation.MODIFY_FILE,
            cwd=work,
            path=work / "x",
        ),
        "bash": _request(
            tool_name="bash",
            operation=ToolOperation.EXECUTE_COMMAND,
            cwd=work,
            command="ls",
        ),
    }

    outcomes = {
        name: asyncio.run(policy.check(request)).outcome
        for name, request in requests.items()
    }

    assert outcomes == {
        "read data": ToolPermissionOutcome.ALLOW,
        "write data": ToolPermissionOutcome.DENY,
        "write work": ToolPermissionOutcome.ALLOW,
        "patch work": ToolPermissionOutcome.DENY,
        "bash": ToolPermissionOutcome.REQUIRE_APPROVAL,
    }


@pytest.mark.parametrize(
    ("rules", "non_path", "message"),
    [
        (
            [PathRule("/work", _READ), PathRule("/work/", _WRITE)],
            (),
            "more than one rule",
        ),
        (
            [PathRule("/work", (ToolOperation.EXECUTE_COMMAND,))],
            (),
            "path operations",
        ),
        ([], (ToolOperation.READ_FILE,), "non-path operations"),
    ],
)
def test_path_rules_reject_invalid_configuration(
    rules: list[PathRule],
    non_path: tuple[ToolOperation, ...],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        PathRulesToolPermissionPolicy(rules, allowed_non_path_operations=non_path)


def test_parse_tool_permission_grants_supports_tool_and_operation_entries() -> None:
    grants, invalid_entries = parse_tool_permission_grants(
        "read, write:create_file, write:overwrite_file, bash:execute_command"
    )

    assert invalid_entries == ()
    assert [grant.tool_name for grant in grants] == ["read", "write", "write", "bash"]
    assert [grant.operation for grant in grants] == [
        ToolOperation.READ_FILE,
        ToolOperation.CREATE_FILE,
        ToolOperation.OVERWRITE_FILE,
        ToolOperation.EXECUTE_COMMAND,
    ]


def test_parse_tool_permission_grants_reports_unknown_entries() -> None:
    grants, invalid_entries = parse_tool_permission_grants(
        "read, write:read_file, unknown, bash:missing"
    )

    assert [grant.tool_name for grant in grants] == ["read"]
    assert invalid_entries == ("write:read_file", "unknown", "bash:missing")


def test_parse_tool_permission_grants_preserves_duplicate_entries() -> None:
    grants, invalid_entries = parse_tool_permission_grants(
        "read, read, write:create_file, write:create_file"
    )

    assert invalid_entries == ()
    assert [(grant.tool_name, grant.operation) for grant in grants] == [
        ("read", ToolOperation.READ_FILE),
        ("read", ToolOperation.READ_FILE),
        ("write", ToolOperation.CREATE_FILE),
        ("write", ToolOperation.CREATE_FILE),
    ]


def test_parse_tool_permission_grants_accepts_known_tool_network_access() -> None:
    grants, invalid_entries = parse_tool_permission_grants(
        "web_search:network_access",
        known_tools={"web_search": frozenset({ToolOperation.NETWORK_ACCESS})},
    )

    assert invalid_entries == ()
    assert [(grant.tool_name, grant.operation) for grant in grants] == [
        ("web_search", ToolOperation.NETWORK_ACCESS)
    ]


def test_parse_tool_permission_grants_expands_known_tool_whole_tool_entry() -> None:
    grants, invalid_entries = parse_tool_permission_grants(
        "web_search",
        known_tools={"web_search": frozenset({ToolOperation.NETWORK_ACCESS})},
    )

    assert invalid_entries == ()
    assert [(grant.tool_name, grant.operation) for grant in grants] == [
        ("web_search", ToolOperation.NETWORK_ACCESS)
    ]


def test_parse_tool_permission_grants_expands_whole_entry_to_declared_operations() -> (
    None
):
    grants, invalid_entries = parse_tool_permission_grants(
        "web_cache",
        known_tools={
            "web_cache": (
                ToolOperation.NETWORK_ACCESS,
                ToolOperation.CREATE_FILE,
            )
        },
    )

    assert invalid_entries == ()
    assert [(grant.tool_name, grant.operation) for grant in grants] == [
        ("web_cache", ToolOperation.NETWORK_ACCESS),
        ("web_cache", ToolOperation.CREATE_FILE),
    ]


def test_parse_tool_permission_grants_whole_known_tool_does_not_widen_operations(
    tmp_path: Path,
) -> None:
    grants, invalid_entries = parse_tool_permission_grants(
        "web_search",
        known_tools={"web_search": frozenset({ToolOperation.NETWORK_ACCESS})},
    )
    policy = ToolPermissionGrantPolicy(grants)

    network_decision = policy.check(
        _request(
            tool_name="web_search",
            operation=ToolOperation.NETWORK_ACCESS,
            cwd=tmp_path,
        )
    )
    command_decision = policy.check(
        _request(
            tool_name="web_search",
            operation=ToolOperation.EXECUTE_COMMAND,
            cwd=tmp_path,
        )
    )

    assert invalid_entries == ()
    assert network_decision.outcome == ToolPermissionOutcome.ALLOW
    assert command_decision.outcome == ToolPermissionOutcome.DENY


def test_parse_tool_permission_grants_rejects_network_access_without_known_tools() -> (
    None
):
    grants, invalid_entries = parse_tool_permission_grants("web_search:network_access")

    assert grants == ()
    assert invalid_entries == ("web_search:network_access",)


def test_parse_tool_permission_grants_rejects_garbage_for_known_tool() -> None:
    grants, invalid_entries = parse_tool_permission_grants(
        "web_search:not_an_operation, web_search:read_file",
        known_tools={"web_search": frozenset({ToolOperation.NETWORK_ACCESS})},
    )

    assert grants == ()
    assert invalid_entries == (
        "web_search:not_an_operation",
        "web_search:read_file",
    )


def test_parse_tool_permission_grants_keeps_builtin_operations_for_collisions() -> None:
    # A known-tools entry that collides with a built-in name must not widen the
    # built-in operation set: `bash` only exposes execute_command.
    grants, invalid_entries = parse_tool_permission_grants(
        "bash:network_access",
        known_tools={"bash": frozenset({ToolOperation.NETWORK_ACCESS})},
    )

    assert grants == ()
    assert invalid_entries == ("bash:network_access",)


def test_tool_permission_grant_all_operations_allows_any_operation_for_tool(
    tmp_path: Path,
) -> None:
    grant = ToolPermissionGrant.all_operations("write")

    assert grant.allows(
        _request(
            tool_name="write",
            operation=ToolOperation.CREATE_FILE,
            cwd=tmp_path,
        )
    )
    assert grant.allows(
        _request(
            tool_name="write",
            operation=ToolOperation.OVERWRITE_FILE,
            cwd=tmp_path,
        )
    )
    assert not grant.allows(
        _request(
            tool_name="read",
            operation=ToolOperation.READ_FILE,
            cwd=tmp_path,
        )
    )


def test_tool_permission_grant_policy_checks_operation_level_grants(
    tmp_path: Path,
) -> None:
    grants, _ = parse_tool_permission_grants("write:create_file")
    policy = ToolPermissionGrantPolicy(grants)

    create_decision = policy.check(
        _request(
            tool_name="write",
            operation=ToolOperation.CREATE_FILE,
            cwd=tmp_path,
            path=tmp_path / "notes.txt",
        )
    )
    overwrite_decision = policy.check(
        _request(
            tool_name="write",
            operation=ToolOperation.OVERWRITE_FILE,
            cwd=tmp_path,
            path=tmp_path / "notes.txt",
        )
    )

    assert create_decision.outcome == ToolPermissionOutcome.ALLOW
    assert overwrite_decision.outcome == ToolPermissionOutcome.DENY


def test_all_of_tool_permission_policy_intersects_decisions(tmp_path: Path) -> None:
    grants, _ = parse_tool_permission_grants("write:create_file")
    policy = AllOfToolPermissionPolicy(
        (
            WorkspaceToolPermissionPolicy(tmp_path),
            ToolPermissionGrantPolicy(grants),
        )
    )
    request = _request(
        tool_name="write",
        operation=ToolOperation.CREATE_FILE,
        cwd=tmp_path,
        path=tmp_path / "notes.txt",
    )

    decision = asyncio.run(policy.check(request))

    assert decision == ToolPermissionDecision.allow()


def test_all_of_tool_permission_policy_allows_empty_composition(
    tmp_path: Path,
) -> None:
    policy = AllOfToolPermissionPolicy(())

    decision = asyncio.run(
        policy.check(
            _request(
                cwd=tmp_path,
                path=tmp_path / "notes.txt",
            )
        )
    )

    assert decision == ToolPermissionDecision.allow()


def test_all_of_tool_permission_policy_denies_after_approval_required(
    tmp_path: Path,
) -> None:
    class RequireApprovalPolicy:
        def check(
            self,
            request: ToolPermissionRequest,
        ) -> ToolPermissionDecision:
            del request
            return ToolPermissionDecision.require_approval()

    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside.txt"
    workspace.mkdir()
    outside.write_text("secret", encoding="utf-8")
    policy = AllOfToolPermissionPolicy(
        (
            RequireApprovalPolicy(),
            WorkspaceToolPermissionPolicy(workspace),
        )
    )
    request = _request(cwd=workspace, path=outside)

    decision = asyncio.run(policy.check(request))

    assert decision.outcome == ToolPermissionOutcome.DENY


def test_all_of_tool_permission_policy_requires_approval_after_allows(
    tmp_path: Path,
) -> None:
    class RequireApprovalPolicy:
        def check(
            self,
            request: ToolPermissionRequest,
        ) -> ToolPermissionDecision:
            del request
            return ToolPermissionDecision.require_approval("approval needed")

    policy = AllOfToolPermissionPolicy(
        (
            WorkspaceToolPermissionPolicy(tmp_path),
            RequireApprovalPolicy(),
        )
    )
    request = _request(cwd=tmp_path, path=tmp_path / "notes.txt")

    decision = asyncio.run(policy.check(request))

    assert decision == ToolPermissionDecision.require_approval("approval needed")


def test_side_effect_approval_policy_requires_approval_for_writes(
    tmp_path: Path,
) -> None:
    policy = SideEffectApprovalToolPermissionPolicy()

    read_decision = policy.check(
        _request(
            tool_name="read",
            operation=ToolOperation.READ_FILE,
            cwd=tmp_path,
            path=tmp_path / "notes.txt",
        )
    )
    write_decision = policy.check(
        _request(
            tool_name="write",
            operation=ToolOperation.CREATE_FILE,
            cwd=tmp_path,
            path=tmp_path / "notes.txt",
        )
    )

    assert read_decision == ToolPermissionDecision.allow()
    assert write_decision.outcome == ToolPermissionOutcome.REQUIRE_APPROVAL


def test_side_effect_approval_policy_can_require_specific_operations(
    tmp_path: Path,
) -> None:
    policy = SideEffectApprovalToolPermissionPolicy((ToolOperation.EXECUTE_COMMAND,))

    write_decision = policy.check(
        _request(
            tool_name="write",
            operation=ToolOperation.CREATE_FILE,
            cwd=tmp_path,
            path=tmp_path / "notes.txt",
        )
    )
    bash_decision = policy.check(
        _request(
            tool_name="bash",
            operation=ToolOperation.EXECUTE_COMMAND,
            cwd=tmp_path,
            command="printf 'hello\\n'",
        )
    )

    assert write_decision == ToolPermissionDecision.allow()
    assert bash_decision.outcome == ToolPermissionOutcome.REQUIRE_APPROVAL


def test_workspace_tool_policy_allows_reads_and_requires_approval_for_side_effects(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    grants, invalid_entries = parse_tool_permission_grants(
        "read, write:create_file, bash:execute_command"
    )
    policy = workspace_tool_policy(
        workspace,
        grants=grants,
        require_approval_for_side_effects=True,
        require_bash_approval=True,
    )

    read_decision = asyncio.run(
        policy.check(
            _request(
                tool_name="read",
                operation=ToolOperation.READ_FILE,
                cwd=workspace,
                path=workspace / "notes.txt",
            )
        )
    )
    create_decision = asyncio.run(
        policy.check(
            _request(
                tool_name="write",
                operation=ToolOperation.CREATE_FILE,
                cwd=workspace,
                path=workspace / "notes.txt",
            )
        )
    )
    bash_decision = asyncio.run(
        policy.check(
            _request(
                tool_name="bash",
                operation=ToolOperation.EXECUTE_COMMAND,
                cwd=workspace,
                command="printf 'hello\\n'",
            )
        )
    )

    assert invalid_entries == ()
    assert read_decision == ToolPermissionDecision.allow()
    assert create_decision.outcome == ToolPermissionOutcome.REQUIRE_APPROVAL
    assert bash_decision.outcome == ToolPermissionOutcome.REQUIRE_APPROVAL


def test_workspace_tool_policy_without_grants_uses_workspace_only(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    policy = workspace_tool_policy(workspace)

    decision = asyncio.run(
        policy.check(
            _request(
                tool_name="read",
                operation=ToolOperation.READ_FILE,
                cwd=workspace,
                path=workspace / "notes.txt",
            )
        )
    )

    assert decision == ToolPermissionDecision.allow()


def test_workspace_tool_policy_with_empty_grants_denies_all_granted_tools(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    policy = workspace_tool_policy(workspace, grants=())

    decision = asyncio.run(
        policy.check(
            _request(
                tool_name="read",
                operation=ToolOperation.READ_FILE,
                cwd=workspace,
                path=workspace / "notes.txt",
            )
        )
    )

    assert decision.outcome == ToolPermissionOutcome.DENY


def test_workspace_tool_policy_still_denies_outside_paths_before_approval(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside.txt"
    workspace.mkdir()
    grants, _ = parse_tool_permission_grants("write:create_file")
    policy = workspace_tool_policy(
        workspace,
        grants=grants,
        require_approval_for_side_effects=True,
    )

    decision = asyncio.run(
        policy.check(
            _request(
                tool_name="write",
                operation=ToolOperation.CREATE_FILE,
                cwd=workspace,
                path=outside,
            )
        )
    )

    assert decision.outcome == ToolPermissionOutcome.DENY


def test_workspace_tool_policy_denies_bash_without_required_approval(
    tmp_path: Path,
) -> None:
    grants, _ = parse_tool_permission_grants("bash:execute_command")
    policy = workspace_tool_policy(
        tmp_path,
        grants=grants,
        require_approval_for_side_effects=True,
    )

    decision = asyncio.run(
        policy.check(
            _request(
                tool_name="bash",
                operation=ToolOperation.EXECUTE_COMMAND,
                cwd=tmp_path,
                command="printf 'hello\\n'",
            )
        )
    )

    assert decision.outcome == ToolPermissionOutcome.DENY


def test_workspace_tool_policy_denies_network_without_allowed_non_path_operation(
    tmp_path: Path,
) -> None:
    grants, invalid_entries = parse_tool_permission_grants(
        "web_search:network_access",
        known_tools={"web_search": frozenset({ToolOperation.NETWORK_ACCESS})},
    )
    policy = workspace_tool_policy(
        tmp_path,
        grants=grants,
        require_approval_for_side_effects=True,
    )

    decision = asyncio.run(
        policy.check(
            _request(
                tool_name="web_search",
                operation=ToolOperation.NETWORK_ACCESS,
                cwd=tmp_path,
                command="functional medicine protocols",
            )
        )
    )

    assert invalid_entries == ()
    assert decision.outcome == ToolPermissionOutcome.DENY


def test_workspace_tool_policy_allows_network_with_allowed_non_path_operation(
    tmp_path: Path,
) -> None:
    grants, invalid_entries = parse_tool_permission_grants(
        "web_search:network_access",
        known_tools={"web_search": frozenset({ToolOperation.NETWORK_ACCESS})},
    )
    policy = workspace_tool_policy(
        tmp_path,
        grants=grants,
        allowed_non_path_operations=(ToolOperation.NETWORK_ACCESS,),
        require_approval_for_side_effects=True,
    )

    decision = asyncio.run(
        policy.check(
            _request(
                tool_name="web_search",
                operation=ToolOperation.NETWORK_ACCESS,
                cwd=tmp_path,
                command="functional medicine protocols",
            )
        )
    )

    assert invalid_entries == ()
    assert decision.outcome == ToolPermissionOutcome.REQUIRE_APPROVAL


def test_workspace_tool_policy_grant_downgrade_allows_network(
    tmp_path: Path,
) -> None:
    grants, invalid_entries = parse_tool_permission_grants(
        "web_search",
        known_tools={"web_search": frozenset({ToolOperation.NETWORK_ACCESS})},
    )
    policy = workspace_tool_policy(
        tmp_path,
        grants=grants,
        allowed_non_path_operations=(ToolOperation.NETWORK_ACCESS,),
        require_approval_for_side_effects=True,
        grants_downgrade_side_effect_approval=True,
    )

    decision = asyncio.run(
        policy.check(
            _request(
                tool_name="web_search",
                operation=ToolOperation.NETWORK_ACCESS,
                cwd=tmp_path,
                command="functional medicine protocols",
            )
        )
    )

    assert invalid_entries == ()
    assert decision.outcome == ToolPermissionOutcome.ALLOW


def test_workspace_tool_policy_rejects_path_operations_as_non_path_operations(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="allowed_non_path_operations"):
        workspace_tool_policy(
            tmp_path,
            allowed_non_path_operations=(ToolOperation.READ_FILE,),
        )


def test_workspace_tool_policy_rejects_bash_as_non_path_operation(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="execute_command"):
        workspace_tool_policy(
            tmp_path,
            allowed_non_path_operations=(ToolOperation.EXECUTE_COMMAND,),
        )


def test_workspace_tool_policy_requires_bash_approval_without_other_side_effects(
    tmp_path: Path,
) -> None:
    grants, _ = parse_tool_permission_grants("bash:execute_command")
    policy = workspace_tool_policy(
        tmp_path,
        grants=grants,
        require_bash_approval=True,
    )

    decision = asyncio.run(
        policy.check(
            _request(
                tool_name="bash",
                operation=ToolOperation.EXECUTE_COMMAND,
                cwd=tmp_path,
                command="printf 'hello\\n'",
            )
        )
    )

    assert decision.outcome == ToolPermissionOutcome.REQUIRE_APPROVAL


def test_network_access_is_side_effect_requiring_approval(tmp_path: Path) -> None:
    policy = SideEffectApprovalToolPermissionPolicy()

    decision = policy.check(
        _request(
            tool_name="web_search",
            operation=ToolOperation.NETWORK_ACCESS,
            cwd=tmp_path,
            command="functional medicine protocols",
        )
    )

    assert decision.outcome == ToolPermissionOutcome.REQUIRE_APPROVAL


def test_network_access_approval_message_names_network_not_command(
    tmp_path: Path,
) -> None:
    request = _request(
        tool_name="web_search",
        operation=ToolOperation.NETWORK_ACCESS,
        cwd=tmp_path,
        command="functional medicine protocols",
    )

    result = format_tool_permission_result(
        request=request,
        decision=ToolPermissionDecision.require_approval(),
    )

    assert "network access requires application approval" in result
    assert "command" not in result


def test_network_access_reason_flows_into_model_facing_result(
    tmp_path: Path,
) -> None:
    request = ToolPermissionRequest(
        tool_name="web_search",
        operation=ToolOperation.NETWORK_ACCESS,
        cwd=tmp_path,
        reason="approval required: outbound web search awaiting approval",
    )

    result = format_tool_permission_result(
        request=request,
        decision=ToolPermissionDecision.require_approval(request.reason),
    )

    assert result == request.reason


def test_side_effect_grant_downgrades_approval_to_allow(tmp_path: Path) -> None:
    grant = ToolPermissionGrant("bash", ToolOperation.EXECUTE_COMMAND)
    policy = SideEffectApprovalToolPermissionPolicy(grants=(grant,))

    decision = policy.check(
        _request(
            tool_name="bash",
            operation=ToolOperation.EXECUTE_COMMAND,
            cwd=tmp_path,
            command="printf 'hello\\n'",
        )
    )

    assert decision.outcome == ToolPermissionOutcome.ALLOW


def test_side_effect_grant_does_not_widen_unrelated_operation(tmp_path: Path) -> None:
    grant = ToolPermissionGrant("bash", ToolOperation.EXECUTE_COMMAND)
    policy = SideEffectApprovalToolPermissionPolicy(grants=(grant,))

    decision = policy.check(
        _request(
            tool_name="write",
            operation=ToolOperation.CREATE_FILE,
            cwd=tmp_path,
            path=tmp_path / "notes.txt",
        )
    )

    assert decision.outcome == ToolPermissionOutcome.REQUIRE_APPROVAL


def test_workspace_tool_policy_grant_downgrade_opt_in_allows_bash(
    tmp_path: Path,
) -> None:
    grants, _ = parse_tool_permission_grants("bash:execute_command")
    policy = workspace_tool_policy(
        tmp_path,
        grants=grants,
        require_bash_approval=True,
        grants_downgrade_side_effect_approval=True,
    )

    decision = asyncio.run(
        policy.check(
            _request(
                tool_name="bash",
                operation=ToolOperation.EXECUTE_COMMAND,
                cwd=tmp_path,
                command="printf 'hello\\n'",
            )
        )
    )

    assert decision.outcome == ToolPermissionOutcome.ALLOW


def test_workspace_tool_policy_without_downgrade_keeps_bash_approval(
    tmp_path: Path,
) -> None:
    grants, _ = parse_tool_permission_grants("bash:execute_command")
    policy = workspace_tool_policy(
        tmp_path,
        grants=grants,
        require_bash_approval=True,
    )

    decision = asyncio.run(
        policy.check(
            _request(
                tool_name="bash",
                operation=ToolOperation.EXECUTE_COMMAND,
                cwd=tmp_path,
                command="printf 'hello\\n'",
            )
        )
    )

    assert decision.outcome == ToolPermissionOutcome.REQUIRE_APPROVAL

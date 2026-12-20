#!/usr/bin/env bash
# Stop hook for coding agents: run `trunk check` when the agent ends a turn.
#
# Exit codes follow the Stop hook contract that Claude Code and Codex share:
#   0  let the agent stop.
#   2  keep the agent working; stderr tells the agent what to correct.
#
# The opencode plugin in .opencode/plugins/trunk-check.ts calls this script
# and uses the same exit codes.
set -uo pipefail

MAX_OUTPUT_LINES=200

# Claude Code and Codex send the hook payload as JSON on stdin.
payload=""
if [[ ! -t 0 ]]; then
	payload="$(cat)"
fi

# Run from the repository root of the session, so worktrees check themselves.
repo_root="$(git rev-parse --show-toplevel 2>/dev/null)" || exit 0
cd "${repo_root}" || exit 0

# Do not block the agent when Trunk is not set up on this machine.
if [[ ! -f .trunk/trunk.yaml ]]; then
	exit 0
fi
if ! command -v trunk >/dev/null 2>&1; then
	echo '{"systemMessage":"trunk is not installed; the trunk check hook did not run."}'
	exit 0
fi

output="$(trunk check --no-fix --no-progress --color=false 2>&1)"
status=$?
if [[ ${status} -eq 0 ]]; then
	exit 0
fi

# The agent already got one more turn to correct the issues. Let it stop now
# and warn the user, so issues that the agent cannot correct do not cause an
# endless loop.
if grep -Eq '"stop_hook_active"[[:space:]]*:[[:space:]]*true' <<<"${payload}"; then
	echo '{"systemMessage":"trunk check still reports issues. Run trunk check to see them."}'
	exit 0
fi

{
	echo "trunk check reports issues. Correct them before you complete the task."
	echo "Run 'trunk fmt' for formatting issues. Then run 'trunk check' again."
	echo
	# Trunk colors the autofix diffs also when color is off; remove the codes.
	printf '%s\n' "${output}" | sed 's/\x1b\[[0-9;]*m//g' | tail -n "${MAX_OUTPUT_LINES}"
} >&2

exit 2

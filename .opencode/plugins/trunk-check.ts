// Run `trunk check` when an opencode session completes a turn. If Trunk
// reports issues, send them back to the session so the agent corrects them.
//
// The check itself is in .agents/hooks/trunk-check.sh, which the Claude Code
// and Codex Stop hooks also use.
import { spawn } from "node:child_process";
import { join } from "node:path";

import { Plugin } from "@opencode/plugin";

const HOOK_SCRIPT = join(import.meta.dir, "../../.agents/hooks/trunk-check.sh");

// Exit code that the hook script uses when the agent must continue.
const ISSUES_EXIT_CODE = 2;

type HookResult = { exitCode: number | null; stderr: string };

function runHook(directory: string): Promise<HookResult> {
  return new Promise((resolve) => {
    const child = spawn(HOOK_SCRIPT, {
      cwd: directory,
      stdio: ["ignore", "ignore", "pipe"],
    });

    let stderr = "";
    child.stderr.on("data", (chunk: Buffer) => {
      stderr += chunk.toString();
    });

    child.on("error", (error) =>
      resolve({ exitCode: null, stderr: String(error) }),
    );
    child.on("close", (exitCode) => resolve({ exitCode, stderr }));
  });
}

export default Plugin.define({
  id: "trunk-check",
  async setup(ctx) {
    // Sessions that already got one more turn to correct Trunk issues.
    const retried = new Set<string>();

    const checkSession = async (sessionID: string): Promise<void> => {
      // Subagent sessions report to a parent; only check the parent's turn.
      const session = await ctx.session.get({ sessionID });
      if (session.parentID) {
        return;
      }

      const result = await runHook(session.location.directory);
      if (result.exitCode !== ISSUES_EXIT_CODE) {
        retried.delete(sessionID);
        return;
      }

      // Give the agent one more turn only. Issues that the agent cannot
      // correct must not cause an endless loop.
      if (retried.has(sessionID)) {
        retried.delete(sessionID);
        return;
      }

      retried.add(sessionID);
      await ctx.session.prompt({ sessionID, text: result.stderr });
    };

    // The event stream stays open for the life of the plugin, so do not
    // await it in setup.
    void (async () => {
      const events = ctx.event.subscribe({
        types: ["session.execution.succeeded"],
      });
      for await (const event of events) {
        await checkSession(event.data.sessionID).catch((error: unknown) =>
          console.error("trunk-check plugin:", error),
        );
      }
    })();
  },
});

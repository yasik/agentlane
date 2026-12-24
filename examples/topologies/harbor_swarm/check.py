"""Run the scripted swarm in live Harbor trials and check the results."""

import argparse
import asyncio
import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from harbor.models.trial.config import AgentConfig, TaskConfig, TrialConfig
from harbor.models.trial.error_policy import ErrorPolicyOverride
from harbor.trial.errors import AgentTimeoutError
from harbor.trial.hooks import TrialEvent, TrialHookEvent
from harbor.trial.trial import Trial

from agentlane.topologies import SwarmStatus

from .agent import PEER_WORKDIR, SwarmFailedError, peer_names
from .scripted import POPULATION, TOOL_LOG_FILENAME, Scenario

_TASK_PATH = Path(__file__).parent / "task"
"""Harbor task that every trial runs."""

_AGENT_IMPORT_PATH = f"{__package__}.scripted:ScriptedSwarmAgent"
"""Agent that Harbor imports for each trial."""

_PROBE = (
    "before=$(cat child detached 2>/dev/null); sleep 1; "
    "after=$(cat child detached 2>/dev/null); "
    'if [ -z "$before" ]; then echo absent; '
    'elif [ "$before" = "$after" ]; then echo stopped; else echo running; fi'
)
"""Command that shows whether the endless loops still change their files."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Case:
    """One live trial and its expected result."""

    name: str
    scenario: Scenario
    status: SwarmStatus | None
    reward: float | None
    error: str | None = None
    swarm_timeout: float = 60
    agent_timeout: float = 60
    commands: str = "stopped"


CASES = (
    Case(
        name="correct answer",
        scenario=Scenario.SOLVE,
        status=SwarmStatus.COMPLETED,
        reward=1,
        commands="absent",
    ),
    Case(
        name="wrong answer",
        scenario=Scenario.WRONG_ANSWER,
        status=SwarmStatus.COMPLETED,
        reward=0,
        commands="absent",
    ),
    Case(
        name="command timeout",
        scenario=Scenario.COMMAND_TIMEOUT,
        status=SwarmStatus.COMPLETED,
        reward=0,
    ),
    Case(
        name="failed peer",
        scenario=Scenario.PEER_FAILURE,
        status=SwarmStatus.FAILED,
        reward=None,
        error=SwarmFailedError.__name__,
    ),
    Case(
        name="swarm timeout",
        scenario=Scenario.ENDLESS,
        status=SwarmStatus.LIMIT_REACHED,
        reward=0,
        swarm_timeout=4,
    ),
    Case(
        name="Harbor timeout",
        scenario=Scenario.ENDLESS,
        status=None,
        reward=0,
        error=AgentTimeoutError.__name__,
        agent_timeout=4,
    ),
)


async def run_case(case: Case, trials_dir: Path) -> list[str]:
    """Run one trial and return the differences from the expected result."""
    trial = await Trial.create(
        TrialConfig(
            task=TaskConfig(path=_TASK_PATH),
            trials_dir=trials_dir,
            agent=AgentConfig(
                import_path=_AGENT_IMPORT_PATH,
                override_timeout_sec=case.agent_timeout,
                kwargs={
                    "scenario": case.scenario.value,
                    "swarm_timeout": case.swarm_timeout,
                },
            ),
            # Without this rule, Harbor records a failed peer as a valid zero.
            override_error_policy={
                SwarmFailedError.__name__: ErrorPolicyOverride(
                    should_grade=False, has_valid_reward=False
                )
            },
        )
    )

    # Look into the peer containers after the agent ends and before cleanup.
    commands: dict[str, str] = {}

    async def probe(event: TrialHookEvent) -> None:
        del event
        names = peer_names(POPULATION)
        results = await asyncio.gather(
            *(
                trial.agent_environment.service_exec(
                    _PROBE, service=name, cwd=PEER_WORKDIR
                )
                for name in names
            )
        )
        commands.update(
            {
                name: (result.stdout or "").strip()
                for name, result in zip(names, results, strict=True)
            }
        )

    trial.add_hook(TrialEvent.AGENT_END, probe)
    result = await trial.run()

    # Compare the records of Harbor with the expected result.
    rewards = result.verifier_result.rewards if result.verifier_result else None
    metadata = (result.agent_result.metadata if result.agent_result else None) or {}
    actual = {
        "status": metadata.get("status"),
        "reward": rewards.get("reward") if rewards else None,
        "error": (
            result.exception_info.exception_type if result.exception_info else None
        ),
        "commands": set(commands.values()),
    }
    expected = {
        "status": case.status,
        "reward": case.reward,
        "error": case.error,
        # The failed peer does not run a command.
        "commands": (
            {"absent", "stopped"}
            if case.scenario is Scenario.PEER_FAILURE
            else {case.commands}
        ),
    }
    problems = [
        f"{key}: expected {expected[key]!r}, got {actual[key]!r}"
        for key in expected
        if actual[key] != expected[key]
    ]

    # Each peer wrote its name to the same path and must read its own name.
    if case.scenario is Scenario.SOLVE:
        log_path = trial.paths.agent_dir / TOOL_LOG_FILENAME
        tool_results: dict[str, list[str]] = json.loads(log_path.read_text())
        owners = {name: items[0].split()[0] for name, items in tool_results.items()}
        if len(owners) != POPULATION or any(
            name != owner for name, owner in owners.items()
        ):
            problems.append(f"peers share a file system: {owners!r}")

    return problems


async def run(trials_dir: Path, *, samples: int, concurrency: int) -> bool:
    """Run every case and print one line for each trial."""
    cases = [case for case in CASES for _ in range(samples)]
    slots = asyncio.Semaphore(concurrency)

    async def run_in_slot(case: Case) -> list[str]:
        async with slots:
            return await run_case(case, trials_dir)

    outcomes = await asyncio.gather(
        *(run_in_slot(case) for case in cases), return_exceptions=True
    )

    passed = True
    for case, outcome in zip(cases, outcomes, strict=True):
        problems = [repr(outcome)] if isinstance(outcome, BaseException) else outcome
        passed = passed and not problems
        print(
            f"{'FAIL' if problems else 'pass'}  {case.name}", *problems, sep="\n      "
        )

    return passed


def main() -> None:
    """Read the settings from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1, help="trials for each case")
    parser.add_argument("--concurrency", type=int, default=6, help="parallel trials")
    parser.add_argument("--trials-dir", type=Path, help="folder for the trial records")
    arguments = parser.parse_args()

    trials_dir = arguments.trials_dir or Path(tempfile.mkdtemp(prefix="harbor-swarm-"))
    print(f"Trial records: {trials_dir}")
    passed = asyncio.run(
        run(
            trials_dir,
            samples=arguments.samples,
            concurrency=arguments.concurrency,
        )
    )
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()

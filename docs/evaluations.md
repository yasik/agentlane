# Tool-call evaluations

The suite in `evals/` checks a model's choice of tools and arguments through
the AgentLane LiteLLM client. [Harbor](https://github.com/harbor-framework/harbor)
0.25.0 manages trials, Docker environments, and results. A Python verifier
compares recorded calls with expected values.

Each trial makes one real model request with `strict: true` and
`tool_choice: auto`. Tools are declared but never executed. The catalog tasks
use synthetic model identifiers; they check schema interpretation and argument
selection. They do not spawn helpers or test child model configuration.

## Cases

| Task | Expected decision |
| --- | --- |
| `select-weather` | Select the weather tool and pass `Prague` as the city. |
| `greet-without-tools` | Give a text answer without a tool call. |
| `catalog-high-first` | Select the first model, which supports high effort. |
| `catalog-high-second` | Select the second model after the allowed efforts change. |
| `catalog-null` | Select the model that supports JSON `null` effort. |
| `catalog-unavailable` | Give a text answer without a call when medium effort is unavailable. |

Catalog schemas use separate `model` and `reasoning_effort` fields. The model
field has an enum and explicit effort-to-model rules in its description.
Expected answers stay in verifier files and are excluded from model input.

## Set up

Use Python 3.12, `uv`, and a running Docker engine. From the repository root:

```bash
make eval-sync
make eval-check
```

`eval-sync` creates an isolated environment in `evals/.venv`. It installs the
locked AgentLane dependencies with the LiteLLM extra, then installs the pinned
additions and version overrides from `evals/requirements.txt` without resolving
more dependencies. A dependency check verifies the combined environment.
The normal project environment is unchanged. `eval-check` runs type checks and
offline tests without API requests. Use `--no-sync` for the commands below to
keep the eval dependency versions. When updating dependencies, update the pins
and run `make eval-sync` and `make eval-check` together.

## Run a model

Set `OPENAI_API_KEY` in your shell, then run:

```bash
UV_PROJECT_ENVIRONMENT=evals/.venv PYTHONPATH=. \
  uv run --no-sync harbor run --config evals/job.yaml \
  --agent evals.agent:ToolChoiceAgent --model openai/gpt-4.1-nano
```

The model identifier follows LiteLLM's provider format. For another provider,
change `--model` and add `--ak api_key_env=YOUR_KEY_VARIABLE`. For a fixed API
base URL, set an environment variable and add
`--ak api_base_env=YOUR_BASE_URL_VARIABLE`. Pass variable names in these options;
keep credential values out of command arguments and task files.

The default job runs each of the six cases once, with one concurrent trial and
no retries. The request timeout is 60 seconds. Model settings default to
`temperature=0.3` and `max_tokens=1200`; change them with
`--ak temperature=0` or `--ak max_tokens=2000` when the selected model requires
different settings. Choose a provider and model that support these settings
and strict function tools.

Add `--n-attempts 3` to repeat each case three times. Repeated trials use the
same fixtures. They measure variation on those fixtures; they are not fresh
holdout cases.

## Inspect results

Harbor writes jobs under the ignored `evals/jobs/` directory. Each trial keeps:

- `agent/request.json`: messages, tool schemas, model settings, and package
  versions at the AgentLane client boundary. This is not a wire capture or a
  provider-internal prompt.
- `agent/response.json`: the returned model response, including tool calls.
- `verifier/checks.json`: the deterministic score and its reason.
- `verifier/reward.json`: the numeric reward used by Harbor.

A reward of `1` means the complete list of tool names and decoded arguments
matches the expectation. Extra calls, wrong pairs, malformed arguments, and
incomplete responses score `0`. Missing, JSON `null`, and string `"null"`
arguments are distinct. A no-call case also requires a complete, nonempty text
answer. The verifier does not grade the meaning of that text.

API failures and absent or corrupt evidence are trial errors. Report them
separately from incorrect model decisions. Check rewards and errors even when
the Harbor command exits successfully. A result from six cases gives evidence
for those cases and settings only.

## Add a case

Copy a task directory under `evals/tasks/` and edit these files:

- `task.toml`: task name, environment, and time limits.
- `instruction.md`: the user message.
- `environment/case.json`: system message and public tool schemas.
- `tests/expected.json`: exact expected calls, or `{"calls": []}` for no call.
- `tests/test.sh`: entry point for the shared verifier.

Keep expected answers out of public input. Add an offline verifier test when a
case needs a new scoring rule. The job discovers task directories under
`evals/tasks/`.

## CI

The Tool-call evals workflow runs offline checks on relevant pull requests.
Live requests run only through `workflow_dispatch`, using the supplied model
identifier and repository secret `AGENTLANE_EVAL_API_KEY`. The workflow uploads
all job files as the `tool-call-evals` artifact, including failed trials.

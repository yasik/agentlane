# Helper model settings

This example asks two helper agents to use the model and reasoning effort
named in the user prompt. One computes `17 * 19`; the other computes `23 * 7`.
The parent adds their results and returns `484`.

`DefaultAgentTool(model_factory=openrouter_model, tools=None)` exposes optional
`model` and `reasoning_effort` arguments. The factory constructs the requested
client with the application's OpenRouter connection settings. The harness
applies the effort to the child request and binds the child to its own ID.

## Run

Set model IDs available to your OpenRouter account. The parent model must
support tool calls; the helper must support the requested effort.

```bash
export OPENROUTER_API_KEY=...
export OPENROUTER_MODEL='<parent-model-id>'
export HELPER_MODEL='<helper-model-id>'
export HELPER_EFFORT=medium
uv run --extra litellm python examples/harness/agent_model_settings/main.py
```

`HELPER_EFFORT` defaults to `medium`. All model calls use real clients through
the normal `DefaultAgent.run()` path.

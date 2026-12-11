# Helper model settings

This example asks two helper agents to use the model and reasoning effort
named in the user prompt. One computes `17 * 19`; the other computes `23 * 7`.
The parent adds their results and returns `484`.

`DefaultAgentTool(tools=None)` exposes optional `model` and `reasoning_effort`
arguments. The parent and both helpers share one configured LiteLLM client.
The harness applies the requested model and effort to each child's request
arguments and binds the child to its own ID. The client's OpenRouter
credentials, timeout, and parent model defaults remain unchanged.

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

The example adds the LiteLLM `openrouter/` prefix to both model IDs if needed.
`HELPER_EFFORT` defaults to `medium`. All model calls use the real shared
client through the normal `DefaultAgent.run()` path.

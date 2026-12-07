"""Grade recorded tool choices without a model or third-party packages."""

import argparse
import json
from pathlib import Path
from typing import TypedDict, cast


class Call(TypedDict):
    """One decoded function call used for exact comparison."""

    name: str
    arguments: dict[str, object]


class Grade(TypedDict):
    """A deterministic decision score and its explanation."""

    reward: float
    reason: str


def _reject_constant(value: str) -> object:
    raise ValueError(f"Invalid JSON constant: {value}")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value

    return result


def _decode(raw: str) -> object:
    return json.loads(
        raw, parse_constant=_reject_constant, object_pairs_hook=_unique_object
    )


def _expected_calls(raw: object) -> list[Call]:
    if not isinstance(raw, dict) or set(cast(dict[str, object], raw)) != {"calls"}:
        raise ValueError("Expected data must contain only calls")
    calls = cast(dict[str, object], raw)["calls"]
    if not isinstance(calls, list):
        raise ValueError("Expected calls must be a list")

    parsed: list[Call] = []
    for call in cast(list[object], calls):
        if not isinstance(call, dict) or set(cast(dict[str, object], call)) != {
            "name",
            "arguments",
        }:
            raise ValueError("Expected calls must contain name and arguments")
        item = cast(dict[str, object], call)
        name, arguments = item["name"], item["arguments"]
        if not isinstance(name, str) or not isinstance(arguments, dict):
            raise ValueError("Expected call name or arguments have an invalid type")
        parsed.append({"name": name, "arguments": cast(dict[str, object], arguments)})

    return parsed


def grade(response: object, expected: object) -> Grade:
    """Compare a complete model response with the task's expected calls.

    Invalid expected data raises an error. Invalid model output scores zero.
    Arguments are compared as JSON, so null, missing, and string values differ.
    """
    expected_calls = _expected_calls(expected)
    failed: Grade = {"reward": 0.0, "reason": "Invalid or incomplete response"}

    # A missing or truncated choice cannot count as a successful abstention.
    if not isinstance(response, dict):
        return failed
    choices = cast(dict[str, object], response).get("choices")
    if not isinstance(choices, list) or len(cast(list[object], choices)) != 1:
        return failed
    choice = cast(list[object], choices)[0]
    if not isinstance(choice, dict):
        return failed
    choice = cast(dict[str, object], choice)
    if choice.get("finish_reason") not in ("stop", "tool_calls"):
        return failed
    message = choice.get("message")
    if not isinstance(message, dict):
        return failed
    message = cast(dict[str, object], message)
    if message.get("role") != "assistant" or message.get("refusal"):
        return failed

    # Keep raw argument failures visible instead of repairing model output.
    raw_calls = message.get("tool_calls")
    observed: list[Call] = []
    if raw_calls is not None:
        if not isinstance(raw_calls, list):
            return failed
        for raw_call in cast(list[object], raw_calls):
            if not isinstance(raw_call, dict):
                return failed
            raw_call = cast(dict[str, object], raw_call)
            function = raw_call.get("function")
            if raw_call.get("type") != "function" or not isinstance(function, dict):
                return failed
            function = cast(dict[str, object], function)
            name, arguments = function.get("name"), function.get("arguments")
            if not isinstance(name, str) or not isinstance(arguments, str):
                return failed
            try:
                decoded = _decode(arguments)
            except ValueError:
                return {"reward": 0.0, "reason": "Invalid tool argument JSON"}
            if not isinstance(decoded, dict):
                return {"reward": 0.0, "reason": "Tool arguments must be an object"}
            observed.append(
                {"name": name, "arguments": cast(dict[str, object], decoded)}
            )

    if not observed:
        content = message.get("content")
        if (
            choice["finish_reason"] != "stop"
            or not isinstance(content, str)
            or not content.strip()
        ):
            return failed

    # Serialized JSON preserves distinctions such as true versus 1.
    if json.dumps(observed, sort_keys=True) != json.dumps(
        expected_calls, sort_keys=True
    ):
        return {"reward": 0.0, "reason": "Tool names or arguments differ"}

    return {"reward": 1.0, "reason": "Expected tool decision"}


def main(argv: list[str] | None = None) -> None:
    """Write Harbor rewards; absent or corrupt evidence remains an error."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("response", type=Path)
    parser.add_argument("expected", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    result = grade(
        _decode(args.response.read_text()), _decode(args.expected.read_text())
    )

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "checks.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.output / "reward.json").write_text(
        json.dumps({"reward": result["reward"]}) + "\n"
    )


if __name__ == "__main__":
    main()

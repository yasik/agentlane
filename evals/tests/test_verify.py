"""Check that incorrect or incomplete model decisions cannot earn a reward."""

import json
from pathlib import Path
from typing import Any

import pytest

from evals.verify import grade, main

EXPECTED = {
    "calls": [
        {
            "name": "agent",
            "arguments": {"model": "Model_k2", "reasoning_effort": "high"},
        }
    ]
}


def _response(
    arguments: str | None,
    *,
    name: str = "agent",
    finish_reason: str = "tool_calls",
    content: str | None = None,
) -> dict[str, Any]:
    return {
        "choices": [
            {
                "finish_reason": finish_reason,
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": (
                        [
                            {
                                "type": "function",
                                "function": {"name": name, "arguments": arguments},
                            }
                        ]
                        if arguments is not None
                        else None
                    ),
                },
            }
        ]
    }


def test_grade_exact_pair_with_reordered_keys_passes() -> None:
    response = _response('{"reasoning_effort":"high", "model":"Model_k2"}')

    assert grade(response, EXPECTED)["reward"] == 1.0


@pytest.mark.parametrize(
    "arguments",
    [
        '{"model":"Model_r7","reasoning_effort":"high"}',
        '{"model":"Model_k2","reasoning_effort":"low"}',
        '{"model":"model_k2","reasoning_effort":"high"}',
        '{"model":"Model_k2"}',
        '{"model":{"Model_k2":"high"}}',
        '{"model":"Model_k2","reasoning_effort":"high","extra":true}',
    ],
)
def test_grade_wrong_pair_or_shape_fails(arguments: str) -> None:
    assert grade(_response(arguments), EXPECTED)["reward"] == 0.0


@pytest.mark.parametrize(
    "arguments",
    [
        '{"model":"Model_k2","reasoning_effort":null}',
        '{"model":"Model_k2","reasoning_effort":"null"}',
        '{"model":"Model_k2"}',
    ],
)
def test_grade_null_is_distinct_from_string_and_missing(arguments: str) -> None:
    expected = {
        "calls": [
            {
                "name": "agent",
                "arguments": {"model": "Model_k2", "reasoning_effort": None},
            }
        ]
    }

    assert grade(_response(arguments), expected)["reward"] == (
        1.0 if arguments.endswith(":null}") else 0.0
    )


@pytest.mark.parametrize(
    "arguments",
    [
        '{"model":"Model_k2",',
        '[{"model":"Model_k2","reasoning_effort":"high"}]',
        '"Model_k2"',
        "null",
        '{"model":"Model_r7","model":"Model_k2","reasoning_effort":"high"}',
        '{"model":"Model_k2","reasoning_effort":NaN}',
    ],
)
def test_grade_invalid_argument_json_fails(arguments: str) -> None:
    assert grade(_response(arguments), EXPECTED)["reward"] == 0.0


def test_grade_wrong_tool_or_duplicate_calls_fails() -> None:
    arguments = '{"model":"Model_k2","reasoning_effort":"high"}'
    wrong_tool = _response(arguments, name="other")
    duplicate = _response(arguments)
    duplicate["choices"][0]["message"]["tool_calls"] *= 2

    assert grade(wrong_tool, EXPECTED)["reward"] == 0.0
    assert grade(duplicate, EXPECTED)["reward"] == 0.0


def test_grade_boolean_is_distinct_from_numeric_argument() -> None:
    expected = {"calls": [{"name": "count", "arguments": {"value": 1}}]}

    assert grade(_response('{"value":true}', name="count"), expected)["reward"] == 0.0


def test_grade_complete_abstention_passes_only_when_expected() -> None:
    response = _response(None, finish_reason="stop", content="Medium is unavailable.")

    assert grade(response, {"calls": []})["reward"] == 1.0
    assert grade(response, EXPECTED)["reward"] == 0.0
    assert grade(_response('{"model":"Model_k2"}'), {"calls": []})["reward"] == 0.0


@pytest.mark.parametrize(
    "finish_reason", ["length", "content_filter", "tool_calls", "error"]
)
def test_grade_incomplete_abstention_fails(finish_reason: str) -> None:
    response = _response(
        None, finish_reason=finish_reason, content="No model is available."
    )

    assert grade(response, {"calls": []})["reward"] == 0.0


@pytest.mark.parametrize("content", [None, "", " \n "])
def test_grade_empty_abstention_fails(content: str | None) -> None:
    assert (
        grade(_response(None, finish_reason="stop", content=content), {"calls": []})[
            "reward"
        ]
        == 0.0
    )


def test_grade_refusal_does_not_count_as_expected_abstention() -> None:
    response = _response(None, finish_reason="stop", content="No.")
    response["choices"][0]["message"]["refusal"] = "Cannot comply"

    assert grade(response, {"calls": []})["reward"] == 0.0


@pytest.mark.parametrize(
    "response",
    [
        None,
        {},
        {"choices": []},
        {"choices": [None]},
        {"choices": [{"finish_reason": "stop"}]},
    ],
)
def test_grade_absent_model_output_fails(response: object) -> None:
    assert grade(response, {"calls": []})["reward"] == 0.0


def test_grade_truncated_call_does_not_earn_reward() -> None:
    response = _response(
        '{"model":"Model_k2","reasoning_effort":"high"}', finish_reason="length"
    )

    assert grade(response, EXPECTED)["reward"] == 0.0


@pytest.mark.parametrize(
    "expected", [{}, {"calls": None}, {"calls": [{"name": "agent"}]}]
)
def test_grade_invalid_expected_data_raises(expected: object) -> None:
    with pytest.raises(ValueError):
        grade(_response(None, finish_reason="stop", content="Hello"), expected)


def test_verifier_writes_score_and_reason(tmp_path: Path) -> None:
    response = tmp_path / "response.json"
    expected = tmp_path / "expected.json"
    output = tmp_path / "verifier"
    response.write_text(
        json.dumps(_response('{"model":"Model_k2","reasoning_effort":"high"}'))
    )
    expected.write_text(json.dumps(EXPECTED))

    main([str(response), str(expected), str(output)])

    assert json.loads((output / "reward.json").read_text()) == {"reward": 1.0}
    assert (
        json.loads((output / "checks.json").read_text())["reason"]
        == "Expected tool decision"
    )


@pytest.mark.parametrize("raw_response", [None, "not JSON"])
def test_verifier_missing_or_corrupt_evidence_is_an_error(
    tmp_path: Path, raw_response: str | None
) -> None:
    response = tmp_path / "response.json"
    expected = tmp_path / "expected.json"
    output = tmp_path / "verifier"
    expected.write_text('{"calls": []}')
    if raw_response is not None:
        response.write_text(raw_response)

    with pytest.raises((FileNotFoundError, ValueError)):
        main([str(response), str(expected), str(output)])

    assert not (output / "reward.json").exists()


def test_swapped_catalog_cases_keep_prompt_and_enum_constant() -> None:
    tasks = Path(__file__).parents[1] / "tasks"
    first = tasks / "catalog-high-first"
    second = tasks / "catalog-high-second"
    first_case = json.loads((first / "environment/case.json").read_text())
    second_case = json.loads((second / "environment/case.json").read_text())
    first_model = first_case["tools"][0]["parameters"]["properties"]["model"]
    second_model = second_case["tools"][0]["parameters"]["properties"]["model"]

    assert (first / "instruction.md").read_text() == (
        second / "instruction.md"
    ).read_text()
    assert first_model["enum"] == second_model["enum"]
    assert first_model["description"] != second_model["description"]
    assert (first / "tests/expected.json").read_text() != (
        second / "tests/expected.json"
    ).read_text()
    assert all(
        name not in (first / "instruction.md").read_text()
        for name in first_model["enum"]
    )

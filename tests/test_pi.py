"""Pi JSON-event accounting without invoking a model or reading auth state."""

import json
import subprocess

import pytest

from expandorini.llm.base import LLMError, Usage
from expandorini.llm.pi import PiClient, extract_usage, parse_events


def assistant_message(usage, *, text="expanded query", stop_reason="stop"):
    return {
        "role": "assistant",
        "content": [{"type": "text", "text": text}],
        "usage": usage,
        "stopReason": stop_reason,
    }


def completion_events(message):
    # Print mode serializes both these events for each completed assistant turn.
    return [
        {"type": "message_end", "message": message},
        {"type": "turn_end", "message": message, "toolResults": []},
    ]


def test_counts_final_message_once_despite_streaming_and_turn_summary():
    message = assistant_message({"input": 10, "output": 5, "totalTokens": 15, "cost": {"total": 0.01}})
    events = [
        {"type": "message_start", "message": message},
        {"type": "message_update", "message": message},
        *completion_events(message),
        {"type": "agent_end", "messages": [message]},
        {"type": "message_end", "message": {"role": "toolResult", "usage": {"input": 999}}},
        {"type": "message_end", "message": {"role": "user", "usage": {"input": 999}}},
    ]
    # JSON decoding produces independent copies of the same message, as Pi does.
    parsed = parse_events("\n".join(json.dumps(event) for event in events))
    assert extract_usage(parsed) == Usage(10, 5, 15, 0.01)


def test_distinct_completions_with_identical_text_and_usage_both_count():
    message = assistant_message({"input": 10, "output": 5, "cost": {"total": 0.01}})
    events = [*completion_events(message), *completion_events(message)]
    assert extract_usage(iter(events)) == Usage(20, 10, 30, 0.02)


@pytest.mark.parametrize("usage", [
    {"input": 10, "output": 5, "totalTokens": 15, "cost": {"total": 0.01}},
    {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15, "cost_usd": 0.01},
    {"prompt_tokens": 10, "completion_tokens": 5, "total": 15, "cost": 0.01},
])
def test_usage_field_aliases(usage):
    assert extract_usage(completion_events(assistant_message(usage))) == Usage(10, 5, 15, 0.01)


@pytest.mark.parametrize("total", [None, 45])
def test_native_pi_cache_tokens_are_part_of_input_usage(total):
    usage = {
        "input": 10, "output": 5, "cacheRead": 20, "cacheWrite": 10,
        "cacheWrite1h": 5,  # Subset of cacheWrite; must not be added again.
        "cost": {"input": 0.01, "output": 0.02, "cacheRead": 0.003, "cacheWrite": 0.007, "total": 0.04},
    }
    if total is not None:
        usage["totalTokens"] = total
    assert extract_usage(completion_events(assistant_message(usage))) == Usage(40, 5, 45, 0.04)


def test_total_fallback_applies_to_each_completion():
    events = [
        *completion_events(assistant_message({"input": 10, "output": 5, "totalTokens": 15})),
        *completion_events(assistant_message({"input": 3, "output": 4})),
    ]
    assert extract_usage(events) == Usage(13, 9, 22)


def test_missing_usage_is_zero():
    assert extract_usage([]) == Usage()
    assert extract_usage(completion_events(assistant_message(None))) == Usage()


def test_client_reports_correct_result_and_running_totals(monkeypatch, tmp_path):
    message = assistant_message({"input": 10, "output": 5, "totalTokens": 15, "cost": {"total": 0.01}})
    stdout = "\n".join(json.dumps(event) for event in completion_events(message))
    monkeypatch.setattr(
        "expandorini.llm.pi.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout, stderr=""),
    )
    client = PiClient(agent_state_dir=tmp_path / "empty-auth", retries=0)
    result = client.complete([{"role": "user", "content": "query"}])
    assert result.text == "expanded query"
    assert result.usage == Usage(10, 5, 15, 0.01)
    assert client.usage_totals == {"calls": 1, **result.usage.to_dict()}


def test_provider_error_does_not_become_successful_completion(monkeypatch, tmp_path):
    message = assistant_message({}, text="", stop_reason="error")
    message["errorMessage"] = "provider failure"
    stdout = "\n".join(json.dumps(event) for event in completion_events(message))
    monkeypatch.setattr(
        "expandorini.llm.pi.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout, stderr=""),
    )
    client = PiClient(agent_state_dir=tmp_path / "empty-auth", retries=0)
    with pytest.raises(LLMError, match="provider failure"):
        client.complete([{"role": "user", "content": "query"}])

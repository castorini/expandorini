"""Offline regressions for Pi's JSON event usage accounting.

Protocol: https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/json.md
Usage: https://github.com/earendil-works/pi/blob/main/packages/ai/src/types.ts
"""

import pytest

from expandorini.llm.pi import extract_usage


def test_usage_counts_terminal_assistant_once():
    usage = {
        "input": 100,
        "output": 20,
        "cacheRead": 40,
        "cacheWrite": 10,
        "reasoning": 5,  # Already included in output, not another token charge.
        "totalTokens": 170,
        "cost": {"total": 0.01},
    }
    message = {"role": "assistant", "usage": usage}
    events = [
        {"type": "message_start", "message": message},
        {"type": "message_update", "usage": usage},
        {"type": "message_update", "message": message},
        {"type": "message_end", "message": message},
        {"type": "turn_end", "message": message, "toolResults": []},
        {"type": "agent_end", "messages": [message]},
    ]

    result = extract_usage(events)

    assert result.input_tokens == 150
    assert result.output_tokens == 20
    assert result.total_tokens == 170
    assert result.cost_usd == pytest.approx(0.01)


def test_usage_sums_separate_completions_with_per_message_total_fallback():
    events = [
        {"type": "message_end", "message": {
            "role": "assistant",
            "usage": {"input": 10, "output": 2, "totalTokens": 12, "cost": {"total": 0.001}},
        }},
        {"type": "message_end", "message": {
            "role": "assistant",
            "usage": {"input": 20, "output": 3, "cost": {"total": 0.002}},
        }},
    ]

    result = extract_usage(events)

    assert (result.input_tokens, result.output_tokens, result.total_tokens) == (30, 5, 35)
    assert result.cost_usd == pytest.approx(0.003)


@pytest.mark.parametrize("usage", [
    {"input_tokens": 30, "output_tokens": 4, "total_tokens": 34, "cost_usd": 0.003},
    {"prompt_tokens": 30, "completion_tokens": 4, "total_tokens": 34, "cost": 0.003},
])
def test_usage_accepts_normalized_token_names_without_adding_cache_twice(usage):
    usage = {**usage, "cacheRead": 10, "cacheWrite": 5}
    result = extract_usage([{"type": "message_end", "message": {"role": "assistant", "usage": usage}}])

    assert (result.input_tokens, result.output_tokens, result.total_tokens) == (30, 4, 34)
    assert result.cost_usd == pytest.approx(0.003)


def test_usage_ignores_non_assistant_messages_and_incomplete_snapshots():
    usage = {"input": 100, "output": 20, "cost": {"total": 0.01}}
    events = [
        {"type": "message_end", "message": {"role": "user", "usage": usage}},
        {"type": "message_end", "message": {"role": "toolResult", "usage": usage}},
        {"type": "message_update", "usage": usage},
        {"type": "message_end", "message": {"role": "assistant"}},
    ]

    result = extract_usage(events)

    assert result.to_dict() == {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cost_usd": 0.0}

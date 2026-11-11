"""OpenAI-compatible response handling without an SDK install or live calls."""

from types import SimpleNamespace
import sys
from unittest.mock import Mock

import pytest

from expandorini import Query, create_method
from expandorini.llm.base import LLMError, Usage
from expandorini.llm.openai_compat import OpenAIClient


def choice(content="useful expansion", finish_reason="stop", **message_fields):
    return SimpleNamespace(
        message=SimpleNamespace(content=content, **message_fields),
        finish_reason=finish_reason,
    )


def response(*choices):
    return SimpleNamespace(
        choices=list(choices),
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


@pytest.fixture
def client(monkeypatch):
    create = Mock()
    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=Mock(return_value=sdk)))
    monkeypatch.setattr("expandorini.llm.openai_compat.time.sleep", lambda _: None)
    return OpenAIClient("test-model", api_key="test-key", retries=2)


@pytest.mark.parametrize(
    "invalid_choice",
    [
        choice(None),
        choice(""),
        choice(" \n\t "),
        choice(None, finish_reason="length"),
        choice([{"type": "text", "text": "not a chat-completion string"}]),
        choice("refused", refusal="Cannot answer"),
        choice("partial text", finish_reason="content_filter"),
        choice("partial text", finish_reason="tool_calls"),
        choice("partial text", tool_calls=[{"id": "call_1"}]),
        choice("partial text", function_call={"name": "unexpected"}),
        SimpleNamespace(message=None, finish_reason="stop"),
    ],
)
def test_unusable_completions_fail_without_retry_and_keep_billed_usage(client, invalid_choice):
    create = client.client.chat.completions.create
    create.return_value = response(invalid_choice)

    with pytest.raises(LLMError):
        client.complete([{"role": "user", "content": "query"}])

    assert create.call_count == 1
    assert client.usage_totals == {
        "calls": 1, "input_tokens": 10, "output_tokens": 5,
        "total_tokens": 15, "cost_usd": 0.0,
    }


@pytest.mark.parametrize("finish_reason", ["stop", "length", None])
def test_nonempty_text_retains_output_and_token_cap(client, finish_reason):
    create = client.client.chat.completions.create
    create.return_value = response(choice("  useful expansion  ", finish_reason))

    result = client.complete([], max_tokens=37)

    assert result.text == "  useful expansion  "
    assert result.usage == Usage(10, 5, 15)
    assert create.call_args.kwargs["max_tokens"] == 37


@pytest.mark.parametrize("count", [0, 1, 3])
def test_requested_sample_count_must_match_without_fallback_or_retry(client, count):
    create = client.client.chat.completions.create
    create.return_value = response(*(choice(str(i)) for i in range(count)))

    with pytest.raises(LLMError, match=f"returned {count} choices; expected 2"):
        client.complete_n([], 2)

    assert create.call_count == 1
    assert client.usage_totals["calls"] == 1
    assert client.usage_totals["total_tokens"] == 15


def test_batch_usage_is_counted_once(client):
    client.client.chat.completions.create.return_value = response(choice("first"), choice("second"))

    results = client.complete_n([], 2)

    assert [result.text for result in results] == ["first", "second"]
    assert sum((result.usage for result in results), Usage()) == Usage(10, 5, 15)
    assert client.usage_totals["calls"] == 1
    assert client.usage_totals["total_tokens"] == 15


def test_invalid_choice_rejects_entire_batch(client):
    client.client.chat.completions.create.return_value = response(choice("valid"), choice(None))

    with pytest.raises(LLMError):
        client.complete_n([], 2)

    assert client.usage_totals["total_tokens"] == 15


class EndpointError(Exception):
    def __init__(self, status_code, message):
        super().__init__(message)
        self.status_code = status_code


def test_transient_transport_error_still_retries(client):
    create = client.client.chat.completions.create
    create.side_effect = [EndpointError(429, "busy"), response(choice())]

    assert client.complete([]).text == "useful expansion"
    assert create.call_count == 2
    assert client.usage_totals["calls"] == 1


def test_endpoint_rejecting_batch_sampling_still_falls_back_to_single_calls(client):
    create = client.client.chat.completions.create
    create.side_effect = [
        EndpointError(400, "parameter n is not supported"),
        response(choice("first")),
        response(choice("second")),
    ]

    results = client.complete_n([], 2, seed=13)

    assert [result.text for result in results] == ["first", "second"]
    assert [call.kwargs["seed"] for call in create.call_args_list] == [13, 13, 14]
    assert [call.kwargs.get("n", 1) for call in create.call_args_list] == [2, 1, 1]
    assert client.usage_totals["calls"] == 2
    assert client.usage_totals["total_tokens"] == 30


def test_query_expansion_raises_by_default_and_marks_opted_in_fallback(client):
    client.client.chat.completions.create.return_value = response(choice(None, "length"))
    method = create_method("query2doc", llm=client)
    query = Query("q1", "original query")

    with pytest.raises(LLMError):
        method.expand_batch([query], progress=False)
    result, = method.expand_batch([query], progress=False, on_error="fallback")

    assert result.expanded == query.text
    assert result.generated == []
    assert result.metadata["fallback"] is True
    assert "empty or non-text" in result.metadata["error"]
    assert client.usage_totals["calls"] == 2
    assert client.usage_totals["total_tokens"] == 30

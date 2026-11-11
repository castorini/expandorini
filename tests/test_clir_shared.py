from unittest.mock import Mock

import pytest

from expandorini.judge.store import JudgeStore
from expandorini.judge.umbrela import UmbrelaJudge
from expandorini.llm.base import ChatResult, LLMError, Usage
from expandorini.prompts import PromptBank
from expandorini.translate.llm import LLMTranslator


def client_with_responses(texts):
    client = Mock(model="test-model")
    client.complete.side_effect = [ChatResult(text, Usage(10, 20, 30), 0.1) for text in texts]
    return client


@pytest.mark.parametrize("text", ["", "   ", 'Translation: ""', "<think>reasoning</think>"])
def test_translation_rejects_empty_cleaned_output_instead_of_returning_source(text):
    client = client_with_responses([text])
    translator = LLMTranslator(client, PromptBank(packages=["expandorini.translate"]), target_lang="fa")

    with pytest.raises(LLMError, match="en to fa"):
        translator.translate("original English query")

    assert client.complete.call_count == 1


def test_translation_preserves_valid_output_and_usage():
    client = client_with_responses(['Translation: "متن فارسی"'])
    translator = LLMTranslator(client, PromptBank(packages=["expandorini.translate"]), target_lang="fa")

    result = translator.translate("original English query")

    assert result.text == "متن فارسی"
    assert len(result.chat_results) == 1
    assert result.chat_results[0].usage == Usage(10, 20, 30)


@pytest.mark.parametrize("mode,responses", [
    ("pointwise", ["Not relevant.\n##final score: 0", "Relevant.\n3"]),
    ("listwise", ['```json\n{"2": 3, "1": 0}\n```']),
    ("listwise", ["[1]: 0\n2: 3"]),
    ("listwise", ["0 3"]),
])
def test_judge_preserves_valid_grades_and_reuses_cached_results(mode, responses):
    client = client_with_responses(responses)
    judge = UmbrelaJudge(client, PromptBank(packages=["expandorini.judge"]), mode=mode)
    docs = [("d1", "first passage"), ("d2", "second passage")]

    grades, calls = judge.grade("query", docs)
    cached_grades, cached_calls = judge.grade("query", docs)

    assert grades == cached_grades == {"d1": 0, "d2": 3}
    assert len(calls) == client.complete.call_count == len(responses)
    assert cached_calls == []
    assert sum((call.usage for call in calls), Usage()) == Usage(
        10 * len(responses), 20 * len(responses), 30 * len(responses),
    )


@pytest.mark.parametrize("mode,response", [
    ("pointwise", "I cannot judge this passage"),
    ("pointwise", "Reasoning mentions category 3.\nUnfinished reasoning"),
    ("pointwise", "##final score: 1\n##final score: 3"),
    ("pointwise", "##final score: 4"),
    ("pointwise", "-1"),
    ("pointwise", "2.5"),
    ("listwise", '{"1": 0}'),
    ("listwise", '{"1": 0, "2": "unknown"}'),
    ("listwise", '{"1": 0, "2": 4}'),
    ("listwise", '{"1": 0, "1": 3, "2": 1}'),
    ("listwise", '{"1": 0, "2": 3, "3": 1}'),
    ("listwise", '[{"1": 0, "2": 3}]'),
    ("listwise", '{"1": 0, "2":'),
    ("listwise", "1: 0\n1: 3"),
    ("listwise", "0 3 1"),
])
def test_judge_aborts_invalid_responses_without_caching_fabricated_grades(mode, response):
    client = client_with_responses([response])
    store = JudgeStore()
    judge = UmbrelaJudge(client, PromptBank(packages=["expandorini.judge"]), mode=mode, store=store)

    with pytest.raises(LLMError) as raised:
        judge.grade("query", [("d1", "first passage"), ("d2", "second passage")])

    assert mode in str(raised.value) and "d1" in str(raised.value)
    assert client.complete.call_count == 1
    assert len(store) == 0


@pytest.mark.parametrize("grade", [None, -1, 4, 2.5, True, "invalid"])
def test_judge_rejects_invalid_cached_grades_without_calling_the_model(grade):
    client = client_with_responses([])
    store = Mock()
    store.get.return_value = {"grade": grade}
    judge = UmbrelaJudge(client, PromptBank(packages=["expandorini.judge"]), mode="pointwise", store=store)

    with pytest.raises(LLMError, match="cached pointwise judgment for document 'd1'"):
        judge.grade("query", [("d1", "passage")])

    client.complete.assert_not_called()
    store.put.assert_not_called()

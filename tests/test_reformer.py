import json
from unittest.mock import Mock

import pytest

from expandorini import Query, create_method
from expandorini.llm.base import ChatResult, LLMError, Usage


@pytest.mark.parametrize("fenced", [False, True])
def test_reformer_selects_a_catalog_pattern_then_applies_it(fenced):
    client = Mock(model="test-model")
    selection = json.dumps({"pattern_name": "Temporal Adjustment", "description": "Literal } in JSON text"})
    if fenced:
        selection = f"```json\n{selection}\n```"
    client.complete.side_effect = [
        ChatResult(selection, Usage(10, 5, 15), 0.1),
        ChatResult("when do babies start teething", Usage(10, 5, 15), 0.1),
    ]
    method = create_method("reformer", llm=client)
    result, = method.expand_batch(
        [Query("q1", "when kids start teething")],
        ctx_map={"q1": ["Babies usually begin teething in their first year."]}, progress=False,
    )

    assert result.metadata["pattern"] == "Temporal Adjustment"
    assert result.generated == ["when do babies start teething"]
    assert result.expanded == "when kids start teething when do babies start teething"
    assert [record.label for record in result.rounds] == ["select", "apply"]
    assert result.n_llm_calls == client.complete.call_count == 2
    assert result.usage == Usage(20, 10, 30)


@pytest.mark.parametrize("responses,stage", [
    (["not JSON"], "selection"),
    (['{"pattern_name": "unfinished'], "selection"),
    ([json.dumps([{"pattern_name": "Temporal Adjustment"}])], "selection"),
    ([json.dumps({"pattern_name": "Temporal Adjustment"}) + " trailing incomplete output"], "selection"),
    ([json.dumps({"pattern_name": "invented", "transformation_rule": "invented rule"})], "selection"),
    ([json.dumps({"pattern_name": "Temporal Adjustment"}), '""'], "apply"),
])
def test_reformer_aborts_on_invalid_selection_or_empty_reformulation(responses, stage):
    client = Mock(model="test-model")
    client.complete.side_effect = [ChatResult(text, Usage(), 0) for text in responses]
    method = create_method("reformer", llm=client)

    with pytest.raises(LLMError, match=f"reformer query 'q1', {stage} stage"):
        method.expand_batch([Query("q1", "query")], ctx_map={"q1": ["retrieved passage"]}, progress=False)

    assert client.complete.call_count == len(responses)

import json
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from expandorini.cli import app
from expandorini.llm.base import ChatResult, LLMError, Usage


QUESTIONS = {"question2": "What does a literal } mean?", "question1": "What is the main idea?"}
ANSWERS = {"answer1": "First answer", "answer2": "Second answer"}


def run_qa(tmp_path, monkeypatch, responses, queries="q1\toriginal query\n", extra_args=()):
    client = Mock(model="test-model")
    client.complete.side_effect = [ChatResult(text, Usage(10, 20, 30), 0.1) for text in responses]
    monkeypatch.setattr("expandorini.llm.build_llm", lambda config: client)
    topics = tmp_path / "queries.tsv"
    topics.write_text(queries)
    output = tmp_path / "expansions.jsonl"
    result = CliRunner().invoke(app, [
        "run", "--method", "qa_expand", "--queries", str(topics),
        "--out", str(output), "--no-progress", *extra_args,
    ])
    return result, output, client


@pytest.mark.parametrize("feedback", [
    {"answer2": "Refined answer"}, {}, {"answer1": "", "answer2": " "},
])
def test_qa_run_honors_feedback_and_records_all_three_stages(tmp_path, monkeypatch, feedback):
    responses = [f"```json\n{json.dumps(QUESTIONS)}\n```", json.dumps(ANSWERS), json.dumps(feedback)]
    result, output, client = run_qa(tmp_path, monkeypatch, responses)

    assert result.exit_code == 0, result.output
    row, = [json.loads(line) for line in output.read_text().splitlines()]
    kept = [value.strip() for value in feedback.values() if value.strip()]
    assert row["generated"] == kept
    assert row["expanded"] == " ".join(["original query"] * 3 + kept)
    assert row["metadata"] == {
        "questions": [QUESTIONS["question1"], QUESTIONS["question2"]],
        "n_answers": 2, "n_kept": len(kept),
    }
    assert row["n_llm_calls"] == client.complete.call_count == 3
    assert [record["label"] for record in row["rounds"]] == ["questions", "answers", "feedback"]
    assert [record["n_llm_calls"] for record in row["rounds"]] == [1, 1, 1]
    assert row["usage"] == Usage(30, 60, 90).to_dict()
    assert "expanded=1 fallbacks=0" in result.output


@pytest.mark.parametrize("stage,bad_response", [
    ("questions", "not JSON"),
    ("questions", json.dumps([QUESTIONS])),
    ("questions", '{"question1": null}'),
    ("questions", '{}'),
    ("answers", '{"answer1": "unfinished'),
    ("answers", '{"answer1": "Only one answer"}'),
    ("answers", '{"answer1": "First", "answer2": " "}'),
    ("answers", '{"answer1": "First", "answer2": ["Second"]}'),
    ("feedback", "not JSON"),
    ("feedback", '{"answer_summary": "unexpected field"}'),
    ("feedback", '{"answer3": "No such initial answer"}'),
    ("feedback", '{"answer1": null}'),
])
def test_qa_run_aborts_at_invalid_stage_without_writing_partial_results(
    tmp_path, monkeypatch, stage, bad_response,
):
    valid = [json.dumps(QUESTIONS), json.dumps(ANSWERS), '{"answer1": "Refined answer"}']
    stage_index = ["questions", "answers", "feedback"].index(stage)
    responses = valid + valid[:stage_index] + [bad_response]
    result, output, client = run_qa(
        tmp_path, monkeypatch, responses, queries="q1\tvalid query\nq2\tinvalid query\n",
    )

    assert result.exit_code != 0
    assert isinstance(result.exception, LLMError), result.exception
    assert "q2" in str(result.exception) and stage in str(result.exception)
    assert client.complete.call_count == 4 + stage_index
    assert not output.exists()
    assert "expanded=" not in result.output


def test_qa_fallback_requires_explicit_opt_in_and_reports_the_failure(tmp_path, monkeypatch):
    result, output, client = run_qa(
        tmp_path, monkeypatch,
        [json.dumps(QUESTIONS), '{"answer1": "unfinished'],
        extra_args=["--fallback-on-error"],
    )

    assert result.exit_code == 0, result.output
    row, = [json.loads(line) for line in output.read_text().splitlines()]
    assert row["expanded"] == "original query" and row["generated"] == []
    assert row["metadata"]["fallback"] is True
    assert "q1" in row["metadata"]["error"] and "answers" in row["metadata"]["error"]
    assert client.complete.call_count == 2
    assert "expanded=1 fallbacks=1" in result.output

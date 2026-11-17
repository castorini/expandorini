import json
from unittest.mock import Mock

from typer.testing import CliRunner

from expandorini.cli import app
from expandorini.llm.base import ChatResult, LLMError, Usage


QUESTIONS = {"question1": "What is the main idea?", "question2": "What examples explain it?"}
ANSWERS = {"answer1": "First answer", "answer2": "Second answer"}


def run_qa(tmp_path, monkeypatch, responses, queries="q1\toriginal query\n"):
    client = Mock(model="test-model")
    client.complete.side_effect = [ChatResult(text, Usage(10, 20, 30), 0.1) for text in responses]
    monkeypatch.setattr("expandorini.llm.build_llm", lambda config: client)
    topics = tmp_path / "queries.tsv"
    topics.write_text(queries)
    output = tmp_path / "expansions.jsonl"
    result = CliRunner().invoke(app, [
        "run", "--method", "qa_expand", "--queries", str(topics),
        "--out", str(output), "--no-progress",
    ])
    return result, output


def test_qa_run_records_the_complete_expansion(tmp_path, monkeypatch):
    responses = [json.dumps(QUESTIONS), json.dumps(ANSWERS), '{"answer2": "Refined answer"}']
    result, output = run_qa(tmp_path, monkeypatch, responses)

    assert result.exit_code == 0, result.output
    row, = [json.loads(line) for line in output.read_text().splitlines()]
    assert row["generated"] == ["Refined answer"]
    assert "original query" in row["expanded"] and "Refined answer" in row["expanded"]
    assert row["n_llm_calls"] == 3
    assert row["usage"] == Usage(30, 60, 90).to_dict()
    assert [record["label"] for record in row["rounds"]] == ["questions", "answers", "feedback"]
    assert "expanded=1 fallbacks=0" in result.output


def test_failed_qa_batch_does_not_publish_partial_results(tmp_path, monkeypatch):
    responses = [
        json.dumps(QUESTIONS), json.dumps(ANSWERS), '{"answer1": "Refined answer"}',
        json.dumps(QUESTIONS), '{"answer1": "unfinished',
    ]
    result, output = run_qa(
        tmp_path, monkeypatch, responses, queries="q1\tvalid query\nq2\tinvalid query\n",
    )

    assert result.exit_code != 0
    assert isinstance(result.exception, LLMError), result.exception
    assert "q2" in str(result.exception)
    assert not output.exists()
    assert "expanded=" not in result.output

import json
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

pytest.importorskip("ir_measures")

from expandorini import cli
from expandorini.evaluation.qrels import read_trec_qrels
from expandorini.evaluation.trec import read_run, write_run


@pytest.fixture
def native_backend(tmp_path, monkeypatch):
    package = tmp_path / "pyserini"
    package.mkdir()
    (package / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "pyserini", raising=False)
    native = SimpleNamespace(
        calls=[], error=None, exit_code=0, output=None,
        aggregates={"ndcg_cut_1": 0.1234, "ndcg_cut_2": 0.2234, "judged_1": 0.6,
                    "judged_2": 0.4, "recall_2": 0.6789, "recall_100": 0.3567,
                    "map_cut_100": 0.2345, "recip_rank": 0.3456, "recall_1000": 0.4567},
        per_query={},
    )

    def execute(argv, **kwargs):
        assert argv[1:3] == ["-m", "pyserini.eval.trec_eval"]
        native_measures = [argv[i + 1] for i, value in enumerate(argv) if value == "-m" and i > 1]
        assert len({measure.partition(".")[0] for measure in native_measures}) == len(native_measures)
        measures = []
        for measure in native_measures:
            family, separator, cutoffs = measure.partition(".")
            if separator:
                measures.extend(f"{family}_{cutoff}" for cutoff in cutoffs.split(","))
            else:
                measures.append(family)
        native.calls.append({
            "argv": argv, "measures": measures, "native_measures": native_measures,
            "qrels": read_trec_qrels(argv[-2]), "run": read_run(argv[-1]),
        })
        if native.error is not None:
            raise native.error
        output = native.output
        if output is None:
            lines = []
            for measure in measures:
                per_query = native.per_query.get(measure, {})
                aggregate = native.aggregates.get(measure)
                if measure == "num_ret":
                    per_query = {qid: len(docs) for qid, docs in native.calls[-1]["run"].items()
                                 if qid in native.calls[-1]["qrels"]}
                    aggregate = sum(per_query.values())
                if "-q" in argv:
                    lines.extend(f"{measure}\t{qid}\t{value}\n"
                                 for qid, value in per_query.items())
                lines.append(f"{measure}\tall\t{aggregate}\n")
            output = "".join(lines)
        if native.exit_code and kwargs.get("check"):
            raise subprocess.CalledProcessError(native.exit_code, argv, output=output, stderr="native evaluation failed")
        return subprocess.CompletedProcess(argv, native.exit_code, output, "native evaluation failed" if native.exit_code else "")

    monkeypatch.setattr(subprocess, "run", execute)
    return native


@pytest.fixture
def coverage_inputs(tmp_path):
    qrels = tmp_path / "qrels.txt"
    qrels.write_text("q1 0 d1 1\nq2 0 d2 1\nq3 0 d3 1\n")
    run = tmp_path / "run.txt"
    write_run(run, {"q1": {"d1": 2.0, "u1": 1.0}, "q2": {"d2": 1.0}, "qx": {"u2": 3.0, "u3": 2.0}})
    return ["evaluate", "--qrels", str(qrels), "--run", str(run), "--metrics", "nDCG@1,Judged@2"]


@pytest.mark.parametrize("backend", [None, "pyserini", "ir_measures"])
def test_cli_uses_one_selected_backend_for_every_requested_metric(coverage_inputs, native_backend, backend):
    args = coverage_inputs if backend is None else [*coverage_inputs, "--eval-backend", backend]
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    if backend == "ir_measures":
        assert "eval_backend=ir_measures" in result.output
        assert "nDCG@1=0.6667" in result.output
        assert "Judged@2=0.5000" in result.output
        assert native_backend.calls == []
    else:
        assert "eval_backend=pyserini" in result.output
        assert "nDCG@1=0.1234" in result.output
        assert "Judged@2=0.4000" in result.output
        assert {m for call in native_backend.calls for m in call["measures"]} == {"ndcg_cut_1", "judged_2", "num_ret"}
        assert all("-c" in call["argv"] for call in native_backend.calls)


@pytest.mark.parametrize("backend", [None, "pyserini"])
def test_cli_auto_uses_ir_only_when_pyserini_is_unavailable(coverage_inputs, monkeypatch, backend):
    monkeypatch.setitem(sys.modules, "pyserini", None)
    external = Mock(side_effect=AssertionError("native evaluator must not start"))
    monkeypatch.setattr(subprocess, "run", external)
    args = coverage_inputs if backend is None else [*coverage_inputs, "--eval-backend", backend]
    result = CliRunner().invoke(cli.app, args)
    if backend is None:
        assert result.exit_code == 0, result.output
        assert "eval_backend=ir_measures" in result.output
        assert "nDCG@1=0.6667" in result.output
        assert "Judged@2=0.5000" in result.output
    else:
        assert result.exit_code != 0
        assert "pyserini" in str(result.exception).lower()
    external.assert_not_called()


@pytest.mark.parametrize("failure", ["exception", "nonzero_exit", "missing_output", "wrong_metric", "nonfinite"])
def test_cli_does_not_fall_back_after_native_evaluation_failure(coverage_inputs, native_backend, failure):
    if failure == "exception":
        native_backend.error = OSError("native process could not start")
    elif failure == "nonzero_exit":
        native_backend.exit_code = 2
    elif failure == "missing_output":
        native_backend.output = ""
    elif failure == "wrong_metric":
        native_backend.output = "unrequested_metric\tall\t1.0\n"
    else:
        native_backend.output = "ndcg_cut_1\tall\tnan\njudged_2\tall\t0.4\nnum_ret\tall\t3\n"
    result = CliRunner().invoke(cli.app, coverage_inputs)
    assert result.exit_code != 0
    assert native_backend.calls
    assert "nDCG@1=" not in result.output
    assert "Judged@2=" not in result.output


@pytest.mark.parametrize("omit_returned_query", [False, True])
def test_native_cli_preserves_subset_exclusions_and_zero_hit_queries_in_per_query_output(tmp_path, native_backend, omit_returned_query):
    qrels = tmp_path / "qrels.txt"
    qrels.write_text("q1 0 d1 1\nq2 0 d2 1\nq3 0 d3 1\n")
    run = tmp_path / "run.txt"
    write_run(run, {"q1": {"q1": 3.0, "d1": 2.0}, "q2": {"q2": 3.0}, "q3": {"d3": 1.0}, "qx": {"u": 1.0}})
    subset = tmp_path / "queries.tsv"
    subset.write_text("q1\tfirst\nq2\tsecond\n")
    output = tmp_path / "per_query.jsonl"
    native_backend.aggregates = {"ndcg_cut_1": 0.5, "recall_2": 0.5}
    native_backend.per_query = {measure: {} if omit_returned_query else {"q1": 1.0}
                                for measure in native_backend.aggregates}
    result = CliRunner().invoke(cli.app, [
        "evaluate", "--dataset", "beir-arguana", "--qrels", str(qrels), "--run", str(run),
        "--queries", str(subset), "--metrics", "nDCG@1,R@2", "--eval-backend", "pyserini",
        "--per-query-out", str(output),
    ])
    if omit_returned_query:
        assert result.exit_code != 0
        assert isinstance(result.exception, ValueError)
        assert "ndcg_cut_1" in str(result.exception)
        assert "q1" in str(result.exception)
        assert not output.exists()
        return
    assert result.exit_code == 0, result.output
    assert "eval_backend=pyserini" in result.output
    assert "queries=2" in result.output
    assert "nDCG@1=0.5000" in result.output
    assert "R@2=0.5000" in result.output
    for call in native_backend.calls:
        assert call["qrels"] == {"q1": {"d1": 1}, "q2": {"d2": 1}}
        assert call["run"] == {"q1": {"d1": 2.0}}
    rows = {row["qid"]: row["metrics"] for row in map(json.loads, output.read_text().splitlines())}
    assert rows == {"q1": {"nDCG@1": 1.0, "R@2": 1.0}, "q2": {"nDCG@1": 0.0, "R@2": 0.0}}


@pytest.mark.parametrize("unsupported", ["empty_run", "judged_per_query"])
def test_native_cli_reports_unsupported_inputs_without_switching_backend(coverage_inputs, native_backend, tmp_path, unsupported):
    args = [*coverage_inputs, "--eval-backend", "pyserini"]
    output = tmp_path / "per_query.jsonl"
    if unsupported == "empty_run":
        run = args[args.index("--run") + 1]
        write_run(run, {})
    else:
        args.extend(["--per-query-out", str(output)])
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code != 0
    assert not output.exists()
    if unsupported == "empty_run":
        assert "empty" in str(result.exception).lower()
        assert native_backend.calls == []
    else:
        assert "per-query" in str(result.exception).lower()


def test_native_cli_keeps_metric_cutoffs_and_relevance_thresholds_separate(coverage_inputs, native_backend):
    args = list(coverage_inputs)
    args[args.index("--metrics") + 1] = "nDCG@1,nDCG@2,AP(rel=2)@100,RR(rel=2)@10,R(rel=2)@100,R(rel=2)@1000,Judged@1,Judged@2"
    result = CliRunner().invoke(cli.app, [*args, "--eval-backend", "pyserini"])
    assert result.exit_code == 0, result.output
    for metric, value in {"nDCG@1": "0.1234", "nDCG@2": "0.2234", "AP(rel=2)@100": "0.2345",
                          "RR(rel=2)@10": "0.3456", "R(rel=2)@100": "0.3567", "R(rel=2)@1000": "0.4567",
                          "Judged@1": "0.6000", "Judged@2": "0.4000"}.items():
        assert f"{metric}={value}" in result.output
    assert {measure for call in native_backend.calls for measure in call["native_measures"]} == {
        "ndcg_cut.1,2", "map_cut.100", "recip_rank", "recall.100,1000", "judged.1,2", "num_ret",
    }
    for call in native_backend.calls:
        argv = call["argv"]
        if "ndcg_cut_1" in call["measures"]:
            assert "-l" not in argv
        else:
            assert argv[argv.index("-l") + 1] == "2"
        if "recip_rank" in call["measures"]:
            assert argv[argv.index("-M") + 1] == "10"
        else:
            assert "-M" not in argv

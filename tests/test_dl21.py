"""DL21 catalog and scoring contracts, without dataset or index downloads."""

import pytest

from expandorini.benchmarks import EvaluationProtocol, benchmarks, corpora


def test_dl21_reuses_v2_corpus_with_its_own_topic_and_judgment_sources():
    benchmark = benchmarks.get("dl21")
    assert benchmark.corpus is corpora.get("msmarco-v2-passage")
    assert benchmark.corpus is benchmarks.get("dl22").corpus is benchmarks.get("dl23").corpus
    assert benchmark.index_for("pyserini") == "msmarco-v2-passage"
    assert benchmark.topics == {
        "pyserini": "dl21", "irds": "msmarco-passage-v2/trec-dl-2021/judged",
    }
    assert benchmark.qrels == {
        "pyserini": "dl21-passage", "irds": "msmarco-passage-v2/trec-dl-2021/judged",
    }
    assert (benchmark.k1, benchmark.b) == (0.9, 0.4)
    assert type(benchmark.protocol) is EvaluationProtocol
    assert benchmark.collapse_segments is False


def test_dl21_defaults_preserve_graded_ndcg_binary_threshold_and_ap_cutoff():
    pytest.importorskip("ir_measures", reason="install the eval extra to check DL21 scoring")
    benchmark = benchmarks.get("dl21")
    qrels = {
        "q1": {"related": 1, "related-missing": 1, "relevant": 2},
        "q2": {"missing-relevant": 2},
    }
    # The grade-1 passage earns graded nDCG credit, but no binary AP/recall
    # credit. The only binary-relevant hit is just outside the AP@100 cutoff.
    hits = {"related": 102.0}
    hits.update({f"unjudged-{rank}": 102.0 - rank for rank in range(2, 101)})
    hits["relevant"] = 1.0
    evaluator = benchmark.build_evaluator(qrels=qrels, backend="ir_measures")
    scores = evaluator.aggregate({"q1": hits})

    assert evaluator.query_ids == {"q1", "q2"}
    assert 0.0 < scores["nDCG@10"] < 0.5
    assert scores["AP(rel=2)@100"] == 0.0
    assert scores["R(rel=2)@100"] == 0.0
    assert scores["R(rel=2)@1000"] == 0.5
    # Ensure this fixture would catch accidentally copying untruncated AP.
    full_ap = benchmark.evaluate({"q1": hits}, ["AP(rel=2)"], qrels=qrels, backend="ir_measures")
    assert full_ap["AP(rel=2)"] == pytest.approx(1 / 202)

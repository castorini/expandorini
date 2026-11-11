from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from expandorini.retrieval.base import Hit
from expandorini.retrieval.pyserini_local import PyseriniSearcher


@pytest.mark.parametrize("scenario", ["backend_error", "missing_query", "results", "empty_batch", "blank_queries"])
def test_batch_search_preserves_results_and_surfaces_failures(scenario):
    backend = Mock()
    searcher = object.__new__(PyseriniSearcher)
    searcher.searcher = backend
    queries = ["", "first query", " \t", "zero-hit query"]
    backend.batch_search.return_value = {
        "0": [SimpleNamespace(docid="d1", score=2.5, raw=None)], "1": [],
    }

    if scenario == "backend_error":
        error = RuntimeError("batch failed")
        backend.batch_search.side_effect = error
        with pytest.raises(RuntimeError) as raised:
            searcher.batch_search(queries, k=7, num_threads=3)
        assert raised.value is error
    elif scenario == "missing_query":
        backend.batch_search.return_value = {"0": []}
        with pytest.raises(RuntimeError, match="omitted query IDs: 1"):
            searcher.batch_search(queries, k=7, num_threads=3)
    elif scenario == "results":
        assert searcher.batch_search(queries, k=7, num_threads=3) == [
            [], [Hit(docid="d1", score=2.5, content="", rank=1)], [], [],
        ]
    else:
        queries = [] if scenario == "empty_batch" else ["", " \t"]
        assert searcher.batch_search(queries, k=7, num_threads=3) == [[] for _ in queries]

    if scenario in ("empty_batch", "blank_queries"):
        backend.batch_search.assert_not_called()
    else:
        backend.batch_search.assert_called_once_with(["first query", "zero-hit query"], ["0", "1"], k=7, threads=3)
    backend.search.assert_not_called()

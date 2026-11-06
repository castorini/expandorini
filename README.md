# Expandorini

A Python toolkit for LLM-based query expansion, retrieval, and evaluation.

For BM25 baseline commands and expected Pyserini/Anserini scores, see
[BM25 Reproductions](docs/onboarding_bm25.md).

## Install

Requires Python 3.11+; the checkout defaults to 3.12. With
[uv](https://docs.astral.sh/uv/getting-started/installation/):

```bash
git clone git@github.com:castorini/expandorini.git
cd expandorini
uv sync --locked
```

For pip, run `python -m pip install -e .` from the checkout in a virtual environment.

Optional integrations:

| Extra | Enables |
| --- | --- |
| `openai` | OpenAI-compatible endpoints, including vLLM |
| `eval` | Retrieval metrics via `ir-measures` |
| `datasets` | `ir_datasets`, parquet, and Hugging Face datasets |
| `pyserini` | Local Lucene retrieval; requires Java 21 |
| `dense` | Pyserini + CPU FAISS, PyTorch, and Transformers; requires Java 21 |

Combine the extras you need in one sync, then use `uv run --no-sync`:

```bash
uv sync --locked --extra pyserini --extra eval
```

## Quick start

Run the baseline without a model:

```bash
printf '1\twhat is query expansion?\n' > queries.tsv
uv run --no-sync expandorini run --method direct \
  --queries queries.tsv --out direct.jsonl
```

For LLM expansion, install and authenticate `pi` separately, then select a model
available to your account:

```bash
uv run --no-sync expandorini run --method query2doc \
  --queries queries.tsv --backbone pi --model openai-codex/gpt-6-luna \
  --param temperature=null --out expanded.jsonl
```

`temperature=null` avoids the current `pi` CLI's unsupported temperature flag.
For OpenAI-compatible endpoints, install the `openai` extra, set `OPENAI_API_KEY`
and optionally `OPENAI_BASE_URL`, and use `--backbone openai --model MODEL`.
The CLI also loads credentials from `.env`. Hosted retrieval uses `CASTORINI_API_TOKEN`.

Empty, refused, or filtered OpenAI-compatible responses raise an error. Use
`--fallback-on-error` to emit the original query with a fallback marker instead.
Nonempty responses that reach the output token limit remain usable.

Retrieve and evaluate using an existing Lucene index and TREC qrels matching your queries:

```bash
uv run --no-sync expandorini retrieve --in expanded.jsonl \
  --searcher pyserini --index /path/to/index --k 100 --out run.txt
uv run --no-sync expandorini evaluate --run run.txt \
  --qrels /path/to/qrels.txt --metrics 'nDCG@10,R@100'
```

Evaluation includes every judged query, counting queries with no retrieved documents
as zero. For an intentionally limited run, add `--queries subset.tsv` to select the
judged queries in that file. Pass `--dataset NAME` for a registered benchmark's
metrics, document exclusions, and segment collapsing, even when overriding its qrels
with `--qrels`. BRIGHT benchmarks with excluded documents also need the `datasets`
extra. The `pipeline` command applies these rules to its processed query set,
including when using `--limit`.

Discover methods and resources with `expandorini methods`, `expandorini prompts list`,
and `expandorini datasets list` through `uv run --no-sync`. Add `--help` to any command.

## Python API

```python
from expandorini import Query, create_method

result = create_method("direct").expand(Query("1", "what is query expansion?"))
print(result.expanded)
```

## Corpora and benchmarks

A `Corpus` provides document access and index references. A `Benchmark` adds
queries, judgments, and an `EvaluationProtocol`. The registry contains 42 benchmarks
sharing 25 corpora; for example, DL19 and DL20 use the same MS MARCO v1 passage corpus.
Registry lookup does not download data or open an index.

```python
from expandorini.benchmarks import benchmarks, corpora
from expandorini.evaluation import read_run

benchmark = benchmarks.get("beir-arguana")
queries = benchmark.load_queries()
qrels = benchmark.load_qrels()
document = benchmark.corpus.get_document("document-id")  # None if absent
scores = benchmark.evaluate(read_run("run.txt"))

assert benchmarks.get("dl19").corpus is benchmarks.get("dl20").corpus
corpus = corpora.get("msmarco-v1-passage")
```

`benchmark.evaluate()` and `benchmark.build_evaluator()` apply the benchmark's
metrics, document normalization, exclusions, and judged-query set. Pass `query_ids`
for an intentional subset or `metrics` to choose different measures. Supplying a
custom `qrels` mapping retains the benchmark's other evaluation requirements.
Use `benchmark.build_evaluator().per_query_table(run)` for individual query scores.
The CLI's `evaluate` and `pipeline` commands use these same objects.

Corpus adapters load on first access: `IRDatasetsCorpus` uses the `datasets` extra;
`JsonlCorpus` streams local documents; `IndexedCorpus` supports lookup through an
existing searcher and raises `NotImplementedError` for bulk iteration. A
`Document` has `docid`, retrieval-ready `text`, and an optional `title`.

For a local benchmark, use ordinary objects:

```python
from expandorini.benchmarks import Benchmark, EvaluationProtocol, JsonlCorpus, benchmarks

local = Benchmark(
    name="local", title="Local benchmark",
    corpus=JsonlCorpus(name="local-docs", path="documents.jsonl"),
    topics={"path": "queries.tsv"},
    qrels={"path": "qrels.txt"},
    protocol=EvaluationProtocol(metrics=("nDCG@10", "R@100")),
)
benchmarks.register(local.name, local)
```

Local corpus rows use `{"docid": "d1", "text": "document text", "title": "optional"}`.
Document iteration streams the file; lookup scans it. Subclass `Corpus` for another
document source, or `EvaluationProtocol` to customize `load_exclusions(query_ids)`
and `normalize_run(run, *, collapse_segments=False)`. `SelfMatchProtocol` and
`BrightProtocol` provide the existing special cases. Custom normalizers should
leave the input unchanged and be idempotent so saved runs can be evaluated again.

The packaged YAML separates `corpora` from `datasets`, with each dataset referencing
a corpus. `load_catalog("catalog.yaml")` loads a separate catalog with `.corpora`
and `.benchmarks` registries; local source paths in custom version-2 catalogs are
relative to that YAML file. Existing dataset names, CLI commands, and metadata
helpers in `expandorini.evaluation.datasets` remain available. `datasets show NAME`
also reports the corpus and evaluation protocol.

## Development

```bash
uv run --locked --extra eval pytest
uv build
```

Run `uv lock` after changing dependencies and commit it with `pyproject.toml`.

# Usage and development

This guide covers installation, optional integrations, the Python API, and development checks. For benchmark reproduction, see the [BM25 onboarding guide](onboarding_bm25.md).

## 1. Install

Use **Python 3.12** and [uv](https://docs.astral.sh/uv/getting-started/installation/) **0.13.6 or newer**.

Clone the repository with your GitHub SSH access, then work from its root:

```bash
git clone git@github.com:castorini/expandorini.git
cd expandorini
```

**Expected:** the repository is available in the `expandorini` directory.

**Disk:** approximately 10 MB for the checkout.
**Wall time:** under 1 minute.

Install the locked dependencies:

```bash
uv sync --locked --python 3.12
```

**Expected:** uv creates `.venv` and installs Expandorini and its base dependencies.

**Disk:** allow about 100 MB for the environment and package cache, plus space for Python if uv needs to download it.
**Wall time:** under 1 minute with Python already installed. Download speed affects first-use timing.

Discover methods with `uv run --no-sync expandorini methods`, prompts with `uv run --no-sync expandorini prompts list`, and benchmarks with `uv run --no-sync expandorini datasets list`. Add `--help` to any command for its options.

## 2. Retrieve and evaluate

Follow the [BM25 onboarding guide](onboarding_bm25.md) to load DL19 and DL20, retrieve passages, and reproduce their scores. It starts with a shared 2.7 GB index and includes the other benchmarks in an optional section.

For expanded queries, `retrieve` accepts the JSONL file through `--in`. Use `--dataset NAME` when evaluating a registered benchmark so its document exclusions, segment handling, and judged-query set are applied.

## Optional features

<details>
<summary>Install optional packages</summary>

Choose the extras needed for your workflow:

| Extra | Enables |
| --- | --- |
| `openai` | OpenAI-compatible endpoints, including vLLM |
| `eval` | Evaluation with `ir_measures` |
| `datasets` | `ir_datasets`, Hugging Face datasets, and parquet files |
| `pyserini` | Lucene retrieval and Pyserini evaluation; requires Java 21 |
| `dense` | Dense retrieval with Pyserini, CPU FAISS, PyTorch, and Transformers; requires Java 21 |

Include all the extras you need in the same `uv sync` command. Use `uv run --no-sync` afterward to use that environment.

For BM25 benchmarks:

```bash
uv sync --locked --python 3.12 --extra pyserini --extra eval --extra datasets
```

**Expected:** the environment includes the retrieval, evaluation, and dataset packages. Python 3.12 selects Pyserini 2.4.0.

**Disk:** allow roughly 10 GB for dependencies and caches. Dataset indexes require additional space listed in the onboarding guide.
**Wall time:** about 1–5 minutes on first installation.

For OpenAI-compatible endpoints only:

```bash
uv sync --locked --python 3.12 --extra openai
```

**Expected:** the environment includes the OpenAI-compatible client.

**Disk:** allow about 100 MB for the client, dependencies, and caches.
**Wall time:** under 1 minute.

If you need both workflows, add `--extra openai` to the BM25 installation command above.

</details>

<details>
<summary>Expand queries with an LLM</summary>

Create a query file for either backend below. The generated text depends on the selected model.

```bash
mkdir -p outputs/quickstart
printf '1\twhat is query expansion?\n' > outputs/quickstart/queries.tsv
```

**Expected:** `outputs/quickstart/queries.tsv` contains one query ID and query, separated by a tab.

**Disk:** less than 1 KB.
**Wall time:** a few seconds.

### Pi

Install and authenticate `pi` separately. Set `MODEL` to a model available in your Pi account, then run:

```bash
uv run --no-sync expandorini run --method query2doc \
  --queries outputs/quickstart/queries.tsv \
  --backbone pi --model "${MODEL:?Set MODEL to a model available to your backend}" \
  --param temperature=null \
  --out outputs/quickstart/expanded.jsonl --no-progress
```

**Expected output** after a successful response:

```text
expanded=1 fallbacks=0 out=outputs/quickstart/expanded.jsonl
```

The file contains the generated passage and expanded query. `temperature=null` leaves temperature control to Pi.

**Disk:** small output files.
**Wall time:** seconds to minutes per query, depending on the model and provider.

### OpenAI-compatible endpoints

Install the `openai` extra above. Set `OPENAI_API_KEY` and `MODEL`; set `OPENAI_BASE_URL` when using another compatible endpoint, such as vLLM. Credentials can also be loaded from `.env`.

```bash
uv run --no-sync expandorini run --method query2doc \
  --queries outputs/quickstart/queries.tsv \
  --backbone openai --model "${MODEL:?Set MODEL to a model available to your backend}" \
  --out outputs/quickstart/expanded.jsonl --no-progress
```

**Expected output** after a successful response:

```text
expanded=1 fallbacks=0 out=outputs/quickstart/expanded.jsonl
```

**Disk:** small output files. A local model server needs its own model storage.
**Wall time:** seconds to minutes per query, depending on the model and endpoint.

Authentication failures, failed requests, or empty responses raise an error.

</details>

<details>
<summary>Use the Python API and benchmark registry</summary>

The same methods are available from Python:

```python
from expandorini import Query, create_method

result = create_method("direct").expand(Query("1", "what is query expansion?"))
print(result.expanded)
```

**Expected output:**

```text
what is query expansion?
```

**Disk:** no new data.
**Wall time:** a few seconds.

A `Corpus` describes documents and indexes. A `Benchmark` adds queries, judgments, and an `EvaluationProtocol`. The registry contains 43 benchmarks sharing 25 corpora:

```python
from expandorini.benchmarks import benchmarks, corpora

dl19 = benchmarks.get("dl19")
dl20 = benchmarks.get("dl20")

print(len(benchmarks), len(corpora))
print(dl19.corpus.name)
print(dl19.corpus is dl20.corpus)
```

**Expected output:**

```text
43 25
msmarco-v1-passage
True
```

Registry lookup does not download data or open an index. Data loads when you call methods such as `load_queries()`, `load_qrels()`, or `corpus.get_document()`.

**Disk:** no new data for this lookup.
**Wall time:** a few seconds.

`benchmark.evaluate(run)` and `benchmark.build_evaluator()` apply the registered metrics, document normalization, exclusions, and judged-query set. Pass `query_ids` for an intentional subset or `metrics` to choose measures. The CLI uses the same evaluation rules.

### Register a local benchmark

Register paths to your local document, query, and judgment files:

```python
from expandorini.benchmarks import Benchmark, EvaluationProtocol, JsonlCorpus, benchmarks

local = Benchmark(
    name="local",
    title="Local benchmark",
    corpus=JsonlCorpus(name="local-docs", path="documents.jsonl"),
    topics={"path": "queries.tsv"},
    qrels={"path": "qrels.txt"},
    protocol=EvaluationProtocol(metrics=("nDCG@10", "R@100")),
)
benchmarks.register(local.name, local)
print(benchmarks.get("local").corpus.name)
```

**Expected output:**

```text
local-docs
```

Registration is for the current Python process and does not read the files. Local document rows use `{"docid": "d1", "text": "document text", "title": "optional"}`; queries use `qid<TAB>query`, and judgments use TREC qrels format.

**Disk:** no new data for registration; storage depends on your collection.
**Wall time:** a few seconds.

`JsonlCorpus` streams local documents. `IRDatasetsCorpus` uses the `datasets` extra. `IndexedCorpus` looks up documents through an existing searcher and does not support bulk iteration.

Subclass `Corpus` for another document source, or `EvaluationProtocol` to customize `load_exclusions(query_ids)` and `normalize_run(run, *, collapse_segments=False)`. Normalization should leave its input unchanged and be safe to apply more than once.

For a separate YAML catalog, use `load_catalog("catalog.yaml")`. It provides `.corpora` and `.benchmarks` registries; local paths are relative to the YAML file. See the [packaged catalog](../src/expandorini/config/dataset_registry.yaml) for its structure.

</details>

<details>
<summary>Development and checks</summary>

Run the tests with the evaluation extra:

```bash
uv run --locked --extra eval pytest
```

**Expected:** the available tests pass. Tests requiring optional backends may be skipped.

**Disk:** test caches and dependencies for the evaluation extra.
**Wall time:** allow about 1 minute.

Build a source distribution and wheel:

```bash
uv build
```

**Expected:** `dist/` contains `expandorini-0.1.0.tar.gz` and `expandorini-0.1.0-py3-none-any.whl`.

**Disk:** a few MB for the build artifacts.
**Wall time:** under 1 minute.

After changing dependencies, regenerate `uv.lock` with `uv lock` and include it with `pyproject.toml` in your change.

</details>

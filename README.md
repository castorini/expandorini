# Expandorini

A Python toolkit for LLM-based query expansion, retrieval, and evaluation, accompanying
*LLM-based Query Expansion Under Control: Reproducibility, Portability, and Cost*
(SIGIR-AP 2026, Pouya Sadeghi and Jimmy Lin).

This checkout contains method implementations, prompt templates, configuration, and
command-line tools. The paper's experimental run files, cost ledger, complete run
manifest, and table/figure regeneration scripts are **not included**. See
[reproducibility status](docs/reproducibility.md) before interpreting a working
example as reproduction of a paper result.

## Install

The core package requires Python 3.11+. Use Python 3.12 for the local Pyserini
workflow below, and install Java 21 separately for Lucene retrieval.
With [uv](https://docs.astral.sh/uv/getting-started/installation/):

```bash
git clone https://github.com/castorini/expandorini.git
cd expandorini
uv sync --locked
```

For pip, run `python -m pip install -e .` from the checkout in a virtual environment.
Pip does not use `uv.lock`; the locked uv environment is the reference for this
checkout. No PyPI publication is established by these instructions.

| Extra | Enables | Additional requirements |
| --- | --- | --- |
| `openai` | OpenAI-compatible chat-completions endpoints, including vLLM | A running endpoint and its model ID; credentials for hosted providers |
| `eval` | Retrieval metrics via `ir-measures` | Matching TREC qrels and run files |
| `datasets` | `ir_datasets`, parquet, and Hugging Face datasets | Network access, dataset access/terms, and disk space |
| `pyserini` | Local Lucene retrieval | Java 21; large upstream ML dependencies, including PyTorch |
| `dense` | Pyserini, CPU FAISS, PyTorch, and Transformers | Java 21, an encoder, and a compatible dense index |

Install all needed extras in the **same** sync, then use `uv run --no-sync` to
preserve them. For pip, the corresponding syntax is
`python -m pip install -e '.[openai,eval]'`.

## Quick start without credentials

The two-query, three-document fixture in `examples/toy/` is synthetic. It tests
installation and file formats; it is not experimental data from the paper.

```bash
uv run --no-sync expandorini run --method direct \
  --queries examples/toy/queries.tsv --out outputs/toy/direct.jsonl
```

`direct` writes the original query unchanged and makes no LLM calls. A BM25
baseline additionally requires the retrieval step below.

To test evaluation without Java or a model, score the **hand-authored** reference
run against the fixture qrels:

```bash
uv sync --locked --extra eval
uv run --no-sync expandorini evaluate --run examples/toy/reference.run \
  --qrels examples/toy/qrels.txt --metrics 'nDCG@10,R@100'
```

Expected: `queries=2`, `nDCG@10=1.0000`, and `R@100=1.0000`. Missing run queries
are scored against the supplied qrels rather than silently removed from the
denominator. For an intentionally smaller experiment, supply matching subset
qrels or use `pipeline --limit`, which defines the processed query set explicitly.

## Build an index, retrieve, and evaluate

Check that `java -version` reports Java 21 and `JAVA_HOME` points to that JDK.
The `pyserini` extra can download hundreds of megabytes or more of upstream
dependencies, even for sparse retrieval.

```bash
uv sync --locked --extra pyserini --extra eval
uv run --no-sync python -m pyserini.index.lucene \
  --collection JsonCollection --input examples/toy/corpus \
  --index outputs/toy/index --generator DefaultLuceneDocumentGenerator \
  --threads 1 --storePositions --storeDocvectors --storeRaw

uv run --no-sync expandorini retrieve --in outputs/toy/direct.jsonl \
  --searcher pyserini --index outputs/toy/index --k 1000 \
  --out outputs/toy/run.direct.txt
uv run --no-sync expandorini evaluate --run outputs/toy/run.direct.txt \
  --qrels examples/toy/qrels.txt --metrics 'nDCG@10,R@100'
```

The indexing command follows [Pyserini's custom-corpus guide](https://github.com/castorini/pyserini/blob/master/docs/usage-index.md).
The November 3 audit did not execute this full stack because its host had Java
17 and no Pyserini installation. A separate manual CI job is provided for it;
see [release readiness](docs/release-readiness.md). Toy results are not evidence
of agreement with a benchmark baseline.

## Expand with an LLM

For an already available OpenAI-compatible endpoint, select a model served by
that endpoint. Set `OPENAI_API_KEY` for a hosted provider; a local service may
accept a dummy key. Set `OPENAI_BASE_URL` only when using a non-default endpoint.
The CLI loads `.env` in the current directory; that file is ignored by Git.

```bash
uv sync --locked --extra openai --extra pyserini --extra eval

# Set these in your shell before running:
# export EXPANDORINI_MODEL='your-available-model-id'
# export OPENAI_API_KEY='your-provider-key'
# export OPENAI_BASE_URL='http://localhost:8000/v1'  # an existing local service

uv run --no-sync expandorini run --method query2doc \
  --queries examples/toy/queries.tsv --config examples/toy/query2doc.yaml \
  --model "${EXPANDORINI_MODEL:?Set EXPANDORINI_MODEL to an available model ID}" \
  --out outputs/toy/query2doc.jsonl

uv run --no-sync expandorini retrieve --in outputs/toy/query2doc.jsonl \
  --searcher pyserini --index outputs/toy/index --k 1000 \
  --out outputs/toy/run.query2doc.txt
uv run --no-sync expandorini evaluate --run outputs/toy/run.query2doc.txt \
  --qrels examples/toy/qrels.txt --metrics 'nDCG@10,R@100'
uv run --no-sync expandorini cost --in outputs/toy/query2doc.jsonl
```

The configuration explicitly selects the `openai` backend, sampling temperature,
token limit, and `llm.seed`. Endpoint support for these parameters varies, and a
seed does not guarantee identical live output. Expansion can change retrieval
quality; there is no fixed expected score for a live model in this toy example.
The local HTTP-fixture test verifies the actual adapter and CLI, not live inference.

OpenAI-compatible responses record tokens but do **not** currently supply dollar
costs. `cost_usd: 0.0` from this backend means unavailable pricing, not free
generation. Pi costs may be backend estimates. See the accounting limitations
in [reproducibility status](docs/reproducibility.md).

### Optional pi backend

`pi` is a separate Node.js CLI, not a Python extra. Follow its current
[installation and authentication instructions](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/README.md)
and record `pi --version` with your experiment. Select a model accessible to
your account:

```bash
uv run --no-sync expandorini run --method query2doc \
  --queries examples/toy/queries.tsv --backbone pi \
  --model "${PI_MODEL:?Set PI_MODEL to an available provider/model ID}" \
  --param temperature=null --out outputs/toy/query2doc.pi.jsonl
```

`temperature=null` avoids the unsupported pi CLI temperature flag. This adapter
currently ignores seed and token-limit arguments; keep its opt-in completion
cache disabled for independent draws. The default `minimal` reasoning setting
is not the paper's `low` API setting. Pin and validate a provider configuration
before treating a pi run as part of a paper reproduction.

## Benchmarks and methods

```bash
uv run --no-sync expandorini methods
uv run --no-sync expandorini prompts list
uv run --no-sync expandorini prompts hash
uv run --no-sync expandorini datasets list
uv run --no-sync expandorini datasets show dl19
```

Each method has packaged `config.yaml` and prompt templates. YAML supplied with
`--config` overrides packaged defaults; CLI options override that YAML. Context
methods also need a retriever/index or `--ctx-jsonl` with `{qid, contexts:[...]}`
records. A registry entry does not download or prove access to an index.
See the [paper-to-CLI mapping and resource requirements](docs/reproducibility.md).

The default hosted searcher requires a provisioned service and may require
`CASTORINI_API_TOKEN`. Its legacy default URL is HTTP. Authenticated requests
require a verified HTTPS `CASTORINI_BASE_URL`; redirects are refused for such
requests. Use `--searcher pyserini` for the paper's local retrieval protocol.
Hosted service access and equivalence to local indexes have not been verified.

## Python API

```python
from expandorini import Query, create_method

result = create_method("direct").expand(Query("1", "what is query expansion?"))
print(result.expanded)
```

## Development

```bash
uv sync --locked --extra openai --extra eval
uv run --no-sync pytest
uv build
```

The tests cover installed-package resources, the direct baseline, local HTTP
adapter fixtures, evaluation protocol regressions, and pi usage parsing. They
do not establish live-model correctness or paper-score reproduction. Run
`uv lock` after dependency changes and commit it with `pyproject.toml`.

## Release status

See [release readiness](docs/release-readiness.md) for executed checks and remaining
gates. This checkout currently has no declared software license; maintainers
must choose and add one before advertising an open-source release.

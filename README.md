# Expandorini

A Python toolkit for LLM-based query expansion, retrieval, and evaluation.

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

Retrieve and evaluate using an existing Lucene index and TREC qrels matching your queries:

```bash
uv run --no-sync expandorini retrieve --in expanded.jsonl \
  --searcher pyserini --index /path/to/index --k 100 --out run.txt
uv run --no-sync expandorini evaluate --run run.txt \
  --qrels /path/to/qrels.txt --metrics 'nDCG@10,R@100'
```

Discover methods and resources with `expandorini methods`, `expandorini prompts list`,
and `expandorini datasets list` through `uv run --no-sync`. Add `--help` to any command.

## Python API

```python
from expandorini import Query, create_method

result = create_method("direct").expand(Query("1", "what is query expansion?"))
print(result.expanded)
```

## Development

```bash
uv run --locked pytest
uv build
```

Run `uv lock` after changing dependencies and commit it with `pyproject.toml`.

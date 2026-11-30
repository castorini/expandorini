# Run post-retrieval methods on DL19 and DL20

Post-retrieval methods first search the collection with the original query, then use the retrieved passages to expand or reformulate it. The expanded query is searched again for evaluation. The methods in this guide reuse one initial set of passages; methods that retrieve again during generation are covered in the [iterative guide](onboarding_iterative.md).

We start with CSQE on the 43 judged DL19 queries and 54 judged DL20 queries. Commands for LameR and ReFormeR are in the collapsed section below. All three methods use **Qwen/Qwen3.5-9B** and the shared MS MARCO v1 passage index.

| Method | Use of the initial passages | Generated responses per query |
| --- | --- | ---: |
| `csqe` | Combine two generated passages with two corpus-sentence extraction responses | 4 |
| `lamer` | Generate five possible answering passages | 5 |
| `reformer` | Select a reformulation pattern, then apply it | 2 |


## 1. Set up the environment

Follow the installation, CUDA, and cache instructions in [the pre-retrieval environment setup](onboarding_pre_retrieval.md#1-set-up-the-environment). Start the model using [the server command for longer histories](onboarding_iterative.md#serve-the-model-for-longer-histories), then complete its readiness checks. That command uses the same Qwen/Qwen3.5-9B, vLLM 0.23.0, one GPU, and disabled thinking, with a larger context window for retrieved passages and pattern prompts.

Allow approximately **100 GB of free disk space** for the environments, CUDA toolkit, model, caches, shared index, and outputs.

In the client terminal on the same GPU host, start in the repository root and set the retrieval caches and output directory:

```bash
export PYSERINI_CACHE="$PWD/.cache/pyserini"
export IR_DATASETS_HOME="$PWD/.cache/ir_datasets"
mkdir -p "$PYSERINI_CACHE" "$IR_DATASETS_HOME" data outputs/post_retrieval
```

Create the configuration shared by all three methods:

```bash
cat > data/post_retrieval.yaml <<'YAML'
llm:
  backbone: openai
  model: Qwen/Qwen3.5-9B
  base_url: http://127.0.0.1:8000/v1
  api_key: EMPTY
  seed: 13
  cache_dir: null
retrieval:
  searcher: pyserini
  context_k: 10
  k1: 0.9
  b: 0.4
  rm3: false
  rocchio: false
  cache_dir: null
YAML
```

The initial retrieval uses ten passages per query. The saved context files are reused by all three methods so each sees the same original-query evidence. Final retrieval returns 1,000 passages per query.

## 2. Run CSQE on DL19

[CSQE][csqe] combines generated answering passages with sentences extracted from the initial retrieval results. The packaged recipe uses ten passages, truncates each to 128 whitespace-separated words, and samples two responses from each prompt. Its final query repeats the original query twice and appends the generated text.

Retrieve the original-query contexts:

```bash
uv run --no-sync expandorini retrieve \
  --dataset dl19 --searcher pyserini \
  --k1 0.9 --b 0.4 --k 10 --context-k 10 \
  --contexts-out outputs/post_retrieval/contexts.dl19.jsonl
```

**Expected final output** after download/progress messages:

```text
contexts=outputs/post_retrieval/contexts.dl19.jsonl queries=43
```

**Disk:** a 2.7 GB cached index, about 0.17 MB for contexts, and a few MB for benchmark files. Reserve about 6 GB for the first index download and extraction.
**Wall time:** allow 5–20 minutes on first use; cached context retrieval would take about a few seconds.

Generate the expansions:

```bash
uv run --no-sync expandorini run \
  --method csqe --dataset dl19 --searcher pyserini \
  --config data/post_retrieval.yaml \
  --ctx-jsonl outputs/post_retrieval/contexts.dl19.jsonl \
  --out outputs/post_retrieval/csqe.dl19.jsonl --no-progress
```

**Expected final output** after a successful run:

```text
expanded=43 fallbacks=0 out=outputs/post_retrieval/csqe.dl19.jsonl
```

**Disk:** less than 1 MB for expansions.
**Wall time:** about 18 minutes for generation.

Retrieve the expanded queries with the same BM25 parameters:

```bash
uv run --no-sync expandorini retrieve \
  --in outputs/post_retrieval/csqe.dl19.jsonl --dataset dl19 \
  --searcher pyserini --k1 0.9 --b 0.4 --k 1000 \
  --out outputs/post_retrieval/csqe.dl19.txt
```

**Expected final output:**

```text
run=outputs/post_retrieval/csqe.dl19.txt queries=43 lines=43000
```

**Disk:** about 2 MB for the run.
**Wall time:** about a few seconds.

Evaluate the saved run:

```bash
uv run --no-sync expandorini evaluate \
  --eval-backend pyserini --dataset dl19 \
  --run outputs/post_retrieval/csqe.dl19.txt \
  --metrics 'nDCG@10,AP(rel=2),R(rel=2)@1000'
```

**Expected output:**

```text
eval_backend=pyserini
outputs/post_retrieval/csqe.dl19.txt: queries=43  AP(rel=2)=0.4378  R(rel=2)@1000=0.8770  nDCG@10=0.6705
```

## 3. Reuse the index for DL20

Retrieve DL20's own original-query contexts from the shared index:

```bash
uv run --no-sync expandorini retrieve \
  --dataset dl20 --searcher pyserini \
  --k1 0.9 --b 0.4 --k 10 --context-k 10 \
  --contexts-out outputs/post_retrieval/contexts.dl20.jsonl
```

**Expected final output:**

```text
contexts=outputs/post_retrieval/contexts.dl20.jsonl queries=54
```

Check the context file:

```bash
uv run --no-sync python - <<'PYCODE'
import json
from pathlib import Path

with Path("outputs/post_retrieval/contexts.dl20.jsonl").open(encoding="utf-8") as handle:
    rows = [json.loads(line) for line in handle]
assert len(rows) == len({row["qid"] for row in rows}) == 54
assert all(len(row["contexts"]) == 10 for row in rows)
assert all(isinstance(text, str) and text.strip() for row in rows for text in row["contexts"])
PYCODE
```

Generate CSQE expansions using the same configuration:

```bash
uv run --no-sync expandorini run \
  --method csqe --dataset dl20 --searcher pyserini \
  --config data/post_retrieval.yaml \
  --ctx-jsonl outputs/post_retrieval/contexts.dl20.jsonl \
  --out outputs/post_retrieval/csqe.dl20.jsonl --no-progress
```

**Expected final output** after a successful run:

```text
expanded=54 fallbacks=0 out=outputs/post_retrieval/csqe.dl20.jsonl
```

**Disk:** less than 1 MB for expansions.
**Wall time:** about 21 minutes for generation.

Retrieve the expanded queries:

```bash
uv run --no-sync expandorini retrieve \
  --in outputs/post_retrieval/csqe.dl20.jsonl --dataset dl20 \
  --searcher pyserini --k1 0.9 --b 0.4 --k 1000 \
  --out outputs/post_retrieval/csqe.dl20.txt
```

**Expected final output:**

```text
run=outputs/post_retrieval/csqe.dl20.txt queries=54 lines=54000
```

**Disk:** about 2.43 MB for the run.
**Wall time:** about 20 seconds.

Evaluate it:

```bash
uv run --no-sync expandorini evaluate \
  --eval-backend pyserini --dataset dl20 \
  --run outputs/post_retrieval/csqe.dl20.txt \
  --metrics 'nDCG@10,AP(rel=2),R(rel=2)@1000'
```

**Expected output:**

```text
eval_backend=pyserini
outputs/post_retrieval/csqe.dl20.txt: queries=54  AP(rel=2)=0.4587  R(rel=2)@1000=0.8752  nDCG@10=0.6530
```

## Optional: run the other post-retrieval methods

<details>
<summary>Expand DL19/DL20 commands for LameR and ReFormeR</summary>

Complete the setup and both context-retrieval steps above first. These recipes reuse those context files and the same Qwen server. The command groups stop at the first failure.

### LameR

[LameR][lamer] generates five possible answering passages from the ten original-query contexts. The packaged recipe limits each context passage to 1,200 characters and each generated response to 128 tokens, then interleaves each response with the original query. The paper uses a different generator and token-based input truncation.

Generate both sets of expansions:

```bash
(
  set -e
  for dataset in dl19 dl20; do
    uv run --no-sync expandorini run \
      --method lamer --dataset "$dataset" --searcher pyserini \
      --config data/post_retrieval.yaml \
      --ctx-jsonl "outputs/post_retrieval/contexts.$dataset.jsonl" \
      --out "outputs/post_retrieval/lamer.$dataset.jsonl" --no-progress
  done
)
```

**Expected final output for each successful run:**

```text
expanded=43 fallbacks=0 out=outputs/post_retrieval/lamer.dl19.jsonl
expanded=54 fallbacks=0 out=outputs/post_retrieval/lamer.dl20.jsonl
```

Each record should report ten contexts, five responses, and five nonempty generated passages.

**Disk:** about 1.2 MB for both expansion files.
**Wall time:** about 4 minutes for DL19 and 5 minutes for DL20, producing 215 and 270 responses respectively.

Retrieve the expansions:

```bash
(
  set -e
  for dataset in dl19 dl20; do
    uv run --no-sync expandorini retrieve \
      --in "outputs/post_retrieval/lamer.$dataset.jsonl" --dataset "$dataset" \
      --searcher pyserini --k1 0.9 --b 0.4 --k 1000 \
      --out "outputs/post_retrieval/lamer.$dataset.txt"
  done
)
```

**Expected final output for each run:**

```text
run=outputs/post_retrieval/lamer.dl19.txt queries=43 lines=43000
run=outputs/post_retrieval/lamer.dl20.txt queries=54 lines=54000
```

**Disk:** about 4.4 MB for both runs; no new index.
**Wall time:** about 18 seconds for DL19 and 19 seconds for DL20.

Evaluate the saved runs:

```bash
(
  set -e
  for dataset in dl19 dl20; do
    uv run --no-sync expandorini evaluate \
      --eval-backend pyserini --dataset "$dataset" \
      --run "outputs/post_retrieval/lamer.$dataset.txt" \
      --metrics 'nDCG@10,AP(rel=2),R(rel=2)@1000'
  done
)
```

**Expected output:**

```text
eval_backend=pyserini
outputs/post_retrieval/lamer.dl19.txt: queries=43  AP(rel=2)=0.3811  R(rel=2)@1000=0.8565  nDCG@10=0.5637
eval_backend=pyserini
outputs/post_retrieval/lamer.dl20.txt: queries=54  AP(rel=2)=0.3764  R(rel=2)@1000=0.8885  nDCG@10=0.5554
```

### ReFormeR

[ReFormeR][reformer] selects a pattern from the packaged library using the original query and its ten passages, then applies that pattern in a second LLM call. The final query combines the original query and reformulation. Both calls use the same Qwen model; the packaged limits are 1,200 characters per context passage and 1,024 output tokens per call.

Generate both sets of expansions and save the round traces:

```bash
(
  set -e
  for dataset in dl19 dl20; do
    uv run --no-sync expandorini run \
      --method reformer --dataset "$dataset" --searcher pyserini \
      --config data/post_retrieval.yaml \
      --ctx-jsonl "outputs/post_retrieval/contexts.$dataset.jsonl" \
      --rounds-dir "outputs/post_retrieval/reformer.$dataset.rounds" \
      --out "outputs/post_retrieval/reformer.$dataset.jsonl" --no-progress
  done
)
```

**Expected final output for each successful run**, after the round-directory message:

```text
expanded=43 fallbacks=0 out=outputs/post_retrieval/reformer.dl19.jsonl
expanded=54 fallbacks=0 out=outputs/post_retrieval/reformer.dl20.jsonl
```

**Disk:** about 0.18 MB for both expansion files and their round traces.
**Wall time:** about 3 minutes for DL19 and 4 minutes for DL20, producing 86 and 108 responses respectively.

Retrieve the reformulated queries:

```bash
(
  set -e
  for dataset in dl19 dl20; do
    uv run --no-sync expandorini retrieve \
      --in "outputs/post_retrieval/reformer.$dataset.jsonl" --dataset "$dataset" \
      --searcher pyserini --k1 0.9 --b 0.4 --k 1000 \
      --out "outputs/post_retrieval/reformer.$dataset.txt"
  done
)
```

**Expected final output for each run:**

```text
run=outputs/post_retrieval/reformer.dl19.txt queries=43 lines=43000
run=outputs/post_retrieval/reformer.dl20.txt queries=54 lines=54000
```

**Disk:** about 4.3 MB for both runs.
**Wall time:** about 16 seconds for DL19 and 17 seconds for DL20.

Evaluate the saved runs:

```bash
(
  set -e
  for dataset in dl19 dl20; do
    uv run --no-sync expandorini evaluate \
      --eval-backend pyserini --dataset "$dataset" \
      --run "outputs/post_retrieval/reformer.$dataset.txt" \
      --metrics 'nDCG@10,AP(rel=2),R(rel=2)@1000'
  done
)
```

**Expected output:**

```text
eval_backend=pyserini
outputs/post_retrieval/reformer.dl19.txt: queries=43  AP(rel=2)=0.3136  R(rel=2)@1000=0.7857  nDCG@10=0.5012
eval_backend=pyserini
outputs/post_retrieval/reformer.dl20.txt: queries=54  AP(rel=2)=0.3019  R(rel=2)@1000=0.8112  nDCG@10=0.5103
```

</details>

## Results


| Method | Dataset | nDCG@10 | AP(rel=2) | R(rel=2)@1000 |
| --- | --- | ---: | ---: | ---: |
| csqe | DL19 | 0.6705 | 0.4378 | 0.8770 |
| csqe | DL20 | 0.6530 | 0.4587 | 0.8752 |
| lamer | DL19 | 0.5637 | 0.3811 | 0.8565 |
| lamer | DL20 | 0.5554 | 0.3764 | 0.8885 |
| reformer | DL19 | 0.5012 | 0.3136 | 0.7857 |
| reformer | DL20 | 0.5103 | 0.3019 | 0.8112 |


## References

[csqe]: https://arxiv.org/html/2402.18031
[lamer]: https://arxiv.org/html/2304.14233
[reformer]: https://arxiv.org/html/2604.01417
[pyserini-content]: https://github.com/castorini/pyserini/blob/master/docs/usage-fetch.md


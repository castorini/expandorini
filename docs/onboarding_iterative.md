# Run iterative methods on DL19 and DL20

Iterative methods alternate query expansion and retrieval. Retrieved passages from one round inform the next expansion. ThinkQE uses fresh passages as generation context; ADORE also assigns relevance grades and feeds them back to the generator.

In this guide, we start with ThinkQE on DL19 and DL20. They contain 43 and 54 judged queries and share one MS MARCO v1 passage index. Commands for ADORE are in the collapsed section below. Both methods use Qwen/Qwen3.5-9B and BM25 with `k1=0.9` and `b=0.4`.

| Method | Description |
| --- | --- |
| `thinkqe` | Expand the query using newly retrieved passages |
| `adore` | Use relevance grades from retrieved passages to guide expansion |

## 1. Set up the environment

Complete the [pre-retrieval environment setup](onboarding_pre_retrieval.md#1-set-up-the-environment), including vLLM, CUDA, and the cache variables. Then start the model with the longer context below.

Allow about 100 GB of free disk space for the environments, model, caches, index, and outputs.

### Serve the model for longer histories

Use the same Qwen/Qwen3.5-9B model with a 65,536-token context window for retrieved passages and iteration history.

If a server is already running on port 8000, stop it with Ctrl-C. Start this command in the repository root and leave the terminal running:

```bash
.venv-vllm/bin/vllm serve Qwen/Qwen3.5-9B \
  --host 127.0.0.1 --port 8000 \
  --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a \
  --tokenizer-revision c202236235762e1c871ad0ccb60c8ee5ba337b9a \
  --dtype bfloat16 --tensor-parallel-size 1 \
  --max-model-len 65536 --max-num-seqs 8 \
  --gpu-memory-utilization 0.9 --enforce-eager \
  --seed 13 --generation-config vllm \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --language-model-only --no-enable-prefix-caching
```

**Expected:** vLLM starts its API server on port 8000. The command keeps running.

**Disk:** about 20 GB for model weights if they are not already cached.
**Wall time:** a few minutes for startup, plus the first model download.

Open a second terminal on the same machine, enter the repository root, and check that the server is ready:

```bash
curl --fail --silent --show-error http://127.0.0.1:8000/health
```

### Configure retrieval and generation

Set the caches and output directories in this terminal:

```bash
export PYSERINI_CACHE="$PWD/.cache/pyserini"
export IR_DATASETS_HOME="$PWD/.cache/ir_datasets"
export HF_HOME="$PWD/.cache/huggingface"
mkdir -p "$PYSERINI_CACHE" "$IR_DATASETS_HOME" "$HF_HOME" data outputs/iterative
```

Create the shared configuration:

```bash
cat > data/iterative.yaml <<'YAML'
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

## 2. Run ThinkQE on DL19

[ThinkQE][thinkqe] alternates expansion and retrieval for up to three interactions. Each interaction uses up to five new passages to generate two expansions. The final query combines the accumulated expansions.

Generate the expanded queries and save the interaction traces. The shared passage index is downloaded on first use:

```bash
uv run --no-sync expandorini run \
  --method thinkqe --dataset dl19 --searcher pyserini \
  --config data/iterative.yaml \
  --out outputs/iterative/thinkqe.dl19.jsonl \
  --rounds-dir outputs/iterative/rounds/thinkqe.dl19 --no-progress
```

**Expected final output:**

```text
expanded=43 fallbacks=0 out=outputs/iterative/thinkqe.dl19.jsonl
```

The `--rounds-dir` option saves the queries and expansion history for each interaction.

**Disk:** about 3 GB for the index and 50 MB for expansions and traces. Allow 6 GB for the first index download and extraction.
**Wall time:** tens of minutes.

Retrieve the final expanded queries:

```bash
uv run --no-sync expandorini retrieve \
  --in outputs/iterative/thinkqe.dl19.jsonl --dataset dl19 \
  --searcher pyserini --k1 0.9 --b 0.4 --k 1000 \
  --out outputs/iterative/thinkqe.dl19.txt
```

**Expected final output:**

```text
run=outputs/iterative/thinkqe.dl19.txt queries=43 lines=43000
```

**Disk:** about 2 MB for the run.
**Wall time:** under a minute with the index cached.

Evaluate the saved run:

```bash
uv run --no-sync expandorini evaluate \
  --eval-backend pyserini --dataset dl19 \
  --run outputs/iterative/thinkqe.dl19.txt \
  --metrics 'nDCG@10,AP(rel=2),R(rel=2)@1000'
```

**Expected output:**

```text
eval_backend=pyserini
outputs/iterative/thinkqe.dl19.txt: queries=43  AP(rel=2)=0.4563  R(rel=2)@1000=0.8583  nDCG@10=0.6716
```

## 3. Reuse the index for DL20

Generate DL20 expansions with the same model, configuration, and shared index:

```bash
uv run --no-sync expandorini run \
  --method thinkqe --dataset dl20 --searcher pyserini \
  --config data/iterative.yaml \
  --out outputs/iterative/thinkqe.dl20.jsonl \
  --rounds-dir outputs/iterative/rounds/thinkqe.dl20 --no-progress
```

**Expected final output:**

```text
expanded=54 fallbacks=0 out=outputs/iterative/thinkqe.dl20.jsonl
```

**Disk:** allow about 50 MB for expansions and round traces.
**Wall time:** tens of minutes.

Retrieve with BM25:

```bash
uv run --no-sync expandorini retrieve \
  --in outputs/iterative/thinkqe.dl20.jsonl --dataset dl20 \
  --searcher pyserini --k1 0.9 --b 0.4 --k 1000 \
  --out outputs/iterative/thinkqe.dl20.txt
```

**Expected final output:**

```text
run=outputs/iterative/thinkqe.dl20.txt queries=54 lines=54000
```

**Disk:** less than 3 MB for the run.
**Wall time:** under a minute with the index cached.

Evaluate it:

```bash
uv run --no-sync expandorini evaluate \
  --eval-backend pyserini --dataset dl20 \
  --run outputs/iterative/thinkqe.dl20.txt \
  --metrics 'nDCG@10,AP(rel=2),R(rel=2)@1000'
```

**Expected output:**

```text
eval_backend=pyserini
outputs/iterative/thinkqe.dl20.txt: queries=54  AP(rel=2)=0.4418  R(rel=2)@1000=0.8840  nDCG@10=0.6566
```

## Optional: run ADORE

<details>
<summary>Expand DL19/DL20 commands for ADORE</summary>

[ADORE][adore] alternates expansion, retrieval, and relevance assessment for up to five rounds. Each round generates five passages and grades the top ten retrieved passages. These grades guide the next expansion. The final query uses the last round's generated passages with adaptive repetition of the original query.

Generation and relevance assessment use the same Qwen/Qwen3.5-9B model.

Generate both sets of expansions:

```bash
(
  set -e
  for dataset in dl19 dl20; do
    uv run --no-sync expandorini run \
      --method adore --dataset "$dataset" --searcher pyserini \
      --config data/iterative.yaml \
      --param 'judge_llm={}' --param judge_store=null \
      --out "outputs/iterative/adore.$dataset.jsonl" \
      --rounds-dir "outputs/iterative/rounds/adore.$dataset" --no-progress
  done
)
```

**Expected final output for each run:**

```text
expanded=43 fallbacks=0 out=outputs/iterative/adore.dl19.jsonl
expanded=54 fallbacks=0 out=outputs/iterative/adore.dl20.jsonl
```

**Disk:** allow about 50 MB per dataset for expansions and round traces.
**Wall time:** several minutes per dataset.

Retrieve the final expansions:

```bash
(
  set -e
  for dataset in dl19 dl20; do
    uv run --no-sync expandorini retrieve \
      --in "outputs/iterative/adore.$dataset.jsonl" --dataset "$dataset" \
      --searcher pyserini --k1 0.9 --b 0.4 --k 1000 \
      --out "outputs/iterative/adore.$dataset.txt"
  done
)
```

**Expected final output for each run:**

```text
run=outputs/iterative/adore.dl19.txt queries=43 lines=43000
run=outputs/iterative/adore.dl20.txt queries=54 lines=54000
```

**Disk:** about 5 MB for both runs.
**Wall time:** under a minute per dataset with the index cached.

Evaluate the saved runs:

```bash
(
  set -e
  for dataset in dl19 dl20; do
    uv run --no-sync expandorini evaluate \
      --eval-backend pyserini --dataset "$dataset" \
      --run "outputs/iterative/adore.$dataset.txt" \
      --metrics 'nDCG@10,AP(rel=2),R(rel=2)@1000'
  done
)
```

**Expected output:**

```text
eval_backend=pyserini
outputs/iterative/adore.dl19.txt: queries=43  AP(rel=2)=0.4796  R(rel=2)@1000=0.8847  nDCG@10=0.7058
eval_backend=pyserini
outputs/iterative/adore.dl20.txt: queries=54  AP(rel=2)=0.4676  R(rel=2)@1000=0.8898  nDCG@10=0.6732
```

</details>

## Results

| Method | Dataset | nDCG@10 | AP(rel=2) | R(rel=2)@1000 |
| --- | --- | ---: | ---: | ---: |
| thinkqe | DL19 | 0.6716 | 0.4563 | 0.8583 |
| thinkqe | DL20 | 0.6566 | 0.4418 | 0.8840 |
| adore | DL19 | 0.7058 | 0.4796 | 0.8847 |
| adore | DL20 | 0.6732 | 0.4676 | 0.8898 |

[thinkqe]: https://arxiv.org/html/2506.09260
[adore]: https://arxiv.org/html/2606.13905

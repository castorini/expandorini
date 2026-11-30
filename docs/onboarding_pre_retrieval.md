# Run pre-retrieval methods on DL19 and DL20

Pre-retrieval methods expand a query before searching the collection. They use the original query and generated text, without consulting retrieved passages.

In this guide, we generate expanded queries, retrieve 1,000 passages with BM25, and evaluate the TREC Deep Learning 2019 and 2020 passage benchmarks.

We start with Query2Doc on DL19 and DL20. Commands for the other seven methods are in the collapsed section below. Every method uses Qwen/Qwen3.5-9B with thinking disabled, served by vLLM on one GPU, and the same BM25 retrieval settings.

| Method | Expansion | Generated responses per query |
| --- | --- | ---: |
| `query2doc` | One pseudo-document | 1 |
| `q2e` | Expansion terms | 1 |
| `cot` | An answer with reasoning | 1 |
| `genqr` | Terms combined from five samples | 5 |
| `genqr_ensemble` | Terms combined from ten instructions | 10 |
| `mugi` | Five pseudo-documents with adaptive query repetition | 5 |
| `qa_expand` | Questions, answers, and feedback |  3 |
| `hyde` | A hypothetical passage, combined with the query | 1 |


## 1. Set up the environment

[Clone the repository](usage.md#1-install), then start in its root on a GPU compute host with [uv][uv-install] **0.13.6 or newer**, **Python 3.12**, **Java 21**, a **CUDA 13.0 toolkit**, and a C++ compiler installed. See [Pyserini's installation guide][pyserini-install] for Java setup and [NVIDIA's installation guide][cuda-install] for the CUDA toolkit.

The compute host also needs outbound HTTPS access, since Pyserini 2.4.0 loads its index catalog over the network.

Allow approximately 100 GB of free disk space for environments, package caches, the CUDA toolkit, the model download, shared retrieval index, extraction, and outputs. The model weights occupy about 20 GB and the retained passage index occupies 2.7 GB. You may need 32 GB or more of GPU memory to run experiments.

Install the locked Expandorini dependencies:

```bash
uv sync --locked --python 3.12 --extra pyserini --extra eval --extra datasets --extra openai
```

**Expected:** uv creates the project environment and installs Expandorini, retrieval, evaluation, dataset, and OpenAI-compatible client packages.

Check Java and Pyserini:

```bash
java -version
uv run --no-sync python -c 'from importlib.metadata import version; print(version("pyserini"))'
```

**Expected:** Java reports a version beginning with `21`; Pyserini prints `2.4.0` with the current Python 3.12 lockfile.

Keep the caches and results in this checkout:

```bash
export PYSERINI_CACHE="$PWD/.cache/pyserini"
export IR_DATASETS_HOME="$PWD/.cache/ir_datasets"
export HF_HOME="$PWD/.cache/huggingface"
export FLASHINFER_WORKSPACE_BASE="$PWD/.cache/flashinfer"
mkdir -p "$PYSERINI_CACHE" "$IR_DATASETS_HOME" "$HF_HOME" "$FLASHINFER_WORKSPACE_BASE" data outputs/pre_retrieval
```

### Serve Qwen/Qwen3.5-9B on one GPU

All eight methods use [Qwen/Qwen3.5-9B][qwen-model]. Install vLLM 0.23.0 in a separate environment:

```bash
uv venv --python 3.12 .venv-vllm
uv pip install --python .venv-vllm/bin/python --torch-backend=cu130 'vllm==0.23.0'
```

Expose the CUDA toolkit and serving environment so FlashInfer can compile its kernels. The pip runtime libraries alone do not provide the full development toolkit:

```bash
: "${CUDA_HOME:?Set CUDA_HOME to the CUDA 13.0 toolkit installation}"
export PATH="$PWD/.venv-vllm/bin:$CUDA_HOME/bin:$PATH"
nvcc --version
c++ --version
```

**Expected:** `nvcc` reports CUDA 13.0 and the host C++ compiler reports its version. Keep these variables set in the server terminal.

Check the server version and visible GPU:

```bash
.venv-vllm/bin/python - <<'PYCODE'
from importlib.metadata import version
import torch

assert torch.cuda.is_available(), "A CUDA GPU is required"
assert torch.cuda.device_count() >= 1, "Expose al least one allocated GPU"
print(f"vllm={version('vllm')}")
print(f"gpus={torch.cuda.device_count()}")
print(f"gpu={torch.cuda.get_device_name(0)}")
PYCODE
```

**Expected:** `vllm=0.23.0`, `gpus=1(or more)`, and the allocated GPU's name. This checks device visibility; successful model startup is checked next.

Start the server in the foreground and leave this terminal running:

```bash
.venv-vllm/bin/vllm serve Qwen/Qwen3.5-9B \
  --host 127.0.0.1 --port 8000 \
  --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a \
  --tokenizer-revision c202236235762e1c871ad0ccb60c8ee5ba337b9a \
  --dtype bfloat16 --tensor-parallel-size 1 \
  --max-model-len 8192 --max-num-seqs 8 \
  --gpu-memory-utilization 0.9 --enforce-eager \
  --seed 13 --generation-config vllm \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --language-model-only --no-enable-prefix-caching
```

- **Expected:** vLLM downloads the pinned model and tokenizer, initializes the engine on one GPU, and starts its API server on port 8000. The command keeps running. Thinking, multimodal processing, and prefix caching are disabled for this recipe.

- **Disk:** about 20 GB for the model weights, plus small tokenizer and configuration files.
- **Wall time:** about 3 minutes for the model download and 3 minutes for startup in our run.

Open a second terminal on the same GPU host, enter this repository directory, and set the cache variables above there too. Keep the GPU allocation and server terminal active. Check readiness:

```bash
curl --fail --silent --show-error http://127.0.0.1:8000/health
```

**Expected:** no printed output and exit status zero once the server is ready.

Check the served model:

```bash
uv run --no-sync python - <<'PYCODE'
import json
from urllib.request import urlopen

with urlopen("http://127.0.0.1:8000/v1/models", timeout=30) as response:
    model_ids = [item["id"] for item in json.load(response)["data"]]
assert model_ids == ["Qwen/Qwen3.5-9B"], model_ids
print(model_ids[0])
PYCODE
```

**Expected output:**

```text
Qwen/Qwen3.5-9B
```

Create the shared configuration:

```bash
cat > data/pre_retrieval.yaml <<'YAML'
llm:
  backbone: openai
  model: Qwen/Qwen3.5-9B
  base_url: http://127.0.0.1:8000/v1
  api_key: EMPTY
  seed: 13
  cache_dir: null
YAML
```

## 2. Run Query2Doc on DL19

[Query2Doc][query2doc] generates a pseudo-document answering the query. The packaged recipe uses the zero-shot prompt, one response, and five repetitions of the original query before the generated text.

Generate the expanded queries:

```bash
uv run --no-sync expandorini run \
  --method query2doc --dataset dl19 \
  --config data/pre_retrieval.yaml \
  --out outputs/pre_retrieval/query2doc.dl19.jsonl --no-progress
```

**Expected final output:**

```text
expanded=43 fallbacks=0 out=outputs/pre_retrieval/query2doc.dl19.jsonl
```

The file contains 43 expansion records, each with its original query, generated text, expanded query, model identifier, and usage information.

**Disk:** allow a few MB for expansions and small query/judgment files.
**Wall time:** about 5 minutes for generation.

Retrieve the expanded queries with BM25, `k1=0.9` and `b=0.4`:

```bash
uv run --no-sync expandorini retrieve \
  --in outputs/pre_retrieval/query2doc.dl19.jsonl --dataset dl19 \
  --searcher pyserini --k1 0.9 --b 0.4 --k 1000 \
  --out outputs/pre_retrieval/query2doc.dl19.txt
```

**Expected final output** after download/progress messages:

```text
run=outputs/pre_retrieval/query2doc.dl19.txt queries=43 lines=43000
```

**Disk:** a 2.7 GB cached index and approximately 2 MB for the run. Reserve about 6 GB for the first index download and extraction in addition to the environment.
**Wall time:** about 2 minutes for the first index download and BM25 retrieval in this audit; allow 5–15 minutes on a slower connection. Cached expansion retrieval took under 1 minute.

Evaluate the saved run:

```bash
uv run --no-sync expandorini evaluate \
  --eval-backend pyserini --dataset dl19 \
  --run outputs/pre_retrieval/query2doc.dl19.txt \
  --metrics 'nDCG@10,AP(rel=2),R(rel=2)@1000'
```

**Expected output for our saved run:**

```text
eval_backend=pyserini
outputs/pre_retrieval/query2doc.dl19.txt: queries=43  AP(rel=2)=0.4354  R(rel=2)@1000=0.8741  nDCG@10=0.6390
```

**Disk:** small temporary evaluation files; no new index.
**Wall time:** a few seconds.


## 3. Reuse the index for DL20

Generate DL20 expansions with the same configuration:

```bash
uv run --no-sync expandorini run \
  --method query2doc --dataset dl20 \
  --config data/pre_retrieval.yaml \
  --out outputs/pre_retrieval/query2doc.dl20.jsonl --no-progress
```

**Expected final output:**

```text
expanded=54 fallbacks=0 out=outputs/pre_retrieval/query2doc.dl20.jsonl
```

**Disk:** allow a few MB for expansions and small query/judgment files.
**Wall time:** about 5 minutes for generation.

Retrieve with the shared index:

```bash
uv run --no-sync expandorini retrieve \
  --in outputs/pre_retrieval/query2doc.dl20.jsonl --dataset dl20 \
  --searcher pyserini --k1 0.9 --b 0.4 --k 1000 \
  --out outputs/pre_retrieval/query2doc.dl20.txt
```

**Expected final output:**

```text
run=outputs/pre_retrieval/query2doc.dl20.txt queries=54 lines=54000
```

**Disk:** approximately 2.3 MB for the run; no second index.
**Wall time:** under 1 minute with the cached index.

Evaluate it:

```bash
uv run --no-sync expandorini evaluate \
  --eval-backend pyserini --dataset dl20 \
  --run outputs/pre_retrieval/query2doc.dl20.txt \
  --metrics 'nDCG@10,AP(rel=2),R(rel=2)@1000'
```

**Expected output for our saved run:**

```text
eval_backend=pyserini
outputs/pre_retrieval/query2doc.dl20.txt: queries=54  AP(rel=2)=0.4229  R(rel=2)@1000=0.8729  nDCG@10=0.6259
```

**Disk:** small temporary evaluation files.
**Wall time:** a few seconds.


## Optional: run the other pre-retrieval methods

<details>
<summary>Expand DL19/DL20 commands for Q2E, CoT, GenQR, GenQR-Ensemble, MuGI, QA-Expand, and HyDE-style expansion</summary>

Complete the setup above first. Each recipe below generates, retrieves, and evaluates both datasets. Choose one method at a time; all recipes reuse the same index and configuration. The command groups stop at the first failure.

### Q2E

[Q2E][q2e] generates expansion terms from the query. The packaged recipe uses one response, up to 20 parsed terms, and five repetitions of the original query.

Generate both sets of expansions:

```bash
(
  set -e
  for dataset in dl19 dl20; do
    uv run --no-sync expandorini run \
      --method q2e --dataset "$dataset" \
      --config data/pre_retrieval.yaml \
      --out "outputs/pre_retrieval/q2e.$dataset.jsonl" --no-progress
  done
)
```

**Expected final output for each run:**

```text
expanded=43 fallbacks=0 out=outputs/pre_retrieval/q2e.dl19.jsonl
expanded=54 fallbacks=0 out=outputs/pre_retrieval/q2e.dl20.jsonl
```

**Disk:** a few MB for expansion files.
**Wall time:** about 5 minutes per dataset for generation.

Retrieve the expansions:

```bash
(
  set -e
  for dataset in dl19 dl20; do
    uv run --no-sync expandorini retrieve \
      --in "outputs/pre_retrieval/q2e.$dataset.jsonl" --dataset "$dataset" \
      --searcher pyserini --k1 0.9 --b 0.4 --k 1000 \
      --out "outputs/pre_retrieval/q2e.$dataset.txt"
  done
)
```

**Expected final output for each run:**

```text
run=outputs/pre_retrieval/q2e.dl19.txt queries=43 lines=43000
run=outputs/pre_retrieval/q2e.dl20.txt queries=54 lines=54000
```

**Disk:** approximately 4–5 MB for the two runs; no new index after the main walkthrough.
**Wall time:** under 1 minute per dataset with the cached index.

Evaluate the saved runs:

```bash
(
  set -e
  for dataset in dl19 dl20; do
    uv run --no-sync expandorini evaluate \
      --eval-backend pyserini --dataset "$dataset" \
      --run "outputs/pre_retrieval/q2e.$dataset.txt" \
      --metrics 'nDCG@10,AP(rel=2),R(rel=2)@1000'
  done
)
```

**Expected output for our saved runs:**

```text
eval_backend=pyserini
outputs/pre_retrieval/q2e.dl19.txt: queries=43  AP(rel=2)=0.4118  R(rel=2)@1000=0.8879  nDCG@10=0.6380
eval_backend=pyserini
outputs/pre_retrieval/q2e.dl20.txt: queries=54  AP(rel=2)=0.3643  R(rel=2)@1000=0.8751  nDCG@10=0.5920
```

**Disk:** small temporary evaluation files.
**Wall time:** a few seconds per dataset.

### CoT

[CoT expansion][q2e] asks for an answer and reasoning, then combines the generated text with five repetitions of the original query. It uses one response per query.

Generate both sets of expansions:

```bash
(
  set -e
  for dataset in dl19 dl20; do
    uv run --no-sync expandorini run \
      --method cot --dataset "$dataset" \
      --config data/pre_retrieval.yaml \
      --out "outputs/pre_retrieval/cot.$dataset.jsonl" --no-progress
  done
)
```

**Expected final output for each run:**

```text
expanded=43 fallbacks=0 out=outputs/pre_retrieval/cot.dl19.jsonl
expanded=54 fallbacks=0 out=outputs/pre_retrieval/cot.dl20.jsonl
```

**Disk:** a few MB for expansion files.
**Wall time:** about 10 minutes per dataset for generation.

Retrieve the expansions:

```bash
(
  set -e
  for dataset in dl19 dl20; do
    uv run --no-sync expandorini retrieve \
      --in "outputs/pre_retrieval/cot.$dataset.jsonl" --dataset "$dataset" \
      --searcher pyserini --k1 0.9 --b 0.4 --k 1000 \
      --out "outputs/pre_retrieval/cot.$dataset.txt"
  done
)
```

**Expected final output for each run:**

```text
run=outputs/pre_retrieval/cot.dl19.txt queries=43 lines=43000
run=outputs/pre_retrieval/cot.dl20.txt queries=54 lines=54000
```

**Disk:** approximately 4–5 MB for the two runs; no new index after the main walkthrough.
**Wall time:** under 1 minute per dataset with the cached index.

Evaluate the saved runs:

```bash
(
  set -e
  for dataset in dl19 dl20; do
    uv run --no-sync expandorini evaluate \
      --eval-backend pyserini --dataset "$dataset" \
      --run "outputs/pre_retrieval/cot.$dataset.txt" \
      --metrics 'nDCG@10,AP(rel=2),R(rel=2)@1000'
  done
)
```

**Expected output for our saved runs:**

```text
eval_backend=pyserini
outputs/pre_retrieval/cot.dl19.txt: queries=43  AP(rel=2)=0.3900  R(rel=2)@1000=0.8640  nDCG@10=0.5845
eval_backend=pyserini
outputs/pre_retrieval/cot.dl20.txt: queries=54  AP(rel=2)=0.3916  R(rel=2)@1000=0.8692  nDCG@10=0.5775
```

**Disk:** small temporary evaluation files.
**Wall time:** a few seconds per dataset.

### GenQR

[GenQR][genqr] combines terms from five generated reformulations and removes duplicates. The packaged recipe uses the FlanQR-style prompt and up to 20 terms from each response.

Generate both sets of expansions:

```bash
(
  set -e
  for dataset in dl19 dl20; do
    uv run --no-sync expandorini run \
      --method genqr --dataset "$dataset" \
      --config data/pre_retrieval.yaml \
      --out "outputs/pre_retrieval/genqr.$dataset.jsonl" --no-progress
  done
)
```

**Expected final output for each run:**

```text
expanded=43 fallbacks=0 out=outputs/pre_retrieval/genqr.dl19.jsonl
expanded=54 fallbacks=0 out=outputs/pre_retrieval/genqr.dl20.jsonl
```

**Disk:** a few MB for expansion files.
**Wall time:** about 5–10 minutes per dataset for generation.

Retrieve the expansions:

```bash
(
  set -e
  for dataset in dl19 dl20; do
    uv run --no-sync expandorini retrieve \
      --in "outputs/pre_retrieval/genqr.$dataset.jsonl" --dataset "$dataset" \
      --searcher pyserini --k1 0.9 --b 0.4 --k 1000 \
      --out "outputs/pre_retrieval/genqr.$dataset.txt"
  done
)
```

**Expected final output for each run:**

```text
run=outputs/pre_retrieval/genqr.dl19.txt queries=43 lines=43000
run=outputs/pre_retrieval/genqr.dl20.txt queries=54 lines=54000
```

**Disk:** approximately 4–5 MB for the two runs; no new index after the main walkthrough.
**Wall time:** under 1 minute per dataset with the cached index.

Evaluate the saved runs:

```bash
(
  set -e
  for dataset in dl19 dl20; do
    uv run --no-sync expandorini evaluate \
      --eval-backend pyserini --dataset "$dataset" \
      --run "outputs/pre_retrieval/genqr.$dataset.txt" \
      --metrics 'nDCG@10,AP(rel=2),R(rel=2)@1000'
  done
)
```

**Expected output for our saved runs:**

```text
eval_backend=pyserini
outputs/pre_retrieval/genqr.dl19.txt: queries=43  AP(rel=2)=0.3486  R(rel=2)@1000=0.8502  nDCG@10=0.5223
eval_backend=pyserini
outputs/pre_retrieval/genqr.dl20.txt: queries=54  AP(rel=2)=0.3866  R(rel=2)@1000=0.8616  nDCG@10=0.5424
```

**Disk:** small temporary evaluation files.
**Wall time:** a few seconds per dataset.

### GenQR-Ensemble

[GenQR-Ensemble][genqr-ensemble] combines terms from ten instruction variants. The runner executes those prompts sequentially for each query.

Generate both sets of expansions:

```bash
(
  set -e
  for dataset in dl19 dl20; do
    uv run --no-sync expandorini run \
      --method genqr_ensemble --dataset "$dataset" \
      --config data/pre_retrieval.yaml \
      --out "outputs/pre_retrieval/genqr_ensemble.$dataset.jsonl" --no-progress
  done
)
```

**Expected final output for each run:**

```text
expanded=43 fallbacks=0 out=outputs/pre_retrieval/genqr_ensemble.dl19.jsonl
expanded=54 fallbacks=0 out=outputs/pre_retrieval/genqr_ensemble.dl20.jsonl
```

**Disk:** a few MB for expansion files.
**Wall time:** about 35 minutes for DL19 and 45 minutes for DL20 generation.

Retrieve the expansions:

```bash
(
  set -e
  for dataset in dl19 dl20; do
    uv run --no-sync expandorini retrieve \
      --in "outputs/pre_retrieval/genqr_ensemble.$dataset.jsonl" --dataset "$dataset" \
      --searcher pyserini --k1 0.9 --b 0.4 --k 1000 \
      --out "outputs/pre_retrieval/genqr_ensemble.$dataset.txt"
  done
)
```

**Expected final output for each run:**

```text
run=outputs/pre_retrieval/genqr_ensemble.dl19.txt queries=43 lines=43000
run=outputs/pre_retrieval/genqr_ensemble.dl20.txt queries=54 lines=54000
```

**Disk:** approximately 4–5 MB for the two runs; no new index after the main walkthrough.
**Wall time:** under 1 minute per dataset with the cached index.

Evaluate the saved runs:

```bash
(
  set -e
  for dataset in dl19 dl20; do
    uv run --no-sync expandorini evaluate \
      --eval-backend pyserini --dataset "$dataset" \
      --run "outputs/pre_retrieval/genqr_ensemble.$dataset.txt" \
      --metrics 'nDCG@10,AP(rel=2),R(rel=2)@1000'
  done
)
```

**Expected output for our saved runs:**

```text
eval_backend=pyserini
outputs/pre_retrieval/genqr_ensemble.dl19.txt: queries=43  AP(rel=2)=0.3900  R(rel=2)@1000=0.8598  nDCG@10=0.5835
eval_backend=pyserini
outputs/pre_retrieval/genqr_ensemble.dl20.txt: queries=54  AP(rel=2)=0.3967  R(rel=2)@1000=0.8996  nDCG@10=0.5623
```

**Disk:** small temporary evaluation files.
**Wall time:** a few seconds per dataset.

### MuGI

[MuGI][mugi] generates five pseudo-documents and combines them using adaptive query repetition. The packaged `adaptive_times` setting is 6; the repetition count depends on the generated text and query lengths. The paper uses a different weighting setting.

Generate both sets of expansions:

```bash
(
  set -e
  for dataset in dl19 dl20; do
    uv run --no-sync expandorini run \
      --method mugi --dataset "$dataset" \
      --config data/pre_retrieval.yaml \
      --out "outputs/pre_retrieval/mugi.$dataset.jsonl" --no-progress
  done
)
```

**Expected final output for each run:**

```text
expanded=43 fallbacks=0 out=outputs/pre_retrieval/mugi.dl19.jsonl
expanded=54 fallbacks=0 out=outputs/pre_retrieval/mugi.dl20.jsonl
```

**Disk:** up to about 10 MB for expansion files.
**Wall time:** about 5 minutes per dataset for generation.

Retrieve the expansions:

```bash
(
  set -e
  for dataset in dl19 dl20; do
    uv run --no-sync expandorini retrieve \
      --in "outputs/pre_retrieval/mugi.$dataset.jsonl" --dataset "$dataset" \
      --searcher pyserini --k1 0.9 --b 0.4 --k 1000 \
      --out "outputs/pre_retrieval/mugi.$dataset.txt"
  done
)
```

**Expected final output for each run:**

```text
run=outputs/pre_retrieval/mugi.dl19.txt queries=43 lines=43000
run=outputs/pre_retrieval/mugi.dl20.txt queries=54 lines=54000
```

**Disk:** approximately 4–5 MB for the two runs; no new index after the main walkthrough.
**Wall time:** under 1 minute per dataset with the cached index.

Evaluate the saved runs:

```bash
(
  set -e
  for dataset in dl19 dl20; do
    uv run --no-sync expandorini evaluate \
      --eval-backend pyserini --dataset "$dataset" \
      --run "outputs/pre_retrieval/mugi.$dataset.txt" \
      --metrics 'nDCG@10,AP(rel=2),R(rel=2)@1000'
  done
)
```

**Expected output for our saved runs:**

```text
eval_backend=pyserini
outputs/pre_retrieval/mugi.dl19.txt: queries=43  AP(rel=2)=0.4609  R(rel=2)@1000=0.8880  nDCG@10=0.6903
eval_backend=pyserini
outputs/pre_retrieval/mugi.dl20.txt: queries=54  AP(rel=2)=0.4322  R(rel=2)@1000=0.8971  nDCG@10=0.6337
```

**Disk:** small temporary evaluation files.
**Wall time:** a few seconds per dataset.

### QA-Expand / AMD

The `qa_expand` method uses the [AMD question/answer/feedback prompts][qa-expand]. It generates questions, answers them, and refines the answers before repeating the original query three times. A complete three-stage expansion normally produces three responses per query.

Use `--param max_tokens=2048` for this Qwen recipe. The packaged 512-token limit truncated the JSON containing all three answers. The larger budget lets the answers finish while preserving strict JSON validation.

Generate both sets of expansions:

```bash
(
  set -e
  for dataset in dl19 dl20; do
    uv run --no-sync expandorini run \
      --method qa_expand --dataset "$dataset" \
      --config data/pre_retrieval.yaml --param max_tokens=2048 \
      --out "outputs/pre_retrieval/qa_expand.$dataset.jsonl" --no-progress
  done
)
```

**Expected final output for each run:**

```text
expanded=43 fallbacks=0 out=outputs/pre_retrieval/qa_expand.dl19.jsonl
expanded=54 fallbacks=0 out=outputs/pre_retrieval/qa_expand.dl20.jsonl
```

**Disk:** about 0.5 MB for DL19 expansions and 0.6 MB for DL20.
**Wall time:** about 25 minutes per dataset; measured generation took 22 minutes for DL19 and 27 minutes for DL20 on one 48 GB GPU.

Retrieve the expansions:

```bash
(
  set -e
  for dataset in dl19 dl20; do
    uv run --no-sync expandorini retrieve \
      --in "outputs/pre_retrieval/qa_expand.$dataset.jsonl" --dataset "$dataset" \
      --searcher pyserini --k1 0.9 --b 0.4 --k 1000 \
      --out "outputs/pre_retrieval/qa_expand.$dataset.txt"
  done
)
```

**Expected final output for each run:**

```text
run=outputs/pre_retrieval/qa_expand.dl19.txt queries=43 lines=43000
run=outputs/pre_retrieval/qa_expand.dl20.txt queries=54 lines=54000
```

**Disk:** approximately 1.9 MB for the DL19 run and 2.4 MB for DL20; no new index after the main walkthrough.
**Wall time:** about 30 seconds for DL19 and 20 seconds for DL20 with the cached index.

Evaluate the saved runs:

```bash
(
  set -e
  for dataset in dl19 dl20; do
    uv run --no-sync expandorini evaluate \
      --eval-backend pyserini --dataset "$dataset" \
      --run "outputs/pre_retrieval/qa_expand.$dataset.txt" \
      --metrics 'nDCG@10,AP(rel=2),R(rel=2)@1000'
  done
)
```

**Expected output for our saved runs:**

```text
eval_backend=pyserini
outputs/pre_retrieval/qa_expand.dl19.txt: queries=43  AP(rel=2)=0.3486  R(rel=2)@1000=0.8155  nDCG@10=0.5446
eval_backend=pyserini
outputs/pre_retrieval/qa_expand.dl20.txt: queries=54  AP(rel=2)=0.3583  R(rel=2)@1000=0.8369  nDCG@10=0.5198
```

**Disk:** small temporary evaluation files.
**Wall time:** about 4–5 seconds per dataset.


### HyDE-style expansion

The `hyde` runner generates one hypothetical passage and combines it with five repetitions of the query. Here that text is searched with BM25. The [original HyDE paper][hyde] instead uses dense embedding aggregation, so its retrieval scores are not targets for this recipe.

Generate both sets of expansions:

```bash
(
  set -e
  for dataset in dl19 dl20; do
    uv run --no-sync expandorini run \
      --method hyde --dataset "$dataset" \
      --config data/pre_retrieval.yaml \
      --out "outputs/pre_retrieval/hyde.$dataset.jsonl" --no-progress
  done
)
```

**Expected final output for each run:**

```text
expanded=43 fallbacks=0 out=outputs/pre_retrieval/hyde.dl19.jsonl
expanded=54 fallbacks=0 out=outputs/pre_retrieval/hyde.dl20.jsonl
```

**Disk:** a few MB for expansion files.
**Wall time:** about 5 minutes per dataset for generation.

Retrieve the expansions:

```bash
(
  set -e
  for dataset in dl19 dl20; do
    uv run --no-sync expandorini retrieve \
      --in "outputs/pre_retrieval/hyde.$dataset.jsonl" --dataset "$dataset" \
      --searcher pyserini --k1 0.9 --b 0.4 --k 1000 \
      --out "outputs/pre_retrieval/hyde.$dataset.txt"
  done
)
```

**Expected final output for each run:**

```text
run=outputs/pre_retrieval/hyde.dl19.txt queries=43 lines=43000
run=outputs/pre_retrieval/hyde.dl20.txt queries=54 lines=54000
```

**Disk:** approximately 4–5 MB for the two runs; no new index after the main walkthrough.
**Wall time:** under 1 minute per dataset with the cached index.

Evaluate the saved runs:

```bash
(
  set -e
  for dataset in dl19 dl20; do
    uv run --no-sync expandorini evaluate \
      --eval-backend pyserini --dataset "$dataset" \
      --run "outputs/pre_retrieval/hyde.$dataset.txt" \
      --metrics 'nDCG@10,AP(rel=2),R(rel=2)@1000'
  done
)
```

**Expected output for our saved runs:**

```text
eval_backend=pyserini
outputs/pre_retrieval/hyde.dl19.txt: queries=43  AP(rel=2)=0.4344  R(rel=2)@1000=0.8811  nDCG@10=0.6394
eval_backend=pyserini
outputs/pre_retrieval/hyde.dl20.txt: queries=54  AP(rel=2)=0.4182  R(rel=2)@1000=0.8777  nDCG@10=0.6267
```

**Disk:** small temporary evaluation files.
**Wall time:** a few seconds per dataset.

</details>

## Results

These are the saved-run results at Expandorini commit `9322cc0cd0780935bbb4d5d4b138a84f4b94fad9`, using the pinned Qwen/Qwen3.5-9B configuration above.


| Method | Dataset | nDCG@10 | AP(rel=2) | R(rel=2)@1000 |
| --- | --- | ---: | ---: | ---: |
| query2doc | DL19 | 0.6390 | 0.4354 | 0.8741 |
| query2doc | DL20 | 0.6259 | 0.4229 | 0.8729 |
| q2e | DL19 | 0.6380 | 0.4118 | 0.8879 |
| q2e | DL20 | 0.5920 | 0.3643 | 0.8751 |
| cot | DL19 | 0.5845 | 0.3900 | 0.8640 |
| cot | DL20 | 0.5775 | 0.3916 | 0.8692 |
| genqr | DL19 | 0.5223 | 0.3486 | 0.8502 |
| genqr | DL20 | 0.5424 | 0.3866 | 0.8616 |
| genqr_ensemble | DL19 | 0.5835 | 0.3900 | 0.8598 |
| genqr_ensemble | DL20 | 0.5623 | 0.3967 | 0.8996 |
| mugi | DL19 | 0.6903 | 0.4609 | 0.8880 |
| mugi | DL20 | 0.6337 | 0.4322 | 0.8971 |
| qa_expand | DL19 | 0.5446 | 0.3486 | 0.8155 |
| qa_expand | DL20 | 0.5198 | 0.3583 | 0.8369 |
| hyde | DL19 | 0.6394 | 0.4344 | 0.8811 |
| hyde | DL20 | 0.6267 | 0.4182 | 0.8777 |


## References

[uv-install]: https://docs.astral.sh/uv/getting-started/installation/
[pyserini-install]: https://github.com/castorini/pyserini/blob/master/docs/installation.md
[cuda-install]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-installation-guide-linux/index.html
[query2doc]: https://arxiv.org/html/2303.07678
[q2e]: https://arxiv.org/html/2305.03653
[genqr]: https://arxiv.org/html/2308.00415
[genqr-ensemble]: https://arxiv.org/html/2404.03746
[mugi]: https://arxiv.org/html/2401.06311
[qa-expand]: https://arxiv.org/html/2502.08557
[hyde]: https://arxiv.org/html/2212.10496
[qwen-model]: https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a

# Run CLIR methods on NeuCLIR 2022

Cross-language information retrieval (CLIR) searches documents written in a different language from the query. Here, the original queries are English and the collections are Persian (`fa`), Russian (`ru`), or Chinese (`zh`).

We start with BM25 using the original English queries, then add translation alone, translation followed by MuGI, xADORE, xThinkQE, and finally MATE-QE. Each section runs all three languages. Translation, expansion, and relevance judging use the same Qwen/Qwen3.5-9B model.

| Method | Description |
| --- | --- |
| BM25, original English | Search without translation or expansion |
| Translation only (`direct`) | Translate the query, then search with BM25 |
| Translation + MuGI (`mugi`) | Translate the query, then generate pseudo-passages |
| `xadore` | Alternate expansion, retrieval, and relevance assessment |
| `xthinkqe` | Expand using retrieved target-language passages |
| `mateqe` | Propose expansions and assess retrieval against both queries |

## 1. Set up the environment

For BM25 alone, complete the [BM25 environment setup](onboarding_bm25.md#1-set-up-the-environment), set the caches below, and run Section 2. No model server is needed.

For translation and expansion, follow the [pre-retrieval setup](onboarding_pre_retrieval.md#1-set-up-the-environment), then start the [server for longer histories](onboarding_iterative.md#serve-the-model-for-longer-histories). This uses Qwen/Qwen3.5-9B with a 65,536-token context window. Run the commands below in a second terminal on the same machine.

Allow about 200 GB of free disk space for the model, environments, collections, indexes, and temporary files.

Set the caches and output directory in the client terminal:

```bash
export PYSERINI_CACHE="$PWD/.cache/pyserini"
export IR_DATASETS_HOME="$PWD/.cache/ir_datasets"
export HF_HOME="$PWD/.cache/huggingface"
mkdir -p "$PYSERINI_CACHE" "$IR_DATASETS_HOME" "$HF_HOME" data outputs/clir
```

Create the shared configuration:

```bash
cat > data/clir.yaml <<'YAML'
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
translation:
  provider: llm
  source_lang: en
  temperature: 0.0
  max_tokens: 256
  llm: {}
YAML
```

The main recipes use original-English `neuclir22-fa`, `neuclir22-ru`, and `neuclir22-zh` topics. Each language has 114 input queries. Our evaluation uses its judged queries: 46 Persian, 45 Russian, and 49 Chinese.

## 2. BM25 baselines

### Prepare all three collections

Download the collections, load the original English topics and language-specific judgments, and build the language-specific indexes:

```bash
(
  set -e
  for lang in fa ru zh; do
    uv run --no-sync expandorini datasets prepare-neuclir "neuclir22-$lang" --threads 8
  done
)
```

**Expected:** download and indexing progress, followed by one `neuclir22-LANG: ready (<index path>)` message per language. Prepared indexes are reused on subsequent runs.


### BM25 with original English queries

Retrieve up to 1,000 documents per query using the original English queries, without translation or expansion:

```bash
(
  set -e
  for lang in fa ru zh; do
    uv run --no-sync expandorini retrieve \
      --dataset "neuclir22-$lang" --searcher pyserini --language "$lang" \
      --k1 0.9 --b 0.4 --k 1000 \
      --out "outputs/clir/bm25_english.$lang.txt"
  done
)
```

**Expected final output for each run:**

```text
run=outputs/clir/bm25_english.fa.txt queries=114 lines=95883
run=outputs/clir/bm25_english.ru.txt queries=114 lines=105604
run=outputs/clir/bm25_english.zh.txt queries=114 lines=100986
```

Queries with no hits produce no TREC rows and are still included in evaluation when judged.

Evaluate the saved runs:

```bash
(
  set -e
  for lang in fa ru zh; do
    uv run --no-sync expandorini evaluate \
      --eval-backend pyserini --dataset "neuclir22-$lang" \
      --run "outputs/clir/bm25_english.$lang.txt" \
      --metrics 'nDCG@20,AP,R@1000,Judged@20'
  done
)
```

**Expected output:**

```text
eval_backend=pyserini
outputs/clir/bm25_english.fa.txt: queries=46  AP=0.0063  Judged@20=0.0473  R@1000=0.0345  nDCG@20=0.0239
eval_backend=pyserini
outputs/clir/bm25_english.ru.txt: queries=45  AP=0.0052  Judged@20=0.0544  R@1000=0.0618  nDCG@20=0.0201
eval_backend=pyserini
outputs/clir/bm25_english.zh.txt: queries=49  AP=0.0238  Judged@20=0.1019  R@1000=0.1576  nDCG@20=0.0457
```

### Published BM25 title-query recipes

<details>
<summary>Expand human-translated and machine-translated BM25 recipes</summary>

The Anserini references for [Persian][neuclir-fa], [Russian][neuclir-ru], and [Chinese][neuclir-zh] use supplied human-translated (HT) and machine-translated (MT) titles. The commands below reproduce those fixed topic files without an LLM server.

Load the translated topic variants and validate the shared indexes:

```bash
(
  set -e
  for lang in fa ru zh; do
    for variant in ht mt; do
      uv run --no-sync expandorini datasets prepare-neuclir \
        "neuclir22-$lang-$variant-title" --threads 8
    done
  done
)
```

**Expected:** six `neuclir22-LANG-VARIANT-title: ready (<index path>)` messages. The variants reuse the language indexes prepared above.

Retrieve the supplied translated titles:

```bash
(
  set -e
  for lang in fa ru zh; do
    for variant in ht mt; do
      uv run --no-sync expandorini retrieve \
        --dataset "neuclir22-$lang-$variant-title" \
        --searcher pyserini --language "$lang" --k1 0.9 --b 0.4 --k 1000 \
        --out "outputs/clir/bm25_$variant.$lang.txt"
    done
  done
)
```

**Expected final output for each run:**

```text
run=outputs/clir/bm25_ht.fa.txt queries=114 lines=113836
run=outputs/clir/bm25_mt.fa.txt queries=114 lines=113206
run=outputs/clir/bm25_ht.ru.txt queries=114 lines=113794
run=outputs/clir/bm25_mt.ru.txt queries=114 lines=113821
run=outputs/clir/bm25_ht.zh.txt queries=114 lines=113934
run=outputs/clir/bm25_mt.zh.txt queries=114 lines=112496
```

Evaluate all six runs:

```bash
(
  set -e
  for lang in fa ru zh; do
    for variant in ht mt; do
      uv run --no-sync expandorini evaluate \
        --eval-backend pyserini --dataset "neuclir22-$lang-$variant-title" \
        --run "outputs/clir/bm25_$variant.$lang.txt" \
        --metrics 'nDCG@20,AP,R@1000,Judged@20'
    done
  done
)
```

**Expected output:**

```text
eval_backend=pyserini
outputs/clir/bm25_ht.fa.txt: queries=46  AP=0.2492  Judged@20=0.3746  R@1000=0.7324  nDCG@20=0.3595
eval_backend=pyserini
outputs/clir/bm25_mt.fa.txt: queries=46  AP=0.2638  Judged@20=0.3789  R@1000=0.7631  nDCG@20=0.3678
eval_backend=pyserini
outputs/clir/bm25_ht.ru.txt: queries=45  AP=0.2821  Judged@20=0.3732  R@1000=0.7125  nDCG@20=0.3668
eval_backend=pyserini
outputs/clir/bm25_mt.ru.txt: queries=45  AP=0.2639  Judged@20=0.3838  R@1000=0.7332  nDCG@20=0.3564
eval_backend=pyserini
outputs/clir/bm25_ht.zh.txt: queries=49  AP=0.1505  Judged@20=0.3895  R@1000=0.4759  nDCG@20=0.2478
eval_backend=pyserini
outputs/clir/bm25_mt.zh.txt: queries=49  AP=0.1009  Judged@20=0.3750  R@1000=0.3829  nDCG@20=0.1830
```

</details>

## 3. Translation only

Translate the English queries with Qwen, then retrieve without expansion. The `direct` method uses the translated query unchanged.

Generate all three sets of records:

```bash
(
  set -e
  for lang in fa ru zh; do
    uv run --no-sync expandorini run \
      --method direct --dataset "neuclir22-$lang" --searcher pyserini \
      --translate-to "$lang" --translate-provider llm --config data/clir.yaml \
      --out "outputs/clir/direct.$lang.jsonl" \
      --rounds-dir "outputs/clir/rounds/direct.$lang" --no-progress
  done
)
```

**Expected final output for each language:**

```text
expanded=114 fallbacks=0 out=outputs/clir/direct.fa.jsonl
expanded=114 fallbacks=0 out=outputs/clir/direct.ru.jsonl
expanded=114 fallbacks=0 out=outputs/clir/direct.zh.jsonl
```

Retrieve the saved queries:

```bash
(
  set -e
  for lang in fa ru zh; do
    uv run --no-sync expandorini retrieve \
      --in "outputs/clir/direct.$lang.jsonl" --dataset "neuclir22-$lang" \
      --searcher pyserini --language "$lang" --k1 0.9 --b 0.4 --k 1000 \
      --out "outputs/clir/direct.$lang.txt"
  done
)
```

**Expected final output for each run:**

```text
run=outputs/clir/direct.fa.txt queries=114 lines=113725
run=outputs/clir/direct.ru.txt queries=114 lines=113460
run=outputs/clir/direct.zh.txt queries=114 lines=113409
```

Evaluate the saved runs:

```bash
(
  set -e
  for lang in fa ru zh; do
    uv run --no-sync expandorini evaluate \
      --eval-backend pyserini --dataset "neuclir22-$lang" \
      --run "outputs/clir/direct.$lang.txt" \
      --metrics 'nDCG@20,AP,R@1000,Judged@20'
  done
)
```

**Expected output:**

```text
eval_backend=pyserini
outputs/clir/direct.fa.txt: queries=46  AP=0.2157  Judged@20=0.3320  R@1000=0.6794  nDCG@20=0.3145
eval_backend=pyserini
outputs/clir/direct.ru.txt: queries=45  AP=0.2324  Judged@20=0.3697  R@1000=0.7300  nDCG@20=0.3355
eval_backend=pyserini
outputs/clir/direct.zh.txt: queries=49  AP=0.0733  Judged@20=0.3461  R@1000=0.3937  nDCG@20=0.1479
```

<details>
<summary>Translate a query through the Python API</summary>

Translate one query using the same configuration:

```bash
uv run --no-sync python - <<'PYCODE'
from expandorini import Query, create_method

translator = create_method(
    "direct", config_file="data/clir.yaml", translation={"target_lang": "fa"},
)
result = translator.expand(Query("example", "information retrieval"))
print(result.expanded)
PYCODE
```

**Expected:** the translated query in Persian. Use `ru` or `zh` for the other languages.

</details>

## 4. Translation followed by MuGI

[MuGI][mugi] generates five pseudo-passages and combines them with adaptive repetitions of the query. Here, each English query is translated before expansion. MuGI's prompt does not enforce the generated passages' language.

Generate all three sets of records:

```bash
(
  set -e
  for lang in fa ru zh; do
    uv run --no-sync expandorini run \
      --method mugi --dataset "neuclir22-$lang" --searcher pyserini \
      --translate-to "$lang" --translate-provider llm --config data/clir.yaml \
      --out "outputs/clir/mugi.$lang.jsonl" \
      --rounds-dir "outputs/clir/rounds/mugi.$lang" --no-progress
  done
)
```

**Expected final output for each language:**

```text
expanded=114 fallbacks=0 out=outputs/clir/mugi.fa.jsonl
expanded=114 fallbacks=0 out=outputs/clir/mugi.ru.jsonl
expanded=114 fallbacks=0 out=outputs/clir/mugi.zh.jsonl
```


Retrieve the saved queries:

```bash
(
  set -e
  for lang in fa ru zh; do
    uv run --no-sync expandorini retrieve \
      --in "outputs/clir/mugi.$lang.jsonl" --dataset "neuclir22-$lang" \
      --searcher pyserini --language "$lang" --k1 0.9 --b 0.4 --k 1000 \
      --out "outputs/clir/mugi.$lang.txt"
  done
)
```

**Expected final output for each run:**

```text
run=outputs/clir/mugi.fa.txt queries=114 lines=114000
run=outputs/clir/mugi.ru.txt queries=114 lines=114000
run=outputs/clir/mugi.zh.txt queries=114 lines=114000
```


Evaluate the saved runs:

```bash
(
  set -e
  for lang in fa ru zh; do
    uv run --no-sync expandorini evaluate \
      --eval-backend pyserini --dataset "neuclir22-$lang" \
      --run "outputs/clir/mugi.$lang.txt" \
      --metrics 'nDCG@20,AP,R@1000,Judged@20'
  done
)
```

**Expected output:**

```text
eval_backend=pyserini
outputs/clir/mugi.fa.txt: queries=46  AP=0.1577  Judged@20=0.2658  R@1000=0.6677  nDCG@20=0.2335
eval_backend=pyserini
outputs/clir/mugi.ru.txt: queries=45  AP=0.1508  Judged@20=0.1917  R@1000=0.5510  nDCG@20=0.2224
eval_backend=pyserini
outputs/clir/mugi.zh.txt: queries=49  AP=0.0959  Judged@20=0.3509  R@1000=0.4310  nDCG@20=0.1846
```

## 5. xADORE

xADORE adapts [ADORE][adore] to cross-language retrieval. After translation, each round generates five target-language passages and grades the top ten retrieved documents. These grades guide later expansions, for up to five rounds.

Generate all three sets of records:

```bash
(
  set -e
  for lang in fa ru zh; do
    uv run --no-sync expandorini run \
      --method xadore --dataset "neuclir22-$lang" --searcher pyserini \
      --translate-to "$lang" --translate-provider llm --config data/clir.yaml \
      --out "outputs/clir/xadore.$lang.jsonl" \
      --rounds-dir "outputs/clir/rounds/xadore.$lang" --no-progress
  done
)
```

**Expected final output for each language:**

```text
expanded=114 fallbacks=0 out=outputs/clir/xadore.fa.jsonl
expanded=114 fallbacks=0 out=outputs/clir/xadore.ru.jsonl
expanded=114 fallbacks=0 out=outputs/clir/xadore.zh.jsonl
```


Retrieve the saved queries:

```bash
(
  set -e
  for lang in fa ru zh; do
    uv run --no-sync expandorini retrieve \
      --in "outputs/clir/xadore.$lang.jsonl" --dataset "neuclir22-$lang" \
      --searcher pyserini --language "$lang" --k1 0.9 --b 0.4 --k 1000 \
      --out "outputs/clir/xadore.$lang.txt"
  done
)
```

**Expected final output for each run:**

```text
run=outputs/clir/xadore.fa.txt queries=114 lines=114000
run=outputs/clir/xadore.ru.txt queries=114 lines=114000
run=outputs/clir/xadore.zh.txt queries=114 lines=114000
```

Evaluate the saved runs:

```bash
(
  set -e
  for lang in fa ru zh; do
    uv run --no-sync expandorini evaluate \
      --eval-backend pyserini --dataset "neuclir22-$lang" \
      --run "outputs/clir/xadore.$lang.txt" \
      --metrics 'nDCG@20,AP,R@1000,Judged@20'
  done
)
```

**Expected output:**

```text
eval_backend=pyserini
outputs/clir/xadore.fa.txt: queries=46  AP=0.2897  Judged@20=0.3474  R@1000=0.7389  nDCG@20=0.4054
eval_backend=pyserini
outputs/clir/xadore.ru.txt: queries=45  AP=0.3010  Judged@20=0.3404  R@1000=0.7819  nDCG@20=0.4202
eval_backend=pyserini
outputs/clir/xadore.zh.txt: queries=49  AP=0.1637  Judged@20=0.3636  R@1000=0.5000  nDCG@20=0.2696
```

## 6. xThinkQE

xThinkQE adapts [ThinkQE][thinkqe] to cross-language retrieval. It translates the query, retrieves target-language passages, and generates two expansions per interaction. It accumulates these expansions for up to three interactions.

Generate all three sets of records:

```bash
(
  set -e
  for lang in fa ru zh; do
    uv run --no-sync expandorini run \
      --method xthinkqe --dataset "neuclir22-$lang" --searcher pyserini \
      --translate-to "$lang" --translate-provider llm --config data/clir.yaml \
      --out "outputs/clir/xthinkqe.$lang.jsonl" \
      --rounds-dir "outputs/clir/rounds/xthinkqe.$lang" --no-progress
  done
)
```

**Expected final output for each language:**

```text
expanded=114 fallbacks=0 out=outputs/clir/xthinkqe.fa.jsonl
expanded=114 fallbacks=0 out=outputs/clir/xthinkqe.ru.jsonl
expanded=114 fallbacks=0 out=outputs/clir/xthinkqe.zh.jsonl
```


Retrieve the saved queries:

```bash
(
  set -e
  for lang in fa ru zh; do
    uv run --no-sync expandorini retrieve \
      --in "outputs/clir/xthinkqe.$lang.jsonl" --dataset "neuclir22-$lang" \
      --searcher pyserini --language "$lang" --k1 0.9 --b 0.4 --k 1000 \
      --out "outputs/clir/xthinkqe.$lang.txt"
  done
)
```

**Expected final output for each run:**

```text
run=outputs/clir/xthinkqe.fa.txt queries=114 lines=114000
run=outputs/clir/xthinkqe.ru.txt queries=114 lines=114000
run=outputs/clir/xthinkqe.zh.txt queries=114 lines=114000
```

Evaluate the saved runs:

```bash
(
  set -e
  for lang in fa ru zh; do
    uv run --no-sync expandorini evaluate \
      --eval-backend pyserini --dataset "neuclir22-$lang" \
      --run "outputs/clir/xthinkqe.$lang.txt" \
      --metrics 'nDCG@20,AP,R@1000,Judged@20'
  done
)
```

**Expected output:**

```text
eval_backend=pyserini
outputs/clir/xthinkqe.fa.txt: queries=46  AP=0.2540  Judged@20=0.3478  R@1000=0.7550  nDCG@20=0.3555
eval_backend=pyserini
outputs/clir/xthinkqe.ru.txt: queries=45  AP=0.3213  Judged@20=0.3728  R@1000=0.7800  nDCG@20=0.4331
eval_backend=pyserini
outputs/clir/xthinkqe.zh.txt: queries=49  AP=0.1203  Judged@20=0.3737  R@1000=0.4700  nDCG@20=0.2123
```

## 7. MATE-QE

[MATE-QE](../src/expandorini/methods/sequential/mateqe/runner.py) proposes up to four target-language expansions per round and retrieves documents for each candidate. It uses model judgments against both the original and translated queries to choose which expansions to keep. The default recipe uses three rounds.

Generate all three sets of records:

```bash
(
  set -e
  for lang in fa ru zh; do
    uv run --no-sync expandorini run \
      --method mateqe --dataset "neuclir22-$lang" --searcher pyserini \
      --translate-to "$lang" --translate-provider llm --config data/clir.yaml \
      --out "outputs/clir/mateqe.$lang.jsonl" \
      --rounds-dir "outputs/clir/rounds/mateqe.$lang" --no-progress
  done
)
```

**Expected final output for each language:**

```text
expanded=114 fallbacks=0 out=outputs/clir/mateqe.fa.jsonl
expanded=114 fallbacks=0 out=outputs/clir/mateqe.ru.jsonl
expanded=114 fallbacks=0 out=outputs/clir/mateqe.zh.jsonl
```

Retrieve the saved queries:

```bash
(
  set -e
  for lang in fa ru zh; do
    uv run --no-sync expandorini retrieve \
      --in "outputs/clir/mateqe.$lang.jsonl" --dataset "neuclir22-$lang" \
      --searcher pyserini --language "$lang" --k1 0.9 --b 0.4 --k 1000 \
      --out "outputs/clir/mateqe.$lang.txt"
  done
)
```

**Expected final output for each run:**

```text
run=outputs/clir/mateqe.fa.txt queries=114 lines=113789
run=outputs/clir/mateqe.ru.txt queries=114 lines=114000
run=outputs/clir/mateqe.zh.txt queries=114 lines=114000
```

Evaluate the saved runs:

```bash
(
  set -e
  for lang in fa ru zh; do
    uv run --no-sync expandorini evaluate \
      --eval-backend pyserini --dataset "neuclir22-$lang" \
      --run "outputs/clir/mateqe.$lang.txt" \
      --metrics 'nDCG@20,AP,R@1000,Judged@20'
  done
)
```

**Expected output:**

```text
eval_backend=pyserini
outputs/clir/mateqe.fa.txt: queries=46  AP=0.2947  Judged@20=0.3518  R@1000=0.7179  nDCG@20=0.4116
eval_backend=pyserini
outputs/clir/mateqe.ru.txt: queries=45  AP=0.2916  Judged@20=0.3706  R@1000=0.7695  nDCG@20=0.4220
eval_backend=pyserini
outputs/clir/mateqe.zh.txt: queries=49  AP=0.1569  Judged@20=0.3588  R@1000=0.5312  nDCG@20=0.2703
```

## Results

### Original English and Qwen-based recipes

| Recipe | Dataset | nDCG@20 | AP | R@1000 | Judged@20 |
| --- | --- | ---: | ---: | ---: | ---: |
| BM25, original English | neuclir22-fa | 0.0239 | 0.0063 | 0.0345 | 0.0473 |
| Translation only | neuclir22-fa | 0.3145 | 0.2157 | 0.6794 | 0.3320 |
| Translation + MuGI | neuclir22-fa | 0.2335 | 0.1577 | 0.6677 | 0.2658 |
| xADORE | neuclir22-fa | 0.4054 | 0.2897 | 0.7389 | 0.3474 |
| xThinkQE | neuclir22-fa | 0.3555 | 0.2540 | 0.7550 | 0.3478 |
| MATE-QE | neuclir22-fa | 0.4116 | 0.2947 | 0.7179 | 0.3518 |
| BM25, original English | neuclir22-ru | 0.0201 | 0.0052 | 0.0618 | 0.0544 |
| Translation only | neuclir22-ru | 0.3355 | 0.2324 | 0.7300 | 0.3697 |
| Translation + MuGI | neuclir22-ru | 0.2224 | 0.1508 | 0.5510 | 0.1917 |
| xADORE | neuclir22-ru | 0.4202 | 0.3010 | 0.7819 | 0.3404 |
| xThinkQE | neuclir22-ru | 0.4331 | 0.3213 | 0.7800 | 0.3728 |
| MATE-QE | neuclir22-ru | 0.4220 | 0.2916 | 0.7695 | 0.3706 |
| BM25, original English | neuclir22-zh | 0.0457 | 0.0238 | 0.1576 | 0.1019 |
| Translation only | neuclir22-zh | 0.1479 | 0.0733 | 0.3937 | 0.3461 |
| Translation + MuGI | neuclir22-zh | 0.1846 | 0.0959 | 0.4310 | 0.3509 |
| xADORE | neuclir22-zh | 0.2696 | 0.1637 | 0.5000 | 0.3636 |
| xThinkQE | neuclir22-zh | 0.2123 | 0.1203 | 0.4700 | 0.3737 |
| MATE-QE | neuclir22-zh | 0.2703 | 0.1569 | 0.5312 | 0.3588 |

### Published HT/MT BM25 recipes

| Recipe | Dataset | nDCG@20 | AP | R@1000 | Judged@20 |
| --- | --- | ---: | ---: | ---: | ---: |
| BM25, HT titles | neuclir22-fa-ht-title | 0.3595 | 0.2492 | 0.7324 | 0.3746 |
| BM25, MT titles | neuclir22-fa-mt-title | 0.3678 | 0.2638 | 0.7631 | 0.3789 |
| BM25, HT titles | neuclir22-ru-ht-title | 0.3668 | 0.2821 | 0.7125 | 0.3732 |
| BM25, MT titles | neuclir22-ru-mt-title | 0.3564 | 0.2639 | 0.7332 | 0.3838 |
| BM25, HT titles | neuclir22-zh-ht-title | 0.2478 | 0.1505 | 0.4759 | 0.3895 |
| BM25, MT titles | neuclir22-zh-mt-title | 0.1830 | 0.1009 | 0.3829 | 0.3750 |

[mugi]: https://arxiv.org/html/2401.06311
[thinkqe]: https://arxiv.org/html/2506.09260
[adore]: https://arxiv.org/html/2606.13905
[neuclir-fa]: https://github.com/castorini/anserini/blob/a0755a9e10aee8b835c1ffc3b0fe12359b37d12a/docs/reproduce/from-document-collection/neuclir22-fa-qt.md
[neuclir-ru]: https://github.com/castorini/anserini/blob/a0755a9e10aee8b835c1ffc3b0fe12359b37d12a/docs/reproduce/from-document-collection/neuclir22-ru-qt.md
[neuclir-zh]: https://github.com/castorini/anserini/blob/a0755a9e10aee8b835c1ffc3b0fe12359b37d12a/docs/reproduce/from-document-collection/neuclir22-zh-qt.md

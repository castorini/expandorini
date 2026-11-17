# Reproduce BM25 on DL19 and DL20

In this guide, we start by retrieving and evaluating the TREC Deep Learning 2019 and 2020 passage benchmarks. They share one MS MARCO v1 passage index.
No GPU or language model serving is required for this guide.

You will load the benchmark's queries and relevance judgments, retrieve 1,000 passages per query, and reproduce the published BM25 scores. 
Commands for the  other benchmarks are in the collapsed section below; the final table records  the results we reproduced for all 43 datasets.

## 1. Set up the environment

Start in the repository root with [uv][uv-install] and **Java 21** installed. See [Pyserini's installation guide][pyserini-install] for Java setup. Use **Python 3.12** for this guide; the lockfile selects Pyserini **2.4.0**.

Allow approximately **20 GB of free disk space** for this DL19/20 exercise, including dependencies, caches, and temporary index extraction. The shared index itself occupies 2.7 GB.

Wall times below are rounded estimates based on an average system we used; hardware and download speed affect timing. `First use` includes downloading and unpacking an index; `cached` means that an earlier command has already prepared it.

Install the locked dependencies:

```bash
uv sync --locked --python 3.12 --extra pyserini --extra eval --extra datasets
```

**Expected:** uv creates the project environment, builds Expandorini, and installs the dependencies without an error. Our run reported `Prepared 157 packages` and `Installed 157 packages`.

**Disk:** budget roughly 10 GB for dependencies and package caches within the 20 GB exercise allowance.
**Wall time:** about 1 minute measured; allow 1–5 minutes on first installation.

Check Java:

```bash
java -version
```

**Expected:** a version beginning with `21`. Our run used Temurin `21.0.13`.

**Disk:** no new data. 
**Wall time:** a few seconds.

Check the installed Pyserini version:

```bash
uv run --no-sync python -c 'from importlib.metadata import version; print(version("pyserini"))'
```

**Expected output:**

```text
2.4.0
```

**Disk:** no new data. 
**Wall time:** a few seconds.

Keep the retrieval caches and outputs in this checkout:

```bash
export PYSERINI_CACHE="$PWD/.cache/pyserini"
export IR_DATASETS_HOME="$PWD/.cache/ir_datasets"
mkdir -p "$PYSERINI_CACHE" "$IR_DATASETS_HOME" outputs/bm25 data
```

**Expected:** no printed output; the cache, run, and data directories exist. 
Keep these environment variables set when running the following commands.

**Disk:** negligible until data is downloaded. 
**Wall time:** a few seconds.

## 2. Retrieve and evaluate DL19

Retrieve the original queries with BM25, `k1=0.9`, `b=0.4`, and 1,000 hits. The benchmark loader fetches its queries and judgments automatically, and Pyserini downloads the prebuilt index on first use.

```bash
uv run --no-sync expandorini retrieve \
  --dataset dl19 --searcher pyserini --k1 0.9 --b 0.4 --k 1000 \
  --out outputs/bm25/dl19.txt
```

**Expected final output** after download/progress messages:

```text
run=outputs/bm25/dl19.txt queries=43 lines=43000
```

This means the run contains 43,000 TREC rows: 43 judged queries $\times$ 1,000 passages.

**Disk:** a 2.7 GB cached index, approximately 2 MB for the run, and small query/judgment files. Reserve about 6 GB for the index download and extraction in addition to the environment.
**Wall time:** about 1 minute; allow 1–5 minutes on first use.

Evaluate the saved run:

```bash
uv run --no-sync expandorini evaluate \
  --eval-backend pyserini \
  --dataset dl19 --run outputs/bm25/dl19.txt \
  --metrics 'nDCG@10,AP(rel=2),R(rel=2)@1000'
```

**Expected output:**

```text
eval_backend=pyserini
outputs/bm25/dl19.txt: queries=43  AP(rel=2)=0.3013  R(rel=2)@1000=0.7501  nDCG@10=0.5058
```

**Disk:** small temporary evaluation files; no new index.
**Wall time:** a few seconds.

Here are the [Pyserini original-passage BM25 reference values][msmarco-v1].

## 3. Reuse the index for DL20

DL20 loads its own queries and judgments while reusing the DL19 index:

```bash
uv run --no-sync expandorini retrieve \
  --dataset dl20 --searcher pyserini --k1 0.9 --b 0.4 --k 1000 \
  --out outputs/bm25/dl20.txt
```

**Expected final output:**

```text
run=outputs/bm25/dl20.txt queries=54 lines=54000
```

**Disk:** approximately 2.3 MB for the run and small query/judgment files.
**Wall time:** under 1 minute.

Evaluate it:

```bash
uv run --no-sync expandorini evaluate \
  --eval-backend pyserini \
  --dataset dl20 --run outputs/bm25/dl20.txt \
  --metrics 'nDCG@10,AP(rel=2),R(rel=2)@1000'
```

**Expected output:**

```text
eval_backend=pyserini
outputs/bm25/dl20.txt: queries=54  AP(rel=2)=0.2856  R(rel=2)@1000=0.7863  nDCG@10=0.4796
```

**Disk:** small temporary evaluation files.
**Wall time:** a few seconds.

You have now reproduced DL19 and DL20. Compare scores at four decimal places on the 0–1 scale. If a value differs, check the index, judgments, BM25  parameters, relevance threshold, and query set before changing anything.
Note that `--limit` runs a subset and does not reproduce these reference scores.

These recipes explicitly select Pyserini for evaluation. It is also the default  when installed. Selecting `--eval-backend ir_measures` routes to that backend.


## Optional: reproduce other benchmarks

<details>
<summary>Expand commands, expected outputs, disk budgets, and timings for the other 41 benchmarks</summary>

Run the setup above first and choose the benchmarks you need. Datasets that share a corpus reuse the same index.

Allow approximately **300 GB of free disk space** for the entire suite, including dependencies, caches, and temporary downloads. Running all commands sequentially takes a few hours.

### DL21, DL22, and DL23

DL21, DL22, and DL23 share one MS MARCO v2 passage index. The first run downloads the index, and the following runs reuse it:

```bash
for dataset in dl21 dl22 dl23; do
  uv run --no-sync expandorini retrieve \
    --dataset "$dataset" --searcher pyserini \
    --k1 0.9 --b 0.4 --k 1000 \
    --out "outputs/bm25/$dataset.txt"
done
```

**Expected final output for each run:**

```text
run=outputs/bm25/dl21.txt queries=53 lines=53000
run=outputs/bm25/dl22.txt queries=76 lines=76000
run=outputs/bm25/dl23.txt queries=82 lines=82000
```

**Disk:** one 50.7 GB cached index and approximately 14 MB of run files. Reserve about 100 GB for the index download and extraction in addition to the environment.
**Wall time:** about 25 minutes on first use; under 1 minute per dataset once the index is cached.

Evaluate the saved runs using `AP(rel=2)@100`:

```bash
for dataset in dl21 dl22 dl23; do
  uv run --no-sync expandorini evaluate \
    --eval-backend pyserini \
    --dataset "$dataset" --run "outputs/bm25/$dataset.txt" \
    --metrics 'nDCG@10,AP(rel=2)@100,R(rel=2)@1000'
done
```

**Expected:** each invocation prints `eval_backend=pyserini` and its score row:

```text
outputs/bm25/dl21.txt: queries=53  AP(rel=2)@100=0.1357  R(rel=2)@1000=0.6149  nDCG@10=0.4458
outputs/bm25/dl22.txt: queries=76  AP(rel=2)@100=0.0325  R(rel=2)@1000=0.3321  nDCG@10=0.2692
outputs/bm25/dl23.txt: queries=82  AP(rel=2)@100=0.0793  R(rel=2)@1000=0.4346  nDCG@10=0.2627
```

**Disk:** small temporary evaluation files; no new index.
**Wall time:** a few seconds per dataset, under 1 minute for all three.

Here are the [Pyserini MS MARCO v2 reference values][msmarco-v2].

### BEIR: flat BM25

Retrieve the queries using the registered flat BM25 indexes:

```bash
for subset in trec-covid scifact fiqa nfcorpus dbpedia-entity arguana trec-news; do
  uv run --no-sync expandorini retrieve \
    --dataset "beir-$subset" --searcher pyserini \
    --k1 0.9 --b 0.4 --k 1000 \
    --out "outputs/bm25/beir-$subset.txt"
done
```

**Expected final output** for `beir-trec-covid`:

```text
run=outputs/bm25/beir-trec-covid.txt queries=50 lines=50000
```

This creates seven TREC run files, with up to 1,000 hits per query.

**Disk:** 6.2 GB of cached indexes and approximately 217 MB of run files. Reserve about 15 GB for downloads, extraction, and dataset caches in addition to the environment.
**Wall time:** about 2 minutes for all seven datasets with the indexes cached; allow about 10 minutes on first use.

Evaluate the saved runs. ArguAna excludes each query's own document during evaluation:

```bash
for subset in trec-covid scifact fiqa nfcorpus dbpedia-entity arguana trec-news; do
  uv run --no-sync expandorini evaluate \
    --eval-backend pyserini \
    --dataset "beir-$subset" --run "outputs/bm25/beir-$subset.txt" \
    --metrics 'nDCG@10,R@100,R@1000'
done
```

**Expected output** for `beir-trec-covid`:

```text
eval_backend=pyserini
outputs/bm25/beir-trec-covid.txt: queries=50  R@100=0.1091  R@1000=0.3955  nDCG@10=0.5947
```

NFCorpus evaluates all 323 judged queries, including 15 queries with no retrieved hits.

**Disk:** small temporary evaluation files within the 15 GB allowance above.
**Wall time:** a few seconds per dataset; under 1 minute for all seven.

Here are the [Pyserini BEIR reference values][beir].

### BRIGHT: BM25

Retrieve the complete queries with BM25 and the default English analyzer:

```bash
for domain in biology earth-science economics psychology robotics stackoverflow \
  sustainable-living leetcode pony aops theoremqa-theorems theoremqa-questions; do
  uv run --no-sync expandorini retrieve \
    --dataset "bright-$domain" --searcher pyserini \
    --k1 0.9 --b 0.4 --k 1000 \
    --out "outputs/bm25/bright-$domain.txt"
done
```

**Expected final output** for `bright-biology`:

```text
run=outputs/bm25/bright-biology.txt queries=103 lines=103000
```

This creates twelve TREC run files. Biology contains 103,000 rows: 103 queries $\times$ 1,000 documents.

**Disk:** 1.22 GB of cached indexes and approximately 105 MB of run files. Reserve about 3 GB for downloads, extraction, and dataset caches in addition to the environment.
**Wall time:** under 1 minute per dataset; about 2 minutes for all twelve with the indexes cached. Allow about 5 minutes on first use.

Evaluate the saved runs. The benchmark applies the required document exclusions for AoPS, LeetCode, and TheoremQA-Questions during evaluation:

```bash
for domain in biology earth-science economics psychology robotics stackoverflow \
  sustainable-living leetcode pony aops theoremqa-theorems theoremqa-questions; do
  uv run --no-sync expandorini evaluate \
    --eval-backend pyserini \
    --dataset "bright-$domain" --run "outputs/bm25/bright-$domain.txt" \
    --metrics 'nDCG@10,R@100,R@1000'
done
```

**Expected output** for `bright-biology`:

```text
eval_backend=pyserini
outputs/bm25/bright-biology.txt: queries=103  R@100=0.4205  R@1000=0.7644  nDCG@10=0.1824
```

The final table lists the results for all twelve datasets.

**Disk:** dataset and exclusion files within the 3 GB allowance above.
**Wall time:** a few seconds per dataset; about 1 minute for all twelve.

Here are the [Pyserini BRIGHT reference values][bright] and [Anserini configuration][bright-anserini].

### TREC RAG: shared MS MARCO v2.1 segmented index

These three benchmarks share one MS MARCO v2.1 segmented index and use `k1=0.9` and `b=0.4`. First, download their topics and judgments:

```bash
EVAL_BASE=https://raw.githubusercontent.com/castorini/eval/5a26fd8d1a9e8408ae9a2606e95852312f1e0062

for name in rag24.raggy-dev rag24.test; do
  curl -fL "$EVAL_BASE/topics/topics.$name.txt" -o "data/topics.$name.txt"
done
for name in rag24.raggy-dev rag24.test-umbrela-all rag25.test; do
  curl -fL "$EVAL_BASE/qrels/qrels.$name.txt" -o "data/qrels.$name.txt"
done
curl -fL "$EVAL_BASE/topics/topics.rag25.test.jsonl" -o data/topics.rag25.test.jsonl
```

**Expected:** download progress and six files in `data/`: two topic TSVs, three qrels files, and `topics.rag25.test.jsonl`.

**Disk:** approximately 13.4 MB for the topics and judgments.
**Wall time:** a few seconds; allow under 1 minute for the downloads.

Convert the RAG25 titles to a query TSV:

```bash
uv run --no-sync python - <<'PY'
import json
from pathlib import Path

with Path("data/topics.rag25.test.jsonl").open(encoding="utf-8") as source, Path("data/topics.rag25.test.txt").open("w", encoding="utf-8") as out:
    for line in source:
        row = json.loads(line)
        text = row["title"].replace("\t", " ").replace("\n", " ")
        out.write(f"{row['id']}\t{text}\n")
PY
```

**Expected:** create `data/topics.rag25.test.txt` with 105 query-ID/title pairs.

**Disk:** approximately 32 KB.
**Wall time:** a few seconds.

#### RAGgy dev: evaluate document IDs

Retrieve 10,000 segments per query and keep the highest-scoring segment for each document. The evaluation below uses cutoffs up to 1,000 documents:

```bash
uv run --no-sync expandorini retrieve \
  --dataset rag24-raggy-dev --searcher pyserini --k1 0.9 --b 0.4 --k 10000 \
  --out outputs/bm25/rag24-raggy-dev.txt
```

**Expected final output:**

```text
run=outputs/bm25/rag24-raggy-dev.txt queries=120 lines=404315
```

The saved run contains document IDs without segment suffixes. It can contain more than 1,000 documents per query; evaluation applies the requested cutoffs.

**Disk:** one 89.1 GB cached index and approximately 27 MB for the run. Reserve about 160 GB for the index download and extraction in addition to the environment.
**Wall time:** about 40 minutes on first use; under 1 minute with the index cached.

Evaluate the document-level judgments:

```bash
uv run --no-sync expandorini evaluate \
  --eval-backend pyserini \
  --dataset rag24-raggy-dev --run outputs/bm25/rag24-raggy-dev.txt \
  --metrics 'nDCG@10,AP@100,RR@100,R@100,R@1000'
```

**Expected output:**

```text
eval_backend=pyserini
outputs/bm25/rag24-raggy-dev.txt: queries=120  AP@100=0.1561  R@100=0.2807  R@1000=0.5745  RR@100=0.7465  nDCG@10=0.4227
```

**Disk:** small temporary evaluation files; no new index.
**Wall time:** a few seconds.

Here are the [Pyserini RAGgy reference values][raggy].

#### RAG24 test: retain segment IDs

RAG24 loads its own queries and judgments while reusing the RAG index. Its judgments refer to segments, so the run keeps IDs such as `msmarco_v2.1_doc_...#...`:

```bash
uv run --no-sync expandorini retrieve \
  --dataset rag24-test --searcher pyserini --k1 0.9 --b 0.4 --k 1000 \
  --out outputs/bm25/rag24-test.txt
```

**Expected final output:**

```text
run=outputs/bm25/rag24-test.txt queries=301 lines=301000
```

**Disk:** approximately 25 MB for the run; reuse the 89.1 GB index.
**Wall time:** under 1 minute with the index cached; about 40 minutes on first use.

Evaluate against the UMBRELA-all judgments:

```bash
uv run --no-sync expandorini evaluate \
  --eval-backend pyserini \
  --dataset rag24-test --run outputs/bm25/rag24-test.txt \
  --metrics 'nDCG@20,nDCG@100,R@100'
```

**Expected output:**

```text
eval_backend=pyserini
outputs/bm25/rag24-test.txt: queries=301  R@100=0.1395  nDCG@100=0.2563  nDCG@20=0.3198
```

**Disk:** small temporary evaluation files.
**Wall time:** a few seconds.

Here are the [Anserini RAG24 reference values][rag24].

#### RAG25 test: retain segment IDs

RAG25 loads its own queries and judgments while reusing the same index. Its run also keeps segment IDs:

```bash
uv run --no-sync expandorini retrieve \
  --dataset rag25-test --searcher pyserini --k1 0.9 --b 0.4 --k 1000 \
  --out outputs/bm25/rag25-test.txt
```

**Expected final output:**

```text
run=outputs/bm25/rag25-test.txt queries=105 lines=105000
```

**Disk:** approximately 8 MB for the run; reuse the 89.1 GB index.
**Wall time:** under 1 minute with the index cached; about 40 minutes on first use.

Evaluate against the NIST judgments:

```bash
uv run --no-sync expandorini evaluate \
  --eval-backend pyserini \
  --dataset rag25-test --run outputs/bm25/rag25-test.txt \
  --metrics 'nDCG@30,nDCG@100,R@100'
```

**Expected output:**

```text
eval_backend=pyserini
outputs/bm25/rag25-test.txt: queries=22  R@100=0.1107  nDCG@100=0.2900  nDCG@30=0.3468
```

This evaluates the 22 judged queries from the 105 queries retrieved above.

**Disk:** small temporary evaluation files.
**Wall time:** a few seconds.

Here are the [Anserini RAG25 reference values][rag25].

### NeuCLIR 2022: translated title queries

These benchmarks use the supplied human-translated (HT) or machine-translated (MT) titles to search Persian, Russian, and Chinese documents. No translation model serving is required.

Load the data and build each language's index:

```bash
for lang in fa ru zh; do
  for variant in ht mt; do
    uv run --no-sync expandorini datasets prepare-neuclir \
      "neuclir22-$lang-$variant-title" --threads 8
  done
done
```

**Expected:** download/indexing progress and a `ready` message for each benchmark. HT builds the language index on first use, and MT reuses it.

| Language | Index size | First use |
| --- | ---: | ---: |
| Persian (`fa`) | 8.7 GB | about 10 minutes |
| Russian (`ru`) | 16.7 GB | about 20 minutes |
| Chinese (`zh`) | 18.0 GB | about 30 minutes |

**Disk:** approximately 43.5 GB of indexes and 10.1 GB of compressed collections across the three languages. Reserve about 100 GB for data preparation and indexing in addition to the environment.
**Wall time:** about 1 hour on first use; a few seconds per benchmark with the indexes cached.

Retrieve the translated queries:

```bash
for lang in fa ru zh; do
  for variant in ht mt; do
    dataset="neuclir22-$lang-$variant-title"
    uv run --no-sync expandorini retrieve \
      --dataset "$dataset" --searcher pyserini --language "$lang" \
      --k1 0.9 --b 0.4 --k 1000 --out "outputs/bm25/$dataset.txt"
  done
done
```

**Expected:** six TREC run files and a `run=...` summary for each. Each benchmark searches 114 translated titles and returns up to 1,000 hits per query.

**Disk:** approximately 47 MB for all six runs; reuse the language indexes.
**Wall time:** under 1 minute per dataset; about 1 minute for all six.

Evaluate:

```bash
for lang in fa ru zh; do
  for variant in ht mt; do
    dataset="neuclir22-$lang-$variant-title"
    uv run --no-sync expandorini evaluate \
      --eval-backend pyserini \
      --dataset "$dataset" --run "outputs/bm25/$dataset.txt" \
      --metrics 'nDCG@20,AP,R@1000,Judged@20'
  done
done
```

**Expected output** for `neuclir22-fa-ht-title`:

```text
eval_backend=pyserini
outputs/bm25/neuclir22-fa-ht-title.txt: queries=46  AP=0.2492  Judged@20=0.3746  R@1000=0.7324  nDCG@20=0.3595
```

Evaluation uses 46 judged Persian queries, 45 Russian, and 49 Chinese. Keep `--eval-backend pyserini` for these results; `Judged@20` uses a different aggregation under `ir_measures`.

**Disk:** small temporary evaluation files; no new indexes.
**Wall time:** a few seconds per run, under 1 minute for the loop.

Here are the Anserini reference values for [Persian][neuclir-fa], [Russian][neuclir-ru], and [Chinese][neuclir-zh].

### DL-HARD

DL-HARD loads its own queries and judgments while reusing the DL19/20 index:

```bash
uv run --no-sync expandorini retrieve \
  --dataset dl-hard --searcher pyserini --k1 0.9 --b 0.4 --k 1000 \
  --out outputs/bm25/dl-hard.txt
```

**Expected final output:**

```text
run=outputs/bm25/dl-hard.txt queries=50 lines=50000
```

**Disk:** approximately 2.2 MB for the run and small query/judgment files.
**Wall time:** under 1 minute with the index cached; allow 1–5 minutes on first use.

Evaluate:

```bash
uv run --no-sync expandorini evaluate \
  --eval-backend pyserini \
  --dataset dl-hard --run outputs/bm25/dl-hard.txt \
  --metrics 'nDCG@10,AP(rel=2),R(rel=2)@1000'
```

**Expected output:**

```text
eval_backend=pyserini
outputs/bm25/dl-hard.txt: queries=50  AP(rel=2)=0.1595  R(rel=2)@1000=0.6806  nDCG@10=0.2850
```

**Disk:** small temporary evaluation files.
**Wall time:** a few seconds.

Here is the [DL-HARD benchmark and baseline documentation](https://github.com/grill-lab/DL-Hard#baselines).

### NeuCLIR 2022–2024: original English queries

These nine benchmarks use the original English titles to search Persian, Russian, and Chinese documents. No translation is performed.

Prepare each year's queries and judgments:

```bash
for year in 22 23 24; do
  for lang in fa ru zh; do
    uv run --no-sync expandorini datasets prepare-neuclir \
      "neuclir$year-$lang" --threads 8
  done
done
```

**Expected:** a `ready` message for each benchmark. The command loads each year's queries and judgments and reuses the language indexes prepared above.

**Disk:** additional query/judgment files; reuse the language indexes. If starting here, reserve the 100 GB preparation budget above.
**Wall time:** under 1 minute with the indexes cached; about 1 hour on first use.

Retrieve:

```bash
for year in 22 23 24; do
  for lang in fa ru zh; do
    dataset="neuclir$year-$lang"
    uv run --no-sync expandorini retrieve \
      --dataset "$dataset" --searcher pyserini \
      --k1 0.9 --b 0.4 --k 1000 --out "outputs/bm25/$dataset.txt"
  done
done
```

**Expected:** nine TREC run files and `run=...` summaries. Each language has 114 queries for 2022, 76 for 2023, and 93 for 2024, with up to 1,000 hits per query.

**Disk:** approximately 50 MB of run files; reuse the language indexes.
**Wall time:** under 1 minute per dataset; about 2 minutes for all nine.

Evaluate:

```bash
for year in 22 23 24; do
  for lang in fa ru zh; do
    dataset="neuclir$year-$lang"
    uv run --no-sync expandorini evaluate \
      --eval-backend pyserini \
      --dataset "$dataset" --run "outputs/bm25/$dataset.txt" \
      --metrics 'nDCG@20,AP,R@1000,Judged@20'
  done
done
```

**Expected output** for `neuclir22-fa`:

```text
eval_backend=pyserini
outputs/bm25/neuclir22-fa.txt: queries=46  AP=0.0063  Judged@20=0.0473  R@1000=0.0345  nDCG@20=0.0239
```

Evaluation uses the judged queries: `46/45/49` for Persian/Russian/Chinese in 2022, `60/62/62` in 2023, and `68/65/56` in 2024. Queries with no retrieved hits contribute zero.

**Disk:** small temporary evaluation files; no new indexes.
**Wall time:** a few seconds per dataset, under 1 minute for all nine.

</details>

## Reproduced results

All 43 benchmarks were run using the commands above and `pipeline --method direct`.
The table records our results on the 0–1 scale, rounded to four decimal places. Reference pages are linked in each section.

| Dataset | Primary metric | Reproduced | Other reproduced metrics |
| --- | --- | ---: | --- |
| `dl19` | `nDCG@10` | 0.5058 | `AP(rel=2)` = 0.3013<br>`R(rel=2)@1000` = 0.7501 |
| `dl20` | `nDCG@10` | 0.4796 | `AP(rel=2)` = 0.2856<br>`R(rel=2)@1000` = 0.7863 |
| `dl21` | `nDCG@10` | 0.4458 | `AP(rel=2)@100` = 0.1357<br>`R(rel=2)@1000` = 0.6149 |
| `dl22` | `nDCG@10` | 0.2692 | `AP(rel=2)@100` = 0.0325<br>`R(rel=2)@1000` = 0.3321 |
| `dl23` | `nDCG@10` | 0.2627 | `AP(rel=2)@100` = 0.0793<br>`R(rel=2)@1000` = 0.4346 |
| `beir-trec-covid` | `nDCG@10` | 0.5947 | `R@100` = 0.1091<br>`R@1000` = 0.3955 |
| `beir-scifact` | `nDCG@10` | 0.6789 | `R@100` = 0.9253<br>`R@1000` = 0.9767 |
| `beir-fiqa` | `nDCG@10` | 0.2361 | `R@100` = 0.5395<br>`R@1000` = 0.7393 |
| `beir-nfcorpus` | `nDCG@10` | 0.3218 | `R@100` = 0.2457<br>`R@1000` = 0.3704 |
| `beir-dbpedia-entity` | `nDCG@10` | 0.3180 | `R@100` = 0.4682<br>`R@1000` = 0.6760 |
| `beir-arguana` | `nDCG@10` | 0.3970 | `R@100` = 0.9324<br>`R@1000` = 0.9872 |
| `beir-trec-news` | `nDCG@10` | 0.3952 | `R@100` = 0.4469<br>`R@1000` = 0.7051 |
| `bright-biology` | `nDCG@10` | 0.1824 | `R@100` = 0.4205<br>`R@1000` = 0.7644 |
| `bright-earth-science` | `nDCG@10` | 0.2791 | `R@100` = 0.5955<br>`R@1000` = 0.8101 |
| `bright-economics` | `nDCG@10` | 0.1645 | `R@100` = 0.4077<br>`R@1000` = 0.6833 |
| `bright-psychology` | `nDCG@10` | 0.1342 | `R@100` = 0.3769<br>`R@1000` = 0.6212 |
| `bright-robotics` | `nDCG@10` | 0.1091 | `R@100` = 0.3711<br>`R@1000` = 0.6582 |
| `bright-stackoverflow` | `nDCG@10` | 0.1626 | `R@100` = 0.4093<br>`R@1000` = 0.6735 |
| `bright-sustainable-living` | `nDCG@10` | 0.1613 | `R@100` = 0.4200<br>`R@1000` = 0.7424 |
| `bright-leetcode` | `nDCG@10` | 0.2471 | `R@100` = 0.5076<br>`R@1000` = 0.8001 |
| `bright-pony` | `nDCG@10` | 0.0434 | `R@100` = 0.1722<br>`R@1000` = 0.8007 |
| `bright-aops` | `nDCG@10` | 0.0645 | `R@100` = 0.1965<br>`R@1000` = 0.3630 |
| `bright-theoremqa-theorems` | `nDCG@10` | 0.0214 | `R@100` = 0.1338<br>`R@1000` = 0.3846 |
| `bright-theoremqa-questions` | `nDCG@10` | 0.0733 | `R@100` = 0.1587<br>`R@1000` = 0.3007 |
| `rag24-raggy-dev` | `nDCG@10` | 0.4227 | `AP@100` = 0.1561<br>`RR@100` = 0.7465<br>`R@100` = 0.2807<br>`R@1000` = 0.5745 |
| `rag24-test` | `nDCG@20` | 0.3198 | `nDCG@100` = 0.2563<br>`R@100` = 0.1395 |
| `rag25-test` | `nDCG@30` | 0.3468 | `nDCG@100` = 0.2900<br>`R@100` = 0.1107 |
| `neuclir22-fa-ht-title` | `nDCG@20` | 0.3595 | `AP` = 0.2492<br>`R@1000` = 0.7324<br>`Judged@20` = 0.3746 |
| `neuclir22-fa-mt-title` | `nDCG@20` | 0.3678 | `AP` = 0.2638<br>`R@1000` = 0.7631<br>`Judged@20` = 0.3789 |
| `neuclir22-ru-ht-title` | `nDCG@20` | 0.3668 | `AP` = 0.2821<br>`R@1000` = 0.7125<br>`Judged@20` = 0.3732 |
| `neuclir22-ru-mt-title` | `nDCG@20` | 0.3564 | `AP` = 0.2639<br>`R@1000` = 0.7332<br>`Judged@20` = 0.3838 |
| `neuclir22-zh-ht-title` | `nDCG@20` | 0.2478 | `AP` = 0.1505<br>`R@1000` = 0.4759<br>`Judged@20` = 0.3895 |
| `neuclir22-zh-mt-title` | `nDCG@20` | 0.1830 | `AP` = 0.1009<br>`R@1000` = 0.3829<br>`Judged@20` = 0.3750 |
| `dl-hard` | `nDCG@10` | 0.2850 | `AP(rel=2)` = 0.1595<br>`R(rel=2)@1000` = 0.6806 |
| `neuclir22-fa` | `nDCG@20` | 0.0239 | `AP` = 0.0063<br>`R@1000` = 0.0345<br>`Judged@20` = 0.0473 |
| `neuclir22-ru` | `nDCG@20` | 0.0201 | `AP` = 0.0052<br>`R@1000` = 0.0618<br>`Judged@20` = 0.0544 |
| `neuclir22-zh` | `nDCG@20` | 0.0457 | `AP` = 0.0238<br>`R@1000` = 0.1576<br>`Judged@20` = 0.1019 |
| `neuclir23-fa` | `nDCG@20` | 0.0450 | `AP` = 0.0263<br>`R@1000` = 0.0909<br>`Judged@20` = 0.1785 |
| `neuclir23-ru` | `nDCG@20` | 0.0699 | `AP` = 0.0497<br>`R@1000` = 0.1554<br>`Judged@20` = 0.1944 |
| `neuclir23-zh` | `nDCG@20` | 0.1398 | `AP` = 0.0877<br>`R@1000` = 0.3307<br>`Judged@20` = 0.2932 |
| `neuclir24-fa` | `nDCG@20` | 0.0355 | `AP` = 0.0162<br>`R@1000` = 0.0944<br>`Judged@20` = 0.1660 |
| `neuclir24-ru` | `nDCG@20` | 0.0703 | `AP` = 0.0474<br>`R@1000` = 0.1892<br>`Judged@20` = 0.1972 |
| `neuclir24-zh` | `nDCG@20` | 0.1463 | `AP` = 0.0928<br>`R@1000` = 0.4164<br>`Judged@20` = 0.2600 |

[uv-install]: https://docs.astral.sh/uv/getting-started/installation/
[pyserini-install]: https://github.com/castorini/pyserini/blob/pyserini-2.4.0/docs/installation.md
[pyserini-guide]: https://github.com/castorini/pyserini/blob/pyserini-2.4.0/docs/experiments-msmarco-passage.md
[msmarco-v1]: https://github.com/castorini/pyserini/blob/pyserini-2.4.0/pyserini/2cr/msmarco-v1-passage.yaml
[msmarco-v2]: https://github.com/castorini/pyserini/blob/pyserini-2.4.0/pyserini/2cr/msmarco-v2-passage.yaml
[beir]: https://github.com/castorini/pyserini/blob/pyserini-2.4.0/pyserini/2cr/beir.yaml
[bright]: https://github.com/castorini/pyserini/blob/c846a610e224ff12155519be214bc12a5a794e24/pyserini/2cr/bright.yaml
[raggy]: https://github.com/castorini/pyserini/blob/pyserini-2.4.0/docs/experiments-msmarco-v2.1.md
[rag24]: https://github.com/castorini/anserini/blob/a0755a9e10aee8b835c1ffc3b0fe12359b37d12a/docs/reproduce/from-document-collection/rag24-doc-segmented-test-umbrela.md
[rag25]: https://github.com/castorini/anserini/blob/a0755a9e10aee8b835c1ffc3b0fe12359b37d12a/docs/reproduce/from-document-collection/rag25-doc-segmented-test-nist.md
[neuclir-fa]: https://github.com/castorini/anserini/blob/a0755a9e10aee8b835c1ffc3b0fe12359b37d12a/docs/reproduce/from-document-collection/neuclir22-fa-qt.md
[neuclir-ru]: https://github.com/castorini/anserini/blob/a0755a9e10aee8b835c1ffc3b0fe12359b37d12a/docs/reproduce/from-document-collection/neuclir22-ru-qt.md
[neuclir-zh]: https://github.com/castorini/anserini/blob/a0755a9e10aee8b835c1ffc3b0fe12359b37d12a/docs/reproduce/from-document-collection/neuclir22-zh-qt.md
[bright-anserini]: https://github.com/castorini/anserini/blob/a0755a9e10aee8b835c1ffc3b0fe12359b37d12a/src/main/resources/reproduce/from-prebuilt-indexes/configs/bright.yaml

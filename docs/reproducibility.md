# Reproducibility status

This document separates executable toolkit functionality from evidence needed to
regenerate the SIGIR-AP 2026 experiments. It was prepared on November 3, 2026,
against upstream commit `6620d4e90a14d226ab149eda8356951a1ae8ddbd` and the proposed
release-readiness fixes.

The paper comparison uses the latest manuscript located for the audit,
`SIGIR_AP_Pouya_Expandorini(8).pdf`, uploaded October 26, 2026. That establishes
the reviewed version, not the identity of the final submitted camera-ready.
Its abstract promises experiment-reproduction commands, its introduction
promises accompanying artifacts, and Section 3 describes recorded tokens/costs.
Do not substitute stronger release promises from earlier drafts.

## What is present

| Capability | Current evidence | Limit |
| --- | --- | --- |
| Python distribution and CLI | Locked installation, wheel/sdist builds, installed-wheel tests on Python 3.11 and 3.12 | Optional stacks need their own execution checks |
| All 13 paper methods | Runner, packaged config, and prompt files; offline injected-provider contract smoke | This does not establish historical implementation fidelity or scores |
| Baseline | `direct` preserves query text; `retrieve` supports Lucene BM25 and RM3 | A working `direct` expansion alone is not a retrieval baseline |
| Query2doc via OpenAI-compatible HTTP | Actual CLI/SDK exercised against a loopback fixture | No live LLM call was made |
| Evaluation | Real `ir_measures` regression tests and synthetic qrels/run example | Dataset downloads and paper outputs still need verification |
| Cost tooling | Usage fields, aggregate report, model-size FLOPs estimator | Pricing provenance and historical ledgers are incomplete |

## Paper method mapping

The paper records deliberate adaptations from the original publications.
Implementation presence should not be described as exact reproduction of each
original method.

| Paper name | CLI name | Relevant packaged behavior |
| --- | --- | --- |
| Q2E | `q2e` | Keyword prompt; no Terrier weighting |
| CoT | `cot` | Keeps the generated answer/text |
| Query2doc | `query2doc` | Zero-shot prompt, one pseudo-document, query repeated five times |
| HyDE | `hyde` | One pseudo-document with sparse query composition; not the original dense/eight-sample setting |
| AMD | `qa_expand` | Reconstructed question/answer/feedback prompts; sparse variant |
| GenQR | `genqr` | Five completions; no Terrier weighting |
| GenQREnsemble | `genqr_ensemble` | Ten prompt variants, one completion per variant |
| MuGI | `mugi` | Five pseudo-documents and adaptive query repetition |
| LameR | `lamer` | Ten contexts capped at 1,200 characters each; five generated passages |
| CSQE | `csqe` | Ten contexts, 128 whitespace words per context; knowledge/evidence stages |
| ReFormeR | `reformer` | Two-call implementation, packaged pattern bank, no trained selector |
| ThinkQE | `thinkqe` | Up to three rounds; selects up to five new passages from ten retrieved hits |
| ADORE | `adore` | Up to five rounds with generation, judgments, cumulative feedback, and stopping rules |

`direct` is the unexpanded baseline. RM3 is enabled with a local retrieval option,
for example `retrieve --searcher pyserini --rm3`; it is not a registered expansion
method. `mateqe`, `xadore`, and `thinkxqe` are additional methods outside this
paper's thirteen-method comparison.

### Settings requiring reconciliation with historical runs

- Table 1 says MuGI repeats a query six times. The implementation uses
  `adaptive_times=6` as a divisor in a generated-text/query length ratio, so it
  does not always repeat exactly six times. Recover the actual run settings
  before changing the code or paper description.
- The framework text refers to ten context passages. ThinkQE retrieves ten but
  selects up to five unseen passages per round. Record both counts explicitly.
- Default pi reasoning is `minimal`; the principal paper API setting is `low`.
  A default command is not necessarily the paper configuration.
- The OpenAI-compatible client does not forward a thinking/reasoning option.
  Recover the vLLM server/model/template configuration used to disable thinking.
- The paper describes 7,150 configurations evaluated three times and analyzes
  variation on a 468-configuration Qwen/DL subset. The subset need not contradict
  the broader claim, but neither coverage claim can be checked without a manifest.

## Experimental artifacts still missing

The original 125-file snapshot contains no paper run bundle or links to one.
To support the complete paper reproduction claim, release or point to versioned
artifacts with checksums and clear access conditions:

1. **Experiment manifest.** Method, dataset/split, query IDs, model/checkpoint or
   API model ID, revision/date, reasoning/decoding settings, seed/repetition ID,
   success/failure status, and exact code/config/prompt versions for every run.
2. **Retrieval environment.** Index name/version/checksum or exact build recipe;
   corpus source and terms; Pyserini/Anserini/Java versions; analyzer, BM25 values,
   RM3 settings, segment collapsing, context selection, and depth 1,000.
3. **Outputs.** Generated queries/pseudo-documents, TREC runs, per-query metrics,
   and aggregate results, including baseline reference values and their sources.
4. **Evaluation inputs.** Topic and qrels identifiers/checksums, query subsets,
   graded versus binary relevance conventions, and exclusion metadata.
5. **Cost records.** Input/output/cache tokens, generation and judgment calls,
   model attribution, provider/version/date, pricing basis, and a reconciled
   spending ledger where a dollar value is described as metered spending.
6. **Regeneration scripts.** Commands that reproduce each main table/figure and
   its aggregation/significance procedure from released outputs, without
   requiring a new expensive LLM sweep.
7. **A small benchmark reproduction.** One fully specified baseline and one
   expansion run with stored outputs and expected metrics. The toy corpus is an
   onboarding check, not a substitute for this scientific artifact.

These can live in an external artifact archive rather than Git. Include stable
links, a manifest, checksums, and retrieval instructions in this repository.
Do not silently generate replacement data and label it as the historical results.

## Resources and dependencies

The registry has 42 entries, exceeding the 25 paper collections. Its non-paper
extensions must not be mistaken for available benchmark artifacts.

| Resource | What a new user needs |
| --- | --- |
| Local Lucene search | Java 21, the `pyserini` extra, and an existing index or a build recipe; raw documents stored for context methods |
| Benchmark topics/qrels | `datasets` and/or `pyserini` integration, network access, matching resource versions, and any dataset-specific permissions |
| BRIGHT exclusion metadata | Hugging Face `datasets` and accessible `xlangai/BRIGHT` metadata for the registered exclusion subsets |
| RAGgy development data | Registry download sources or Pyserini resources; `datasets fetch rag24-raggy-dev` can fetch configured local sources |
| Hosted Castorini retrieval | Service access, any required token, and a verified final HTTPS `CASTORINI_BASE_URL`; local Pyserini is the paper backend |
| NeuCLIR extensions | Fifteen entries reference `${PYSERINI_CACHE}/indexes/neuclir22-{fa,ru,zh}-rebuilt`; these indexes/build recipes are absent |
| Manual extension files | RAG24 test nuggets; RAG25 topics/qrels/nuggets; NeuCLIR24 topics/qrels have paths without automatic download sources |
| Pi | A separately installed/authenticated CLI and a provider/model accessible to the caller; preserve its version |
| OpenAI-compatible API | `openai` extra, model ID, provider credentials, and optionally `OPENAI_BASE_URL`; no local model server is launched by Expandorini |

The 49 configured Pyserini topic/qrels names were compared against the current
official metadata during the audit; identifier existence does not establish
successful resource download or index compatibility. The registry's metrics
parse in `ir_measures`. Offline evaluation fixes apply ArguAna self exclusions
and BRIGHT exclusions before metric cutoffs. TREC DL registry metrics use
graded nDCG and relevance threshold 2 for binary metrics.

`datasets fetch` only fetches sources with a configured URL. Inspect its output:
a missing local source without a URL still requires manual provisioning.
Remote dataset files and models may change; capture their versions/checksums.

## Accounting and provenance limits

- The pi parser now counts authoritative assistant `message_end` events once,
  instead of summing repeated streaming/turn events. It recognizes native
  `totalTokens` and cache-read/cache-write token fields. This corrects new runs;
  historical raw event logs are needed to determine whether old results were
  affected.
- Pi's `cost.total` can be a catalog estimate. Expandorini does not preserve
  pi's provider-billing provenance flag. Reconcile billing before describing it
  as metered spending.
- OpenAI-compatible responses provide tokens but no configured dollar-price
  calculation. Their `cost_usd=0.0` is not proof of zero spending.
- Pi ignores seed and token-limit arguments. Its optional cache is off by
  default; keep it off for independent sampling. Cached responses replay their
  original usage/cost, and the cached flag is not saved in expansion JSONL.
- Run rows include a generator model, but usage from auxiliary judge/translator
  models is pooled. The FLOPs calculation must not attribute all tokens to one
  model when auxiliary models differ.
- `n_llm_calls` counts recorded completions, not necessarily HTTP requests or
  provider-billed attempts. Failed/retried requests may not appear in successful
  completion usage. Expansion elapsed time is not a measured end-to-end
  retrieval/evaluation latency benchmark.
- FLOPs use `2 * active_parameters * (input_tokens + output_tokens)` and exclude
  retrieval. The model-size registry is not a hardware measurement, latency
  measurement, or complete serving-cost estimate.
- The result JSONL does not automatically preserve the entire resolved config,
  source commit, prompt hashes, dependency versions, and index checksum. Save
  these alongside each experiment; keep credentials out of manifests.
- `compare` corrects across the supplied metrics for one method pair. The
  paper's Holm correction across 13 methods needs a separate experiment-level
  script; the default CLI invocation is not the paper's complete analysis.

For a new experiment based on the documented toy configuration, useful companion
records include:

```bash
mkdir -p outputs/toy/provenance
git rev-parse HEAD > outputs/toy/provenance/commit.txt
cp examples/toy/query2doc.yaml outputs/toy/provenance/query2doc.yaml
uv pip freeze > outputs/toy/provenance/python-packages.txt
uv run --no-sync expandorini prompts hash > outputs/toy/provenance/prompts.json
```

Also record the selected model, provider/server configuration, index identity,
data hashes, and expected metrics. These commands preserve an illustrative
configuration; they do not recover historical paper experiments.

## Release interpretation

A public implementation preview can be explicitly scoped to code, prompts, and
tested toy workflows. Calling it a complete paper reproducibility package
requires the missing evidence above. A website, logo, badges, or a future
composable-pipeline API do not resolve those requirements.

The maintainers still need to choose a software license and check any reused
code/prompt/pattern attribution. The paper's publication license should not be
assumed to license this software repository.

## Upstream references

- [Pyserini installation](https://github.com/castorini/pyserini/blob/master/README.md)
- [Pyserini custom indexing](https://github.com/castorini/pyserini/blob/master/docs/usage-index.md)
- [Pi event protocol](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/json.md)
- [Pi usage and cost schema](https://github.com/earendil-works/pi/blob/main/packages/ai/src/types.ts)
- [GitHub repository licensing](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository)

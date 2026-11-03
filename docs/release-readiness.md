# Release-readiness audit — November 3, 2026

## Recommendation

**Do not describe the current checkout as a complete paper reproducibility
release.** The core package is installable, all thirteen paper methods are
present, and the proposed changes repair concrete workflow/accounting defects.
Historical experiment outputs, cost evidence, and table/figure regeneration
commands are still missing.

A clearly labelled public implementation preview is a narrower option after
maintainer review of these fixes and an explicit publication decision. For a
reusable open-source release, resolve the software license; for a validated
end-to-end release, complete the live retrieval and model gates below. A website
is optional and should not delay the essential work.

## Audit basis

- Repository: `castorini/expandorini`.
- Inspected upstream main: `6620d4e90a14d226ab149eda8356951a1ae8ddbd`
  (November 2, 2026, README update).
- Upstream snapshot: 125 files. File contents were fetched at the fixed commit
  and checked against Git blob hashes.
- Upstream state observed before the proposed changes: private, one `main`
  branch, no issues/pull requests, no releases, and no Actions runs.
- Latest paper located: `SIGIR_AP_Pouya_Expandorini(8).pdf`, uploaded October 26,
  2026. This is not independently confirmed as the submitted camera-ready.
- Environment: Python 3.12.14, additional isolated Python 3.11.17, uv 0.13.4,
  Java 17.0.20. Optional test integrations: OpenAI 3.42.0 and ir-measures 0.4.3.
- No live LLM/provider request, hosted retrieval call, model download, or full
  benchmark sweep was made. Toy/injected responses are explicitly synthetic.

## Executed checks

| Check | Result | What it establishes |
| --- | --- | --- |
| Original `uv sync --locked` | Passed | Core/development install from the unchanged 167-package resolution |
| Original packaging suite | 10 passed | Installed metadata, entry points, imports, packaged YAML/prompts, direct API/CLI |
| Original wheel and sdist build | Passed | Valid distributions; wheel contained 39 YAML resources |
| Original wheel outside checkout on Python 3.12 | 10 passed | Core wheel works without source checkout or optional backends |
| Original wheel outside checkout on Python 3.11 | 10 passed | Same core checks on the declared minimum Python version |
| Locked `openai` and `eval` extras | Passed | Small optional integrations install |
| Integrated modified test suite | 29 passed | Packaging plus 19 focused workflow/accounting/transport regressions |
| Modified wheel and sdist build | Passed | All 39 YAML resources plus documentation, toy fixtures, and tests in the sdist |
| Modified core wheel outside checkout | 10 passed on Python 3.12; 10 passed on Python 3.11 | Final code remains installable without optional backends |
| README toy direct command | Passed for two queries, zero fallbacks | Credential-free CLI baseline expansion |
| README hand-authored run evaluation | nDCG@10=1.0000, R@100=1.0000 over two queries | Real evaluation engine and fixture file formats |
| Query2doc over loopback HTTP | Passed | Actual SDK/CLI request, config, output composition, and usage fields |
| All 13 methods with injected LLM/searcher | Passed | Nonempty results and internally consistent round/run usage; not method fidelity |
| Registered metrics | All 42 dataset metric lists parse | Syntax only |
| Configured Pyserini topics/qrels names | All 49 found in upstream metadata | Identifier existence only; no downloads |
| `uv lock --check` after packaging change | Passed | No dependency/lock drift |
| CI YAML and shell syntax | Passed | Static workflow validity; remote CI not yet established by this local audit |

The integrated suite emits upstream `ir_measures` AST deprecation warnings on
Python 3.12. They do not fail the tested versions. Python 3.13+ and the full
optional dependency matrix were not validated.

## Defects repaired in the proposed changes

| Finding at the inspected commit | Consequence | Repair and regression |
| --- | --- | --- |
| `evaluate` reduced qrels to query IDs present in a run | Zero-hit/missing queries disappear; a two-query fixture scored 1.0 instead of 0.5 | Preserve supplied qrels population; missing query test uses real ir-measures |
| CLI did not call dataset exclusions | ArguAna self matches and BRIGHT excluded docs affected cutoffs | Apply existing exclusion loader in evaluate and pipeline; numeric fixtures |
| Retrieval wrote `max(k, context_k)` hits | `--k 2 --context-k 5` wrote five entries | Separate run depth from context depth |
| Dataset defaults overrode configured retrieval choices | Configured local index/backend could be ignored; pipeline final search ignored configured BM25/RM3/depth | Resolve config before index selection; use resolved retrieval settings for final search |
| Pipeline expansion rows omitted model ID | Existing cost tooling could not attribute generator | Persist model field consistently with run command |
| Pi counted repeated events | One completion repeated in message_end/turn_end doubled tokens and cost | Count authoritative assistant message_end events once; handle cached tokens/native totals |
| Hosted default used HTTP with bearer tokens and default redirects | Credentials could be transmitted insecurely | Require HTTPS for authenticated requests; refuse authenticated redirects |
| README needed external private/local resources without a complete small example | New reader could not follow a complete owned-data path | Add toy corpus, topics, qrels, reference run, explicit config, and index recipe |
| No repository CI configuration | Regressions would not be checked automatically | Add small integration/core-wheel jobs and separately gated manual Lucene job |

The new tests are `test_evaluation_cli.py`, `test_pi_usage.py`,
`test_castorini_transport.py`, and `test_openai_workflow.py`.

These findings concern the **released code snapshot**. They do not prove that
the historical experimental scripts, final paper scores, or reported spending
used the same defective paths. Check authoritative run records before changing
published numbers or attributing a numerical effect to the paper.

## Remaining gates

| Priority | Gate | Concrete completion criterion |
| --- | --- | --- |
| Essential for useful open-source reuse | Software license and third-party attribution | Maintainer-approved LICENSE and attribution for reused prompts/code/patterns |
| Essential for a validated workflow | Real local retrieval | Java 21 + locked Pyserini; build toy index, retrieve both queries, obtain documented expected metrics |
| Essential for a validated LLM example | One live provider/model smoke | Run explicit Query2doc config; preserve response/usage/version; retrieve/evaluate its output |
| Essential for paper reproduction | Exact experiment and artifact manifest | Recover recorded settings, run/seed coverage, index/data identities, outputs, expected scores, and artifact links/checksums |
| Essential for paper reproduction | Table/figure regeneration and statistical analysis | Regenerate headline outputs from released files, including the paper's correction across methods |
| Essential for cost claims | Historical usage and pricing reconciliation | Determine which logger produced paper values; deduplicate events if necessary; distinguish estimates, cache replay, and billed spend |
| Essential for method fidelity claims | MuGI/ThinkQE/default-setting reconciliation | Check historical configs against paper descriptions without guessing code changes |
| Conditional for hosted retrieval | Verified final HTTPS endpoint and service access | Confirm maintained endpoint, credentials process, and corpus/index identity; local Pyserini avoids this dependency |
| Conditional for additional datasets | Non-paper local resources | Supply missing RAG25/NeuCLIR artifacts and rebuilt-index instructions, or clearly label them as requiring provisioning |

The experiment artifact requirements and method mapping are detailed in
[reproducibility.md](reproducibility.md). Optional presentation work includes a
website, citation metadata, badges, a logo, a gallery, and an interactive method
builder. None replaces the release gates.

## Concrete verification commands still to run

The README contains the local Java/Pyserini commands. Alternatively, after the
workflow is present on an appropriate GitHub branch, a maintainer can manually
run `Tests` with `run_retrieval=true`. This installs the large Pyserini stack and
checks both toy queries against nDCG@10 and R@100 equal to 1.0. This manual job
uses no provider credentials and makes no live LLM call.

A live Query2doc test requires a separately available endpoint/model. Run the
README command with approved credentials and preserve its config, model/server
version, generated output, and usage. Reusing an arbitrary model ID from a
developer's account is not a portable reproduction recipe.

## Credential and publication review

A bounded credential-pattern scan covered all 129 unique file blobs reachable
from the 26 inspected main-history commits, including deleted/changed versions.
It found no private-key blocks, recognized GitHub/OpenAI/AWS/Slack token shapes,
credential-bearing HTTP URLs, or tracked credential filenames. `.env` and cache
paths are ignored. This is not proof that every arbitrary secret or sensitive
datum is absent; the scan did not audit infrastructure outside the repository.

At audit start there were no issues, pull requests, or Actions logs to inspect.
Recheck this immediately before publication because subsequent PR/CI activity
will add repository content. Review all branches and reachable history, not
only the files changed by this patch.

The proposed publication action is a change of repository visibility from
**private to public** after the reviewed source changes are accepted. Its REST
equivalent is:

```http
PATCH /repos/castorini/expandorini
Content-Type: application/json

{"private": false}
```

That action exposes repository content/history and collaboration/Actions
records to public readers and allows public copying/forking. GitHub documents
additional consequences, including disabled push rulesets, public activity,
visible Actions history/logs, and erased stars/watchers. Existing external
copies cannot be recalled by making the repository private again. See
[GitHub's visibility guidance](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/managing-repository-settings/setting-repository-visibility).

This audit does not authorize or perform that action. The owner must explicitly
approve the exact source state and visibility change. Release announcements,
package publication, version tags, and license selection are separate decisions.

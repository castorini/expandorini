"""expandorini CLI — the same workflows as the Python API, one command each."""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Any

import typer

from expandorini.config import load_env_file

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Reproduction harness for LLM query expansion.")
prompts_app = typer.Typer(no_args_is_help=True, help="Inspect the aggregated prompt bank.")
datasets_app = typer.Typer(no_args_is_help=True, help="Inspect the dataset registry.")
app.add_typer(prompts_app, name="prompts")
app.add_typer(datasets_app, name="datasets")


class EvaluationBackend(str, Enum):
    auto = "auto"
    pyserini = "pyserini"
    ir_measures = "ir_measures"


@app.callback()
def _main() -> None:
    load_env_file()




def _load_queries(queries: Path | None, dataset: str | None, limit: int | None):
    from expandorini.evaluation.datasets import read_queries_tsv

    if queries is not None:
        items = read_queries_tsv(queries)
    elif dataset is not None:
        items = _benchmark(dataset).load_queries()
    else:
        raise SystemExit("provide --queries (TSV) or --dataset (registry name)")
    return items[:limit] if limit else items


def _method_overrides(
    backbone: str | None,
    model: str | None,
    thinking: str | None,
    temperature: float | None,
    index: str | None,
    searcher: str | None,
    params: list[str],
) -> dict[str, Any]:
    overrides: dict[str, Any] = {"llm": {}, "retrieval": {}, "params": {}}
    for key, value in (("backbone", backbone), ("model", model), ("thinking", thinking), ("temperature", temperature)):
        if value is not None:
            overrides["llm"][key] = value
    if index is not None:
        overrides["retrieval"]["index"] = index
    if searcher is not None:
        overrides["retrieval"]["searcher"] = searcher
    for item in params:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--param expects key=value, got {item!r}")
        overrides["params"][key] = yaml_value(value)
    return overrides


def _translation_overrides(
    overrides: dict[str, Any],
    translate_to: str | None,
    translate_provider: str | None,
    translate_model: str | None,
    translate_backbone: str | None,
) -> dict[str, Any]:
    translation: dict[str, Any] = {}
    if translate_to is not None:
        translation["target_lang"] = translate_to
    if translate_provider is not None:
        translation["provider"] = translate_provider
    translator_llm = {k: v for k, v in (("backbone", translate_backbone), ("model", translate_model)) if v}
    if translator_llm:
        translation["llm"] = translator_llm
    if translation:
        overrides["translation"] = translation
    return overrides


def _inject_dataset_retrieval(overrides: dict[str, Any], spec, kind: str) -> None:
    if spec is None:
        return
    if not overrides["retrieval"].get("index"):
        candidate = spec.corpus.indexes.get(kind)
        if candidate:
            overrides["retrieval"]["index"] = spec.index_for(kind)
    if spec.language and not overrides["retrieval"].get("language"):
        overrides["retrieval"]["language"] = spec.language


def yaml_value(text: str) -> Any:
    import yaml

    return yaml.safe_load(text)


def _load_ctx_map(path: Path | None) -> dict[str, list[str]] | None:
    if path is None:
        return None
    from expandorini.jsonl import read_jsonl

    return {str(row["qid"]): [str(c) for c in row.get("contexts", [])] for row in read_jsonl(path)}


def _benchmark(dataset: str | None):
    if dataset is None:
        return None
    from expandorini.benchmarks import benchmarks

    return benchmarks.get(dataset)


def _build_searcher(
    spec,
    searcher: str | None,
    index: str | None,
    k1: float | None = None,
    b: float | None = None,
    rm3: bool = False,
    rocchio: bool = False,
    language: str | None = None,
):
    from expandorini.retrieval import create_searcher

    kind = searcher or "castorini"
    resolved_index = index or (spec.index_for(kind) if spec is not None else None)
    if resolved_index is None:
        raise SystemExit("provide --index or --dataset so the searcher knows what to search")
    kwargs: dict[str, Any] = {"kind": kind, "index": resolved_index}
    if kind == "pyserini":
        kwargs.update(
            {
                "k1": k1 if k1 is not None else (spec.k1 if spec else 0.9),
                "b": b if b is not None else (spec.b if spec else 0.4),
                "rm3": rm3,
                "rocchio": rocchio,
                "language": language if language is not None else (spec.language if spec else None),
            }
        )
    return create_searcher(**kwargs)


def _load_qrels_source(spec, qrels: Path | None):
    from expandorini.evaluation.qrels import load_qrels

    if qrels is not None:
        return load_qrels(qrels)
    if spec is not None and spec.qrels:
        return spec.load_qrels()
    raise SystemExit("provide --qrels or a --dataset with registered qrels")


def _measures(spec, metrics: str | None) -> list[str]:
    if metrics:
        return [m.strip() for m in metrics.split(",") if m.strip()]
    if spec is not None and spec.eval_metrics:
        return list(spec.eval_metrics)
    return ["nDCG@10", "R@100", "R@1000"]




@app.command()
def run(
    method: str = typer.Option(..., help="Registered method name (see `expandorini prompts list` / README)."),
    queries: Path | None = typer.Option(None, help="Queries TSV: qid<TAB>text."),
    dataset: str | None = typer.Option(None, help="Registry dataset supplying topics (and index default)."),
    out: Path = typer.Option(..., help="Output JSONL of expansion results."),
    output_tsv: Path | None = typer.Option(None, help="Also write qid<TAB>expanded TSV."),
    config: Path | None = typer.Option(None, "--config", help="User config YAML (merged over method defaults)."),
    backbone: str | None = typer.Option(None, help="pi | openai."),
    model: str | None = typer.Option(None),
    thinking: str | None = typer.Option(None, help="pi reasoning effort."),
    temperature: float | None = typer.Option(None),
    index: str | None = typer.Option(None, help="Retrieval index for context-based methods."),
    searcher: str | None = typer.Option(None, help="castorini | pyserini."),
    ctx_jsonl: Path | None = typer.Option(None, help="Precomputed contexts JSONL: {qid, contexts:[...]}."),
    rounds_dir: Path | None = typer.Option(None, help="Dump per-round traces into round_XXX/ dirs here."),
    param: list[str] = typer.Option([], "--param", help="Method param override key=value (repeatable)."),
    translate_to: str | None = typer.Option(None, help="CLIR translation layer: target language code (e.g. fa)."),
    translate_provider: str | None = typer.Option(None, help="llm (default) | pi | openai | vllm | google."),
    translate_model: str | None = typer.Option(None, help="Translator model (LLM providers)."),
    translate_backbone: str | None = typer.Option(None, help="Translator backbone (LLM providers)."),
    limit: int | None = typer.Option(None, help="Only the first N queries."),
    progress: bool = typer.Option(True, "--progress/--no-progress"),
    fallback_on_error: bool = typer.Option(
        False,
        "--fallback-on-error",
        help="On an LLM error, emit the unexpanded query flagged fallback=True instead of aborting. "
        "Off by default: a degraded row must not silently enter results.",
    ),
) -> None:
    from expandorini.jsonl import write_jsonl
    from expandorini.registry import create_method

    items = _load_queries(queries, dataset, limit)
    overrides = _method_overrides(backbone, model, thinking, temperature, index, searcher, param)
    _translation_overrides(overrides, translate_to, translate_provider, translate_model, translate_backbone)
    spec = _benchmark(dataset)
    _inject_dataset_retrieval(overrides, spec, overrides["retrieval"].get("searcher", "castorini"))
    runner = create_method(method, config_file=config, overrides=overrides)
    results = runner.expand_batch(
        items,
        ctx_map=_load_ctx_map(ctx_jsonl),
        progress=progress,
        on_error="fallback" if fallback_on_error else "raise",
    )
    rows = []
    for result in results:
        row = result.to_dict()
        row["model"] = runner.llm.model if runner.llm is not None else ""
        rows.append(row)
    write_jsonl(out, rows)
    if output_tsv is not None:
        output_tsv.parent.mkdir(parents=True, exist_ok=True)
        output_tsv.write_text("".join(f"{r.qid}\t{r.expanded}\n" for r in results), encoding="utf-8")
    if rounds_dir is not None:
        from expandorini.rounds import write_rounds

        directories = write_rounds(results, rounds_dir)
        typer.echo(f"rounds={len(directories)} rounds_dir={rounds_dir}")
    fallbacks = sum(1 for r in results if r.metadata.get("fallback"))
    typer.echo(f"expanded={len(results)} fallbacks={fallbacks} out={out}")




@app.command()
def retrieve(
    queries: Path | None = typer.Option(None, help="Queries TSV (qid<TAB>text)."),
    results_jsonl: Path | None = typer.Option(None, "--in", help="Expansion results JSONL (uses `expanded`)."),
    dataset: str | None = typer.Option(None),
    out: Path | None = typer.Option(None, help="TREC runfile to write."),
    contexts_out: Path | None = typer.Option(None, help="Also write contexts JSONL (top context passages)."),
    index: str | None = typer.Option(None),
    searcher: str | None = typer.Option(None),
    k: int = typer.Option(1000),
    context_k: int = typer.Option(10, help="Passages per query for --contexts-out."),
    num_threads: int = typer.Option(8),
    collapse_segments: bool = typer.Option(False, "--collapse-segments/--no-collapse-segments"),
    k1: float | None = typer.Option(None),
    b: float | None = typer.Option(None),
    rm3: bool = typer.Option(False, help="RM3 pseudo-relevance feedback (pyserini searcher)."),
    rocchio: bool = typer.Option(False, help="Rocchio feedback (pyserini searcher)."),
    language: str | None = typer.Option(None, help="Query-side Lucene analyzer, e.g. fa (pyserini; defaults from --dataset)."),
    tag: str = typer.Option("expandorini"),
    limit: int | None = typer.Option(None),
) -> None:
    from expandorini.evaluation.trec import write_run
    from expandorini.jsonl import read_jsonl, write_jsonl
    from expandorini.retrieval.segments import collapse_run

    spec = _benchmark(dataset)
    if results_jsonl is not None:
        rows = list(read_jsonl(results_jsonl))
        pairs = [(str(r["qid"]), str(r.get("expanded") or r.get("text", ""))) for r in rows]
    else:
        items = _load_queries(queries, dataset, limit)
        pairs = [(q.qid, q.text) for q in items]
    if limit:
        pairs = pairs[:limit]
    engine = _build_searcher(spec, searcher, index, k1, b, rm3, rocchio, language)
    hits_lists = engine.batch_search([text for _qid, text in pairs], k=max(k, context_k), num_threads=num_threads)
    if out is not None:
        run = {qid: {h.docid: h.score for h in hits} for (qid, _), hits in zip(pairs, hits_lists, strict=True)}
        if spec is not None:
            run = spec.protocol.normalize_run(run, collapse_segments=collapse_segments)
        elif collapse_segments:
            run = collapse_run(run)
        lines = write_run(out, run, tag=tag)
        typer.echo(f"run={out} queries={len(run)} lines={lines}")
    if contexts_out is not None:
        ctx_rows = [
            {"qid": qid, "contexts": [h.content for h in hits[:context_k] if h.content]}
            for (qid, _), hits in zip(pairs, hits_lists, strict=True)
        ]
        write_jsonl(contexts_out, ctx_rows)
        typer.echo(f"contexts={contexts_out} queries={len(ctx_rows)}")
    if out is None and contexts_out is None:
        raise SystemExit("nothing to do: provide --out and/or --contexts-out")


@app.command()
def evaluate(
    run: list[Path] = typer.Option(..., "--run", help="TREC runfile(s) (repeatable)."),
    dataset: str | None = typer.Option(None),
    qrels: Path | None = typer.Option(None, help="TREC qrels file (overrides dataset)."),
    queries: Path | None = typer.Option(
        None, help="Queries TSV defining an explicit evaluation subset; defaults to all judged queries."
    ),
    metrics: str | None = typer.Option(
        None, help='Comma list, e.g. "nDCG@10,AP,Judged@20".',
    ),
    eval_backend: EvaluationBackend = typer.Option(EvaluationBackend.auto),
    per_query_out: Path | None = typer.Option(None, help="Write per-query metric JSONL."),
    collapse_segments: bool = typer.Option(False, "--collapse-segments/--no-collapse-segments"),
) -> None:
    from expandorini.evaluation.datasets import read_queries_tsv
    from expandorini.benchmarks import EvaluationProtocol
    from expandorini.evaluation.trec import read_run
    from expandorini.jsonl import append_jsonl

    spec = _benchmark(dataset)
    measures = _measures(spec, metrics)
    full_qrels = _load_qrels_source(spec, qrels)
    query_ids = {query.qid for query in read_queries_tsv(queries)} if queries is not None else None
    if spec is not None:
        evaluator = spec.build_evaluator(
            measures, qrels=full_qrels, query_ids=query_ids, collapse_segments=collapse_segments,
            backend=eval_backend.value,
        )
    else:
        evaluator = EvaluationProtocol().build_evaluator(
            full_qrels, metrics=measures, query_ids=query_ids, collapse_segments=collapse_segments,
            backend=eval_backend.value,
        )
    typer.echo(f"eval_backend={evaluator.backend}")
    for path in run:
        data = read_run(path)
        aggregate = evaluator.aggregate(data)
        typer.echo(
            f"{path}: queries={len(evaluator.query_ids)}  "
            + "  ".join(f"{name}={value:.4f}" for name, value in sorted(aggregate.items()))
        )
        if per_query_out is not None:
            table = evaluator.per_query_table(data)
            for qid in sorted(table):
                append_jsonl(per_query_out, {"run": str(path), "qid": qid, "metrics": table[qid]})


@app.command()
def pipeline(
    method: str = typer.Option(...),
    dataset: str = typer.Option(..., help="Registry dataset (topics + index + qrels + metrics)."),
    workdir: Path = typer.Option(..., help="Directory for expansions/run/eval outputs."),
    eval_backend: EvaluationBackend = typer.Option(EvaluationBackend.auto),
    config: Path | None = typer.Option(None, "--config"),
    backbone: str | None = typer.Option(None),
    model: str | None = typer.Option(None),
    thinking: str | None = typer.Option(None),
    temperature: float | None = typer.Option(None),
    searcher: str | None = typer.Option(None),
    k: int = typer.Option(1000),
    param: list[str] = typer.Option([], "--param"),
    translate_to: str | None = typer.Option(None, help="CLIR translation layer: target language code (e.g. fa)."),
    translate_provider: str | None = typer.Option(None, help="llm (default) | pi | openai | vllm | google."),
    translate_model: str | None = typer.Option(None, help="Translator model (LLM providers)."),
    translate_backbone: str | None = typer.Option(None, help="Translator backbone (LLM providers)."),
    limit: int | None = typer.Option(None),
    fallback_on_error: bool = typer.Option(
        False,
        "--fallback-on-error",
        help="On an LLM error, emit the unexpanded query flagged fallback=True instead of aborting. "
        "Off by default: a degraded row must not silently enter results.",
    ),
) -> None:
    from expandorini.evaluation.trec import read_run, write_run
    from expandorini.jsonl import write_jsonl
    from expandorini.registry import create_method

    spec = _benchmark(dataset)
    items = _load_queries(None, dataset, limit)
    evaluator = spec.build_evaluator(query_ids=(query.qid for query in items), backend=eval_backend.value)
    typer.echo(f"eval_backend={evaluator.backend}")
    overrides = _method_overrides(backbone, model, thinking, temperature, None, searcher, param)
    _translation_overrides(overrides, translate_to, translate_provider, translate_model, translate_backbone)
    kind = overrides["retrieval"].get("searcher", "castorini")
    overrides["retrieval"]["index"] = spec.index_for(kind)
    _inject_dataset_retrieval(overrides, spec, kind)
    runner = create_method(method, config_file=config, overrides=overrides)
    results = runner.expand_batch(items, on_error="fallback" if fallback_on_error else "raise")
    workdir.mkdir(parents=True, exist_ok=True)
    write_jsonl(workdir / "expansions.jsonl", [r.to_dict() for r in results])
    from expandorini.rounds import write_rounds

    round_dirs = write_rounds(results, workdir / "rounds")
    typer.echo(f"rounds={len(round_dirs)} rounds_dir={workdir / 'rounds'}")

    engine = _build_searcher(spec, searcher, None)
    baseline_hits = engine.batch_search([q.text for q in items], k=k)
    expanded_hits = engine.batch_search([r.expanded for r in results], k=k)
    baseline = {q.qid: {h.docid: h.score for h in hits} for q, hits in zip(items, baseline_hits, strict=True)}
    expanded = {r.qid: {h.docid: h.score for h in hits} for r, hits in zip(results, expanded_hits, strict=True)}
    write_run(workdir / "run.baseline.txt", spec.protocol.normalize_run(baseline), tag="expandorini-baseline")
    write_run(workdir / f"run.{method}.txt", spec.protocol.normalize_run(expanded), tag=f"expandorini-{method}")

    for name in ("baseline", method):
        aggregate = evaluator.aggregate(read_run(workdir / f"run.{name}.txt"))
        typer.echo(f"{name}: queries={len(evaluator.query_ids)}  " + "  ".join(f"{m}={v:.4f}" for m, v in sorted(aggregate.items())))


@app.command()
def compare(
    a: Path = typer.Option(..., "--a", help="Per-query metrics JSONL (from `evaluate --per-query-out`)."),
    b: Path = typer.Option(..., "--b", help="Per-query metrics JSONL to compare against."),
    metrics: str = typer.Option("nDCG@10", help="Comma list of measures to test."),
    n_permutations: int = typer.Option(100_000),
    seed: int = typer.Option(13),
    holm: bool = typer.Option(True, "--holm/--no-holm", help="Holm-correct across the listed measures."),
) -> None:
    from expandorini.evaluation.significance import cohens_d_paired, holm_bonferroni, paired_randomization_test
    from expandorini.jsonl import read_jsonl

    def load(path: Path) -> dict[str, dict[str, float]]:
        table: dict[str, dict[str, float]] = {}
        for row in read_jsonl(path):
            table[str(row["qid"])] = {str(k): float(v) for k, v in row.get("metrics", {}).items()}
        return table

    table_a, table_b = load(a), load(b)
    names = [m.strip() for m in metrics.split(",") if m.strip()]
    results: list[dict[str, Any]] = []
    for name in names:
        series_a = {qid: vals[name] for qid, vals in table_a.items() if name in vals}
        series_b = {qid: vals[name] for qid, vals in table_b.items() if name in vals}
        mean_diff, p_value = paired_randomization_test(series_a, series_b, n_permutations=n_permutations, seed=seed)
        effect = cohens_d_paired(series_a, series_b)
        results.append({"measure": name, "mean_diff": mean_diff, "p": p_value, "cohens_d": effect,
                        "queries": len(series_a.keys() & series_b.keys())})
    if holm and len(results) > 1:
        adjusted = holm_bonferroni([float(r["p"]) for r in results])
        for row, adj in zip(results, adjusted, strict=True):
            row["p_holm"] = adj
    for row in results:
        parts = [f"{row['measure']}: diff={row['mean_diff']:+.4f}", f"p={row['p']:.4f}"]
        if "p_holm" in row:
            parts.append(f"p_holm={row['p_holm']:.4f}")
        parts.append(f"d={row['cohens_d']:.3f}")
        parts.append(f"n={row['queries']}")
        typer.echo("  ".join(parts))


@app.command()
def cost(
    inputs: list[Path] = typer.Option(..., "--in", help="expandorini JSONL(s) with usage rows (pools, results)."),
    model: str | None = typer.Option(None, help="Model for the FLOPs headline (else per-model table only)."),
    n_params: float | None = typer.Option(None, help="Override parameter count for FLOPs."),
) -> None:
    from expandorini.budget import report

    budget = report(list(inputs))
    payload = budget.to_dict()
    flops = budget.flops(n_params=n_params, model=model)
    payload["flops"] = flops if flops is not None else "unknown model params (see config/models.yaml)"
    typer.echo(json.dumps(payload, indent=2))


@app.command()
def doctor(
    probe: bool = typer.Option(False, "--probe", help="Also run one tiny live pi call."),
    model: str | None = typer.Option(None, help="Model for --probe."),
) -> None:
    from expandorini.config import DEFAULT_MODEL
    from expandorini.doctor import probe as run_probe
    from expandorini.doctor import run_checks

    checks = run_checks()
    if probe:
        checks.append(run_probe(model or DEFAULT_MODEL))
    failed = 0
    for check in checks:
        mark = "ok " if check.ok else "FAIL"
        typer.echo(f"[{mark}] {check.name}: {check.detail}")
        failed += 0 if check.ok else 1
    if any(not c.ok and c.name in ("pi binary", "pi probe") for c in checks):
        raise typer.Exit(code=1)


@prompts_app.command("list")
def prompts_list() -> None:
    from expandorini.registry import default_prompt_bank

    for prompt_id in default_prompt_bank().list():
        typer.echo(prompt_id)


@prompts_app.command("show")
def prompts_show(prompt_id: str = typer.Argument(...)) -> None:
    from expandorini.registry import default_prompt_bank

    spec = default_prompt_bank().get(prompt_id)
    typer.echo(
        json.dumps(
            {
                "id": spec.id,
                "method": spec.method,
                "version": spec.version,
                "meta": spec.meta,
                "template": spec.template,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


@prompts_app.command("hash")
def prompts_hash() -> None:
    import hashlib

    from expandorini.prompts import ordered_template_keys, placeholder_fields
    from expandorini.registry import default_prompt_bank

    bank = default_prompt_bank()
    manifest: dict[str, Any] = {}
    for prompt_id in bank.list():
        spec = bank.get(prompt_id)
        manifest[prompt_id] = {
            key: {
                "sha256": hashlib.sha256(spec.template[key].encode("utf-8")).hexdigest(),
                "fields": placeholder_fields(spec.template[key]),
            }
            for key in ordered_template_keys(spec.template)
        }
    typer.echo(json.dumps(manifest, indent=2))


@datasets_app.command("list")
def datasets_list() -> None:
    from expandorini.benchmarks import benchmarks

    for name, spec in sorted(benchmarks.items()):
        hosted = "hosted" if spec.castorini_index else "local"
        typer.echo(f"{name:24s} {hosted:6s} {spec.title}")


@datasets_app.command("show")
def datasets_show(name: str = typer.Argument(...)) -> None:
    from dataclasses import asdict

    from expandorini.benchmarks import benchmarks
    from expandorini.evaluation.datasets import get_dataset

    benchmark = benchmarks.get(name)
    payload = asdict(get_dataset(name))
    payload["corpus"] = benchmark.corpus.name
    payload["evaluation_protocol"] = {"type": type(benchmark.protocol).__name__, **asdict(benchmark.protocol)}
    typer.echo(json.dumps(payload, indent=2))


@datasets_app.command("fetch")
def datasets_fetch(
    names: list[str] = typer.Argument(None, help="datasets to fetch (default: every registry entry)"),
    force: bool = typer.Option(False, "--force", help="re-download files that already exist"),
    warm: bool = typer.Option(False, "--warm", help="resolve pyserini/irds topics+qrels once to fill their caches"),
) -> None:
    from pathlib import Path

    from expandorini.benchmarks import benchmarks
    from expandorini.evaluation.datasets import fetch_source

    specs = [benchmarks.get(n) for n in names] if names else list(benchmarks.values())
    failures = 0
    for spec in specs:
        sources = (("topics", spec.topics), ("qrels", spec.qrels), ("nuggets", spec.nuggets))
        for kind, source in sources:
            if not source:
                if kind != "nuggets":
                    typer.echo(f"{spec.name:28s} {kind:7s} none configured")
                continue
            try:
                status = fetch_source(source, force=force)
            except OSError as exc:
                status = f"fetch FAILED: {exc}"
            if "MISSING" in status or "FAILED" in status:
                failures += 1
            typer.echo(f"{spec.name:28s} {kind:7s} {status}")
            local = source.get("path")
            if warm and kind != "nuggets" and not (local and Path(local).exists()):
                try:
                    count = len(spec.load_queries() if kind == "topics" else spec.load_qrels())
                    typer.echo(f"{'':28s} {'':7s} warmed ({count} entries)")
                except Exception as exc:
                    failures += 1
                    typer.echo(f"{'':28s} {'':7s} warm FAILED: {exc}")
    if failures:
        raise typer.Exit(code=1)


@datasets_app.command("prepare-neuclir")
def datasets_prepare_neuclir(
    name: str = typer.Argument(...),
    threads: int = typer.Option(8, min=1),
) -> None:
    from expandorini.benchmarks.neuclir import prepare_neuclir

    index = prepare_neuclir(name, threads=threads)
    typer.echo(f"{name}: ready ({index})")


@app.command()
def methods() -> None:
    from expandorini.registry import list_methods

    for info in list_methods():
        ctx = "ctx" if info.requires_context else "   "
        typer.echo(f"{info.category:10s} {ctx} {info.name}")

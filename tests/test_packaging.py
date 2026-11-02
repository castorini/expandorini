"""Offline smoke tests for an installed wheel or editable installation."""

import importlib
from importlib.metadata import distribution
from importlib.resources import files
import json
import os
from pathlib import Path
import pkgutil
import subprocess
import sys
import sysconfig

import pytest

import expandorini


def run_cli(tmp_path, *args, module=False):
    script = Path(sysconfig.get_path("scripts")) / (
        "expandorini.exe" if os.name == "nt" else "expandorini"
    )
    command = [sys.executable, "-I", "-m", "expandorini"] if module else [str(script)]
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    result = subprocess.run(command + list(args), cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_installed_metadata():
    dist = distribution("expandorini")
    assert dist.version == expandorini.__version__
    entry, = [entry for entry in dist.entry_points
              if entry.group == "console_scripts" and entry.name == "expandorini"]
    from expandorini.cli import app
    assert entry.load() is app


def test_modules_import_without_optional_backends():
    for module in pkgutil.walk_packages(expandorini.__path__, "expandorini."):
        if not module.name.endswith(".__main__"):
            importlib.import_module(module.name)


def test_packaged_resources():
    from expandorini.budget import model_params
    from expandorini.evaluation.datasets import load_registry
    from expandorini.methods.sequential.reformer.runner import load_patterns
    from expandorini.prompts import placeholder_fields

    bank = expandorini.default_prompt_bank()
    assert bank.list()
    for prompt_id in bank.list():
        spec = bank.get(prompt_id)
        fields = {field: "sample" for text in spec.template.values()
                  for field in placeholder_fields(text)}
        assert bank.render(prompt_id, **fields)
    for method in expandorini.list_methods():
        assert files(method.package).joinpath("config.yaml").is_file()
        config = expandorini.build_method_config(method.name)
        assert config.name == method.name
        for key, value in config.params.items():
            if key.endswith("prompt_id"):
                assert bank.get(value)
    assert load_patterns()
    assert load_registry()
    assert model_params("Qwen2.5-7B-Instruct") > 0


def test_direct_api():
    query = expandorini.Query(qid="q1", text="reproducible information retrieval")
    result = expandorini.create_method("direct").expand(query)
    assert (result.qid, result.expanded, result.method) == (query.qid, query.text, "direct")
    assert result.n_llm_calls == 0


@pytest.mark.parametrize("module", [False, True])
@pytest.mark.parametrize("args", [("--help",), ("run", "--help")])
def test_cli_help_outside_checkout(tmp_path, module, args):
    assert "Usage" in run_cli(tmp_path, *args, module=module)


def test_cli_registries(tmp_path):
    from expandorini.evaluation.datasets import load_registry

    assert set(run_cli(tmp_path, "prompts", "list").splitlines()) == set(
        expandorini.default_prompt_bank().list())
    methods = run_cli(tmp_path, "methods")
    assert {line.split()[-1] for line in methods.splitlines()} == {
        method.name for method in expandorini.list_methods()}
    assert {line.split()[0] for line in run_cli(tmp_path, "datasets", "list").splitlines()} == set(load_registry())


def test_direct_cli(tmp_path):
    (tmp_path / "queries.tsv").write_text("q1\treproducible retrieval\n", encoding="utf-8")
    run_cli(tmp_path, "run", "--method", "direct", "--queries", "queries.tsv",
            "--out", "results.jsonl", "--no-progress")
    row, = [json.loads(line) for line in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert (row["qid"], row["expanded"], row["n_llm_calls"]) == ("q1", "reproducible retrieval", 0)

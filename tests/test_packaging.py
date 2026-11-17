import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig

import pytest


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


@pytest.mark.parametrize("module", [False, True])
def test_installed_cli_workflow(tmp_path, module):
    assert "Usage" in run_cli(tmp_path, "--help", module=module)
    for command in [("methods",), ("prompts", "list"), ("datasets", "list")]:
        assert run_cli(tmp_path, *command, module=module).strip()

    (tmp_path / "queries.tsv").write_text(
        "q1\treproducible retrieval\nq2\tquery expansion\n", encoding="utf-8",
    )
    run_cli(tmp_path, "run", "--method", "direct", "--queries", "queries.tsv",
            "--out", "results.jsonl", "--no-progress", module=module)
    rows = [json.loads(line) for line in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert [(row["qid"], row["expanded"], row["n_llm_calls"]) for row in rows] == [
        ("q1", "reproducible retrieval", 0), ("q2", "query expansion", 0),
    ]

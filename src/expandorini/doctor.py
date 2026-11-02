"""Environment sanity checks: backbones, tokens, optional extras."""

from __future__ import annotations

import importlib.util
import os
import shutil
from dataclasses import dataclass

from expandorini.llm.pi import AGENT_STATE_FILENAMES, default_agent_state_dir
from expandorini.retrieval.castorini import TOKEN_ENV


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


def run_checks() -> list[Check]:
    checks: list[Check] = []

    pi_path = shutil.which("pi")
    checks.append(Check("pi binary", pi_path is not None, pi_path or "not on PATH (install/authenticate `pi`)"))
    state_dir = default_agent_state_dir()
    state_files = [f for f in AGENT_STATE_FILENAMES if (state_dir / f).is_file()]
    checks.append(
        Check(
            "pi auth state",
            bool(state_files),
            f"{state_dir} [{', '.join(state_files) or 'no auth files — run `pi login`'}]",
        )
    )

    has_openai = importlib.util.find_spec("openai") is not None
    checks.append(Check("openai extra", has_openai, "installed" if has_openai else 'not installed ("expandorini[openai]")'))
    key, base = os.environ.get("OPENAI_API_KEY"), os.environ.get("OPENAI_BASE_URL")
    checks.append(
        Check(
            "openai env",
            bool(key or base),
            f"OPENAI_API_KEY={'set' if key else 'unset'} OPENAI_BASE_URL={base or 'unset'}",
        )
    )

    token = os.environ.get(TOKEN_ENV, "").strip()
    checks.append(
        Check(
            "castorini token",
            bool(token),
            f"{TOKEN_ENV} {'set' if token else 'unset (hosted retrieval will 401; put it in .env)'}",
        )
    )

    from expandorini.translate.google import API_KEY_ENV

    google_key = os.environ.get(API_KEY_ENV, "").strip()
    checks.append(
        Check(
            "google translate key",
            bool(google_key),
            f"{API_KEY_ENV} {'set' if google_key else 'unset (only needed for --translate-provider google)'}",
        )
    )

    for module, extra in (
        ("pyserini", "pyserini"),
        ("ir_measures", "eval"),
        ("ir_datasets", "datasets"),
        ("datasets", "datasets"),
        ("faiss", "dense"),
    ):
        found = importlib.util.find_spec(module) is not None
        checks.append(Check(f"{module}", found, "installed" if found else f'optional ("expandorini[{extra}]")'))
    return checks


def probe(model: str, thinking: str = "minimal", timeout_seconds: float = 120.0) -> Check:
    from expandorini.llm.base import LLMError
    from expandorini.llm.pi import PiClient

    client = PiClient(model, thinking=thinking, timeout_seconds=timeout_seconds, retries=0)
    try:
        result = client.complete([{"role": "user", "content": "Reply with exactly: ok"}])
        return Check("pi probe", bool(result.text.strip()), result.text.strip()[:60])
    except LLMError as exc:
        return Check("pi probe", False, str(exc)[:200])

"""Exercise the installed CLI and real SDK against a local HTTP fixture.

No external model, credentials, or paid API is used. This checks transport,
configuration, expansion composition, and recorded usage, not model quality.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import subprocess
import sys
from threading import Thread

import pytest

pytest.importorskip("openai")


def test_query2doc_cli_through_openai_http_endpoint(tmp_path):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            payload = {
                "id": "fixture-completion", "object": "chat.completion", "created": 0,
                "model": request["model"],
                "choices": [{"index": 0, "message": {
                    "role": "assistant", "content": "Expansion adds related retrieval terms."
                }, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 6, "total_tokens": 26},
            }
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    (tmp_path / "queries.tsv").write_text("q1\tquery expansion\n", encoding="utf-8")
    (tmp_path / "config.yaml").write_text(
        "llm:\n  backbone: openai\n  temperature: 0.7\n  max_tokens: 128\n  seed: 13\n",
        encoding="utf-8",
    )
    # This test only connects to its own loopback server. Do not make it
    # depend on a developer's remote HTTP/SOCKS proxy or its optional SDK extras.
    env = {key: value for key, value in os.environ.items()
           if key.lower() not in {"http_proxy", "https_proxy", "all_proxy", "no_proxy"}}
    env.update(OPENAI_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1",
               OPENAI_API_KEY="fixture-not-a-secret", NO_PROXY="127.0.0.1,localhost")
    env.pop("PYTHONPATH", None)
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-m", "expandorini", "run", "--method", "query2doc",
             "--queries", "queries.tsv", "--config", "config.yaml", "--model", "fixture-model",
             "--out", "expanded.jsonl", "--no-progress"],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert result.returncode == 0, result.stdout + result.stderr
    request, = requests
    assert (request["model"], request["seed"], request["max_tokens"], request["temperature"]) == (
        "fixture-model", 13, 128, 0.7
    )
    assert any("query expansion" in message["content"] for message in request["messages"])
    row, = [json.loads(line) for line in (tmp_path / "expanded.jsonl").read_text().splitlines()]
    assert (row["qid"], row["method"], row["model"], row["n_llm_calls"]) == (
        "q1", "query2doc", "fixture-model", 1
    )
    assert row["generated"] == ["Expansion adds related retrieval terms."]
    assert row["generated"][0] in row["expanded"] and "query expansion" in row["expanded"]
    assert row["usage"] == {"input_tokens": 20, "output_tokens": 6,
                            "total_tokens": 26, "cost_usd": 0.0}

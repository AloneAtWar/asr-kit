"""Isolated CLI storage, captured JSON output and loopback HTTP fixtures."""

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from types import SimpleNamespace

import pytest

from asr_kit import cli
from asr_kit.config import HomePaths


@pytest.fixture
def home(tmp_path, monkeypatch):
    for name in list(os.environ):
        if name.startswith("ASR_KIT_") or name == "OPENAI_API_KEY":
            monkeypatch.delenv(name)
    monkeypatch.setenv("ASR_KIT_HOME", str(tmp_path / "h"))
    monkeypatch.setenv("ASR_KIT_NO_UPDATE_CHECK", "1")
    return HomePaths()


@pytest.fixture
def invoke(capsys, home):
    def execute(*args, code=0):
        assert cli.main([str(arg) for arg in args]) == code
        captured = capsys.readouterr()
        if "--json" in args:
            assert len(captured.out.splitlines()) == 1
            result = json.loads(captured.out)
            assert result["ok"] == (code == 0)
            return result
        return captured

    return execute


@pytest.fixture
def http_server(monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    state = SimpleNamespace(responses=[], requests=[])

    class Handler(BaseHTTPRequestHandler):
        def respond(self):
            data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            state.requests.append((self.command, self.path, self.headers, data))
            code, payload = state.responses.pop(0)
            self.send_response(code)
            if self.command == "HEAD":
                for name, value in payload.items():
                    self.send_header(name, value)
                self.end_headers()
                return
            body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_POST = do_GET = do_HEAD = respond  # noqa: N815 - BaseHTTPRequestHandler dispatch names

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        state.url = f"http://127.0.0.1:{server.server_port}"
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield state
        finally:
            server.shutdown()
            thread.join(timeout=5)

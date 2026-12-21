# Copyright (c) 2026 verl-project authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for rl_insight.mcp thin streamable-http shell (Gates 7, 8, B5)."""

from __future__ import annotations

import asyncio
import builtins
import inspect
import json
import logging
from typing import Any

import pytest

from rl_insight.cli import main as cli_main
from rl_insight.mcp.server import (
    create_http_app,
    create_mcp_server,
    validate_bind_security,
)
from rl_insight.query import QueryClient


async def _call_asgi(
    app: Any,
    *,
    method: str = "POST",
    path: str = "/mcp",
    headers: list[tuple[bytes, bytes]] | None = None,
    body: bytes = b"{}",
) -> tuple[int, dict[str, str], bytes]:
    """Minimal ASGI caller without requiring extra test dependencies."""
    sent_body = False
    status_code = 0
    resp_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def receive() -> dict[str, Any]:
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
            for k, v in message.get("headers") or []:
                resp_headers[k.decode("latin-1").lower()] = v.decode("latin-1")
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body") or b"")

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers or [],
        "client": ("127.0.0.1", 54321),
        "server": ("127.0.0.1", 18081),
    }
    await app(scope, receive, send)
    return status_code, resp_headers, b"".join(chunks)


# ---------------------------------------------------------------------------
# Gate 7 (B5): IPv6 / non-loopback bind auth enforcement
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("host", ["::", "0.0.0.0", "192.168.1.50", "10.0.0.8"])
def test_gate7_non_loopback_requires_auth_token(host: str) -> None:
    with pytest.raises(ValueError, match="--auth-token"):
        validate_bind_security(host=host, auth_token=None, allow_insecure_no_auth=False)

    # With auth_token -> allowed
    validate_bind_security(host=host, auth_token="secret-token", allow_insecure_no_auth=False)


def test_gate7_allow_insecure_no_auth_logs_warning(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        validate_bind_security(host="::", auth_token=None, allow_insecure_no_auth=True)
    assert any("SECURITY WARNING" in rec.message for rec in caplog.records)


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "localhost"])
def test_gate7_loopback_allowed_without_token(host: str) -> None:
    validate_bind_security(host=host, auth_token=None, allow_insecure_no_auth=False)


# ---------------------------------------------------------------------------
# Gate 8 (B5): Per-request 401 in stateless mode + Host/Origin validation
# ---------------------------------------------------------------------------
def test_gate8_unauthorized_http_returns_401_and_validates_host_origin() -> None:
    app = create_http_app(
        host="127.0.0.1",
        auth_token="super-secret-token",
    )

    # 1) Missing Authorization header -> 401
    status, headers, body = asyncio.run(
        _call_asgi(
            app,
            headers=[
                (b"host", b"127.0.0.1:18081"),
                (b"content-type", b"application/json"),
            ],
        )
    )
    assert status == 401
    assert headers.get("www-authenticate") == "Bearer"
    assert "Unauthorized" in json.loads(body.decode("utf-8"))["error"]

    # 2) Wrong Bearer token -> 401 (per-request check)
    status2, _, _ = asyncio.run(
        _call_asgi(
            app,
            headers=[
                (b"host", b"127.0.0.1:18081"),
                (b"authorization", b"Bearer wrong-token"),
            ],
        )
    )
    assert status2 == 401

    # 3) Forbidden Host header -> 403
    status3, _, _ = asyncio.run(
        _call_asgi(
            app,
            headers=[
                (b"host", b"evil.attacker.com:18081"),
                (b"authorization", b"Bearer super-secret-token"),
            ],
        )
    )
    assert status3 == 403

    # 4) Forbidden Origin header -> 403
    status4, _, _ = asyncio.run(
        _call_asgi(
            app,
            headers=[
                (b"host", b"127.0.0.1:18081"),
                (b"origin", b"https://evil.example.com"),
                (b"authorization", b"Bearer super-secret-token"),
            ],
        )
    )
    assert status4 == 403


def test_mcp_tools_do_not_expose_backend_url_overrides() -> None:
    client = QueryClient()
    mcp = create_mcp_server(client)
    tools = asyncio.run(mcp.list_tools())
    tool_names = {t.name for t in tools}
    assert tool_names == {"list_experiments", "query_metrics", "query_traces"}
    for tool in tools:
        schema = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None) or {}
        props = schema.get("properties") or {}
        assert "prometheus_url" not in props
        assert "tempo_url" not in props
        assert "prom_url" not in props


def test_cli_mcp_missing_dependency_exits_2(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    real_import = builtins.__import__

    def _fake_import(name: str, *args: Any, **kwargs: Any):
        if name == "mcp" or name.startswith("mcp."):
            raise ImportError("No module named 'mcp'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fake_import)
    rc = cli_main(["mcp"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "rl-insight[mcp]" in err


def _find_free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_real_process_streamable_http_e2e() -> None:
    """Real subprocess E2E: launch `rl_insight.cli mcp`, verify 401 + initialize/tools/list/tools/call."""
    import http.server
    import subprocess
    import sys
    import threading
    import time
    import urllib.error
    import urllib.parse
    import urllib.request

    # 1) Start lightweight mock Prometheus & Tempo HTTP servers
    class _MockHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/api/v1/series":
                body = json.dumps(
                    {
                        "status": "success",
                        "data": [{"project": "e2e-proj", "experiment_name": "e2e-exp-001"}],
                    }
                ).encode("utf-8")
            elif parsed.path == "/api/v1/query":
                body = json.dumps(
                    {
                        "status": "success",
                        "data": {
                            "resultType": "vector",
                            "result": [{"metric": {"__name__": "up"}, "value": [1700000000, "1"]}],
                        },
                    }
                ).encode("utf-8")
            elif parsed.path == "/api/search":
                body = json.dumps(
                    {
                        "traces": [
                            {
                                "traceID": "abcdef1234567890",
                                "rootServiceName": "verl-worker",
                                "rootTraceName": "actor_step",
                                "spanSets": [
                                    {
                                        "spans": [
                                            {
                                                "spanID": "1111222233334444",
                                                "name": "actor_step",
                                                "startTimeUnixNano": "1000000000",
                                                "durationNanos": "5000000",
                                                "attributes": [
                                                    {"key": "project", "value": {"stringValue": "e2e-proj"}},
                                                    {
                                                        "key": "experiment_name",
                                                        "value": {"stringValue": "e2e-exp-001"},
                                                    },
                                                ],
                                            }
                                        ]
                                    }
                                ],
                            }
                        ]
                    }
                ).encode("utf-8")
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    mock_httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    mock_port = mock_httpd.server_address[1]
    mock_thread = threading.Thread(target=mock_httpd.serve_forever, daemon=True)
    mock_thread.start()

    mcp_port = _find_free_port()
    token = "e2e-secret-token"
    mcp_url = f"http://127.0.0.1:{mcp_port}/mcp"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "rl_insight.cli",
            "mcp",
            "--host",
            "127.0.0.1",
            "--port",
            str(mcp_port),
            "--prom-url",
            f"http://127.0.0.1:{mock_port}",
            "--tempo-url",
            f"http://127.0.0.1:{mock_port}",
            "--auth-token",
            token,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    def _post_mcp(payload: dict[str, Any], *, auth: str | None) -> tuple[int, dict[str, Any]]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if auth is not None:
            headers["Authorization"] = auth
        req = urllib.request.Request(
            mcp_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with opener.open(req, timeout=5.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                return exc.code, json.loads(raw)
            except json.JSONDecodeError:
                return exc.code, {"raw": raw}

    try:
        # Wait for server to bind
        ready = False
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                raise AssertionError(f"MCP server exited early ({proc.returncode}): {stderr_out}")
            try:
                status, _ = _post_mcp({"jsonrpc": "2.0", "id": 0, "method": "ping"}, auth=None)
                if status == 401:
                    ready = True
                    break
            except Exception:  # noqa: BLE001
                time.sleep(0.15)
        assert ready, "MCP server did not become ready in time"

        # 2) Unauthorized request MUST return 401
        st_unauth, _ = _post_mcp(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            auth="Bearer wrong-token",
        )
        assert st_unauth == 401

        auth_hdr = f"Bearer {token}"

        # 3) initialize
        st_init, res_init = _post_mcp(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "pytest-e2e", "version": "0.1"},
                },
            },
            auth=auth_hdr,
        )
        assert st_init == 200
        assert "result" in res_init

        # 4) tools/list
        st_list, res_list = _post_mcp(
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}},
            auth=auth_hdr,
        )
        assert st_list == 200
        names = {t["name"] for t in res_list["result"]["tools"]}
        assert names == {"list_experiments", "query_metrics", "query_traces"}

        # 5) tools/call -> list_experiments, query_metrics, query_traces
        st_exp, res_exp = _post_mcp(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "list_experiments", "arguments": {}},
            },
            auth=auth_hdr,
        )
        assert st_exp == 200
        exp_data = json.loads(res_exp["result"]["content"][0]["text"])
        assert exp_data["experiments"][0]["project"] == "e2e-proj"
        assert exp_data["experiments"][0]["experiment_name"] == "e2e-exp-001"

        st_met, res_met = _post_mcp(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "query_metrics", "arguments": {"metric": "up"}},
            },
            auth=auth_hdr,
        )
        assert st_met == 200
        met_data = json.loads(res_met["result"]["content"][0]["text"])
        assert met_data["returned_series"] == 1

        st_tr, res_tr = _post_mcp(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "query_traces", "arguments": {"project": "e2e-proj"}},
            },
            auth=auth_hdr,
        )
        assert st_tr == 200
        tr_data = json.loads(res_tr["result"]["content"][0]["text"])
        assert tr_data["returned_traces"] == 1
        assert tr_data["traces"][0]["trace_id"] == "abcdef1234567890"

        # 6) Warning 4: Error contract consistency between MCP and CLI on invalid params
        st_err, res_err = _post_mcp(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "query_metrics",
                    "arguments": {"promql": "up", "project": "e2e-proj"},
                },
            },
            auth=auth_hdr,
        )
        assert st_err == 200
        assert res_err.get("result", {}).get("isError") is True or "error" in res_err
        err_text = json.dumps(res_err)
        assert "cannot be combined" in err_text

        st_budget_err, res_budget_err = _post_mcp(
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "list_experiments",
                    "arguments": {"max_response_bytes": 64},
                },
            },
            auth=auth_hdr,
        )
        assert st_budget_err == 200
        assert res_budget_err.get("result", {}).get("isError") is True or "error" in res_budget_err
        assert "too small" in json.dumps(res_budget_err)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        mock_httpd.shutdown()
        mock_httpd.server_close()
        mock_thread.join(timeout=2)


# ---------------------------------------------------------------------------
# Blocker #3 & Warning 1: Wildcard bind Host allowlist & FastMCP LAN alignment
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bind_host", ["0.0.0.0", "::"])
def test_blocker3_wildcard_bind_enforces_host_allowlist(bind_host: str) -> None:
    app_default = create_http_app(
        host=bind_host,
        auth_token="wildcard-secret",
    )

    # Arbitrary/malicious Host MUST be rejected even with valid Bearer token
    st_evil, _, _ = asyncio.run(
        _call_asgi(
            app_default,
            headers=[
                (b"host", b"evil.attacker.com:18081"),
                (b"authorization", b"Bearer wildcard-secret"),
            ],
        )
    )
    assert st_evil == 403

    # Explicit allowed_hosts permits only listed LAN/custom hosts
    app_lan = create_http_app(
        host=bind_host,
        auth_token="wildcard-secret",
        allowed_hosts=["10.0.0.5", "rl-insight.internal"],
    )
    st_evil2, _, _ = asyncio.run(
        _call_asgi(
            app_lan,
            headers=[
                (b"host", b"evil.attacker.com:18081"),
                (b"authorization", b"Bearer wildcard-secret"),
            ],
        )
    )
    assert st_evil2 == 403

    # Outer-authorized LAN host MUST NOT be rejected by inner FastMCP (Warning 1)
    init_body = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "pytest-lan", "version": "0.1"},
            },
        }
    ).encode("utf-8")

    async def _run_with_lifespan() -> tuple[int, dict[str, str], bytes]:
        # Run ASGI lifespan startup/shutdown so FastMCP/MCPServer task group is initialized
        startup_done = asyncio.Event()
        shutdown_trigger = asyncio.Event()

        async def lifespan_receive() -> dict[str, Any]:
            if not startup_done.is_set():
                return {"type": "lifespan.startup"}
            await shutdown_trigger.wait()
            return {"type": "lifespan.shutdown"}

        async def lifespan_send(msg: dict[str, Any]) -> None:
            if msg["type"] == "lifespan.startup.complete":
                startup_done.set()

        lifespan_task = asyncio.create_task(
            app_lan({"type": "lifespan", "asgi": {"version": "3.0"}}, lifespan_receive, lifespan_send)
        )
        await asyncio.wait_for(startup_done.wait(), timeout=5.0)
        try:
            return await _call_asgi(
                app_lan,
                headers=[
                    (b"host", b"10.0.0.5:18081"),
                    (b"content-type", b"application/json"),
                    (b"accept", b"application/json, text/event-stream"),
                    (b"authorization", b"Bearer wildcard-secret"),
                ],
                body=init_body,
            )
        finally:
            shutdown_trigger.set()
            await asyncio.wait_for(lifespan_task, timeout=5.0)

    st_lan, _, lan_body = asyncio.run(_run_with_lifespan())
    assert st_lan == 200, f"Expected 200 for allowed LAN host, got {st_lan}: {lan_body!r}"
    assert "result" in json.loads(lan_body.decode("utf-8"))


def test_warning4_cli_error_contract_matches_mcp(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["query", "metrics", "--promql", "up", "--project", "p1"])
    assert rc == 1
    assert "cannot be combined" in capsys.readouterr().err

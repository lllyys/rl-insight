# Copyright (c) 2026 verl-project authors.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

"""Thin streamable-http MCP server shell delegating all logic to rl_insight.query."""

from __future__ import annotations

import hmac
import json
import urllib.parse
from collections.abc import Iterable
from typing import Any

from ..query import DEFAULT_MAX_RESPONSE_BYTES, QueryClient, is_loopback_host

DEFAULT_MCP_HOST = "127.0.0.1"
DEFAULT_MCP_PORT = 18081
DEFAULT_MCP_PATH = "/mcp"


def validate_bind_security(*, host: str, auth_token: str | None) -> None:
    """Enforce B4 bind-address security: non-loopback binds unconditionally require --auth-token."""
    if is_loopback_host(host) or (auth_token and auth_token.strip()):
        return
    raise ValueError(
        f"Refusing to bind non-loopback address {host!r} without --auth-token. "
        "Provide --auth-token <secret>."
    )


def _extract_host_only(header_value: str) -> str:
    """Extract lowercase hostname without port from a Host header."""
    val = header_value.strip().lower()
    if not val:
        return ""
    if val.startswith("["):
        end = val.find("]")
        return val[1:end] if end != -1 else val
    return val.split(":", 1)[0]


class _SecurityASGIMiddleware:
    """Per-request Bearer auth + Host/Origin header validation middleware (B4)."""

    def __init__(
        self,
        app: Any,
        *,
        bind_host: str,
        auth_token: str | None = None,
        allowed_hosts: Iterable[str] | None = None,
        allowed_origins: Iterable[str] | None = None,
    ) -> None:
        self.app = app
        self.bind_host = bind_host
        self.auth_token = auth_token.strip() if auth_token else None
        self.allowed_hosts = {
            h.strip().lower().strip("[]") for h in (allowed_hosts or []) if h.strip()
        }
        self.allowed_origins = {
            o.strip().lower().rstrip("/") for o in (allowed_origins or []) if o.strip()
        }

    def _is_host_allowed(self, host_header: str) -> bool:
        hostname = _extract_host_only(host_header)
        if not hostname:
            return False
        if is_loopback_host(hostname):
            return True
        bind_norm = self.bind_host.strip().lower().strip("[]")
        return (
            bind_norm not in {"0.0.0.0", "::"} and hostname == bind_norm
        ) or hostname in self.allowed_hosts

    def _is_origin_allowed(self, origin_header: str) -> bool:
        cleaned = origin_header.strip().lower().rstrip("/")
        if cleaned in self.allowed_origins:
            return True
        parsed = urllib.parse.urlparse(cleaned)
        return parsed.scheme in {"http", "https"} and is_loopback_host(parsed.hostname)

    async def _send_json_error(self, send: Any, status: int, message: str) -> None:
        body = json.dumps({"error": message}).encode("utf-8")
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
        ]
        if status == 401:
            headers.append((b"www-authenticate", b"Bearer"))
        await send(
            {"type": "http.response.start", "status": status, "headers": headers}
        )
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        headers_map = {
            k.decode("latin-1").lower(): v.decode("latin-1")
            for k, v in (scope.get("headers") or [])
        }
        host_hdr = headers_map.get("host", "")
        if not self._is_host_allowed(host_hdr):
            await self._send_json_error(
                send, 403, f"Forbidden Host header: {host_hdr!r}"
            )
            return
        origin_hdr = headers_map.get("origin")
        if origin_hdr is not None and not self._is_origin_allowed(origin_hdr):
            await self._send_json_error(
                send, 403, f"Forbidden Origin header: {origin_hdr!r}"
            )
            return
        if self.auth_token:
            auth_hdr = headers_map.get("authorization", "")
            provided = auth_hdr[7:] if auth_hdr.startswith("Bearer ") else ""
            if not provided or not hmac.compare_digest(provided, self.auth_token):
                await self._send_json_error(
                    send, 401, "Unauthorized: invalid or missing Bearer token"
                )
                return
        await self.app(scope, receive, send)


def _dump_compact_json(payload: dict[str, Any]) -> str:
    """Serialize payload as compact UTF-8 JSON so FastMCP does not re-indent past 32 KiB."""
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _create_mcp_server(
    client: QueryClient, *, host: str = DEFAULT_MCP_HOST, path: str = DEFAULT_MCP_PATH
) -> Any:
    """Create a FastMCP (mcp v1) server delegating all tool calls to *client*."""
    from mcp.server.fastmcp import FastMCP
    from mcp.server.transport_security import TransportSecuritySettings

    # Outer _SecurityASGIMiddleware is the single authoritative Host/Origin enforcer;
    # disable FastMCP's internal loopback-only check so outer-authorized LAN hosts pass.
    mcp = FastMCP(
        name="rl-insight",
        host=host,
        stateless_http=True,
        json_response=True,
        streamable_http_path=path,
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=False
        ),
    )

    def _call(method: str, bound_locals: dict[str, Any]) -> str:
        kwargs = {k: v for k, v in bound_locals.items() if k not in {"client", "_call"}}
        return _dump_compact_json(getattr(client, method)(**kwargs))

    @mcp.tool(
        name="list_experiments",
        description="Discover distinct (project, experiment_name) pairs from Prometheus and Tempo (read-only).",
    )
    def list_experiments(
        project: str | None = None,
        experiment_name: str | None = None,
        lookback_hours: float = 168.0,
        start: float | str | None = None,
        end: float | str | None = None,
        limit: int = 100,
        timeout: float | None = None,
        max_response_bytes: int | None = None,
    ) -> str:
        return _call("list_experiments", locals())

    @mcp.tool(
        name="query_metrics",
        description="Query Prometheus metrics (read-only). Provide exactly one of 'metric', 'promql', or 'discover_pattern'.",
    )
    def query_metrics(
        metric: str | None = None,
        promql: str | None = None,
        discover_pattern: str | None = None,
        project: str | None = None,
        experiment_name: str | None = None,
        mode: str | None = None,
        time: float | str | None = None,
        start: float | str | None = None,
        end: float | str | None = None,
        lookback_seconds: float | None = None,
        step: float | str | None = None,
        max_points: int = 120,
        max_series: int = 20,
        max_window_seconds: float = 7 * 24 * 3600,
        limit: int = 100,
        timeout: float | None = None,
        max_response_bytes: int | None = None,
    ) -> str:
        return _call("query_metrics", locals())

    @mcp.tool(
        name="query_traces",
        description="Query Tempo traces by trace_id or TraceQL/filters (read-only).",
    )
    def query_traces(
        trace_id: str | None = None,
        traceql: str | None = None,
        project: str | None = None,
        experiment_name: str | None = None,
        span_name: str | None = None,
        trace_segment: str | None = None,
        global_step: int | None = None,
        metric_name: str | None = None,
        service_name: str | None = None,
        start: float | str | None = None,
        end: float | str | None = None,
        lookback_seconds: float | None = None,
        limit: int = 20,
        spss: int = 3,
        max_spans: int = 50,
        max_attr_chars: int = 256,
        timeout: float | None = None,
        max_response_bytes: int | None = None,
    ) -> str:
        return _call("query_traces", locals())

    return mcp


def create_http_app(
    *,
    prometheus_url: str = "http://127.0.0.1:9090",
    tempo_url: str = "http://127.0.0.1:3200",
    host: str = DEFAULT_MCP_HOST,
    path: str = DEFAULT_MCP_PATH,
    auth_token: str | None = None,
    allowed_hosts: Iterable[str] | None = None,
    allowed_origins: Iterable[str] | None = None,
    timeout: float = 15.0,
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
) -> Any:
    """Build the secured streamable-http ASGI app for RL-Insight MCP."""
    validate_bind_security(host=host, auth_token=auth_token)
    client = QueryClient(
        prometheus_url=prometheus_url,
        tempo_url=tempo_url,
        timeout=timeout,
        max_response_bytes=max_response_bytes,
    )
    mcp = _create_mcp_server(client, host=host, path=path)
    return _SecurityASGIMiddleware(
        mcp.streamable_http_app(),
        bind_host=host,
        auth_token=auth_token,
        allowed_hosts=allowed_hosts,
        allowed_origins=allowed_origins,
    )


def serve_http(
    *,
    prometheus_url: str = "http://127.0.0.1:9090",
    tempo_url: str = "http://127.0.0.1:3200",
    host: str = DEFAULT_MCP_HOST,
    port: int = DEFAULT_MCP_PORT,
    path: str = DEFAULT_MCP_PATH,
    auth_token: str | None = None,
    allowed_hosts: Iterable[str] | None = None,
    allowed_origins: Iterable[str] | None = None,
    timeout: float = 15.0,
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
) -> int:
    """Run the streamable-http MCP server via uvicorn."""
    import uvicorn

    app = create_http_app(
        prometheus_url=prometheus_url,
        tempo_url=tempo_url,
        host=host,
        path=path,
        auth_token=auth_token,
        allowed_hosts=allowed_hosts,
        allowed_origins=allowed_origins,
        timeout=timeout,
        max_response_bytes=max_response_bytes,
    )
    uvicorn.run(app, host=host, port=int(port), log_level="info")
    return 0

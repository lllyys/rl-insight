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

"""Thin streamable-http MCP server shell delegating all logic to rl_insight.query."""

from __future__ import annotations

import hmac
import inspect
import json
import logging
import urllib.parse
from collections.abc import Iterable
from typing import Any

from ..query import DEFAULT_MAX_RESPONSE_BYTES, QueryClient, ReadOnlyBackendError, is_loopback_host

logger = logging.getLogger(__name__)

DEFAULT_MCP_HOST = "127.0.0.1"
DEFAULT_MCP_PORT = 18081
DEFAULT_MCP_PATH = "/mcp"


def validate_bind_security(
    *,
    host: str,
    auth_token: str | None,
    allow_insecure_no_auth: bool = False,
) -> None:
    """Enforce B5 bind-address security rules.

    Any non-loopback bind address (including 0.0.0.0, ::, LAN IPs) MUST require
    ``--auth-token`` unless ``--allow-insecure-no-auth`` is explicitly set (with a
    prominent startup WARNING).
    """
    if is_loopback_host(host):
        return
    if auth_token and auth_token.strip():
        return
    if allow_insecure_no_auth:
        logger.warning(
            "SECURITY WARNING: Binding RL-Insight MCP server to non-loopback address %r "
            "WITHOUT authentication (--allow-insecure-no-auth). Do not expose to untrusted networks!",
            host,
        )
        return
    raise ValueError(
        f"Refusing to bind non-loopback address {host!r} without --auth-token. "
        "Provide --auth-token <secret> (recommended) or explicitly pass --allow-insecure-no-auth."
    )


def _extract_host_only(header_value: str) -> str:
    """Extract lowercase hostname without port from a Host header or URL netloc."""
    val = header_value.strip().lower()
    if not val:
        return ""
    if val.startswith("["):
        end = val.find("]")
        if end != -1:
            return val[1:end]
        return val
    if ":" in val:
        return val.split(":", 1)[0]
    return val


class _SecurityASGIMiddleware:
    """Per-request Bearer auth + Host/Origin header validation middleware (B5)."""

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
        self.allowed_hosts = {h.strip().lower().strip("[]") for h in (allowed_hosts or []) if h.strip()}
        self.allowed_origins = {o.strip().lower().rstrip("/") for o in (allowed_origins or []) if o.strip()}

    def _is_host_allowed(self, host_header: str) -> bool:
        hostname = _extract_host_only(host_header)
        if not hostname:
            return False
        if is_loopback_host(hostname):
            return True
        bind_norm = self.bind_host.strip().lower().strip("[]")
        if bind_norm not in {"0.0.0.0", "::"} and hostname == bind_norm:
            return True
        if hostname in self.allowed_hosts:
            return True
        return False

    def _is_origin_allowed(self, origin_header: str) -> bool:
        cleaned = origin_header.strip().lower().rstrip("/")
        if cleaned in self.allowed_origins:
            return True
        parsed = urllib.parse.urlparse(cleaned)
        if parsed.scheme in {"http", "https"} and is_loopback_host(parsed.hostname):
            return True
        return False

    async def _send_json_error(self, send: Any, status: int, message: str) -> None:
        body = json.dumps({"error": message}).encode("utf-8")
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
        ]
        if status == 401:
            headers.append((b"www-authenticate", b"Bearer"))
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        headers_map: dict[str, str] = {}
        for raw_k, raw_v in scope.get("headers") or []:
            headers_map[raw_k.decode("latin-1").lower()] = raw_v.decode("latin-1")

        # 1) Validate Host header
        host_hdr = headers_map.get("host", "")
        if not self._is_host_allowed(host_hdr):
            await self._send_json_error(send, 403, f"Forbidden Host header: {host_hdr!r}")
            return

        # 2) Validate Origin header if present
        origin_hdr = headers_map.get("origin")
        if origin_hdr is not None and not self._is_origin_allowed(origin_hdr):
            await self._send_json_error(send, 403, f"Forbidden Origin header: {origin_hdr!r}")
            return

        # 3) Per-request Bearer auth check (constant-time hmac.compare_digest)
        if self.auth_token:
            auth_hdr = headers_map.get("authorization", "")
            prefix = "Bearer "
            provided = auth_hdr[len(prefix) :] if auth_hdr.startswith(prefix) else ""
            if not provided or not hmac.compare_digest(provided, self.auth_token):
                await self._send_json_error(send, 401, "Unauthorized: invalid or missing Bearer token")
                return

        await self.app(scope, receive, send)


def create_mcp_server(
    client: QueryClient,
    *,
    host: str = DEFAULT_MCP_HOST,
    path: str = DEFAULT_MCP_PATH,
) -> Any:
    """Create an MCPServer (mcp v2) or FastMCP (mcp v1) delegating all calls to *client*."""
    try:
        from mcp.server.mcpserver import MCPServer

        mcp = MCPServer(name="rl-insight")
        mcp._rl_insight_sdk_major = 2  # type: ignore[attr-defined]
    except ImportError:
        from mcp.server.fastmcp import FastMCP

        fastmcp_kwargs: dict[str, Any] = {
            "name": "rl-insight",
            "stateless_http": True,
            "json_response": True,
            "streamable_http_path": path,
        }
        init_params = inspect.signature(FastMCP.__init__).parameters
        if "host" in init_params:
            fastmcp_kwargs["host"] = host
        if "transport_security" in init_params:
            try:
                from mcp.server.transport_security import TransportSecuritySettings

                # Outer _SecurityASGIMiddleware is the single authoritative Host/Origin
                # allowlist enforcer; disable FastMCP's internal loopback-only check so
                # outer-authorized LAN/custom hosts are not rejected inside FastMCP.
                fastmcp_kwargs["transport_security"] = TransportSecuritySettings(
                    enable_dns_rebinding_protection=False
                )
            except ImportError:
                pass
        mcp = FastMCP(**fastmcp_kwargs)
        mcp._rl_insight_sdk_major = 1  # type: ignore[attr-defined]

    tool_error_cls: type[Exception] | None = None
    if getattr(mcp, "_rl_insight_sdk_major", 2) >= 2:
        try:
            from mcp.server.mcpserver.exceptions import ToolError

            tool_error_cls = ToolError
        except ImportError:
            tool_error_cls = None

    def _call_tool(fn: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            return fn(**kwargs)
        except (ValueError, ReadOnlyBackendError) as exc:
            if tool_error_cls is not None:
                raise tool_error_cls(str(exc)) from exc
            raise

    @mcp.tool(
        name="list_experiments",
        description=(
            "Discover distinct (project, experiment_name) pairs from Prometheus and Tempo (read-only)."
        ),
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
    ) -> dict[str, Any]:
        return _call_tool(
            client.list_experiments,
            project=project,
            experiment_name=experiment_name,
            lookback_hours=lookback_hours,
            start=start,
            end=end,
            limit=limit,
            timeout=timeout,
            max_response_bytes=max_response_bytes,
        )

    @mcp.tool(
        name="query_metrics",
        description=(
            "Query Prometheus metrics (read-only). Provide exactly one of "
            "'metric', 'promql', or 'discover_pattern'."
        ),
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
    ) -> dict[str, Any]:
        return _call_tool(
            client.query_metrics,
            metric=metric,
            promql=promql,
            discover_pattern=discover_pattern,
            project=project,
            experiment_name=experiment_name,
            mode=mode,
            time=time,
            start=start,
            end=end,
            lookback_seconds=lookback_seconds,
            step=step,
            max_points=max_points,
            max_series=max_series,
            max_window_seconds=max_window_seconds,
            limit=limit,
            timeout=timeout,
            max_response_bytes=max_response_bytes,
        )

    @mcp.tool(
        name="query_traces",
        description=(
            "Query Tempo traces by trace_id or TraceQL/filters, with optional lane aggregation (read-only)."
        ),
    )
    def query_traces(
        trace_id: str | None = None,
        traceql: str | None = None,
        project: str | None = None,
        experiment_name: str | None = None,
        span_name: str | None = None,
        trace_segment: str | None = None,
        trace_source: str | None = None,
        global_step: int | None = None,
        global_steps: int | str | None = None,
        metric_name: str | None = None,
        service_name: str | None = None,
        start: float | str | None = None,
        end: float | str | None = None,
        lookback_seconds: float | None = None,
        limit: int = 20,
        spss: int = 3,
        max_spans: int = 50,
        max_attr_chars: int = 256,
        aggregate_lanes: bool = False,
        timeout: float | None = None,
        max_response_bytes: int | None = None,
    ) -> dict[str, Any]:
        return _call_tool(
            client.query_traces,
            trace_id=trace_id,
            traceql=traceql,
            project=project,
            experiment_name=experiment_name,
            span_name=span_name,
            trace_segment=trace_segment,
            trace_source=trace_source,
            global_step=global_step,
            global_steps=global_steps,
            metric_name=metric_name,
            service_name=service_name,
            start=start,
            end=end,
            lookback_seconds=lookback_seconds,
            limit=limit,
            spss=spss,
            max_spans=max_spans,
            max_attr_chars=max_attr_chars,
            aggregate_lanes=aggregate_lanes,
            timeout=timeout,
            max_response_bytes=max_response_bytes,
        )

    return mcp


def create_http_app(
    *,
    prometheus_url: str = "http://127.0.0.1:9090",
    tempo_url: str = "http://127.0.0.1:3200",
    host: str = DEFAULT_MCP_HOST,
    path: str = DEFAULT_MCP_PATH,
    auth_token: str | None = None,
    allow_insecure_no_auth: bool = False,
    allowed_hosts: Iterable[str] | None = None,
    allowed_origins: Iterable[str] | None = None,
    timeout: float = 15.0,
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
) -> Any:
    """Build the secured streamable-http ASGI app for RL-Insight MCP."""
    validate_bind_security(
        host=host,
        auth_token=auth_token,
        allow_insecure_no_auth=allow_insecure_no_auth,
    )
    client = QueryClient(
        prometheus_url=prometheus_url,
        tempo_url=tempo_url,
        timeout=timeout,
        max_response_bytes=max_response_bytes,
    )
    mcp = create_mcp_server(client, host=host, path=path)
    sdk_major = getattr(mcp, "_rl_insight_sdk_major", 2)
    if sdk_major >= 2:
        inner_app = mcp.streamable_http_app(
            streamable_http_path=path,
            stateless_http=True,
            json_response=True,
            host=host,
        )
    else:
        inner_app = mcp.streamable_http_app()
    return _SecurityASGIMiddleware(
        inner_app,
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
    allow_insecure_no_auth: bool = False,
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
        allow_insecure_no_auth=allow_insecure_no_auth,
        allowed_hosts=allowed_hosts,
        allowed_origins=allowed_origins,
        timeout=timeout,
        max_response_bytes=max_response_bytes,
    )
    uvicorn.run(app, host=host, port=int(port), log_level="info")
    return 0

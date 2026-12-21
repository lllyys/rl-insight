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

"""Strictly read-only HTTP clients for Prometheus and Tempo (stdlib only)."""

from __future__ import annotations

import ipaddress
import json
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

MAX_UPSTREAM_RESPONSE_BYTES = 10 * 1024 * 1024  # 10 MiB hard cap (B4)
_READ_CHUNK_BYTES = 64 * 1024

_HEX_TRACE_ID_RE = re.compile(r"^[0-9a-fA-F]{16,32}$")
_PROM_LABEL_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")

# Strictly 5 read-only endpoint families across Prometheus & Tempo (B5):
#   Prometheus: /api/v1/series, /api/v1/query, /api/v1/query_range, /api/v1/label/<name>/values
#   Tempo:      /api/search, /api/traces/<trace_id>
_ALLOWED_PROM_PATHS = frozenset(
    {
        "/api/v1/series",
        "/api/v1/query",
        "/api/v1/query_range",
    }
)
_ALLOWED_PROM_LABEL_VALUES_RE = re.compile(r"^/api/v1/label/[a-zA-Z_][a-zA-Z0-9_]*/values$")

_ALLOWED_TEMPO_PATHS = frozenset({"/api/search"})
_ALLOWED_TEMPO_TRACE_RE = re.compile(r"^/api/traces/[0-9a-fA-F]{16,32}$")


class ReadOnlyBackendError(RuntimeError):
    """Raised when a read-only backend request fails or violates guardrails."""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Disable all HTTP 3xx auto-redirects (B5)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001, D401
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"HTTP redirect ({code}) blocked by read-only policy",
            headers,
            fp,
        )


def is_loopback_host(host: str | None) -> bool:
    """Return True if *host* is localhost or a loopback IPv4/IPv6 address."""
    if not host:
        return False
    cleaned = host.strip().lower().strip("[]")
    if cleaned == "localhost":
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def validate_base_url(url: str, name: str) -> str:
    """Validate and normalize an http(s) backend base URL."""
    cleaned = url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"{name} must be a valid http:// or https:// URL, got {url!r}")
    if parsed.params or parsed.query or parsed.fragment:
        raise ValueError(f"{name} must not contain query/fragment components, got {url!r}")
    return cleaned


def _build_opener(base_url: str) -> urllib.request.OpenerDirector:
    """Build opener with redirects disabled and loopback proxy bypass (B5)."""
    host = urllib.parse.urlparse(base_url).hostname
    handlers: list[Any] = [_NoRedirectHandler()]
    if is_loopback_host(host):
        handlers.append(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener(*handlers)


def _read_bounded_body(resp: Any, max_bytes: int, *, name: str, path: str) -> bytes:
    """Read HTTP response body with Content-Length pre-check and streaming cap (B4)."""
    content_length_hdr = resp.headers.get("Content-Length") if resp.headers else None
    if content_length_hdr is not None:
        try:
            declared = int(str(content_length_hdr).strip())
        except ValueError:
            declared = -1
        if declared > max_bytes:
            raise ReadOnlyBackendError(
                f"[{name}] upstream response Content-Length {declared} exceeds "
                f"hard cap of {max_bytes} bytes for GET {path}"
            )

    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = resp.read(min(_READ_CHUNK_BYTES, max_bytes - total + 1))
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise ReadOnlyBackendError(
                f"[{name}] upstream response body exceeded hard cap of "
                f"{max_bytes} bytes for GET {path}"
            )
        chunks.append(chunk)
    return b"".join(chunks)


class _ReadOnlyHTTPClient:
    """Base GET-only JSON HTTP client with strict allowlist, no-redirect, and size caps."""

    def __init__(
        self,
        base_url: str,
        *,
        name: str,
        timeout: float = 15.0,
        max_upstream_bytes: int = MAX_UPSTREAM_RESPONSE_BYTES,
    ) -> None:
        self.base_url = validate_base_url(base_url, name)
        self.name = name
        self.timeout = max(0.5, min(float(timeout), 120.0))
        self.max_upstream_bytes = max(1024, int(max_upstream_bytes))
        self._opener = _build_opener(self.base_url)

    def _is_path_allowed(self, path: str) -> bool:
        raise NotImplementedError

    def get_json(
        self,
        path: str,
        params: list[tuple[str, str]] | dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Execute a strictly read-only HTTP GET request and decode JSON."""
        decoded_path = urllib.parse.unquote(path)
        if (
            not path.startswith("/")
            or ".." in path
            or ".." in decoded_path
            or "\\" in path
            or not self._is_path_allowed(path)
        ):
            raise ReadOnlyBackendError(
                f"[{self.name}] blocked disallowed read-only path: {path!r}"
            )

        url = f"{self.base_url}{path}"
        if params:
            pairs: list[tuple[str, str]] = []
            if isinstance(params, dict):
                for key, value in params.items():
                    if value is None:
                        continue
                    if isinstance(value, (list, tuple)):
                        for item in value:
                            pairs.append((str(key), str(item)))
                    else:
                        pairs.append((str(key), str(value)))
            else:
                pairs = [(str(k), str(v)) for k, v in params if v is not None]
            if pairs:
                url = f"{url}?{urllib.parse.urlencode(pairs, doseq=True)}"

        req = urllib.request.Request(
            url,
            method="GET",
            headers={"Accept": "application/json", "User-Agent": "rl-insight-query/0.1"},
        )
        eff_timeout = (
            self.timeout
            if timeout is None
            else max(0.5, min(float(timeout), self.timeout))
        )
        try:
            with self._opener.open(req, timeout=eff_timeout) as resp:
                status = getattr(resp, "status", None) or resp.getcode()
                if status is not None and 300 <= int(status) < 400:
                    raise ReadOnlyBackendError(
                        f"[{self.name}] HTTP redirect ({status}) blocked for GET {path}"
                    )
                raw = _read_bounded_body(
                    resp, self.max_upstream_bytes, name=self.name, path=path
                )
        except ReadOnlyBackendError:
            raise
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read(512).decode("utf-8", errors="replace").strip()
            except Exception:  # noqa: BLE001
                body = ""
            raise ReadOnlyBackendError(
                f"[{self.name}] HTTP {exc.code} for GET {path}: {body or exc.reason}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as exc:
            raise ReadOnlyBackendError(
                f"[{self.name}] request failed for GET {path}: {exc}"
            ) from exc

        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ReadOnlyBackendError(
                f"[{self.name}] invalid JSON response from GET {path}: {exc}"
            ) from exc

        if not isinstance(payload, dict):
            raise ReadOnlyBackendError(
                f"[{self.name}] expected JSON object from GET {path}, got {type(payload).__name__}"
            )
        return payload


class PrometheusReadOnlyClient(_ReadOnlyHTTPClient):
    """Read-only Prometheus HTTP API v1 client."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 15.0,
        max_upstream_bytes: int = MAX_UPSTREAM_RESPONSE_BYTES,
    ) -> None:
        super().__init__(
            base_url,
            name="prometheus",
            timeout=timeout,
            max_upstream_bytes=max_upstream_bytes,
        )

    def _is_path_allowed(self, path: str) -> bool:
        return path in _ALLOWED_PROM_PATHS or bool(
            _ALLOWED_PROM_LABEL_VALUES_RE.match(path)
        )

    def _unwrap(self, payload: dict[str, Any], path: str) -> Any:
        if payload.get("status") != "success":
            err_type = payload.get("errorType", "unknown")
            err_msg = payload.get("error", "Prometheus query failed")
            raise ReadOnlyBackendError(f"[prometheus] {err_type} on {path}: {err_msg}")
        return payload.get("data")

    def series(
        self,
        matchers: list[str],
        *,
        start: float | None = None,
        end: float | None = None,
        limit: int | None = None,
        timeout: float | None = None,
    ) -> list[dict[str, str]]:
        params: list[tuple[str, str]] = [("match[]", m) for m in matchers]
        if start is not None:
            params.append(("start", str(start)))
        if end is not None:
            params.append(("end", str(end)))
        if limit is not None:
            params.append(("limit", str(limit)))
        data = self._unwrap(
            self.get_json("/api/v1/series", params=params, timeout=timeout),
            "/api/v1/series",
        )
        return data if isinstance(data, list) else []

    def label_values(
        self,
        label_name: str,
        *,
        matchers: list[str] | None = None,
        start: float | None = None,
        end: float | None = None,
        timeout: float | None = None,
    ) -> list[str]:
        if not _PROM_LABEL_NAME_RE.match(label_name):
            raise ValueError(f"invalid Prometheus label name: {label_name!r}")
        params: list[tuple[str, str]] = []
        for matcher in matchers or []:
            params.append(("match[]", matcher))
        if start is not None:
            params.append(("start", str(start)))
        if end is not None:
            params.append(("end", str(end)))
        path = f"/api/v1/label/{label_name}/values"
        data = self._unwrap(
            self.get_json(path, params=params, timeout=timeout),
            path,
        )
        return [str(v) for v in data] if isinstance(data, list) else []

    def query(
        self,
        promql: str,
        *,
        query_time: float | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"query": promql}
        if query_time is not None:
            params["time"] = query_time
        data = self._unwrap(
            self.get_json("/api/v1/query", params=params, timeout=timeout),
            "/api/v1/query",
        )
        return data if isinstance(data, dict) else {}

    def query_range(
        self,
        promql: str,
        *,
        start: float,
        end: float,
        step: str | float,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        params = {
            "query": promql,
            "start": start,
            "end": end,
            "step": step,
        }
        data = self._unwrap(
            self.get_json("/api/v1/query_range", params=params, timeout=timeout),
            "/api/v1/query_range",
        )
        return data if isinstance(data, dict) else {}


class TempoReadOnlyClient(_ReadOnlyHTTPClient):
    """Read-only Tempo HTTP API client."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 15.0,
        max_upstream_bytes: int = MAX_UPSTREAM_RESPONSE_BYTES,
    ) -> None:
        super().__init__(
            base_url,
            name="tempo",
            timeout=timeout,
            max_upstream_bytes=max_upstream_bytes,
        )

    def _is_path_allowed(self, path: str) -> bool:
        return path in _ALLOWED_TEMPO_PATHS or bool(_ALLOWED_TEMPO_TRACE_RE.match(path))

    def search(
        self,
        traceql: str,
        *,
        start: int | None = None,
        end: int | None = None,
        limit: int = 20,
        spss: int = 3,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "q": traceql,
            "limit": int(limit),
            "spss": int(spss),
        }
        if start is not None:
            params["start"] = int(start)
        if end is not None:
            params["end"] = int(end)
        return self.get_json("/api/search", params=params, timeout=timeout)

    def get_trace(
        self,
        trace_id: str,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        cleaned = trace_id.strip()
        if not _HEX_TRACE_ID_RE.match(cleaned):
            raise ValueError(
                f"trace_id must be a 16-32 character hexadecimal string, got {trace_id!r}"
            )
        return self.get_json(f"/api/traces/{cleaned}", timeout=timeout)

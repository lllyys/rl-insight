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

"""Unit tests for rl_insight.query stdlib read-only query core."""

from __future__ import annotations

import http.server
import json
import threading
import urllib.parse
from typing import Any

import pytest

from rl_insight.query import (
    DEFAULT_MAX_RESPONSE_BYTES,
    QueryClient,
    ReadOnlyBackendError,
    encode_json_bytes,
    enforce_json_budget,
    is_loopback_host,
)


class _MockBackendServer:
    """Lightweight stdlib HTTP server for testing Prometheus/Tempo read-only clients."""

    def __init__(self, handler_fn) -> None:
        self._handler_fn = handler_fn
        self.requests: list[tuple[str, str, dict[str, list[str]]]] = []
        outer = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                params = urllib.parse.parse_qs(parsed.query)
                outer.requests.append(("GET", parsed.path, params))
                status, headers, body = outer._handler_fn(parsed.path, params)
                self.send_response(status)
                for k, v in headers.items():
                    if v is not None:
                        self.send_header(k, v)
                if "Content-Length" not in headers and body is not None:
                    self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2)


# ---------------------------------------------------------------------------
# Gate 1 (B1): Cross-project same-name experiments & Tempo span.* alignment
# ---------------------------------------------------------------------------
def test_gate1_cross_project_experiments_and_suffix_preservation() -> None:
    def prom_handler(path: str, params: dict[str, list[str]]):
        if path == "/api/v1/series":
            payload = {
                "status": "success",
                "data": [
                    {"project": "proj-a", "experiment_name": "run-01-20261221_1000"},
                    {"project": "proj-b", "experiment_name": "run-01-20261221_1000"},
                ],
            }
            return 200, {"Content-Type": "application/json"}, json.dumps(payload).encode("utf-8")
        return 404, {}, b"{}"

    def tempo_handler(path: str, params: dict[str, list[str]]):
        if path == "/api/search":
            q = params.get("q", [""])[0]
            assert "span.project" in q
            assert "span.experiment_name" in q
            assert "resource.experiment_name" not in q
            payload = {
                "traces": [
                    {
                        "traceID": "aaaaaaaaaaaaaaaa",
                        "spanSets": [
                            {
                                "spans": [
                                    {
                                        "spanID": "1111111111111111",
                                        "attributes": [
                                            {"key": "project", "value": {"stringValue": "proj-a"}},
                                            {
                                                "key": "experiment_name",
                                                "value": {"stringValue": "run-01-20261221_1000"},
                                            },
                                        ],
                                    }
                                ]
                            }
                        ],
                    }
                ]
            }
            return 200, {"Content-Type": "application/json"}, json.dumps(payload).encode("utf-8")
        return 404, {}, b"{}"

    prom = _MockBackendServer(prom_handler)
    tempo = _MockBackendServer(tempo_handler)
    try:
        client = QueryClient(prometheus_url=prom.base_url, tempo_url=tempo.base_url)
        res = client.list_experiments()
        exps = {(e["project"], e["experiment_name"]): e for e in res["experiments"]}
        assert ("proj-a", "run-01-20261221_1000") in exps
        assert ("proj-b", "run-01-20261221_1000") in exps
        assert exps[("proj-a", "run-01-20261221_1000")]["sources"] == ["prometheus", "tempo"]
        assert exps[("proj-b", "run-01-20261221_1000")]["sources"] == ["prometheus"]
    finally:
        prom.close()
        tempo.close()


def test_b1_single_source_degradation_and_both_failed() -> None:
    def prom_ok(path: str, params: dict[str, list[str]]):
        return (
            200,
            {"Content-Type": "application/json"},
            json.dumps({"status": "success", "data": [{"project": "p1", "experiment_name": "e1"}]}).encode(),
        )

    def fail_500(path: str, params: dict[str, list[str]]):
        return 500, {"Content-Type": "text/plain"}, b"boom"

    prom = _MockBackendServer(prom_ok)
    tempo = _MockBackendServer(fail_500)
    try:
        client = QueryClient(prometheus_url=prom.base_url, tempo_url=tempo.base_url)
        res = client.list_experiments()
        assert res["source_status"] == {"prometheus": "ok", "tempo": "error"}
        assert len(res["experiments"]) == 1
        assert res["warnings"]
    finally:
        prom.close()
        tempo.close()

    prom_bad = _MockBackendServer(fail_500)
    tempo_bad = _MockBackendServer(fail_500)
    try:
        client = QueryClient(prometheus_url=prom_bad.base_url, tempo_url=tempo_bad.base_url)
        with pytest.raises(ReadOnlyBackendError, match="Both Prometheus and Tempo failed"):
            client.list_experiments()
    finally:
        prom_bad.close()
        tempo_bad.close()


# ---------------------------------------------------------------------------
# Gate 4 (B2): Zero-duration metric_log events
# ---------------------------------------------------------------------------
def test_gate4_metric_log_filtering_and_detail_recognition() -> None:
    def tempo_handler(path: str, params: dict[str, list[str]]):
        if path == "/api/search":
            q = params.get("q", [""])[0]
            assert 'span."metric.name" = "loss"' in q
            assert "span.global_step = 42" in q
            payload = {
                "traces": [
                    {
                        "traceID": "1234567890abcdef",
                        "spanSets": [
                            {
                                "matched": 2,
                                "spans": [
                                    {
                                        "spanID": "s_metric",
                                        "name": "metric_log",
                                        "startTimeUnixNano": "1000000000",
                                        "durationNanos": "0",
                                        "attributes": [
                                            {"key": "monitor.trace_segment", "value": {"stringValue": "metric_log"}},
                                            {"key": "metric.name", "value": {"stringValue": "loss"}},
                                            {"key": "global_step", "value": {"intValue": "42"}},
                                            {"key": "project", "value": {"stringValue": "p"}},
                                            {"key": "experiment_name", "value": {"stringValue": "e"}},
                                        ],
                                    },
                                    {
                                        "spanID": "s_work",
                                        "name": "actor_step",
                                        "startTimeUnixNano": "1000000000",
                                        "durationNanos": "10000000",
                                        "attributes": [
                                            {"key": "project", "value": {"stringValue": "p"}},
                                            {"key": "experiment_name", "value": {"stringValue": "e"}},
                                        ],
                                    },
                                ],
                            }
                        ],
                    }
                ]
            }
            return 200, {"Content-Type": "application/json"}, json.dumps(payload).encode("utf-8")
        if path == "/api/traces/1234567890abcdef":
            payload = {
                "batches": [
                    {
                        "resource": {"attributes": []},
                        "scopeSpans": [
                            {
                                "spans": [
                                    {
                                        "traceId": "1234567890abcdef",
                                        "spanId": "s_metric",
                                        "name": "metric_log",
                                        "startTimeUnixNano": "1000000000",
                                        "endTimeUnixNano": "1000000000",
                                        "attributes": [
                                            {"key": "monitor.trace_segment", "value": {"stringValue": "metric_log"}},
                                            {"key": "metric.name", "value": {"stringValue": "loss"}},
                                        ],
                                    },
                                    {
                                        "traceId": "1234567890abcdef",
                                        "spanId": "s_work",
                                        "name": "actor_step",
                                        "startTimeUnixNano": "1000000000",
                                        "endTimeUnixNano": "1010000000",
                                        "attributes": [],
                                    },
                                ]
                            }
                        ],
                    }
                ]
            }
            return 200, {"Content-Type": "application/json"}, json.dumps(payload).encode("utf-8")
        return 404, {}, b"{}"

    tempo = _MockBackendServer(tempo_handler)
    try:
        client = QueryClient(tempo_url=tempo.base_url)
        res_search = client.query_traces(metric_name="loss", global_step=42)
        assert "lanes" not in res_search
        by_id = {sp["span_id"]: sp for sp in res_search["traces"][0]["spans"]}
        assert by_id["s_metric"]["is_metric_log"] is True
        assert by_id["s_work"]["is_metric_log"] is False

        detail = client.query_traces(trace_id="1234567890abcdef")
        detail_by_id = {sp["span_id"]: sp for sp in detail["spans"]}
        assert set(detail_by_id.keys()) == {"s_metric", "s_work"}
        assert detail_by_id["s_metric"]["is_metric_log"] is True
        assert detail_by_id["s_work"]["is_metric_log"] is False
    finally:
        tempo.close()


# ---------------------------------------------------------------------------
# Gate 5 (B4): Upstream HTTP response exceeding 10 MiB (Content-Length + stream)
# ---------------------------------------------------------------------------
def test_gate5_upstream_response_cap_content_length_and_streaming() -> None:
    def handler(path: str, params: dict[str, list[str]]):
        if path == "/api/v1/query":
            return 200, {"Content-Type": "application/json", "Content-Length": str(20 * 1024 * 1024)}, b"{}"
        if path == "/api/v1/series":
            big_body = b'{"status":"success","data":[' + (b'{"a":"' + b"x" * 2000 + b'"},') * 10 + b"{}]}"
            return 200, {"Content-Type": "application/json"}, big_body
        return 404, {}, b"{}"

    srv = _MockBackendServer(handler)
    try:
        client_default = QueryClient(prometheus_url=srv.base_url)
        with pytest.raises(ReadOnlyBackendError, match="Content-Length"):
            client_default.prometheus.query("up")

        client_small = QueryClient(prometheus_url=srv.base_url, max_upstream_bytes=4096)
        with pytest.raises(ReadOnlyBackendError, match="exceeds hard cap|exceeded hard cap"):
            client_small.prometheus.series(["up"])
    finally:
        srv.close()


# ---------------------------------------------------------------------------
# Gate 6 (B4): Chinese UTF-8 budget, tiny budget rejection & 32 KiB hard cap
# ---------------------------------------------------------------------------
def test_gate6_chinese_utf8_json_budget_and_hard_32kib_cap() -> None:
    items = [
        {"project": f"项目-{i}", "experiment_name": f"强化学习训练实验_{i}_" + ("中文测试" * 20)}
        for i in range(40)
    ]
    payload = {
        "experiments": items,
        "total_experiments": len(items),
        "returned_experiments": len(items),
        "truncated": False,
        "truncation_reasons": [],
    }
    budget = 1024
    trimmed = enforce_json_budget(payload, list_key="experiments", max_bytes=budget)
    raw_bytes = encode_json_bytes(trimmed)
    assert len(raw_bytes) <= budget
    assert "response_bytes" not in trimmed
    assert trimmed["truncated"] is True
    assert "response_bytes_budget" in trimmed["truncation_reasons"]
    parsed = json.loads(raw_bytes.decode("utf-8"))
    assert parsed["returned_experiments"] == len(parsed["experiments"])

    # Tiny budget rejected without silent inflation
    with pytest.raises(ValueError, match="too small"):
        enforce_json_budget(
            {"experiments": [{"project": "p", "experiment_name": "x" * 100}]},
            list_key="experiments",
            max_bytes=32,
        )

    with pytest.raises(ValueError, match="positive"):
        QueryClient(max_response_bytes=0)

    # Hard 32 KiB ceiling cannot be exceeded at init or per-call
    client_over = QueryClient(max_response_bytes=DEFAULT_MAX_RESPONSE_BYTES * 4)
    assert client_over.max_response_bytes == DEFAULT_MAX_RESPONSE_BYTES
    assert client_over._resolve_max_bytes(DEFAULT_MAX_RESPONSE_BYTES * 2) == DEFAULT_MAX_RESPONSE_BYTES


# ---------------------------------------------------------------------------
# Gate 9 (B5 & B6): 3xx redirect rejection, path allowlist, PromQL & 7d cap
# ---------------------------------------------------------------------------
def test_gate9_upstream_redirect_rejected_and_path_traversal_blocked() -> None:
    def redirect_handler(path: str, params: dict[str, list[str]]):
        return 302, {"Location": "http://127.0.0.1:9090/api/v1/query"}, b""

    srv = _MockBackendServer(redirect_handler)
    try:
        client = QueryClient(prometheus_url=srv.base_url)
        with pytest.raises(ReadOnlyBackendError, match="302|redirect"):
            client.prometheus.query("up")

        with pytest.raises(ReadOnlyBackendError, match="blocked disallowed"):
            client.prometheus.get_json("/api/v1/admin/tsdb/delete_series")

        with pytest.raises(ReadOnlyBackendError, match="blocked disallowed"):
            client.prometheus.get_json("/api/v1/../admin")
    finally:
        srv.close()


def test_b6_promql_mutual_exclusion_and_7d_window_clamp() -> None:
    seen_params: list[dict[str, list[str]]] = []

    def prom_handler(path: str, params: dict[str, list[str]]):
        if path == "/api/v1/query_range":
            seen_params.append(params)
            return (
                200,
                {"Content-Type": "application/json"},
                json.dumps({"status": "success", "data": {"resultType": "matrix", "result": []}}).encode(),
            )
        return 404, {}, b"{}"

    srv = _MockBackendServer(prom_handler)
    try:
        client = QueryClient(prometheus_url=srv.base_url)
        with pytest.raises(ValueError, match="Exactly one"):
            client.query_metrics()
        with pytest.raises(ValueError, match="Exactly one"):
            client.query_metrics(metric="up", promql="up")
        with pytest.raises(ValueError, match="Exactly one"):
            client.query_metrics(metric="up", discover_pattern=".*")
        with pytest.raises(ValueError, match="cannot be combined"):
            client.query_metrics(promql="rate(http_requests_total[5m])", project="p1")
        with pytest.raises(ValueError, match="cannot be combined"):
            client.query_metrics(promql="up", experiment_name="exp1")

        # 30-day window clamped to 7 days
        end_ts = 1_700_000_000.0
        start_ts = end_ts - 30 * 86400.0
        res = client.query_metrics(metric="up", start=start_ts, end=end_ts)
        assert res["window_clamped"] is True
        assert "time_window_clamped" in res["truncation_reasons"]
        assert res["time_range"]["end"] - res["time_range"]["start"] == pytest.approx(7 * 86400.0)
    finally:
        srv.close()


def test_loopback_detection_ipv4_and_ipv6() -> None:
    assert is_loopback_host("127.0.0.1") is True
    assert is_loopback_host("127.0.0.42") is True
    assert is_loopback_host("::1") is True
    assert is_loopback_host("[::1]") is True
    assert is_loopback_host("localhost") is True
    assert is_loopback_host("0.0.0.0") is False
    assert is_loopback_host("::") is False
    assert is_loopback_host("192.168.1.10") is False


# ---------------------------------------------------------------------------
# Blocker #1 (B1): Full identity preserved before dedup (no suffix collision)
# ---------------------------------------------------------------------------
def test_blocker1_long_identity_not_truncated_before_dedup() -> None:
    prefix = "exp_" + ("x" * 260)
    exp_a = prefix + "_A"
    exp_b = prefix + "_B"

    def prom_handler(path: str, params: dict[str, list[str]]):
        return 200, {"Content-Type": "application/json"}, json.dumps({"status": "success", "data": []}).encode()

    def tempo_handler(path: str, params: dict[str, list[str]]):
        if path == "/api/search":
            payload = {
                "traces": [
                    {
                        "traceID": "aaaa000000000001",
                        "spanSets": [
                            {
                                "spans": [
                                    {
                                        "spanID": "s1",
                                        "name": "rollout",
                                        "startTimeUnixNano": "1000000000",
                                        "durationNanos": "10000000",
                                        "attributes": [
                                            {"key": "project", "value": {"stringValue": "proj-long"}},
                                            {"key": "experiment_name", "value": {"stringValue": exp_a}},
                                        ],
                                    }
                                ]
                            }
                        ],
                    },
                    {
                        "traceID": "bbbb000000000002",
                        "spanSets": [
                            {
                                "spans": [
                                    {
                                        "spanID": "s2",
                                        "name": "rollout",
                                        "startTimeUnixNano": "1000000000",
                                        "durationNanos": "20000000",
                                        "attributes": [
                                            {"key": "project", "value": {"stringValue": "proj-long"}},
                                            {"key": "experiment_name", "value": {"stringValue": exp_b}},
                                        ],
                                    }
                                ]
                            }
                        ],
                    },
                ]
            }
            return 200, {"Content-Type": "application/json"}, json.dumps(payload).encode("utf-8")
        return 404, {}, b"{}"

    prom = _MockBackendServer(prom_handler)
    tempo = _MockBackendServer(tempo_handler)
    try:
        client = QueryClient(prometheus_url=prom.base_url, tempo_url=tempo.base_url)
        res_exps = client.list_experiments()
        returned_names = {e["experiment_name"] for e in res_exps["experiments"]}
        assert returned_names == {exp_a, exp_b}

        # Display attributes on spans are still truncated to max_attr_chars
        res_traces = client.query_traces()
        displayed_attr = res_traces["traces"][0]["spans"][0]["attributes"]["experiment_name"]
        assert "...[truncated:" in displayed_attr
    finally:
        prom.close()
        tempo.close()


# ---------------------------------------------------------------------------
# Tempo 2.6.1 TraceQL | select(...) projection & verbatim custom passthrough
# ---------------------------------------------------------------------------
def test_tempo_traceql_select_projection_and_custom_preservation() -> None:
    seen_queries: list[str] = []

    def tempo_handler(path: str, params: dict[str, list[str]]):
        if path == "/api/search":
            q = params.get("q", [""])[0]
            seen_queries.append(q)
            payload = {
                "traces": [
                    {
                        "traceID": "fedcba9876543210",
                        "spanSets": [
                            {
                                "matched": 2,
                                "spans": [
                                    {
                                        "spanID": "s_metric_zero",
                                        "name": "custom_event",
                                        "startTimeUnixNano": "2000000000",
                                        "durationNanos": "0",
                                        "attributes": [
                                            {"key": "project", "value": {"stringValue": "proj-x"}},
                                            {"key": "experiment_name", "value": {"stringValue": "exp-x"}},
                                            {"key": "metric.name", "value": {"stringValue": "reward/mean"}},
                                        ],
                                    },
                                    {
                                        "spanID": "s_compute",
                                        "name": "step_exec",
                                        "startTimeUnixNano": "2000000000",
                                        "durationNanos": "25000000",
                                        "attributes": [
                                            {"key": "project", "value": {"stringValue": "proj-x"}},
                                            {"key": "experiment_name", "value": {"stringValue": "exp-x"}},
                                        ],
                                    },
                                ],
                            }
                        ],
                    }
                ]
            }
            return 200, {"Content-Type": "application/json"}, json.dumps(payload).encode("utf-8")
        return 404, {}, b"{}"

    tempo = _MockBackendServer(tempo_handler)
    try:
        client = QueryClient(tempo_url=tempo.base_url)

        res_default = client.query_traces()
        q_default = seen_queries[-1]
        assert q_default.startswith("{} | select(")
        for field in (
            "span.project",
            "span.experiment_name",
            "span.lane_id",
            'span."monitor.lane_id"',
            'span."monitor.trace_segment"',
            'span."metric.name"',
            "span.metric_name",
        ):
            assert field in q_default
        assert res_default["traceql"] == q_default

        res_proj = client.query_traces(project="proj-x", start=0, end=10)
        q_proj = seen_queries[-1]
        assert 'span.project = "proj-x"' in q_proj
        assert "| select(" in q_proj
        by_id = {sp["span_id"]: sp for sp in res_proj["traces"][0]["spans"]}
        assert by_id["s_metric_zero"]["is_metric_log"] is True
        assert by_id["s_compute"]["is_metric_log"] is False

        # Custom traceql is ALWAYS passed through verbatim character-for-character
        for custom_query in (
            "{} with(foo=0.5)",
            '{ name = "a | select(b)" }',
            "select(span.project)",
            '{ span.service = "actor" }',
            '  { span.service = "actor" }  ',
            '{ span.project = "proj-x" } | select(span.lane_id, span."metric.name")',
        ):
            res_custom = client.query_traces(traceql=custom_query)
            q_custom = seen_queries[-1]
            assert q_custom == custom_query
            assert res_custom["traceql"] == custom_query
    finally:
        tempo.close()


# ---------------------------------------------------------------------------
# Review Round-1 Regressions (B1-B5 + PromQL scalar/string)
# ---------------------------------------------------------------------------
def test_review_b1_b2_upstream_cap_and_direct_budget_ceiling() -> None:
    # B1: max_upstream_bytes > 10 MiB or <= 0 rejected at init
    with pytest.raises(ValueError, match="max_upstream_bytes"):
        QueryClient(max_upstream_bytes=10 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="max_upstream_bytes"):
        QueryClient(max_upstream_bytes=0)

    # B2: direct enforce_json_budget(max_bytes=50000) still capped at 32 KiB
    items = [{"project": "p", "experiment_name": f"e-{i}-" + ("x" * 1000)} for i in range(60)]
    payload = {
        "experiments": items,
        "total_experiments": len(items),
        "returned_experiments": len(items),
        "truncated": False,
        "truncation_reasons": [],
    }
    trimmed = enforce_json_budget(payload, list_key="experiments", max_bytes=50_000)
    assert len(encode_json_bytes(trimmed)) <= DEFAULT_MAX_RESPONSE_BYTES
    assert trimmed["truncated"] is True
    assert "response_bytes_budget" in trimmed["truncation_reasons"]


def test_review_b3_span_dedup_same_trace_and_cross_trace_preservation() -> None:
    def tempo_handler(path: str, params: dict[str, list[str]]):
        if path == "/api/search":
            dup_span = {
                "spanID": "shared_span_id",
                "name": "step",
                "startTimeUnixNano": "1000000000",
                "durationNanos": "5000000",
                "attributes": [],
            }
            payload = {
                "traces": [
                    {
                        "traceID": "1111111111111111",
                        "spanSets": [{"spans": [dup_span, dup_span]}],
                        "spanSet": {"spans": [dup_span]},
                    },
                    {
                        "traceID": "2222222222222222",
                        "spanSets": [{"spans": [dup_span]}],
                    },
                ]
            }
            return 200, {"Content-Type": "application/json"}, json.dumps(payload).encode("utf-8")
        if path == "/api/traces/1111111111111111":
            sp = {
                "traceId": "1111111111111111",
                "spanId": "shared_span_id",
                "name": "step",
                "startTimeUnixNano": "1000000000",
                "endTimeUnixNano": "1005000000",
                "attributes": [],
            }
            payload = {"batches": [{"resource": {"attributes": []}, "scopeSpans": [{"spans": [sp, sp]}]}]}
            return 200, {"Content-Type": "application/json"}, json.dumps(payload).encode("utf-8")
        return 404, {}, b"{}"

    tempo = _MockBackendServer(tempo_handler)
    try:
        client = QueryClient(tempo_url=tempo.base_url)
        res_search = client.query_traces()
        assert len(res_search["traces"]) == 2
        # Deduplicated within trace 1, preserved in trace 2
        assert len(res_search["traces"][0]["spans"]) == 1
        assert len(res_search["traces"][1]["spans"]) == 1
        assert res_search["traces"][0]["spans"][0]["trace_id"] == "1111111111111111"
        assert res_search["traces"][1]["spans"][0]["trace_id"] == "2222222222222222"

        res_detail = client.query_traces(trace_id="1111111111111111")
        assert res_detail["total_spans"] == 1
        assert len(res_detail["spans"]) == 1
    finally:
        tempo.close()


def test_review_b4_b5_and_promql_scalar_string() -> None:
    def prom_handler(path: str, params: dict[str, list[str]]):
        if path == "/api/v1/series":
            payload = {
                "status": "success",
                "data": [
                    {"__name__": "rl_loss", "project": "p1", "experiment_name": "run"},
                    {"__name__": "rl_reward", "project": "p1", "experiment_name": "run "},
                    {"__name__": "rl_ignored", "project": "   ", "experiment_name": "run"},
                ],
            }
            return 200, {"Content-Type": "application/json"}, json.dumps(payload).encode("utf-8")
        if path == "/api/v1/query":
            q = params.get("query", [""])[0]
            if q == "1+1":
                data = {"resultType": "scalar", "result": [1700000000, "2"]}
            else:
                data = {"resultType": "string", "result": [1700000000, "ok"]}
            return 200, {"Content-Type": "application/json"}, json.dumps({"status": "success", "data": data}).encode()
        return 404, {}, b"{}"

    def tempo_handler(path: str, params: dict[str, list[str]]):
        if path == "/api/search":
            payload = {
                "traces": [
                    {
                        "traceID": "3333333333333333",
                        "spanSets": [
                            {
                                "spans": [
                                    {
                                        "spanID": "s1",
                                        "attributes": [
                                            {"key": "project", "value": {"stringValue": "p1"}},
                                            {"key": "experiment_name", "value": {"stringValue": "run"}},
                                        ],
                                    },
                                    {
                                        "spanID": "s2",
                                        "attributes": [
                                            {"key": "project", "value": {"stringValue": "p1"}},
                                            {"key": "experiment_name", "value": {"stringValue": "run "}},
                                        ],
                                    },
                                ]
                            }
                        ],
                    }
                ]
            }
            return 200, {"Content-Type": "application/json"}, json.dumps(payload).encode("utf-8")
        return 404, {}, b"{}"

    prom = _MockBackendServer(prom_handler)
    tempo = _MockBackendServer(tempo_handler)
    try:
        client = QueryClient(prometheus_url=prom.base_url, tempo_url=tempo.base_url)

        # B4: /api/v1/label/<name>/values blocked; discover uses /api/v1/series
        with pytest.raises(ReadOnlyBackendError, match="blocked disallowed"):
            client.prometheus.get_json("/api/v1/label/__name__/values")
        disc = client.query_metrics(discover_pattern="^rl_")
        assert disc["metrics"] == ["rl_ignored", "rl_loss", "rl_reward"]

        # B5: "run" vs "run " preserved as distinct identities
        exps = client.list_experiments()
        names = {(e["project"], e["experiment_name"]) for e in exps["experiments"]}
        assert names == {("p1", "run"), ("p1", "run ")}

        # Suggestion: PromQL scalar & string results preserved
        res_scalar = client.query_metrics(promql="1+1")
        assert res_scalar["result_type"] == "scalar"
        assert res_scalar["series"] == [{"metric": {}, "value": [1700000000, "2"]}]
        res_str = client.query_metrics(promql='"ok"')
        assert res_str["result_type"] == "string"
        assert res_str["series"] == [{"metric": {}, "value": [1700000000, "ok"]}]
    finally:
        prom.close()
        tempo.close()


def test_b1_small_max_upstream_bytes_not_clamped_to_1024() -> None:
    def handler(path: str, params: dict[str, list[str]]):
        if path == "/api/v1/query":
            body = b'{"status":"success"}'
            return 200, {"Content-Type": "application/json", "Content-Length": str(len(body))}, body
        if path == "/api/v1/series":
            return 200, {"Content-Type": "application/json", "Content-Length": None}, b"{}"
        return 404, {}, b"{}"

    srv = _MockBackendServer(handler)
    try:
        client = QueryClient(prometheus_url=srv.base_url, max_upstream_bytes=1)
        assert client.prometheus.max_upstream_bytes == 1
        assert client.tempo.max_upstream_bytes == 1

        with pytest.raises(ReadOnlyBackendError, match="Content-Length 20 exceeds hard cap of 1 bytes"):
            client.prometheus.query("up")

        with pytest.raises(ReadOnlyBackendError, match="body exceeded hard cap of 1 bytes"):
            client.prometheus.series(["up"])
    finally:
        srv.close()

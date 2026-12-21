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

"""Unit tests for rl_insight.query stdlib core & CLI (Gates 1-6, 9, B1-B6)."""

from __future__ import annotations

import http.server
import json
import threading
import urllib.parse
from typing import Any

import pytest

from rl_insight.cli import main as cli_main
from rl_insight.query import (
    QueryClient,
    ReadOnlyBackendError,
    aggregate_lane_intervals,
    encode_json_bytes,
    enforce_json_budget,
    format_summary,
    is_loopback_host,
    truncate_utf8_text,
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
# Gate 2 & Gate 3 (B3): Dedup by (trace_id, span_id) & overlapping lane union
# ---------------------------------------------------------------------------
def test_gate2_duplicate_span_id_across_different_traces() -> None:
    spans = [
        {
            "trace_id": "t1",
            "span_id": "same_span",
            "name": "rollout",
            "start_time_ns": 0,
            "end_time_ns": 10_000_000,
            "attributes": {"project": "p", "experiment_name": "e", "lane_id": "gpu0"},
        },
        {
            "trace_id": "t2",
            "span_id": "same_span",
            "name": "rollout",
            "start_time_ns": 20_000_000,
            "end_time_ns": 30_000_000,
            "attributes": {"project": "p", "experiment_name": "e", "lane_id": "gpu0"},
        },
        # Exact duplicate (t1, same_span) MUST be deduplicated
        {
            "trace_id": "t1",
            "span_id": "same_span",
            "name": "rollout",
            "start_time_ns": 0,
            "end_time_ns": 10_000_000,
            "attributes": {"project": "p", "experiment_name": "e", "lane_id": "gpu0"},
        },
    ]
    lanes = aggregate_lane_intervals(spans, window_start_ns=0, window_end_ns=100_000_000)
    assert len(lanes) == 1
    assert lanes[0]["count"] == 2
    assert lanes[0]["total_ms"] == 20.0


def test_gate3_overlapping_lane_intervals_and_window_clipping() -> None:
    # [0, 10ms] + [5ms, 15ms] -> count=2, total_ms=15, p50_ms=10, busy_ratio=15/30=0.5
    spans = [
        {
            "trace_id": "t1",
            "span_id": "s1",
            "name": "train",
            "start_time_ns": 0,
            "end_time_ns": 10_000_000,
            "attributes": {"project": "p", "experiment_name": "e", "lane_id": "lane-1"},
        },
        {
            "trace_id": "t1",
            "span_id": "s2",
            "name": "train",
            "start_time_ns": 5_000_000,
            "end_time_ns": 15_000_000,
            "attributes": {"project": "p", "experiment_name": "e", "lane_id": "lane-1"},
        },
    ]
    lanes = aggregate_lane_intervals(spans, window_start_ns=0, window_end_ns=30_000_000)
    assert len(lanes) == 1
    lane = lanes[0]
    assert lane["count"] == 2
    assert lane["total_ms"] == 15.0
    assert lane["p50_ms"] == 10.0
    assert lane["p95_ms"] == 10.0
    assert lane["busy_ratio"] == 0.5


# ---------------------------------------------------------------------------
# Gate 4 (B2): Zero-duration metric_log events
# ---------------------------------------------------------------------------
def test_gate4_metric_log_filtering_and_exclusion_from_lanes() -> None:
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
                                            {"key": "lane_id", "value": {"stringValue": "lane-1"}},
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
                                            {"key": "lane_id", "value": {"stringValue": "lane-1"}},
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
        # Default aggregate_lanes is False
        res_default = client.query_traces(metric_name="loss", global_step=42)
        assert "lanes" not in res_default

        # With aggregate_lanes=True, metric_log is excluded from lane aggregation
        res_lanes = client.query_traces(
            metric_name="loss",
            global_step=42,
            start=0,
            end=10,
            aggregate_lanes=True,
        )
        assert len(res_lanes["lanes"]) == 1
        assert res_lanes["lanes"][0]["count"] == 1
        assert res_lanes["lanes"][0]["total_ms"] == 10.0

        # trace_id detail mode returns all span types by default (both metric_log & actor_step)
        detail = client.query_traces(trace_id="1234567890abcdef")
        names = {sp["name"] for sp in detail["spans"]}
        assert names == {"metric_log", "actor_step"}
    finally:
        tempo.close()


# ---------------------------------------------------------------------------
# Gate 5 (B4): Upstream HTTP response exceeding 10 MiB (Content-Length + stream)
# ---------------------------------------------------------------------------
def test_gate5_upstream_response_cap_content_length_and_streaming() -> None:
    def handler(path: str, params: dict[str, list[str]]):
        if path == "/api/v1/query":
            # Advertise Content-Length > cap (e.g. 20 MiB)
            return 200, {"Content-Type": "application/json", "Content-Length": str(20 * 1024 * 1024)}, b"{}"
        if path == "/api/v1/series":
            # Exceed custom small cap via actual body bytes
            big_body = b'{"status":"success","data":[' + (b'{"a":"' + b"x" * 2000 + b'"},') * 10 + b"{}]}"
            return 200, {"Content-Type": "application/json"}, big_body
        return 404, {}, b"{}"

    srv = _MockBackendServer(handler)
    try:
        # 1) Content-Length pre-check against default 10 MiB cap
        client_default = QueryClient(prometheus_url=srv.base_url)
        with pytest.raises(ReadOnlyBackendError, match="Content-Length"):
            client_default.prometheus.query("up")

        # 2) Streaming body read cap
        client_small = QueryClient(prometheus_url=srv.base_url, max_upstream_bytes=4096)
        with pytest.raises(ReadOnlyBackendError, match="exceeds hard cap|exceeded hard cap"):
            client_small.prometheus.series(["up"])
    finally:
        srv.close()


# ---------------------------------------------------------------------------
# Gate 6 (B4): Long Chinese output exceeding max_response_bytes
# ---------------------------------------------------------------------------
def test_gate6_chinese_utf8_budget_json_and_summary() -> None:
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
    assert trimmed["response_bytes"] == len(raw_bytes)
    assert trimmed["truncated"] is True
    assert "response_bytes_budget" in trimmed["truncation_reasons"]
    # Must be valid parseable JSON
    parsed = json.loads(raw_bytes.decode("utf-8"))
    assert parsed["returned_experiments"] == len(parsed["experiments"])

    # Summary truncation must preserve complete multi-byte Chinese characters
    long_cn = "中文性能分析报告：" + ("轨迹聚合与指标采样" * 200)
    out_text, was_truncated = truncate_utf8_text(long_cn, max_bytes=256)
    assert was_truncated is True
    assert len(out_text.encode("utf-8")) <= 256
    assert "\ufffd" not in out_text
    assert out_text.endswith("...[truncated]")

    summary = format_summary("experiments", trimmed, max_bytes=256)
    assert len(summary.encode("utf-8")) <= 256


# ---------------------------------------------------------------------------
# Gate 9 (B5 client & B6): 3xx redirect rejection + PromQL mutual exclusion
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


def test_b6_promql_mutual_exclusion_and_guardrails() -> None:
    client = QueryClient()
    # None provided
    with pytest.raises(ValueError, match="Exactly one"):
        client.query_metrics()
    # Two provided
    with pytest.raises(ValueError, match="Exactly one"):
        client.query_metrics(metric="up", promql="up")
    with pytest.raises(ValueError, match="Exactly one"):
        client.query_metrics(metric="up", discover_pattern=".*")
    # Raw promql + project/experiment_name rejected
    with pytest.raises(ValueError, match="cannot be combined"):
        client.query_metrics(promql="rate(http_requests_total[5m])", project="p1")
    with pytest.raises(ValueError, match="cannot be combined"):
        client.query_metrics(promql="up", experiment_name="exp1")


def test_loopback_detection_ipv4_and_ipv6() -> None:
    assert is_loopback_host("127.0.0.1") is True
    assert is_loopback_host("127.0.0.42") is True
    assert is_loopback_host("::1") is True
    assert is_loopback_host("[::1]") is True
    assert is_loopback_host("localhost") is True
    assert is_loopback_host("0.0.0.0") is False
    assert is_loopback_host("::") is False
    assert is_loopback_host("192.168.1.10") is False


def test_cli_query_experiments_json_and_summary(capsys: pytest.CaptureFixture[str]) -> None:
    def prom_handler(path: str, params: dict[str, list[str]]):
        return (
            200,
            {"Content-Type": "application/json"},
            json.dumps({"status": "success", "data": [{"project": "p1", "experiment_name": "e1"}]}).encode(),
        )

    def tempo_handler(path: str, params: dict[str, list[str]]):
        return 200, {"Content-Type": "application/json"}, json.dumps({"traces": []}).encode()

    prom = _MockBackendServer(prom_handler)
    tempo = _MockBackendServer(tempo_handler)
    try:
        rc = cli_main(
            [
                "query",
                "experiments",
                "--prom-url",
                prom.base_url,
                "--tempo-url",
                tempo.base_url,
                "--format",
                "json",
            ]
        )
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert out["returned_experiments"] == 1

        rc2 = cli_main(
            [
                "query",
                "experiments",
                "--prom-url",
                prom.base_url,
                "--tempo-url",
                tempo.base_url,
                "--format",
                "summary",
            ]
        )
        assert rc2 == 0
        assert "p1 / e1" in capsys.readouterr().out
    finally:
        prom.close()
        tempo.close()


# ---------------------------------------------------------------------------
# Blocker #1 (B1/B3): Full identity preserved before dedup & lane aggregation
# ---------------------------------------------------------------------------
def test_blocker1_long_identity_not_truncated_before_dedup_or_lane_aggregation() -> None:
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
                                            {"key": "lane_id", "value": {"stringValue": "gpu0"}},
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
                                            {"key": "lane_id", "value": {"stringValue": "gpu0"}},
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

        # 1) list_experiments MUST NOT merge exp_a and exp_b
        res_exps = client.list_experiments()
        returned_names = {e["experiment_name"] for e in res_exps["experiments"]}
        assert returned_names == {exp_a, exp_b}

        # 2) query_traces with aggregate_lanes MUST NOT collide lanes for exp_a and exp_b
        res_traces = client.query_traces(aggregate_lanes=True)
        lane_exps = {lane["experiment_name"]: lane for lane in res_traces["lanes"]}
        assert set(lane_exps.keys()) == {exp_a, exp_b}
        assert lane_exps[exp_a]["total_ms"] == 10.0
        assert lane_exps[exp_b]["total_ms"] == 20.0
        # Display attributes on spans are still truncated to max_attr_chars
        displayed_attr = res_traces["traces"][0]["spans"][0]["attributes"]["experiment_name"]
        assert "...[truncated:" in displayed_attr
    finally:
        prom.close()
        tempo.close()


# ---------------------------------------------------------------------------
# Blocker #2 (B4): Strict byte budget without silent inflation (incl. CLI \n)
# ---------------------------------------------------------------------------
def test_blocker2_strict_budget_rejects_tiny_budget_and_enforces_cli_newline(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1) Core & budget helper reject tiny budgets (64 bytes) instead of inflating to 512/256
    with pytest.raises(ValueError, match="too small"):
        enforce_json_budget(
            {"experiments": [{"project": "p", "experiment_name": "x" * 100}]},
            list_key="experiments",
            max_bytes=64,
        )

    with pytest.raises(ValueError, match="positive"):
        QueryClient(max_response_bytes=0)

    def prom_handler(path: str, params: dict[str, list[str]]):
        return (
            200,
            {"Content-Type": "application/json"},
            json.dumps(
                {
                    "status": "success",
                    "data": [{"project": "p1", "experiment_name": f"exp-{i}"} for i in range(20)],
                }
            ).encode(),
        )

    def tempo_handler(path: str, params: dict[str, list[str]]):
        return 200, {"Content-Type": "application/json"}, json.dumps({"traces": []}).encode()

    prom = _MockBackendServer(prom_handler)
    tempo = _MockBackendServer(tempo_handler)
    try:
        client = QueryClient(prometheus_url=prom.base_url, tempo_url=tempo.base_url)
        with pytest.raises(ValueError, match="too small"):
            client.list_experiments(max_response_bytes=64)

        # 2) CLI rejects tiny budget (64 bytes) with non-zero exit code
        rc_tiny = cli_main(
            [
                "query",
                "experiments",
                "--prom-url",
                prom.base_url,
                "--tempo-url",
                tempo.base_url,
                "--format",
                "json",
                "--max-response-bytes",
                "64",
            ]
        )
        assert rc_tiny == 1
        assert "too small" in capsys.readouterr().err

        # 3) CLI JSON and summary outputs strictly fit <= max_response_bytes including trailing '\n'
        for fmt in ("json", "summary"):
            budget = 256
            rc_ok = cli_main(
                [
                    "query",
                    "experiments",
                    "--prom-url",
                    prom.base_url,
                    "--tempo-url",
                    tempo.base_url,
                    "--format",
                    fmt,
                    "--max-response-bytes",
                    str(budget),
                ]
            )
            assert rc_ok == 0
            out = capsys.readouterr().out
            assert out.endswith("\n")
            assert len(out.encode("utf-8")) <= budget
    finally:
        prom.close()
        tempo.close()


# ---------------------------------------------------------------------------
# Tempo 2.6.1 TraceQL | select(...) projection optimization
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
                                            {"key": "lane_id", "value": {"stringValue": "npu-lane-0"}},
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
                                            {"key": "lane_id", "value": {"stringValue": "npu-lane-0"}},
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

        # 1) Default search appends | select(...) with required span attributes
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

        # 2) aggregate_lanes=True appends | select(...), aggregates by real lane_id,
        #    and recognizes zero-duration metric_log events via metric.name
        res_lanes = client.query_traces(
            project="proj-x",
            start=0,
            end=10,
            aggregate_lanes=True,
        )
        q_lanes = seen_queries[-1]
        assert 'span.project = "proj-x"' in q_lanes
        assert "| select(" in q_lanes
        spans = res_lanes["traces"][0]["spans"]
        by_id = {sp["span_id"]: sp for sp in spans}
        assert by_id["s_metric_zero"]["is_metric_log"] is True
        assert by_id["s_compute"]["is_metric_log"] is False
        assert len(res_lanes["lanes"]) == 1
        assert res_lanes["lanes"][0]["lane_id"] == "npu-lane-0"
        assert res_lanes["lanes"][0]["count"] == 1
        assert res_lanes["lanes"][0]["total_ms"] == 25.0

        # 3) Custom traceql WITHOUT select(...) gets | select(...) appended
        client.query_traces(traceql='{ span.project = "proj-x" }')
        q_custom_plain = seen_queries[-1]
        assert q_custom_plain.startswith('{ span.project = "proj-x" } | select(')
        assert q_custom_plain.count("| select(") == 1

        # 4) Custom traceql ALREADY containing | select(...) is preserved verbatim
        custom_with_select = '{ span.project = "proj-x" } | select(span.lane_id, span."metric.name")'
        res_custom = client.query_traces(traceql=custom_with_select)
        q_custom_select = seen_queries[-1]
        assert q_custom_select == custom_with_select
        assert q_custom_select.lower().count("select(") == 1
        assert res_custom["traceql"] == custom_with_select
    finally:
        tempo.close()

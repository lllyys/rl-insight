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

"""Read-only query core for RL-Insight (Prometheus + Tempo, stdlib only)."""

from __future__ import annotations

import math
import re
import time as _time
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from .budget import DEFAULT_MAX_RESPONSE_BYTES, enforce_json_budget
from .client import (
    MAX_UPSTREAM_RESPONSE_BYTES,
    PrometheusReadOnlyClient,
    ReadOnlyBackendError,
    TempoReadOnlyClient,
)

DEFAULT_MAX_WINDOW_SECONDS = 7 * 24 * 3600  # 7d (B6)
DEFAULT_MAX_POINTS = 120
HARD_MAX_POINTS = 500
DEFAULT_MAX_SERIES = 20
HARD_MAX_SERIES = 100
DEFAULT_TRACE_LIMIT = 20
HARD_TRACE_LIMIT = 100
DEFAULT_MAX_SPANS = 50
HARD_MAX_SPANS = 200
DEFAULT_MAX_ATTR_CHARS = 256
HARD_MAX_ATTR_CHARS = 4096

_BARE_METRIC_RE = re.compile(r"^[a-zA-Z_:][a-zA-Z0-9_:]*$")
_DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([smhd]?)\s*$", re.IGNORECASE)
_DURATION_MULTIPLIERS = {"": 1.0, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}
_TRACEQL_SELECT_RE = re.compile(r"\|\s*select\s*\(", re.IGNORECASE)
_TRACE_SEARCH_SELECT_FIELDS: tuple[str, ...] = (
    "span.project",
    "span.experiment_name",
    "span.lane_id",
    'span."monitor.lane_id"',
    'span."monitor.trace_segment"',
    'span."metric.name"',
    "span.metric_name",
)
_TRACE_SEARCH_SELECT_CLAUSE = f"| select({', '.join(_TRACE_SEARCH_SELECT_FIELDS)})"


def _append_traceql_select(query: str) -> str:
    """Append default span attribute projection unless ``query`` already has ``| select(...)``."""
    stripped = query.strip()
    if not stripped:
        return f"{{}} {_TRACE_SEARCH_SELECT_CLAUSE}"
    if _TRACEQL_SELECT_RE.search(stripped):
        return stripped
    return f"{stripped} {_TRACE_SEARCH_SELECT_CLAUSE}"


def _quote_promql(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _quote_traceql(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _parse_timestamp(value: Any, *, field_name: str) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        try:
            return float(text)
        except ValueError:
            pass
        iso = text[:-1] + "+00:00" if text.endswith("Z") else text
        try:
            dt = datetime.fromisoformat(iso)
        except ValueError as exc:
            raise ValueError(f"invalid {field_name} timestamp: {value!r}") from exc
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    raise ValueError(f"invalid {field_name} timestamp: {value!r}")


def _parse_duration_seconds(step: Any) -> float:
    if isinstance(step, (int, float)) and not isinstance(step, bool):
        val = float(step)
    elif isinstance(step, str):
        match = _DURATION_RE.match(step)
        if not match:
            raise ValueError(f"invalid step duration: {step!r}")
        val = float(match.group(1)) * _DURATION_MULTIPLIERS[match.group(2).lower()]
    else:
        raise ValueError(f"invalid step duration: {step!r}")
    if val <= 0:
        raise ValueError(f"step must be positive, got {step!r}")
    return val


def _decode_otlp_value(raw: Any) -> Any:
    """Flatten an OTLP JSON AnyValue object into a compact Python scalar/list."""
    if not isinstance(raw, Mapping):
        return raw
    if "stringValue" in raw:
        return str(raw["stringValue"])
    if "intValue" in raw:
        try:
            return int(raw["intValue"])
        except (TypeError, ValueError):
            return str(raw["intValue"])
    if "doubleValue" in raw:
        return float(raw["doubleValue"])
    if "boolValue" in raw:
        return bool(raw["boolValue"])
    if "bytesValue" in raw:
        return str(raw["bytesValue"])
    if "arrayValue" in raw and isinstance(raw["arrayValue"], Mapping):
        return [_decode_otlp_value(v) for v in raw["arrayValue"].get("values") or []]
    if "kvlistValue" in raw and isinstance(raw["kvlistValue"], Mapping):
        return {
            str(item.get("key", "")): _decode_otlp_value(item.get("value"))
            for item in raw["kvlistValue"].get("values") or []
            if isinstance(item, Mapping)
        }
    return dict(raw)


def _decode_attrs(
    attrs: Any,
    *,
    max_attr_chars: int | None = DEFAULT_MAX_ATTR_CHARS,
) -> tuple[dict[str, Any], int]:
    """Decode OTLP attribute list and optionally truncate long string values."""
    out: dict[str, Any] = {}
    truncated_count = 0
    if not isinstance(attrs, list):
        return out, truncated_count
    for item in attrs:
        if not isinstance(item, Mapping):
            continue
        key = str(item.get("key", ""))
        if not key:
            continue
        val = _decode_otlp_value(item.get("value"))
        if max_attr_chars is not None:
            if isinstance(val, str) and len(val) > max_attr_chars:
                val = val[:max_attr_chars] + f"...[truncated:{len(val)}chars]"
                truncated_count += 1
            elif isinstance(val, list):
                trimmed_list = []
                for elem in val:
                    if isinstance(elem, str) and len(elem) > max_attr_chars:
                        trimmed_list.append(
                            elem[:max_attr_chars] + f"...[truncated:{len(elem)}chars]"
                        )
                        truncated_count += 1
                    else:
                        trimmed_list.append(elem)
                val = trimmed_list
        out[key] = val
    return out, truncated_count


def _downsample(values: list[Any], max_points: int) -> list[Any]:
    if len(values) <= max_points:
        return values
    if max_points <= 1:
        return [values[-1]]
    step = (len(values) - 1) / (max_points - 1)
    indices = [round(i * step) for i in range(max_points)]
    return [values[i] for i in indices]


def _extract_span_sets(trace_summary: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Support both Tempo 2.6.1 ``spanSets`` (plural) and legacy ``spanSet`` (singular)."""
    sets: list[Mapping[str, Any]] = []
    if isinstance(trace_summary.get("spanSets"), list):
        sets.extend(s for s in trace_summary["spanSets"] if isinstance(s, Mapping))
    if isinstance(trace_summary.get("spanSet"), Mapping):
        sets.append(trace_summary["spanSet"])
    return sets


def _is_metric_log_span(span_name: str, attrs: Mapping[str, Any], duration_ns: int) -> bool:
    """Identify zero-duration metric_log events (B2)."""
    segment = str(attrs.get("monitor.trace_segment", "")).strip()
    if segment == "metric_log" or span_name == "metric_log":
        return True
    if duration_ns == 0 and ("metric.name" in attrs or "metric_name" in attrs):
        return True
    return False


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """Linear-interpolated percentile over a non-empty sorted list."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = rank - lo
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac)


def _union_length_ms(
    intervals_ns: list[tuple[int, int]],
    *,
    window_start_ns: int | None,
    window_end_ns: int | None,
) -> float:
    """Compute union length (ms) of intervals clipped to ``[window_start_ns, window_end_ns]``."""
    clipped: list[tuple[int, int]] = []
    for start_ns, end_ns in intervals_ns:
        s = start_ns
        e = end_ns
        if e < s:
            s, e = e, s
        if window_start_ns is not None:
            s = max(s, window_start_ns)
        if window_end_ns is not None:
            e = min(e, window_end_ns)
        if e > s:
            clipped.append((s, e))
    if not clipped:
        return 0.0
    clipped.sort()
    merged_ns = 0
    cur_s, cur_e = clipped[0]
    for s, e in clipped[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            merged_ns += cur_e - cur_s
            cur_s, cur_e = s, e
    merged_ns += cur_e - cur_s
    return merged_ns / 1_000_000.0


def aggregate_lane_intervals(
    spans: list[Mapping[str, Any]],
    *,
    window_start_ns: int | None = None,
    window_end_ns: int | None = None,
) -> list[dict[str, Any]]:
    """Aggregate deduplicated non-metric_log spans into per-lane stats (B2 & B3).

    - Dedup key: ``(trace_id, span_id)``
    - Grouping key: ``(project, experiment_name, lane_id)``
    - ``count``, ``p50_ms``, ``p95_ms``: over deduplicated raw full intervals
    - ``total_ms``: union length of intervals clipped to the query window
    - ``busy_ratio``: ``total_ms / window_ms`` when window_ms > 0 else None
    """
    deduped: dict[tuple[str, str], Mapping[str, Any]] = {}
    for sp in spans:
        trace_id = str(sp.get("trace_id") or "")
        span_id = str(sp.get("span_id") or "")
        if not trace_id or not span_id:
            continue
        key = (trace_id, span_id)
        if key not in deduped:
            deduped[key] = sp

    groups: dict[tuple[str, str, str], list[tuple[int, int]]] = {}
    for sp in deduped.values():
        attrs = sp.get("attributes") if isinstance(sp.get("attributes"), Mapping) else {}
        span_name = str(sp.get("name") or "")
        start_ns = int(sp.get("start_time_ns") or 0)
        end_ns = int(sp.get("end_time_ns") or start_ns)
        duration_ns = max(0, end_ns - start_ns)

        # B2: metric_log events MUST NEVER participate in lane aggregation.
        if _is_metric_log_span(span_name, attrs, duration_ns):
            continue

        project = str(attrs.get("project") or sp.get("project") or "")
        experiment_name = str(attrs.get("experiment_name") or sp.get("experiment_name") or "")
        lane_id = str(
            attrs.get("lane_id")
            or attrs.get("monitor.lane_id")
            or sp.get("lane_id")
            or span_name
            or "unknown"
        )
        groups.setdefault((project, experiment_name, lane_id), []).append((start_ns, end_ns))

    window_ms: float | None = None
    if window_start_ns is not None and window_end_ns is not None and window_end_ns > window_start_ns:
        window_ms = (window_end_ns - window_start_ns) / 1_000_000.0

    results: list[dict[str, Any]] = []
    for (project, experiment_name, lane_id), intervals in sorted(groups.items()):
        raw_durations_ms = sorted(max(0, e - s) / 1_000_000.0 for s, e in intervals)
        total_ms = _union_length_ms(
            intervals,
            window_start_ns=window_start_ns,
            window_end_ns=window_end_ns,
        )
        busy_ratio = (total_ms / window_ms) if (window_ms and window_ms > 0) else None
        results.append(
            {
                "project": project,
                "experiment_name": experiment_name,
                "lane_id": lane_id,
                "count": len(raw_durations_ms),
                "total_ms": round(total_ms, 6),
                "p50_ms": round(_percentile(raw_durations_ms, 50.0), 6),
                "p95_ms": round(_percentile(raw_durations_ms, 95.0), 6),
                "busy_ratio": round(busy_ratio, 6) if busy_ratio is not None else None,
            }
        )
    return results


class QueryClient:
    """Unified read-only query client over Prometheus and Tempo."""

    def __init__(
        self,
        *,
        prometheus_url: str = "http://127.0.0.1:9090",
        tempo_url: str = "http://127.0.0.1:3200",
        timeout: float = 15.0,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        max_upstream_bytes: int = MAX_UPSTREAM_RESPONSE_BYTES,
    ) -> None:
        self.prometheus = PrometheusReadOnlyClient(
            prometheus_url,
            timeout=timeout,
            max_upstream_bytes=max_upstream_bytes,
        )
        self.tempo = TempoReadOnlyClient(
            tempo_url,
            timeout=timeout,
            max_upstream_bytes=max_upstream_bytes,
        )
        budget = int(max_response_bytes)
        if budget <= 0:
            raise ValueError(f"max_response_bytes must be positive, got {max_response_bytes!r}")
        self.max_response_bytes = budget

    def _resolve_max_bytes(self, override: int | None) -> int:
        if override is None:
            return self.max_response_bytes
        val = int(override)
        if val <= 0:
            raise ValueError(f"max_response_bytes must be positive, got {override!r}")
        return min(val, self.max_response_bytes)

    # ------------------------------------------------------------------ #
    # 1. list_experiments (B1)
    # ------------------------------------------------------------------ #
    def list_experiments(
        self,
        *,
        project: str | None = None,
        experiment_name: str | None = None,
        lookback_hours: float = 168.0,
        start: float | str | None = None,
        end: float | str | None = None,
        limit: int = 100,
        timeout: float | None = None,
        max_response_bytes: int | None = None,
    ) -> dict[str, Any]:
        eff_max_bytes = self._resolve_max_bytes(max_response_bytes)
        eff_limit = max(1, min(int(limit), 500))
        now = _time.time()
        end_ts = _parse_timestamp(end, field_name="end") if end is not None else now
        if start is not None:
            start_ts = _parse_timestamp(start, field_name="start")
        else:
            hours = max(0.05, min(float(lookback_hours), 720.0))
            start_ts = end_ts - hours * 3600.0
        if start_ts > end_ts:
            raise ValueError("start must be <= end")

        records: dict[tuple[str, str], dict[str, Any]] = {}
        warnings: list[str] = []
        source_status: dict[str, str] = {}

        # 1) Prometheus /api/v1/series
        prom_selectors = [
            f'project="{_quote_promql(project)}"' if project else 'project!=""',
            (
                f'experiment_name="{_quote_promql(experiment_name)}"'
                if experiment_name
                else 'experiment_name!=""'
            ),
        ]
        prom_matcher = "{" + ",".join(prom_selectors) + "}"
        try:
            series_list = self.prometheus.series(
                [prom_matcher],
                start=start_ts,
                end=end_ts,
                limit=min(eff_limit * 10, 5000),
                timeout=timeout,
            )
            source_status["prometheus"] = "ok"
            for labels in series_list:
                proj = str(labels.get("project", "")).strip()
                exp = str(labels.get("experiment_name", "")).strip()
                if not proj or not exp:
                    continue
                if project and proj != project:
                    continue
                if experiment_name and exp != experiment_name:
                    continue
                entry = records.setdefault(
                    (proj, exp),
                    {
                        "project": proj,
                        "experiment_name": exp,
                        "sources": set(),
                        "prometheus_series_count": 0,
                        "tempo_trace_count": 0,
                    },
                )
                entry["sources"].add("prometheus")
                entry["prometheus_series_count"] += 1
        except ReadOnlyBackendError as exc:
            source_status["prometheus"] = "error"
            warnings.append(str(exc))

        # 2) Tempo /api/search using span.project and span.experiment_name (B1)
        tempo_preds = [
            (
                f'span.project = "{_quote_traceql(project)}"'
                if project
                else 'span.project != ""'
            ),
            (
                f'span.experiment_name = "{_quote_traceql(experiment_name)}"'
                if experiment_name
                else 'span.experiment_name != ""'
            ),
        ]
        traceql = (
            "{ "
            + " && ".join(tempo_preds)
            + " } | select(span.project, span.experiment_name)"
        )
        try:
            tempo_resp = self.tempo.search(
                traceql,
                start=int(start_ts),
                end=int(end_ts),
                limit=min(eff_limit * 5, 500),
                spss=1,
                timeout=timeout,
            )
            source_status["tempo"] = "ok"
            for trace in tempo_resp.get("traces") or []:
                if not isinstance(trace, Mapping):
                    continue
                pairs_in_trace: set[tuple[str, str]] = set()
                for span_set in _extract_span_sets(trace):
                    for span in span_set.get("spans") or []:
                        if not isinstance(span, Mapping):
                            continue
                        # B1: Preserve full identity fields before deduplication.
                        attrs, _ = _decode_attrs(
                            span.get("attributes"), max_attr_chars=None
                        )
                        proj = str(attrs.get("project", "")).strip()
                        exp = str(attrs.get("experiment_name", "")).strip()
                        if proj and exp:
                            pairs_in_trace.add((proj, exp))
                for proj, exp in pairs_in_trace:
                    if project and proj != project:
                        continue
                    if experiment_name and exp != experiment_name:
                        continue
                    entry = records.setdefault(
                        (proj, exp),
                        {
                            "project": proj,
                            "experiment_name": exp,
                            "sources": set(),
                            "prometheus_series_count": 0,
                            "tempo_trace_count": 0,
                        },
                    )
                    entry["sources"].add("tempo")
                    entry["tempo_trace_count"] += 1
        except ReadOnlyBackendError as exc:
            source_status["tempo"] = "error"
            warnings.append(str(exc))

        if all(status == "error" for status in source_status.values()):
            raise ReadOnlyBackendError(
                "Both Prometheus and Tempo failed: " + "; ".join(warnings)
            )

        sorted_items = [
            {
                "project": item["project"],
                "experiment_name": item["experiment_name"],
                "sources": sorted(item["sources"]),
                "prometheus_series_count": item["prometheus_series_count"],
                "tempo_trace_count": item["tempo_trace_count"],
            }
            for _key, item in sorted(records.items())
        ]

        truncation_reasons: list[str] = []
        total_experiments = len(sorted_items)
        if total_experiments > eff_limit:
            sorted_items = sorted_items[:eff_limit]
            truncation_reasons.append("experiment_limit")

        result: dict[str, Any] = {
            "experiments": sorted_items,
            "total_experiments": total_experiments,
            "returned_experiments": len(sorted_items),
            "time_range": {"start": int(start_ts), "end": int(end_ts)},
            "source_status": source_status,
            "truncated": bool(truncation_reasons),
            "truncation_reasons": truncation_reasons,
        }
        if warnings:
            result["warnings"] = warnings
        return enforce_json_budget(result, list_key="experiments", max_bytes=eff_max_bytes)

    # ------------------------------------------------------------------ #
    # 2. query_metrics (B6)
    # ------------------------------------------------------------------ #
    def query_metrics(
        self,
        *,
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
        max_points: int = DEFAULT_MAX_POINTS,
        max_series: int = DEFAULT_MAX_SERIES,
        max_window_seconds: float = DEFAULT_MAX_WINDOW_SECONDS,
        limit: int = 100,
        timeout: float | None = None,
        max_response_bytes: int | None = None,
    ) -> dict[str, Any]:
        eff_max_bytes = self._resolve_max_bytes(max_response_bytes)

        # B6: metric / promql / discover_pattern MUST be strictly mutually exclusive (exactly one).
        provided = [
            name
            for name, val in (
                ("metric", metric),
                ("promql", promql),
                ("discover_pattern", discover_pattern),
            )
            if val is not None and str(val).strip() != ""
        ]
        if len(provided) != 1:
            raise ValueError(
                "Exactly one of 'metric', 'promql', or 'discover_pattern' must be provided "
                f"(got {provided or 'none'})."
            )

        # B6: When raw promql is provided, project and experiment_name MUST be rejected.
        if promql is not None and str(promql).strip() != "":
            if project is not None or experiment_name is not None:
                raise ValueError(
                    "'project' and 'experiment_name' cannot be combined with raw 'promql'."
                )

        if discover_pattern is not None and str(discover_pattern).strip() != "":
            return self._discover_metrics(
                project=project,
                experiment_name=experiment_name,
                discover_pattern=str(discover_pattern).strip(),
                start=start,
                end=end,
                lookback_seconds=lookback_seconds,
                max_window_seconds=max_window_seconds,
                limit=limit,
                timeout=timeout,
                max_bytes=eff_max_bytes,
            )

        if metric is not None and str(metric).strip() != "":
            raw_metric = str(metric).strip()
            if not _BARE_METRIC_RE.match(raw_metric):
                raise ValueError(
                    f"invalid bare metric name {raw_metric!r}; use 'promql' for expressions."
                )
            selectors: list[str] = []
            if project:
                selectors.append(f'project="{_quote_promql(project)}"')
            if experiment_name:
                selectors.append(f'experiment_name="{_quote_promql(experiment_name)}"')
            effective_promql = (
                f"{raw_metric}{{{','.join(selectors)}}}" if selectors else raw_metric
            )
        else:
            effective_promql = str(promql).strip()

        inferred_mode = mode
        if inferred_mode is None:
            if start is not None or end is not None or lookback_seconds is not None:
                inferred_mode = "range"
            else:
                inferred_mode = "instant"

        eff_max_series = max(1, min(int(max_series), HARD_MAX_SERIES))
        eff_max_points = max(1, min(int(max_points), HARD_MAX_POINTS))

        if inferred_mode == "instant":
            eval_ts = _parse_timestamp(time, field_name="time") if time is not None else None
            data = self.prometheus.query(effective_promql, query_time=eval_ts, timeout=timeout)
            return self._format_metric_result(
                mode="instant",
                promql=effective_promql,
                data=data,
                max_series=eff_max_series,
                max_points=eff_max_points,
                extra_meta={"time": eval_ts} if eval_ts is not None else {},
                truncation_reasons=[],
                max_bytes=eff_max_bytes,
            )

        if inferred_mode == "range":
            now = _time.time()
            end_ts = _parse_timestamp(end, field_name="end") if end is not None else now
            if start is not None:
                start_ts = _parse_timestamp(start, field_name="start")
            elif lookback_seconds is not None:
                start_ts = end_ts - max(1.0, float(lookback_seconds))
            else:
                start_ts = end_ts - 3600.0
            if start_ts > end_ts:
                raise ValueError("start must be <= end")

            truncation_reasons: list[str] = []
            max_win = max(60.0, min(float(max_window_seconds), float(DEFAULT_MAX_WINDOW_SECONDS)))
            window_clamped = False
            if (end_ts - start_ts) > max_win:
                start_ts = end_ts - max_win
                window_clamped = True
                truncation_reasons.append("time_window_clamped")

            duration = max(1.0, end_ts - start_ts)
            min_step = max(1, math.ceil(duration / eff_max_points))
            step_adjusted = False
            if step is None:
                eff_step_seconds = float(min_step)
            else:
                requested_step = _parse_duration_seconds(step)
                if duration / requested_step > eff_max_points:
                    eff_step_seconds = float(min_step)
                    step_adjusted = True
                    truncation_reasons.append("step_auto_increased")
                else:
                    eff_step_seconds = requested_step

            step_str = (
                f"{int(eff_step_seconds)}s"
                if eff_step_seconds.is_integer()
                else f"{eff_step_seconds:.3f}s"
            )
            data = self.prometheus.query_range(
                effective_promql,
                start=start_ts,
                end=end_ts,
                step=step_str,
                timeout=timeout,
            )
            return self._format_metric_result(
                mode="range",
                promql=effective_promql,
                data=data,
                max_series=eff_max_series,
                max_points=eff_max_points,
                extra_meta={
                    "time_range": {"start": start_ts, "end": end_ts},
                    "step": step_str,
                    "step_adjusted": step_adjusted,
                    "window_clamped": window_clamped,
                },
                truncation_reasons=truncation_reasons,
                max_bytes=eff_max_bytes,
            )

        raise ValueError(f"Unsupported query_metrics mode: {inferred_mode!r}")

    def _discover_metrics(
        self,
        *,
        project: str | None,
        experiment_name: str | None,
        discover_pattern: str,
        start: float | str | None,
        end: float | str | None,
        lookback_seconds: float | None,
        max_window_seconds: float,
        limit: int,
        timeout: float | None,
        max_bytes: int,
    ) -> dict[str, Any]:
        eff_limit = max(1, min(int(limit), 500))
        matchers: list[str] = []
        label_parts: list[str] = []
        if project:
            label_parts.append(f'project="{_quote_promql(project)}"')
        if experiment_name:
            label_parts.append(f'experiment_name="{_quote_promql(experiment_name)}"')
        if label_parts:
            matchers.append("{" + ",".join(label_parts) + "}")

        start_ts: float | None = None
        end_ts: float | None = None
        truncation_reasons: list[str] = []
        if start is not None or end is not None or lookback_seconds is not None:
            now = _time.time()
            end_ts = _parse_timestamp(end, field_name="end") if end is not None else now
            if start is not None:
                start_ts = _parse_timestamp(start, field_name="start")
            elif lookback_seconds is not None:
                start_ts = end_ts - max(1.0, float(lookback_seconds))
            else:
                start_ts = end_ts - 3600.0
            if start_ts > end_ts:
                raise ValueError("start must be <= end")
            max_win = max(60.0, min(float(max_window_seconds), float(DEFAULT_MAX_WINDOW_SECONDS)))
            if (end_ts - start_ts) > max_win:
                start_ts = end_ts - max_win
                truncation_reasons.append("time_window_clamped")

        names = self.prometheus.label_values(
            "__name__",
            matchers=matchers or None,
            start=start_ts,
            end=end_ts,
            timeout=timeout,
        )
        try:
            pattern_re = re.compile(discover_pattern)
        except re.error as exc:
            raise ValueError(f"invalid discover_pattern regex {discover_pattern!r}: {exc}") from exc
        matched = sorted(n for n in names if pattern_re.search(n))
        total_metrics = len(matched)
        if total_metrics > eff_limit:
            matched = matched[:eff_limit]
            truncation_reasons.append("metric_limit")

        result: dict[str, Any] = {
            "mode": "discover",
            "discover_pattern": discover_pattern,
            "metrics": matched,
            "total_metrics": total_metrics,
            "returned_metrics": len(matched),
            "truncated": bool(truncation_reasons),
            "truncation_reasons": truncation_reasons,
        }
        return enforce_json_budget(result, list_key="metrics", max_bytes=max_bytes)

    def _format_metric_result(
        self,
        *,
        mode: str,
        promql: str,
        data: Mapping[str, Any],
        max_series: int,
        max_points: int,
        extra_meta: dict[str, Any],
        truncation_reasons: list[str],
        max_bytes: int,
    ) -> dict[str, Any]:
        result_type = str(data.get("resultType") or "")
        raw_results = data.get("result")
        reasons = list(truncation_reasons)

        series_out: list[dict[str, Any]] = []
        total_series = 0
        if isinstance(raw_results, list):
            total_series = len(raw_results)
            if total_series > max_series:
                raw_results = raw_results[:max_series]
                if "max_series" not in reasons:
                    reasons.append("max_series")
            for item in raw_results:
                if not isinstance(item, Mapping):
                    continue
                labels = dict(item.get("metric") or {})
                if "values" in item and isinstance(item["values"], list):
                    vals = item["values"]
                    if len(vals) > max_points:
                        vals = _downsample(vals, max_points)
                        if "max_points" not in reasons:
                            reasons.append("max_points")
                    series_out.append({"metric": labels, "values": vals})
                elif "value" in item:
                    series_out.append({"metric": labels, "value": item["value"]})

        payload: dict[str, Any] = {
            "mode": mode,
            "promql": promql,
            "result_type": result_type,
            "series": series_out,
            "total_series": total_series,
            "returned_series": len(series_out),
            "truncated": bool(reasons),
            "truncation_reasons": reasons,
            **extra_meta,
        }
        return enforce_json_budget(payload, list_key="series", max_bytes=max_bytes)

    # ------------------------------------------------------------------ #
    # 3. query_traces (B2 & B3)
    # ------------------------------------------------------------------ #
    def query_traces(
        self,
        *,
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
        limit: int = DEFAULT_TRACE_LIMIT,
        spss: int = 3,
        max_spans: int = DEFAULT_MAX_SPANS,
        max_attr_chars: int = DEFAULT_MAX_ATTR_CHARS,
        aggregate_lanes: bool = False,
        timeout: float | None = None,
        max_response_bytes: int | None = None,
    ) -> dict[str, Any]:
        eff_max_bytes = self._resolve_max_bytes(max_response_bytes)
        eff_max_attr_chars = max(16, min(int(max_attr_chars), HARD_MAX_ATTR_CHARS))

        if trace_id is not None and str(trace_id).strip():
            return self._get_trace_detail(
                str(trace_id).strip(),
                max_spans=max(1, min(int(max_spans), HARD_MAX_SPANS)),
                max_attr_chars=eff_max_attr_chars,
                aggregate_lanes=bool(aggregate_lanes),
                timeout=timeout,
                max_bytes=eff_max_bytes,
            )

        return self._search_traces(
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
            limit=max(1, min(int(limit), HARD_TRACE_LIMIT)),
            spss=max(1, min(int(spss), 20)),
            max_attr_chars=eff_max_attr_chars,
            aggregate_lanes=bool(aggregate_lanes),
            timeout=timeout,
            max_bytes=eff_max_bytes,
        )

    def _get_trace_detail(
        self,
        trace_id: str,
        *,
        max_spans: int,
        max_attr_chars: int,
        aggregate_lanes: bool,
        timeout: float | None,
        max_bytes: int,
    ) -> dict[str, Any]:
        raw = self.tempo.get_trace(trace_id, timeout=timeout)
        spans_out: list[dict[str, Any]] = []
        agg_spans: list[dict[str, Any]] = []
        truncation_reasons: list[str] = []
        attr_truncations = 0
        total_spans = 0

        for batch in raw.get("batches") or []:
            if not isinstance(batch, Mapping):
                continue
            resource_attrs, res_trunc = _decode_attrs(
                (batch.get("resource") or {}).get("attributes")
                if isinstance(batch.get("resource"), Mapping)
                else None,
                max_attr_chars=max_attr_chars,
            )
            attr_truncations += res_trunc
            for scope_span in batch.get("scopeSpans") or []:
                if not isinstance(scope_span, Mapping):
                    continue
                for sp in scope_span.get("spans") or []:
                    if not isinstance(sp, Mapping):
                        continue
                    total_spans += 1
                    raw_attrs, _ = _decode_attrs(sp.get("attributes"), max_attr_chars=None)
                    attrs, sp_trunc = _decode_attrs(
                        sp.get("attributes"), max_attr_chars=max_attr_chars
                    )
                    attr_truncations += sp_trunc
                    start_ns = int(sp.get("startTimeUnixNano") or 0)
                    end_ns = int(sp.get("endTimeUnixNano") or start_ns)
                    duration_ns = max(0, end_ns - start_ns)
                    span_name = str(sp.get("name") or "")
                    tid_val = str(sp.get("traceId") or trace_id)
                    sid_val = str(sp.get("spanId") or "")
                    spans_out.append(
                        {
                            "trace_id": tid_val,
                            "span_id": sid_val,
                            "parent_span_id": str(sp.get("parentSpanId") or ""),
                            "name": span_name,
                            "start_time_ns": start_ns,
                            "end_time_ns": end_ns,
                            "duration_ms": round(duration_ns / 1_000_000.0, 6),
                            "is_metric_log": _is_metric_log_span(span_name, raw_attrs, duration_ns),
                            "attributes": attrs,
                            "resource_attributes": resource_attrs,
                        }
                    )
                    if aggregate_lanes:
                        agg_spans.append(
                            {
                                "trace_id": tid_val,
                                "span_id": sid_val,
                                "name": span_name,
                                "start_time_ns": start_ns,
                                "end_time_ns": end_ns,
                                "attributes": raw_attrs,
                            }
                        )

        lanes: list[dict[str, Any]] | None = None
        if aggregate_lanes:
            lanes = aggregate_lane_intervals(agg_spans)

        if len(spans_out) > max_spans:
            spans_out = spans_out[:max_spans]
            truncation_reasons.append("max_spans")
        if attr_truncations > 0:
            truncation_reasons.append("attribute_value_truncated")

        result: dict[str, Any] = {
            "mode": "detail",
            "trace_id": trace_id,
            "spans": spans_out,
            "total_spans": total_spans,
            "returned_spans": len(spans_out),
            "partial": len(spans_out) < total_spans,
            "truncated": bool(truncation_reasons),
            "truncation_reasons": truncation_reasons,
        }
        if lanes is not None:
            result["lanes"] = lanes
        return enforce_json_budget(result, list_key="spans", max_bytes=max_bytes)

    def _search_traces(
        self,
        *,
        traceql: str | None,
        project: str | None,
        experiment_name: str | None,
        span_name: str | None,
        trace_segment: str | None,
        trace_source: str | None,
        global_step: int | None,
        global_steps: int | str | None,
        metric_name: str | None,
        service_name: str | None,
        start: float | str | None,
        end: float | str | None,
        lookback_seconds: float | None,
        limit: int,
        spss: int,
        max_attr_chars: int,
        aggregate_lanes: bool,
        timeout: float | None,
        max_bytes: int,
    ) -> dict[str, Any]:
        if traceql and str(traceql).strip():
            eff_traceql = str(traceql).strip()
        else:
            preds: list[str] = []
            if project:
                preds.append(f'span.project = "{_quote_traceql(project)}"')
            if experiment_name:
                preds.append(f'span.experiment_name = "{_quote_traceql(experiment_name)}"')
            if span_name:
                preds.append(f'name = "{_quote_traceql(span_name)}"')
            if trace_segment:
                preds.append(f'span."monitor.trace_segment" = "{_quote_traceql(trace_segment)}"')
            if trace_source:
                preds.append(f'span."monitor.trace_source" = "{_quote_traceql(trace_source)}"')
            if global_step is not None:
                preds.append(f"span.global_step = {int(global_step)}")
            if global_steps is not None:
                if isinstance(global_steps, int) and not isinstance(global_steps, bool):
                    preds.append(f"span.global_steps = {global_steps}")
                else:
                    preds.append(f'span.global_steps = "{_quote_traceql(str(global_steps))}"')
            if metric_name:
                preds.append(f'span."metric.name" = "{_quote_traceql(metric_name)}"')
            if service_name:
                preds.append(f'resource.service.name = "{_quote_traceql(service_name)}"')
            eff_traceql = "{ " + " && ".join(preds) + " }" if preds else "{}"

        eff_traceql = _append_traceql_select(eff_traceql)

        now = _time.time()
        end_ts: float | None = None
        start_ts: float | None = None
        if start is not None or end is not None or lookback_seconds is not None:
            end_ts = _parse_timestamp(end, field_name="end") if end is not None else now
            if start is not None:
                start_ts = _parse_timestamp(start, field_name="start")
            elif lookback_seconds is not None:
                start_ts = end_ts - max(1.0, float(lookback_seconds))
            else:
                start_ts = end_ts - 3600.0
            if start_ts > end_ts:
                raise ValueError("start must be <= end")

        raw = self.tempo.search(
            eff_traceql,
            start=int(start_ts) if start_ts is not None else None,
            end=int(end_ts) if end_ts is not None else None,
            limit=limit,
            spss=spss,
            timeout=timeout,
        )

        raw_traces = raw.get("traces") or []
        partial = False
        if isinstance(raw_traces, list) and len(raw_traces) >= limit:
            partial = True

        traces_out: list[dict[str, Any]] = []
        flat_spans: list[dict[str, Any]] = []
        attr_truncations = 0

        for trace in raw_traces:
            if not isinstance(trace, Mapping):
                continue
            tid = str(trace.get("traceID") or trace.get("traceId") or "")
            matched_spans: list[dict[str, Any]] = []
            for span_set in _extract_span_sets(trace):
                ss_spans = span_set.get("spans") or []
                matched_count = span_set.get("matched")
                if isinstance(matched_count, int) and matched_count > len(ss_spans):
                    partial = True
                for sp in ss_spans:
                    if not isinstance(sp, Mapping):
                        continue
                    raw_attrs, _ = _decode_attrs(sp.get("attributes"), max_attr_chars=None)
                    attrs, sp_trunc = _decode_attrs(
                        sp.get("attributes"), max_attr_chars=max_attr_chars
                    )
                    attr_truncations += sp_trunc
                    start_ns = int(sp.get("startTimeUnixNano") or 0)
                    dur_ns = int(sp.get("durationNanos") or 0)
                    end_ns = int(sp.get("endTimeUnixNano") or (start_ns + dur_ns))
                    if dur_ns == 0 and end_ns > start_ns:
                        dur_ns = end_ns - start_ns
                    sp_name = str(sp.get("name") or trace.get("rootTraceName") or "")
                    sid_val = str(sp.get("spanID") or sp.get("spanId") or "")
                    sp_obj = {
                        "trace_id": tid,
                        "span_id": sid_val,
                        "name": sp_name,
                        "start_time_ns": start_ns,
                        "end_time_ns": end_ns,
                        "duration_ms": round(max(0, dur_ns) / 1_000_000.0, 6),
                        "is_metric_log": _is_metric_log_span(sp_name, raw_attrs, max(0, dur_ns)),
                        "attributes": attrs,
                    }
                    matched_spans.append(sp_obj)
                    if aggregate_lanes:
                        flat_spans.append(
                            {
                                "trace_id": tid,
                                "span_id": sid_val,
                                "name": sp_name,
                                "start_time_ns": start_ns,
                                "end_time_ns": end_ns,
                                "attributes": raw_attrs,
                            }
                        )

            traces_out.append(
                {
                    "trace_id": tid,
                    "root_service_name": str(trace.get("rootServiceName") or ""),
                    "root_trace_name": str(trace.get("rootTraceName") or ""),
                    "start_time_ns": int(trace.get("startTimeUnixNano") or 0),
                    "duration_ms": trace.get("durationMs"),
                    "spans": matched_spans,
                }
            )

        truncation_reasons: list[str] = []
        if attr_truncations > 0:
            truncation_reasons.append("attribute_value_truncated")

        result: dict[str, Any] = {
            "mode": "search",
            "traceql": eff_traceql,
            "traces": traces_out,
            "returned_traces": len(traces_out),
            "partial": partial,
            "truncated": bool(truncation_reasons),
            "truncation_reasons": truncation_reasons,
        }
        if start_ts is not None and end_ts is not None:
            result["time_range"] = {"start": start_ts, "end": end_ts}

        if aggregate_lanes:
            win_start_ns = int(start_ts * 1_000_000_000) if start_ts is not None else None
            win_end_ns = int(end_ts * 1_000_000_000) if end_ts is not None else None
            result["lanes"] = aggregate_lane_intervals(
                flat_spans,
                window_start_ns=win_start_ns,
                window_end_ns=win_end_ns,
            )

        return enforce_json_budget(result, list_key="traces", max_bytes=max_bytes)

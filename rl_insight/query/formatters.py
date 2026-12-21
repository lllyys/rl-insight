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

"""Human-readable summary formatters with UTF-8 byte-budget safety (B4)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .budget import DEFAULT_MAX_RESPONSE_BYTES, truncate_utf8_text


def format_summary(
    kind: str,
    payload: Mapping[str, Any],
    *,
    max_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
) -> str:
    """Format query results into a concise summary within *max_bytes* UTF-8 bytes."""
    lines: list[str] = []
    if kind == "experiments":
        items = payload.get("experiments") or []
        lines.append(
            f"Experiments: {payload.get('returned_experiments', len(items))}"
            f"/{payload.get('total_experiments', len(items))}"
        )
        for item in items:
            sources = ",".join(item.get("sources") or [])
            lines.append(
                f"  - {item.get('project')} / {item.get('experiment_name')} "
                f"[sources={sources}, prom={item.get('prometheus_series_count', 0)}, "
                f"tempo={item.get('tempo_trace_count', 0)}]"
            )
    elif kind == "metrics":
        mode = payload.get("mode", "")
        if mode == "discover":
            metrics = payload.get("metrics") or []
            lines.append(
                f"Metrics (discover): {payload.get('returned_metrics', len(metrics))}"
                f"/{payload.get('total_metrics', len(metrics))}"
            )
            for name in metrics:
                lines.append(f"  - {name}")
        else:
            series = payload.get("series") or []
            lines.append(
                f"Metrics ({mode}): {payload.get('promql', '')} "
                f"[{payload.get('returned_series', len(series))}/{payload.get('total_series', len(series))} series]"
            )
            for s in series:
                labels = s.get("metric") or {}
                label_str = ",".join(f"{k}={v}" for k, v in sorted(labels.items()))
                if "value" in s:
                    lines.append(f"  - {{{label_str}}} -> {s['value']}")
                elif "values" in s:
                    vals = s["values"]
                    tail = vals[-1] if vals else None
                    lines.append(f"  - {{{label_str}}} ({len(vals)} pts, last={tail})")
    elif kind == "traces":
        mode = payload.get("mode", "")
        if mode == "detail":
            spans = payload.get("spans") or []
            lines.append(
                f"Trace {payload.get('trace_id', '')}: "
                f"{payload.get('returned_spans', len(spans))}/{payload.get('total_spans', len(spans))} spans"
            )
            for sp in spans:
                tag = " [metric_log]" if sp.get("is_metric_log") else ""
                lines.append(
                    f"  - {sp.get('name')} ({sp.get('span_id')}) {sp.get('duration_ms')}ms{tag}"
                )
        else:
            traces = payload.get("traces") or []
            partial_tag = " [partial]" if payload.get("partial") else ""
            lines.append(f"Traces: {len(traces)}{partial_tag} (traceql={payload.get('traceql', '')})")
            for tr in traces:
                lines.append(
                    f"  - {tr.get('trace_id')} {tr.get('root_service_name')}/{tr.get('root_trace_name')} "
                    f"({len(tr.get('spans') or [])} spans)"
                )
        if payload.get("lanes"):
            lines.append("Lanes:")
            for lane in payload["lanes"]:
                lines.append(
                    f"  - {lane.get('project')}/{lane.get('experiment_name')}/{lane.get('lane_id')}: "
                    f"count={lane.get('count')} total={lane.get('total_ms')}ms "
                    f"p50={lane.get('p50_ms')}ms p95={lane.get('p95_ms')}ms "
                    f"busy_ratio={lane.get('busy_ratio')}"
                )
    else:
        lines.append(str(payload))

    if payload.get("truncated"):
        reasons = ",".join(payload.get("truncation_reasons") or [])
        lines.append(f"[truncated: {reasons}]")
    if payload.get("warnings"):
        for w in payload["warnings"]:
            lines.append(f"[warning] {w}")

    text = "\n".join(lines)
    truncated_text, _ = truncate_utf8_text(text, max_bytes=max_bytes)
    return truncated_text

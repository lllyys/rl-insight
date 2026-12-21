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

"""Command-line entry point for RL-Insight."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
import subprocess
import sys
from pathlib import Path

from . import __version__
from .server.commands import ServerCommands
from .utils.constants import MonitorPaths


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry for ``rl-insight``."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=getattr(logging, str(args.log_level).upper()))
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        return 130


def _build_parser() -> argparse.ArgumentParser:
    """Construct the root argument parser."""
    parser = argparse.ArgumentParser(prog="rl-insight")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Python logging level.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"rl-insight v{__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_server_parser(subparsers)
    _add_query_parser(subparsers)
    _add_mcp_parser(subparsers)
    return parser


def _log_dir_parser() -> argparse.ArgumentParser:
    """Return the shared data-directory argument parser."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=None,
        help="Directory containing persisted RL-Insight data; defaults to ~/.rl-insight/data.",
    )
    return parser


def _add_server_parser(subparsers: argparse._SubParsersAction) -> None:
    commands = ServerCommands()
    server = subparsers.add_parser(
        "server",
        help="Install and manage the RL-Insight server stack.",
    )
    server_subparsers = server.add_subparsers(dest="server_command", required=True)

    install = server_subparsers.add_parser(
        "install",
        help="Download missing Prometheus, Tempo, and Grafana binaries.",
    )
    _add_common_config_args(install)
    install.add_argument(
        "--install-dir",
        type=Path,
        default=None,
        help="Managed install directory used by this installer; default is ~/.rl-insight/services.",
    )
    install.add_argument(
        "--force",
        action="store_true",
        help="Download and reinstall enabled services even when binaries exist.",
    )
    install.add_argument(
        "--local-archive",
        type=Path,
        default=None,
        help="Directory with pre-downloaded .tar.gz or .zip archives; skip download when archive matches.",
    )

    install.set_defaults(func=commands.install)

    start = server_subparsers.add_parser(
        "start",
        help="Start the RL-Insight server stack.",
        parents=[_log_dir_parser()],
    )
    _add_common_config_args(start)
    start.add_argument(
        "--auto-port",
        action="store_true",
        help="Keep available configured ports and automatically replace occupied ports.",
    )
    start.add_argument(
        "--extra-dashboard-dir",
        type=Path,
        default=None,
        help="Directory containing extra Grafana dashboards.",
    )
    mode_group = start.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--detach",
        action="store_true",
        help="Start in background and return immediately.",
    )
    mode_group.add_argument(
        "--attach-logs",
        action="store_true",
        help="Run in foreground and stream service logs.",
    )
    start.set_defaults(func=commands.start)

    status = server_subparsers.add_parser(
        "status",
        help="List persisted projects, experiments, and their time ranges.",
        parents=[_log_dir_parser()],
    )
    status.add_argument(
        "--promtool-bin",
        type=Path,
        default=None,
        help="Path to promtool; auto-detected when omitted.",
    )
    status.set_defaults(func=_handle_server_status)

    stop = server_subparsers.add_parser(
        "stop",
        help="Stop the RL-Insight server stack.",
    )
    _add_common_config_args(stop)
    stop.set_defaults(func=commands.stop)

    targets = server_subparsers.add_parser(
        "targets",
        help="Manage Prometheus scrape targets.",
    )
    target_subparsers = targets.add_subparsers(dest="targets_command", required=True)
    add_targets = target_subparsers.add_parser(
        "add",
        help="Add scrape targets from a YAML file.",
    )
    add_targets.add_argument(
        "target_file",
        type=Path,
        help="YAML file containing Prometheus jobs and targets.",
    )
    _add_common_config_args(add_targets)
    add_targets.set_defaults(func=commands.add_targets)


def _handle_server_status(args: argparse.Namespace) -> int:
    """Inspect persisted data and print the result."""
    from .utils.data_inspection import inspect_data_directory, print_summaries

    data_dir = _resolve_data_dir(args)
    try:
        summaries = inspect_data_directory(data_dir, promtool_bin=args.promtool_bin)
    except (FileNotFoundError, subprocess.CalledProcessError, ValueError) as exc:
        print(f"Server status failed: {exc}", file=sys.stderr)
        return 1

    print_summaries(summaries)
    return 0


def _resolve_data_dir(args: argparse.Namespace) -> Path:
    if args.log_dir is None:
        return (MonitorPaths.STATE_ROOT / "data").resolve()
    return args.log_dir.expanduser().resolve()


def _add_common_config_args(parser: argparse.ArgumentParser) -> None:
    """Attach ``--config`` shared by subcommands that read stack YAML."""
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Server YAML; default is bundled rl_insight/config/config.yaml.",
    )


def _resolve_backend_urls(args: argparse.Namespace) -> tuple[str, str]:
    """Resolve Prometheus and Tempo base URLs from CLI flags, YAML config, or defaults."""
    prom_port = 9090
    tempo_port = 3200
    config_path: Path | None = getattr(args, "config", None)
    if config_path is not None:
        import yaml

        with config_path.expanduser().open("r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
        if isinstance(cfg, dict):
            prom_cfg = cfg.get("prometheus") or {}
            tempo_cfg = cfg.get("tempo") or {}
            if isinstance(prom_cfg, dict) and prom_cfg.get("prometheus_port"):
                prom_port = int(prom_cfg["prometheus_port"])
            if isinstance(tempo_cfg, dict) and tempo_cfg.get("query_port"):
                tempo_port = int(tempo_cfg["query_port"])

    prom_url = getattr(args, "prom_url", None) or f"http://127.0.0.1:{prom_port}"
    tempo_url = getattr(args, "tempo_url", None) or f"http://127.0.0.1:{tempo_port}"
    return str(prom_url), str(tempo_url)


def _add_query_common_args(parser: argparse.ArgumentParser) -> None:
    _add_common_config_args(parser)
    parser.add_argument("--prom-url", default=None, help="Prometheus base URL (default: http://127.0.0.1:9090).")
    parser.add_argument("--tempo-url", default=None, help="Tempo base URL (default: http://127.0.0.1:3200).")
    parser.add_argument(
        "--format",
        dest="output_format",
        default="summary",
        choices=["summary", "json"],
        help="Output format: summary (default) or json.",
    )
    parser.add_argument("--timeout", type=float, default=15.0, help="HTTP request timeout in seconds.")
    parser.add_argument(
        "--max-response-bytes",
        type=int,
        default=32768,
        help="Maximum UTF-8 response size in bytes (default: 32768).",
    )


def _add_query_parser(subparsers: argparse._SubParsersAction) -> None:
    query = subparsers.add_parser(
        "query",
        help="Read-only query interface for Prometheus metrics and Tempo traces.",
    )
    q_sub = query.add_subparsers(dest="query_command", required=True)

    # experiments
    exp = q_sub.add_parser("experiments", help="List distinct (project, experiment_name) pairs.")
    _add_query_common_args(exp)
    exp.add_argument("--project", default=None, help="Filter by exact project name.")
    exp.add_argument("--experiment-name", default=None, help="Filter by exact experiment_name.")
    exp.add_argument("--lookback-hours", type=float, default=168.0, help="Lookback hours (default: 168).")
    exp.add_argument("--start", default=None, help="Start timestamp (Unix seconds or ISO-8601).")
    exp.add_argument("--end", default=None, help="End timestamp (Unix seconds or ISO-8601).")
    exp.add_argument("--limit", type=int, default=100, help="Maximum experiments to return.")
    exp.set_defaults(func=_handle_query_experiments)

    # metrics
    met = q_sub.add_parser("metrics", help="Query Prometheus metrics (metric / promql / discover_pattern).")
    _add_query_common_args(met)
    met.add_argument("--metric", default=None, help="Bare Prometheus metric name.")
    met.add_argument("--promql", default=None, help="Raw PromQL expression (mutually exclusive with project/experiment).")
    met.add_argument("--discover-pattern", default=None, help="Regex pattern to discover metric names.")
    met.add_argument("--project", default=None, help="Filter by project label (not allowed with --promql).")
    met.add_argument("--experiment-name", default=None, help="Filter by experiment_name label (not allowed with --promql).")
    met.add_argument("--mode", default=None, choices=["instant", "range"], help="Query mode.")
    met.add_argument("--time", default=None, help="Instant query evaluation time.")
    met.add_argument("--start", default=None, help="Range start timestamp.")
    met.add_argument("--end", default=None, help="Range end timestamp.")
    met.add_argument("--lookback-seconds", type=float, default=None, help="Relative lookback in seconds.")
    met.add_argument("--step", default=None, help="Range query step (e.g. 15s, 1m).")
    met.add_argument("--max-points", type=int, default=120, help="Max points per series.")
    met.add_argument("--max-series", type=int, default=20, help="Max series returned.")
    met.add_argument("--max-window-seconds", type=float, default=7 * 24 * 3600, help="Max time window in seconds.")
    met.add_argument("--limit", type=int, default=100, help="Max metric names in discover mode.")
    met.set_defaults(func=_handle_query_metrics)

    # traces
    tr = q_sub.add_parser("traces", help="Search Tempo traces or fetch a trace by trace_id.")
    _add_query_common_args(tr)
    tr.add_argument("--trace-id", default=None, help="Hex trace ID for detail mode.")
    tr.add_argument("--traceql", default=None, help="Raw TraceQL query.")
    tr.add_argument("--project", default=None, help="Filter span.project.")
    tr.add_argument("--experiment-name", default=None, help="Filter span.experiment_name.")
    tr.add_argument("--span-name", default=None, help="Filter span name.")
    tr.add_argument("--trace-segment", default=None, help="Filter span.\"monitor.trace_segment\".")
    tr.add_argument("--trace-source", default=None, help="Filter span.\"monitor.trace_source\".")
    tr.add_argument("--global-step", type=int, default=None, help="Filter span.global_step.")
    tr.add_argument("--global-steps", default=None, help="Filter span.global_steps.")
    tr.add_argument("--metric-name", default=None, help="Filter span.\"metric.name\".")
    tr.add_argument("--service-name", default=None, help="Filter resource.service.name.")
    tr.add_argument("--start", default=None, help="Search start timestamp.")
    tr.add_argument("--end", default=None, help="Search end timestamp.")
    tr.add_argument("--lookback-seconds", type=float, default=None, help="Relative lookback in seconds.")
    tr.add_argument("--limit", type=int, default=20, help="Max traces returned.")
    tr.add_argument("--spss", type=int, default=3, help="Spans per spanSet.")
    tr.add_argument("--max-spans", type=int, default=50, help="Max spans in detail mode.")
    tr.add_argument("--max-attr-chars", type=int, default=256, help="Max attribute string length.")
    tr.add_argument("--aggregate-lanes", action="store_true", default=False, help="Aggregate lane intervals.")
    tr.set_defaults(func=_handle_query_traces)


def _emit_query_output(kind: str, payload: dict, args: argparse.Namespace) -> int:
    import json
    from .query import format_summary

    budget = int(args.max_response_bytes)
    if args.output_format == "json":
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
    else:
        if budget <= 1:
            raise ValueError(f"max_response_bytes={budget} is too small for summary output.")
        text = format_summary(kind, payload, max_bytes=budget - 1) + "\n"
    encoded_len = len(text.encode("utf-8"))
    if encoded_len > budget:
        raise ValueError(
            f"Final encoded output ({encoded_len} bytes including trailing newline) "
            f"exceeds max_response_bytes={budget}."
        )
    sys.stdout.write(text)
    return 0


def _cli_json_budget(args: argparse.Namespace) -> int:
    budget = int(args.max_response_bytes)
    if budget <= 1:
        raise ValueError(f"max_response_bytes={budget} is too small for CLI output.")
    return budget - 1


def _handle_query_experiments(args: argparse.Namespace) -> int:
    from .query import QueryClient, ReadOnlyBackendError

    try:
        prom_url, tempo_url = _resolve_backend_urls(args)
        client = QueryClient(
            prometheus_url=prom_url,
            tempo_url=tempo_url,
            timeout=args.timeout,
            max_response_bytes=_cli_json_budget(args),
        )
        payload = client.list_experiments(
            project=args.project,
            experiment_name=args.experiment_name,
            lookback_hours=args.lookback_hours,
            start=args.start,
            end=args.end,
            limit=args.limit,
            timeout=args.timeout,
        )
        return _emit_query_output("experiments", payload, args)
    except (ValueError, ReadOnlyBackendError, OSError) as exc:
        print(f"Query failed: {exc}", file=sys.stderr)
        return 1


def _handle_query_metrics(args: argparse.Namespace) -> int:
    from .query import QueryClient, ReadOnlyBackendError

    try:
        prom_url, tempo_url = _resolve_backend_urls(args)
        client = QueryClient(
            prometheus_url=prom_url,
            tempo_url=tempo_url,
            timeout=args.timeout,
            max_response_bytes=_cli_json_budget(args),
        )
        payload = client.query_metrics(
            metric=args.metric,
            promql=args.promql,
            discover_pattern=args.discover_pattern,
            project=args.project,
            experiment_name=args.experiment_name,
            mode=args.mode,
            time=args.time,
            start=args.start,
            end=args.end,
            lookback_seconds=args.lookback_seconds,
            step=args.step,
            max_points=args.max_points,
            max_series=args.max_series,
            max_window_seconds=args.max_window_seconds,
            limit=args.limit,
            timeout=args.timeout,
        )
        return _emit_query_output("metrics", payload, args)
    except (ValueError, ReadOnlyBackendError, OSError) as exc:
        print(f"Query failed: {exc}", file=sys.stderr)
        return 1


def _handle_query_traces(args: argparse.Namespace) -> int:
    from .query import QueryClient, ReadOnlyBackendError

    try:
        prom_url, tempo_url = _resolve_backend_urls(args)
        client = QueryClient(
            prometheus_url=prom_url,
            tempo_url=tempo_url,
            timeout=args.timeout,
            max_response_bytes=_cli_json_budget(args),
        )
        payload = client.query_traces(
            trace_id=args.trace_id,
            traceql=args.traceql,
            project=args.project,
            experiment_name=args.experiment_name,
            span_name=args.span_name,
            trace_segment=args.trace_segment,
            trace_source=args.trace_source,
            global_step=args.global_step,
            global_steps=args.global_steps,
            metric_name=args.metric_name,
            service_name=args.service_name,
            start=args.start,
            end=args.end,
            lookback_seconds=args.lookback_seconds,
            limit=args.limit,
            spss=args.spss,
            max_spans=args.max_spans,
            max_attr_chars=args.max_attr_chars,
            aggregate_lanes=args.aggregate_lanes,
            timeout=args.timeout,
        )
        return _emit_query_output("traces", payload, args)
    except (ValueError, ReadOnlyBackendError, OSError) as exc:
        print(f"Query failed: {exc}", file=sys.stderr)
        return 1


def _add_mcp_parser(subparsers: argparse._SubParsersAction) -> None:
    mcp_parser = subparsers.add_parser(
        "mcp",
        help="Start the optional streamable-http MCP server for RL-Insight.",
    )
    _add_common_config_args(mcp_parser)
    mcp_parser.add_argument("--prom-url", default=None, help="Prometheus base URL (locked at startup).")
    mcp_parser.add_argument("--tempo-url", default=None, help="Tempo base URL (locked at startup).")
    mcp_parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    mcp_parser.add_argument("--port", type=int, default=18081, help="Bind port (default: 18081).")
    mcp_parser.add_argument("--path", default="/mcp", help="Streamable-HTTP endpoint path (default: /mcp).")
    mcp_parser.add_argument(
        "--auth-token",
        default=None,
        help="Bearer token required for HTTP requests (mandatory for non-loopback binds).",
    )
    mcp_parser.add_argument(
        "--allow-insecure-no-auth",
        action="store_true",
        default=False,
        help="Explicitly allow non-loopback bind without --auth-token (prints security WARNING).",
    )
    mcp_parser.add_argument(
        "--allowed-hosts",
        action="append",
        default=None,
        help="Additional allowed Host header hostnames (comma-separated or repeatable).",
    )
    mcp_parser.add_argument("--timeout", type=float, default=15.0, help="Backend HTTP timeout in seconds.")
    mcp_parser.add_argument(
        "--max-response-bytes",
        type=int,
        default=32768,
        help="Maximum UTF-8 response size in bytes (default: 32768).",
    )
    mcp_parser.set_defaults(func=_handle_mcp_serve)


def _handle_mcp_serve(args: argparse.Namespace) -> int:
    try:
        import mcp  # noqa: F401
        from .mcp.server import serve_http
    except ImportError:
        print(
            "Optional MCP dependencies are not installed. "
            'Install them with: pip install "rl-insight[mcp]"',
            file=sys.stderr,
        )
        return 2

    try:
        prom_url, tempo_url = _resolve_backend_urls(args)
        allowed_hosts: list[str] | None = None
        if args.allowed_hosts:
            allowed_hosts = [
                h.strip()
                for item in args.allowed_hosts
                for h in str(item).split(",")
                if h.strip()
            ]
        return serve_http(
            prometheus_url=prom_url,
            tempo_url=tempo_url,
            host=args.host,
            port=args.port,
            path=args.path,
            auth_token=args.auth_token,
            allow_insecure_no_auth=args.allow_insecure_no_auth,
            allowed_hosts=allowed_hosts,
            timeout=args.timeout,
            max_response_bytes=args.max_response_bytes,
        )
    except ValueError as exc:
        print(f"MCP server configuration error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

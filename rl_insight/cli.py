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
    prom_port, tempo_port = 9090, 3200
    config_path: Path | None = getattr(args, "config", None)
    if config_path is not None:
        import yaml

        with config_path.expanduser().open("r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
        if isinstance(cfg, dict):
            prom_cfg, tempo_cfg = cfg.get("prometheus") or {}, cfg.get("tempo") or {}
            if isinstance(prom_cfg, dict) and prom_cfg.get("prometheus_port"):
                prom_port = int(prom_cfg["prometheus_port"])
            if isinstance(tempo_cfg, dict) and tempo_cfg.get("query_port"):
                tempo_port = int(tempo_cfg["query_port"])
    return (
        str(getattr(args, "prom_url", None) or f"http://127.0.0.1:{prom_port}"),
        str(getattr(args, "tempo_url", None) or f"http://127.0.0.1:{tempo_port}"),
    )


def _add_query_common_args(parser: argparse.ArgumentParser) -> None:
    _add_common_config_args(parser)
    parser.add_argument("--prom-url", default=None, help="Prometheus base URL (default: http://127.0.0.1:9090).")
    parser.add_argument("--tempo-url", default=None, help="Tempo base URL (default: http://127.0.0.1:3200).")
    parser.add_argument("--timeout", type=float, default=15.0, help="HTTP request timeout in seconds.")
    parser.add_argument(
        "--max-response-bytes", type=int, default=32768,
        help="Maximum UTF-8 JSON response size in bytes (hard cap: 32768).",
    )


def _add_query_parser(subparsers: argparse._SubParsersAction) -> None:
    query = subparsers.add_parser("query", help="Read-only JSON query CLI for Prometheus and Tempo.")
    q_sub = query.add_subparsers(dest="query_command", required=True)

    exp = q_sub.add_parser("experiments", help="List distinct (project, experiment_name) pairs.")
    _add_query_common_args(exp)
    exp.add_argument("--project", default=None)
    exp.add_argument("--experiment-name", default=None)
    exp.add_argument("--lookback-hours", type=float, default=168.0)
    exp.add_argument("--start", default=None)
    exp.add_argument("--end", default=None)
    exp.add_argument("--limit", type=int, default=100)
    exp.set_defaults(func=lambda a: _run_query(a, "list_experiments", (
        "project", "experiment_name", "lookback_hours", "start", "end", "limit", "timeout",
    )))

    met = q_sub.add_parser("metrics", help="Query Prometheus metrics (metric / promql / discover_pattern).")
    _add_query_common_args(met)
    met.add_argument("--metric", default=None)
    met.add_argument("--promql", default=None)
    met.add_argument("--discover-pattern", default=None)
    met.add_argument("--project", default=None)
    met.add_argument("--experiment-name", default=None)
    met.add_argument("--mode", default=None, choices=["instant", "range"])
    met.add_argument("--time", default=None)
    met.add_argument("--start", default=None)
    met.add_argument("--end", default=None)
    met.add_argument("--lookback-seconds", type=float, default=None)
    met.add_argument("--step", default=None)
    met.add_argument("--max-points", type=int, default=120)
    met.add_argument("--max-series", type=int, default=20)
    met.add_argument("--max-window-seconds", type=float, default=7 * 24 * 3600)
    met.add_argument("--limit", type=int, default=100)
    met.set_defaults(func=lambda a: _run_query(a, "query_metrics", (
        "metric", "promql", "discover_pattern", "project", "experiment_name", "mode", "time",
        "start", "end", "lookback_seconds", "step", "max_points", "max_series",
        "max_window_seconds", "limit", "timeout",
    )))

    tr = q_sub.add_parser("traces", help="Search Tempo traces or fetch a trace by trace_id.")
    _add_query_common_args(tr)
    tr.add_argument("--trace-id", default=None)
    tr.add_argument("--traceql", default=None)
    tr.add_argument("--project", default=None)
    tr.add_argument("--experiment-name", default=None)
    tr.add_argument("--span-name", default=None)
    tr.add_argument("--trace-segment", default=None)
    tr.add_argument("--global-step", type=int, default=None)
    tr.add_argument("--metric-name", default=None)
    tr.add_argument("--service-name", default=None)
    tr.add_argument("--start", default=None)
    tr.add_argument("--end", default=None)
    tr.add_argument("--lookback-seconds", type=float, default=None)
    tr.add_argument("--limit", type=int, default=20)
    tr.add_argument("--spss", type=int, default=3)
    tr.add_argument("--max-spans", type=int, default=50)
    tr.add_argument("--max-attr-chars", type=int, default=256)
    tr.set_defaults(func=lambda a: _run_query(a, "query_traces", (
        "trace_id", "traceql", "project", "experiment_name", "span_name", "trace_segment",
        "global_step", "metric_name", "service_name", "start", "end", "lookback_seconds",
        "limit", "spss", "max_spans", "max_attr_chars", "timeout",
    )))


def _run_query(args: argparse.Namespace, method_name: str, fields: tuple[str, ...]) -> int:
    import json
    from .query import DEFAULT_MAX_RESPONSE_BYTES, QueryClient, ReadOnlyBackendError

    try:
        eff_budget = min(int(args.max_response_bytes), DEFAULT_MAX_RESPONSE_BYTES)
        if eff_budget <= 1:
            raise ValueError(f"max_response_bytes={eff_budget} is too small for CLI JSON output.")
        prom_url, tempo_url = _resolve_backend_urls(args)
        client = QueryClient(
            prometheus_url=prom_url, tempo_url=tempo_url,
            timeout=args.timeout, max_response_bytes=eff_budget - 1,
        )
        payload = getattr(client, method_name)(**{k: getattr(args, k) for k in fields})
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
        encoded_len = len(text.encode("utf-8"))
        if encoded_len > eff_budget:
            raise ValueError(
                f"Final encoded output ({encoded_len} bytes including trailing newline) "
                f"exceeds max_response_bytes={eff_budget}."
            )
        sys.stdout.write(text)
        return 0
    except (ValueError, ReadOnlyBackendError, OSError) as exc:
        print(f"Query failed: {exc}", file=sys.stderr)
        return 1


def _add_mcp_parser(subparsers: argparse._SubParsersAction) -> None:
    mcp_parser = subparsers.add_parser("mcp", help="Start the optional streamable-http MCP server.")
    _add_query_common_args(mcp_parser)
    mcp_parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    mcp_parser.add_argument("--port", type=int, default=18081, help="Bind port (default: 18081).")
    mcp_parser.add_argument("--path", default="/mcp", help="Streamable-HTTP endpoint path (default: /mcp).")
    mcp_parser.add_argument(
        "--auth-token", default=None,
        help="Bearer token for HTTP requests (mandatory for non-loopback binds).",
    )
    mcp_parser.add_argument(
        "--allowed-hosts", action="append", default=None,
        help="Additional allowed Host header hostnames (comma-separated or repeatable).",
    )
    mcp_parser.set_defaults(func=_handle_mcp_serve)


def _handle_mcp_serve(args: argparse.Namespace) -> int:
    try:
        import mcp  # noqa: F401
        from .mcp.server import serve_http
    except ImportError:
        print('Optional MCP dependencies are not installed. Install with: pip install "rl-insight[mcp]"', file=sys.stderr)
        return 2

    try:
        prom_url, tempo_url = _resolve_backend_urls(args)
        allowed_hosts = (
            [h.strip() for item in args.allowed_hosts for h in str(item).split(",") if h.strip()]
            if args.allowed_hosts
            else None
        )
        return serve_http(
            prometheus_url=prom_url, tempo_url=tempo_url, host=args.host, port=args.port,
            path=args.path, auth_token=args.auth_token, allowed_hosts=allowed_hosts,
            timeout=args.timeout, max_response_bytes=args.max_response_bytes,
        )
    except ValueError as exc:
        print(f"MCP server configuration error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

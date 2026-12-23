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
import subprocess
import sys
from collections.abc import Sequence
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


def _add_args(
    parser: argparse.ArgumentParser, specs: tuple[tuple[str, dict], ...]
) -> None:
    for flag, kwargs in specs:
        parser.add_argument(flag, **kwargs)


def _add_query_common_args(parser: argparse.ArgumentParser) -> None:
    _add_common_config_args(parser)
    _add_args(
        parser,
        (
            (
                "--prom-url",
                {
                    "default": None,
                    "help": "Prometheus base URL (default: http://127.0.0.1:9090).",
                },
            ),
            (
                "--tempo-url",
                {
                    "default": None,
                    "help": "Tempo base URL (default: http://127.0.0.1:3200).",
                },
            ),
            (
                "--timeout",
                {
                    "type": float,
                    "default": 15.0,
                    "help": "HTTP request timeout in seconds.",
                },
            ),
            (
                "--max-response-bytes",
                {
                    "type": int,
                    "default": 32768,
                    "help": "Maximum UTF-8 JSON response size in bytes (hard cap: 32768).",
                },
            ),
        ),
    )


def _add_query_parser(subparsers: argparse._SubParsersAction) -> None:
    query = subparsers.add_parser(
        "query", help="Read-only JSON query CLI for Prometheus and Tempo."
    )
    q_sub = query.add_subparsers(dest="query_command", required=True)
    subcommands = (
        (
            "experiments",
            "List distinct (project, experiment_name) pairs.",
            "list_experiments",
            (
                ("--project", {"default": None}),
                ("--experiment-name", {"default": None}),
                ("--lookback-hours", {"type": float, "default": 168.0}),
                ("--start", {"default": None}),
                ("--end", {"default": None}),
                ("--limit", {"type": int, "default": 100}),
            ),
        ),
        (
            "metrics",
            "Query Prometheus metrics (metric / promql / discover_pattern).",
            "query_metrics",
            (
                ("--metric", {"default": None}),
                ("--promql", {"default": None}),
                ("--discover-pattern", {"default": None}),
                ("--project", {"default": None}),
                ("--experiment-name", {"default": None}),
                ("--mode", {"default": None, "choices": ["instant", "range"]}),
                ("--time", {"default": None}),
                ("--start", {"default": None}),
                ("--end", {"default": None}),
                ("--lookback-seconds", {"type": float, "default": None}),
                ("--step", {"default": None}),
                ("--max-points", {"type": int, "default": 120}),
                ("--max-series", {"type": int, "default": 20}),
                ("--max-window-seconds", {"type": float, "default": 7 * 24 * 3600}),
                ("--limit", {"type": int, "default": 100}),
            ),
        ),
        (
            "traces",
            "Search Tempo traces or fetch a trace by trace_id.",
            "query_traces",
            (
                ("--trace-id", {"default": None}),
                ("--traceql", {"default": None}),
                ("--project", {"default": None}),
                ("--experiment-name", {"default": None}),
                ("--span-name", {"default": None}),
                ("--trace-segment", {"default": None}),
                ("--global-step", {"type": int, "default": None}),
                ("--metric-name", {"default": None}),
                ("--service-name", {"default": None}),
                ("--start", {"default": None}),
                ("--end", {"default": None}),
                ("--lookback-seconds", {"type": float, "default": None}),
                ("--limit", {"type": int, "default": 20}),
                ("--spss", {"type": int, "default": 3}),
                ("--max-spans", {"type": int, "default": 50}),
                ("--max-attr-chars", {"type": int, "default": 256}),
            ),
        ),
    )
    for name, help_text, method_name, specs in subcommands:
        sub = q_sub.add_parser(name, help=help_text)
        _add_query_common_args(sub)
        _add_args(sub, specs)
        fields = tuple(flag.lstrip("-").replace("-", "_") for flag, _ in specs) + (
            "timeout",
        )
        sub.set_defaults(func=lambda a, m=method_name, f=fields: _run_query(a, m, f))


def _run_query(
    args: argparse.Namespace, method_name: str, fields: tuple[str, ...]
) -> int:
    import json

    from .query import DEFAULT_MAX_RESPONSE_BYTES, QueryClient, ReadOnlyBackendError

    try:
        eff_budget = min(int(args.max_response_bytes), DEFAULT_MAX_RESPONSE_BYTES)
        if eff_budget <= 1:
            raise ValueError(
                f"max_response_bytes={eff_budget} is too small for CLI JSON output."
            )
        prom_url, tempo_url = _resolve_backend_urls(args)
        client = QueryClient(
            prometheus_url=prom_url,
            tempo_url=tempo_url,
            timeout=args.timeout,
            max_response_bytes=eff_budget - 1,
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
    mcp_parser = subparsers.add_parser(
        "mcp", help="Start the optional streamable-http MCP server."
    )
    _add_query_common_args(mcp_parser)
    mcp_parser.add_argument(
        "--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)."
    )
    mcp_parser.add_argument(
        "--port", type=int, default=18081, help="Bind port (default: 18081)."
    )
    mcp_parser.add_argument(
        "--path", default="/mcp", help="Streamable-HTTP endpoint path (default: /mcp)."
    )
    mcp_parser.add_argument(
        "--auth-token",
        default=None,
        help="Bearer token for HTTP requests (mandatory for non-loopback binds).",
    )
    mcp_parser.add_argument(
        "--allowed-hosts",
        action="append",
        default=None,
        help="Additional allowed Host header hostnames (comma-separated or repeatable).",
    )
    mcp_parser.set_defaults(func=_handle_mcp_serve)


def _handle_mcp_serve(args: argparse.Namespace) -> int:
    try:
        import mcp  # noqa: F401

        from .mcp.server import serve_http
    except ImportError:
        print(
            'Optional MCP dependencies are not installed. Install with: pip install "rl-insight[mcp]"',
            file=sys.stderr,
        )
        return 2

    try:
        prom_url, tempo_url = _resolve_backend_urls(args)
        allowed_hosts = (
            [
                h.strip()
                for item in args.allowed_hosts
                for h in str(item).split(",")
                if h.strip()
            ]
            if args.allowed_hosts
            else None
        )
        return serve_http(
            prometheus_url=prom_url,
            tempo_url=tempo_url,
            host=args.host,
            port=args.port,
            path=args.path,
            auth_token=args.auth_token,
            allowed_hosts=allowed_hosts,
            timeout=args.timeout,
            max_response_bytes=args.max_response_bytes,
        )
    except ValueError as exc:
        print(f"MCP server configuration error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

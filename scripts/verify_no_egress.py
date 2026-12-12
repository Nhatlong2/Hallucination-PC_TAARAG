#!/usr/bin/env python3
"""Air-gapped network egress verifier for PC-TAARAG (CON-004, AC-003, DEPLOYMENT_GUIDE §5.2).

Attempts short-timeout outbound TCP/DNS connections to well-known public Internet
endpoints (``huggingface.co:443``, ``pypi.org:443``, ``1.1.1.1:443``).
Exits ``0`` ONLY when 100% of external connections fail (proving air-gapped
isolation under ``--network none`` or Docker ``internal: true``); exits ``1``
if ANY outbound connection succeeds.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import socket
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

DEFAULT_EGRESS_TARGETS: tuple[tuple[str, int], ...] = (
    ("huggingface.co", 443),
    ("pypi.org", 443),
    ("1.1.1.1", 443),
)

ConnectFn = Callable[[tuple[str, int], float], Any]
ResolveFn = Callable[[str, int], Any]


def _is_ip_literal(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def _default_connect(address: tuple[str, int], timeout: float) -> Any:
    return socket.create_connection(address, timeout=timeout)


def _default_resolve(host: str, port: int) -> Any:
    return socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)


def verify_no_egress(
    targets: Sequence[tuple[str, int]] = DEFAULT_EGRESS_TARGETS,
    *,
    timeout_s: float = 2.0,
    connect_fn: ConnectFn | None = None,
    resolve_fn: ResolveFn | None = None,
) -> dict[str, Any]:
    """Probe outbound Internet targets and return PASS only when 100% fail to connect."""
    active_connect = _default_connect if connect_fn is None else connect_fn
    active_resolve = _default_resolve if resolve_fn is None else resolve_fn
    results: list[dict[str, Any]] = []
    reachable_targets: list[str] = []

    for host, port in targets:
        target_label = f"{host}:{port}"
        dns_resolved = False
        dns_error: str | None = None
        tcp_connected = False
        tcp_error: str | None = None

        if not _is_ip_literal(host):
            try:
                active_resolve(host, port)
                dns_resolved = True
            except OSError as exc:
                dns_error = f"{type(exc).__name__}: {exc}"

        try:
            conn = active_connect((host, port), timeout_s)
            tcp_connected = True
            if hasattr(conn, "close"):
                conn.close()
        except OSError as exc:
            tcp_error = f"{type(exc).__name__}: {exc}"

        if tcp_connected:
            reachable_targets.append(target_label)

        results.append(
            {
                "target": target_label,
                "dns_resolved": dns_resolved,
                "dns_error": dns_error,
                "tcp_connected": tcp_connected,
                "tcp_error": tcp_error,
                "isolated": not tcp_connected,
            }
        )

    air_gapped = len(reachable_targets) == 0
    return {
        "passed": air_gapped,
        "air_gapped": air_gapped,
        "timeout_s": timeout_s,
        "targets_checked": len(targets),
        "reachable_count": len(reachable_targets),
        "reachable_targets": reachable_targets,
        "results": results,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for verify_no_egress.py."""
    parser = argparse.ArgumentParser(
        description=(
            "Verify container is strictly air-gapped (exits 0 only when all external "
            "Internet probes fail)."
        )
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=2.0,
        help="Per-target socket timeout in seconds (default: 2.0).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path to save JSON report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning 0 if fully isolated and 1 if any egress succeeds."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    report = verify_no_egress(timeout_s=args.timeout)
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    print(rendered)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")

    if not report["passed"]:
        print(
            f"[SECURITY ALERT] External Internet egress succeeded to: "
            f"{report['reachable_targets']}. Container is NOT air-gapped!",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

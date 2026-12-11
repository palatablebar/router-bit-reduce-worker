"""Module entrypoint for ``python3 -m router_bit_reduce`` execution."""

from __future__ import annotations

import os
import sys
from typing import Sequence

from router_bit_reduce.cli import main as cli_main


def _resolve_default_args(raw_args: Sequence[str]) -> list[str]:
    """Provide a safe default command when invoked without subcommand arguments."""
    args = list(raw_args)
    if args:
        return args
    default_cmd = os.environ.get("ROUTER_BIT_DEFAULT_CMD", "demo").strip()
    if default_cmd in ("demo", "bench", "fault-replay", "fuzz"):
        return [default_cmd]
    return ["demo"]


def run_module_entry(argv: Sequence[str] | None = None) -> int:
    """Validate Python runtime floor and invoke the package CLI entrypoint."""
    if sys.version_info < (3, 11):
        sys.stderr.write("router_bit_reduce requires Python 3.11 or newer.\n")
        return 2
    effective_args = _resolve_default_args(
        sys.argv[1:] if argv is None else argv
    )
    try:
        return cli_main(effective_args)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(run_module_entry())

"""Command-line entry point."""

import argparse
from collections.abc import Sequence

from . import __version__
from .logging_utils import ensure_utf8_stdio


def main(argv: Sequence[str] | None = None) -> int:
    ensure_utf8_stdio()
    parser = argparse.ArgumentParser(prog="asr-kit", description="Local-first ASR toolkit")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.parse_args(argv)
    parser.print_help()
    return 0

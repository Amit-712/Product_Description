"""CLI entry point for test-set evaluation."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    return subprocess.call(
        [sys.executable, "-m", "src.evaluate", *sys.argv[1:]],
        cwd=PROJECT_ROOT,
    )


if __name__ == "__main__":
    sys.exit(main())

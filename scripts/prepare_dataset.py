"""Dataset preparation CLI."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare product attribute NER dataset.")
    parser.add_argument(
        "--import-pdf",
        type=Path,
        metavar="PDF_TEXT",
        help="Import from PDF plain-text extract.",
    )
    parser.add_argument(
        "--dedupe",
        action="store_true",
        help="Deduplicate exact descriptions on import.",
    )
    parser.add_argument(
        "--annotate-draft",
        action="store_true",
        help="Generate draft annotations for human review.",
    )
    parser.add_argument(
        "--promote",
        action="store_true",
        help="Promote reviewed draft to ground-truth products.json.",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Run dataset validation.",
    )
    parser.add_argument(
        "--split",
        action="store_true",
        help="Create template-group train/validation/test splits.",
    )
    parser.add_argument(
        "--show-tokens",
        action="store_true",
        help="Print token-label alignment examples from train split.",
    )
    args = parser.parse_args()

    if args.import_pdf:
        cmd = [
            sys.executable,
            "-m",
            "src.import_raw",
            "--pdf-text",
            str(args.import_pdf),
        ]
        if args.dedupe:
            cmd.append("--dedupe")
        return subprocess.call(cmd, cwd=PROJECT_ROOT)

    if args.annotate_draft:
        return subprocess.call([sys.executable, "-m", "src.annotate_draft"], cwd=PROJECT_ROOT)

    if args.promote:
        return subprocess.call(
            [sys.executable, "-m", "src.annotate_draft", "--promote"],
            cwd=PROJECT_ROOT,
        )

    if args.validate:
        return subprocess.call([sys.executable, "-m", "src.validate_dataset"], cwd=PROJECT_ROOT)

    if args.split:
        cmd = [sys.executable, "-m", "src.prepare_data"]
        if args.dedupe:
            cmd.append("--dedupe")
        return subprocess.call(cmd, cwd=PROJECT_ROOT)

    if args.show_tokens:
        return subprocess.call(
            [sys.executable, "scripts/show_tokenized_examples.py"],
            cwd=PROJECT_ROOT,
        )

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())

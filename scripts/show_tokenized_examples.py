"""Print tokenized examples with aligned BIO labels for manual verification."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import TRAIN_FILE
from src.tokenization import format_tokenized_example, load_tokenizer, tokenize_and_align


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Show token-label alignment examples.")
    parser.add_argument(
        "--input",
        type=Path,
        default=TRAIN_FILE,
        help="Processed split JSON file.",
    )
    parser.add_argument(
        "--num-examples",
        type=int,
        default=3,
        help="Number of examples to print.",
    )
    args = parser.parse_args(argv)

    if not args.input.exists():
        print(f"Split file not found: {args.input}. Run: python -m src.prepare_data", file=sys.stderr)
        return 1

    records = json.loads(args.input.read_text(encoding="utf-8"))
    tokenizer = load_tokenizer()

    for index, record in enumerate(records[: args.num_examples]):
        tokenized = tokenize_and_align(record["text"], record["entities"], tokenizer)
        print("=" * 72)
        print(f"Example {index + 1}")
        print(f"Text: {record['text']}")
        print(format_tokenized_example(tokenized))
        print()

    return 0


if __name__ == "__main__":
    sys.exit(main())

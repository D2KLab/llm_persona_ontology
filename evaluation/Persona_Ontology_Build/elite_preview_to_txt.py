"""Write PersonaHub ElitePersonas preview descriptions as individual text files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE.parent / "datasets/PersonaHub/ElitePersonas/elite_personas_500_near_mean.jsonl"
DEFAULT_OUTPUT = HERE / "personas_txt"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                        help="ElitePersonas preview JSONL file")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                        help="Folder for persona_1.txt, persona_2.txt, and so on")
    parser.add_argument("--max", type=int, dest="max_personas",
                        help="Write only the first N personas (default: all)")
    args = parser.parse_args()

    if args.max_personas is not None and args.max_personas < 1:
        parser.error("--max must be a positive integer")
    if not args.input.is_file():
        parser.error(f"Input file does not exist: {args.input}")

    written = 0
    with args.input.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if args.max_personas is not None and written >= args.max_personas:
                break
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                parser.error(f"Invalid JSON on line {line_number}: {exc}")
            description = record.get("persona") if isinstance(record, dict) else None
            if not isinstance(description, str) or not description.strip():
                parser.error(f"Missing persona description on line {line_number}")
            args.output_dir.mkdir(parents=True, exist_ok=True)
            (args.output_dir / f"persona_{written + 1}.txt").write_text(
                description.strip() + "\n", encoding="utf-8"
            )
            written += 1

    print(f"Wrote {written} persona text files to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

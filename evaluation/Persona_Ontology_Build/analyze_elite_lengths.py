"""Summarize ElitePersonas lengths and optionally select records near the mean."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from statistics import mean, median


DEFAULT_INPUT = (
    Path(__file__).resolve().parent.parent
    / "datasets/PersonaHub/ElitePersonas/elite_personas_preview_1000.jsonl"
)
PERCENTILES = (10, 25, 50, 75, 90, 95, 99)


def percentile(sorted_values: list[int], percent: int) -> float:
    """Return a linearly interpolated percentile, including both endpoints."""
    position = (len(sorted_values) - 1) * percent / 100
    lower = int(position)
    fraction = position - lower
    if fraction == 0:
        return float(sorted_values[lower])
    return sorted_values[lower] + fraction * (
        sorted_values[lower + 1] - sorted_values[lower]
    )


def print_summary(label: str, values: list[int]) -> None:
    ordered = sorted(values)
    print(f"\n{label}")
    print(f"  min:    {ordered[0]:,.0f}")
    print(f"  mean:   {mean(ordered):,.1f}")
    print(f"  median: {median(ordered):,.1f}")
    for percent in PERCENTILES:
        if percent != 50:
            print(f"  p{percent:<2}:    {percentile(ordered, percent):,.1f}")
    print(f"  max:    {ordered[-1]:,.0f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                        help="ElitePersonas JSONL file (default: bundled 1,000-record preview)")
    parser.add_argument("--select-count", type=int,
                        help="Select this many personas closest to the input mean word count")
    parser.add_argument("--output", type=Path,
                        help="JSONL file for selected personas (requires --select-count)")
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Input file does not exist: {args.input}")
    if (args.select_count is None) != (args.output is None):
        parser.error("--select-count and --output must be used together")
    if args.select_count is not None and args.select_count < 1:
        parser.error("--select-count must be a positive integer")
    if args.output is not None and args.output.resolve() == args.input.resolve():
        parser.error("--output must differ from --input")

    word_lengths: list[int] = []
    character_lengths: list[int] = []
    record_lines: list[int] = []
    source_lines: list[str] = []
    with args.input.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                parser.error(f"Invalid JSON on line {line_number}: {exc}")
            description = record.get("persona") if isinstance(record, dict) else None
            if not isinstance(description, str) or not description.strip():
                parser.error(f"Missing persona description on line {line_number}")
            description = description.strip()
            record_lines.append(line_number)
            source_lines.append(line)
            word_lengths.append(len(re.findall(r"\S+", description)))
            character_lengths.append(len(description))

    if not record_lines:
        parser.error(f"No persona descriptions found in {args.input}")
    if args.select_count is not None and args.select_count > len(record_lines):
        parser.error(f"--select-count exceeds the {len(record_lines)} available personas")

    print(f"Input: {args.input}")
    print(f"Personas: {len(record_lines):,}")
    print_summary("Words (whitespace-separated)", word_lengths)
    print_summary("Characters (including spaces, excluding surrounding whitespace)",
                  character_lengths)
    shortest = min(range(len(word_lengths)), key=word_lengths.__getitem__)
    longest = max(range(len(word_lengths)), key=word_lengths.__getitem__)
    print(f"\nShortest by words: line {record_lines[shortest]} "
          f"({word_lengths[shortest]} words, {character_lengths[shortest]} characters)")
    print(f"Longest by words:  line {record_lines[longest]} "
          f"({word_lengths[longest]} words, {character_lengths[longest]} characters)")

    if args.select_count is not None:
        average_words = mean(word_lengths)
        # Source order breaks ties in distance, so selection is reproducible.
        selected = sorted(range(len(word_lengths)),
                          key=lambda index: (abs(word_lengths[index] - average_words), index))
        selected = sorted(selected[:args.select_count])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as destination:
            for index in selected:
                destination.write(source_lines[index].rstrip("\n") + "\n")
        print(f"\nSelected {len(selected):,} personas closest to the "
              f"{average_words:.1f}-word mean; ties use source order.")
        print_summary("Selected words", [word_lengths[index] for index in selected])
        print_summary("Selected characters", [character_lengths[index] for index in selected])
        print(f"Wrote: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Compare the lengths of text and ontology PersonaGym personas.

The script matches ``persona_N.txt`` with ``persona_N.yaml`` and reports
whitespace-insensitive character and word counts for each representation.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from statistics import mean, pstdev


WORD_PATTERN = re.compile(r"\b[\w'-]+\b", re.UNICODE)


def file_length(path: Path) -> dict[str, int]:
    """Return whitespace-insensitive character and word counts."""
    text = path.read_text(encoding="utf-8")
    return {
        # Ignore line breaks, indentation, and other whitespace so formatting
        # changes do not affect the length comparison.
        "characters": len(re.sub(r"\s+", "", text)),
        "words": len(WORD_PATTERN.findall(text)),
    }


def collect_lengths(directory: Path, suffix: str) -> dict[str, dict[str, int]]:
    """Collect lengths keyed by persona ID, such as ``persona_1``."""
    return {
        path.stem: file_length(path)
        for path in sorted(directory.glob(f"*{suffix}"))
        if path.is_file()
    }


def summarize(values: list[float]) -> dict[str, float | int]:
    return {
        "count": len(values),
        "average": mean(values),
        "std": pstdev(values) if len(values) > 1 else 0.0,
        "minimum": min(values),
        "maximum": max(values),
    }


def compare_lengths(text_dir: Path, ontology_dir: Path) -> dict[str, object]:
    text = collect_lengths(text_dir, ".txt")
    ontology = collect_lengths(ontology_dir, ".yaml")
    persona_ids = sorted(text.keys() & ontology.keys())
    if not persona_ids:
        raise ValueError("No matching persona files were found")

    metrics = ("characters", "words")
    method_statistics: dict[str, dict[str, dict[str, float | int]]] = {}
    for method, lengths in (("text", text), ("ontology", ontology)):
        method_statistics[method] = {
            metric: summarize([lengths[persona][metric] for persona in persona_ids])
            for metric in metrics
        }

    differences = {
        metric: summarize(
            [ontology[persona][metric] - text[persona][metric] for persona in persona_ids]
        )
        for metric in metrics
    }
    return {
        "matched_personas": len(persona_ids),
        "text_only": sorted(text.keys() - ontology.keys()),
        "ontology_only": sorted(ontology.keys() - text.keys()),
        "statistics": method_statistics,
        "ontology_minus_text": differences,
    }


def print_report(report: dict[str, object]) -> None:
    statistics = report["statistics"]
    differences = report["ontology_minus_text"]
    print(f"Matched personas: {report['matched_personas']}")
    print("\nAverage lengths")
    print(f"{'Metric':<12} {'Text':>12} {'Ontology':>12} {'Difference':>12}")
    print("-" * 52)
    for metric in ("characters", "words"):
        text_average = statistics["text"][metric]["average"]
        ontology_average = statistics["ontology"][metric]["average"]
        difference = differences[metric]["average"]
        print(f"{metric:<12} {text_average:>12.2f} {ontology_average:>12.2f} {difference:>12.2f}")

    print("\nDifference = ontology minus text; positive means ontology is longer.")
    print(f"{'Metric':<12} {'Avg diff':>12} {'Std diff':>12} {'Min':>12} {'Max':>12}")
    print("-" * 64)
    for metric in ("characters", "words"):
        values = differences[metric]
        print(
            f"{metric:<12} {values['average']:>12.2f} {values['std']:>12.2f} "
            f"{values['minimum']:>12.0f} {values['maximum']:>12.0f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text-dir", type=Path)
    parser.add_argument("--ontology-dir", type=Path)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    text_dir = args.text_dir or project_root / "PersonaGym/personaTxt"
    ontology_dir = args.ontology_dir or project_root / "PersonaGym/personaOnt"
    report = compare_lengths(text_dir, ontology_dir)
    print_report(report)
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

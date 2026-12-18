"""Calculate mean and standard deviation for PersonaGym scores.

By default, the script reads the text-persona and ontology-persona score files
from ``PersonaGym/scores`` and prints one summary table for each method.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, median, pstdev, stdev
from typing import Any


DEFAULT_SCORE_FILES = {
    "text_personas": Path("PersonaGym/scores/txt_full_run1/scores.json"),
    "ontology_personas": Path("PersonaGym/scores/ontology_full_run1/scores.json"),
}


def load_scores(path: Path) -> dict[str, Any]:
    """Load and validate one PersonaGym score JSON file."""
    with path.open(encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict) or not isinstance(data.get("per_persona"), dict):
        raise ValueError(f"Expected a JSON object with a 'per_persona' object: {path}")
    return data


def merge_score_files(paths: list[Path], *, overlap: str = "error") -> dict[str, Any]:
    """Merge persona records, requiring an explicit choice for conflicting duplicates."""
    rows = {}
    protocols = set()
    for path in paths:
        data = load_scores(path)
        protocols.add(data.get("scoring_protocol"))
        for persona, scores in data["per_persona"].items():
            if persona in rows and rows[persona] != scores:
                if overlap == "error":
                    raise ValueError(f"Conflicting scores for {persona} in {path}; "
                                     "choose --overlap first or --overlap last explicitly")
                print(f"Overlap: {persona}; keeping {overlap} record")
                if overlap == "first":
                    continue
            rows[persona] = scores
    if len(protocols) > 1:
        raise ValueError("Cannot combine score files with different scoring protocols")
    return {"per_persona": rows,
            "PersonaScore": {persona: scores["PersonaScore"] for persona, scores in rows.items()},
            "scoring_protocol": next(iter(protocols), None)}


def score_columns(data: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Return aligned score columns keyed by persona ID."""
    rows = data["per_persona"]
    columns: dict[str, dict[str, float]] = {}
    for persona, scores in rows.items():
        for category, value in scores.items():
            columns.setdefault(category, {})[persona] = float(value)

    persona_scores = data.get("PersonaScore")
    if isinstance(persona_scores, dict):
        columns["PersonaScore"] = {
            persona: float(value) for persona, value in persona_scores.items()
        }
    return columns


def calculate_statistics(data: dict[str, Any], *, sample_std: bool = False) -> dict[str, dict[str, float | int]]:
    """Return count, mean, and standard deviation for every score column."""
    rows = data["per_persona"]
    columns: dict[str, list[float]] = {}

    for persona, scores in rows.items():
        if not isinstance(scores, dict):
            raise ValueError(f"Scores for {persona!r} must be an object")
        for category, value in scores.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Score {category!r} for {persona!r} is not numeric")
            columns.setdefault(category, []).append(float(value))

    # Prefer the top-level PersonaScore values when present, but also support
    # files where PersonaScore exists only inside each per-persona record.
    persona_scores = data.get("PersonaScore")
    if isinstance(persona_scores, dict):
        columns["PersonaScore"] = [float(value) for value in persona_scores.values()]
    elif "PersonaScore" not in columns:
        raise ValueError(f"No PersonaScore values found in score file")

    result: dict[str, dict[str, float | int]] = {}
    std_function = stdev if sample_std else pstdev
    for category, values in columns.items():
        if not values:
            continue
        result[category] = {
            "count": len(values),
            "mean": mean(values),
            "std": std_function(values) if len(values) > 1 else 0.0,
        }
    return result


def print_report(reports: dict[str, dict[str, dict[str, float | int]]], *, sample_std: bool) -> None:
    """Print a compact report that can be read directly in the terminal."""
    std_label = "sample std" if sample_std else "population std"
    for method, statistics in reports.items():
        print(f"\n{method}")
        print(f"{'Score':<24} {'N':>5} {'Average':>10} {std_label.title():>16}")
        print("-" * 59)
        for category, values in statistics.items():
            print(
                f"{category:<24} {values['count']:>5} "
                f"{values['mean']:>10.4f} {values['std']:>16.4f}"
            )


def compare_methods(
    text_data: dict[str, Any], ontology_data: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Compare ontology minus text scores for matching personas."""
    text_columns = score_columns(text_data)
    ontology_columns = score_columns(ontology_data)
    comparisons: dict[str, dict[str, Any]] = {}

    try:
        from scipy.stats import pearsonr, ttest_rel, wilcoxon
    except ImportError:
        pearsonr = ttest_rel = wilcoxon = None

    for category in sorted(text_columns.keys() & ontology_columns.keys()):
        persona_ids = sorted(text_columns[category].keys() & ontology_columns[category].keys())
        text_values = [text_columns[category][persona] for persona in persona_ids]
        ontology_values = [ontology_columns[category][persona] for persona in persona_ids]
        differences = [ontology - text for ontology, text in zip(ontology_values, text_values)]
        if not differences:
            continue
        difference_std = stdev(differences) if len(differences) > 1 else 0.0

        result: dict[str, Any] = {
            "count": len(differences),
            "mean_difference_ontology_minus_text": mean(differences),
            "median_difference": median(differences),
            "std_difference": difference_std,
            "ontology_better": sum(value > 0 for value in differences),
            "text_better": sum(value < 0 for value in differences),
            "ties": sum(value == 0 for value in differences),
            "paired_effect_size_dz": (
                mean(differences) / difference_std if difference_std else 0.0
            ),
        }
        if pearsonr is not None and len(text_values) > 1:
            result["pearson_correlation"] = float(pearsonr(text_values, ontology_values).statistic)
            result["paired_t_p_value"] = float(ttest_rel(ontology_values, text_values).pvalue)
            try:
                result["wilcoxon_p_value"] = float(
                    wilcoxon(ontology_values, text_values).pvalue
                )
            except ValueError:
                # This occurs when every paired difference is zero.
                result["wilcoxon_p_value"] = 1.0
        comparisons[category] = result

    return comparisons


def calculate_rank_changes(
    text_data: dict[str, Any], ontology_data: dict[str, Any], limit: int = 10
) -> list[dict[str, Any]]:
    """Return personas with the largest PersonaScore ranking changes."""
    text_scores = score_columns(text_data)["PersonaScore"]
    ontology_scores = score_columns(ontology_data)["PersonaScore"]
    persona_ids = text_scores.keys() & ontology_scores.keys()
    text_rank = {
        persona: rank
        for rank, (persona, _) in enumerate(
            sorted(((p, text_scores[p]) for p in persona_ids), key=lambda item: item[1], reverse=True),
            start=1,
        )
    }
    ontology_rank = {
        persona: rank
        for rank, (persona, _) in enumerate(
            sorted(
                ((p, ontology_scores[p]) for p in persona_ids),
                key=lambda item: item[1],
                reverse=True,
            ),
            start=1,
        )
    }
    changes = [
        {
            "persona": persona,
            "text_rank": text_rank[persona],
            "ontology_rank": ontology_rank[persona],
            "rank_change": text_rank[persona] - ontology_rank[persona],
        }
        for persona in persona_ids
    ]
    return sorted(changes, key=lambda item: abs(item["rank_change"]), reverse=True)[:limit]


def print_comparison(comparisons: dict[str, dict[str, Any]]) -> None:
    """Print paired comparisons between the two methods."""
    print("\nPaired comparison (ontology minus text)")
    print(
        f"{'Score':<24} {'N':>5} {'Mean diff':>11} {'Median':>9} "
        f"{'Ont. wins':>10} {'Text wins':>10} {'Ties':>6} {'p-value':>10}"
    )
    print("-" * 91)
    for category, values in comparisons.items():
        if category.startswith("_"):
            continue
        p_value = values.get("paired_t_p_value")
        p_text = f"{p_value:.4g}" if p_value is not None else "n/a"
        print(
            f"{category:<24} {values['count']:>5} "
            f"{values['mean_difference_ontology_minus_text']:>11.4f} "
            f"{values['median_difference']:>9.4f} "
            f"{values['ontology_better']:>10} {values['text_better']:>10} "
            f"{values['ties']:>6} {p_text:>10}"
        )

    print("\nLargest PersonaScore ranking changes (positive = ontology ranking improved)")
    print(f"{'Persona':<14} {'Text rank':>10} {'Ontology rank':>14} {'Change':>8}")
    print("-" * 50)
    for change in comparisons["_rank_changes"]:
        print(
            f"{change['persona']:<14} {change['text_rank']:>10} "
            f"{change['ontology_rank']:>14} {change['rank_change']:>8}"
        )


def generate_plots(
    text_data: dict[str, Any], ontology_data: dict[str, Any], output_dir: Path
) -> None:
    """Save plots that compare score distributions and paired results."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError(
            "Plotting requires matplotlib. Install dependencies with "
            "'pip install matplotlib'."
        ) from error

    output_dir.mkdir(parents=True, exist_ok=True)
    text_columns = score_columns(text_data)
    ontology_columns = score_columns(ontology_data)
    categories = sorted(text_columns.keys() & ontology_columns.keys())
    labels = [category.replace(" ", "\n") for category in categories]

    # Average score with one standard-deviation error bars.
    figure, axis = plt.subplots(figsize=(12, 6))
    positions = list(range(len(categories)))
    text_means = [mean(list(text_columns[c].values())) for c in categories]
    ontology_means = [mean(list(ontology_columns[c].values())) for c in categories]
    text_errors = [pstdev(list(text_columns[c].values())) for c in categories]
    ontology_errors = [pstdev(list(ontology_columns[c].values())) for c in categories]
    width = 0.38
    axis.bar([p - width / 2 for p in positions], text_means, width, yerr=text_errors,
             capsize=4, label="Text personas")
    axis.bar([p + width / 2 for p in positions], ontology_means, width, yerr=ontology_errors,
             capsize=4, label="Ontology personas")
    axis.set_xticks(positions, labels)
    axis.set_ylabel("Average score")
    axis.set_title("Average scores by category (error bars = population std)")
    axis.set_ylim(0, 5.5)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "average_scores.png", dpi=200)
    plt.close(figure)

    # Distribution of scores for each category and method.
    figure, axis = plt.subplots(figsize=(14, 7))
    box_data = []
    box_labels = []
    for category in categories:
        box_data.extend([list(text_columns[category].values()), list(ontology_columns[category].values())])
        box_labels.extend([f"Text\n{category}", f"Ontology\n{category}"])
    axis.boxplot(box_data, tick_labels=box_labels, showmeans=True)
    axis.set_ylabel("Score")
    axis.set_title("Score distributions by category and method")
    axis.set_ylim(0, 5.5)
    axis.tick_params(axis="x", labelsize=8)
    figure.autofmt_xdate(rotation=25)
    figure.tight_layout()
    figure.savefig(output_dir / "score_distributions.png", dpi=200)
    plt.close(figure)

    # Paired differences for every category.
    figure, axis = plt.subplots(figsize=(12, 6))
    differences = [
        [ontology_columns[c][persona] - text_columns[c][persona]
         for persona in text_columns[c].keys() & ontology_columns[c].keys()]
        for c in categories
    ]
    axis.boxplot(differences, tick_labels=labels, showmeans=True)
    axis.axhline(0, color="black", linewidth=1)
    axis.set_ylabel("Ontology score − text score")
    axis.set_title("Paired score differences by category")
    figure.tight_layout()
    figure.savefig(output_dir / "paired_differences.png", dpi=200)
    plt.close(figure)

    # Overall PersonaScore correlation between methods.
    personas = sorted(text_columns["PersonaScore"].keys() & ontology_columns["PersonaScore"].keys())
    text_scores = [text_columns["PersonaScore"][p] for p in personas]
    ontology_scores = [ontology_columns["PersonaScore"][p] for p in personas]
    figure, axis = plt.subplots(figsize=(7, 7))
    axis.scatter(text_scores, ontology_scores, alpha=0.6)
    axis.plot([0, 5], [0, 5], linestyle="--", color="black", label="Equal score")
    axis.set_xlabel("Text PersonaScore")
    axis.set_ylabel("Ontology PersonaScore")
    axis.set_title("PersonaScore comparison")
    axis.set_xlim(0, 5.2)
    axis.set_ylim(0, 5.2)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "personascore_scatter.png", dpi=200)
    plt.close(figure)

    print(f"\nPlots saved to: {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text-scores", nargs="+", type=Path,
                        default=[DEFAULT_SCORE_FILES["text_personas"]])
    parser.add_argument("--ontology-scores", nargs="+", type=Path,
                        default=[DEFAULT_SCORE_FILES["ontology_personas"]])
    parser.add_argument("--overlap", choices=("error", "first", "last"), default="error",
                        help="How to resolve conflicting persona scores across input files")
    parser.add_argument("--no-plots", action="store_true", help="Only calculate numerical metrics")
    parser.add_argument(
        "--sample-std",
        action="store_true",
        help="Use sample standard deviation (ddof=1); default is population std (ddof=0).",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        help="Also save the statistics as JSON at this path.",
    )
    parser.add_argument(
        "--plot-dir",
        type=Path,
        default=Path("PersonaGym/scores/plots"),
        help="Directory for generated plots (default: PersonaGym/scores/plots).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[2]
    input_files = {"text_personas": args.text_scores, "ontology_personas": args.ontology_scores}
    loaded_data = {method: merge_score_files([project_root / path for path in paths], overlap=args.overlap)
                   for method, paths in input_files.items()}
    reports = {
        method: calculate_statistics(data, sample_std=args.sample_std)
        for method, data in loaded_data.items()
    }
    print_report(reports, sample_std=args.sample_std)
    comparisons = compare_methods(loaded_data["text_personas"], loaded_data["ontology_personas"])
    comparisons["_rank_changes"] = calculate_rank_changes(
        loaded_data["text_personas"], loaded_data["ontology_personas"]
    )
    print_comparison(comparisons)
    plot_dir = args.plot_dir if args.plot_dir.is_absolute() else project_root / args.plot_dir
    if not args.no_plots:
        try:
            generate_plots(loaded_data["text_personas"], loaded_data["ontology_personas"], plot_dir)
        except RuntimeError as error:
            print(f"\nWarning: {error}")

    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        output = {"standard_deviation": "sample (ddof=1)" if args.sample_std else "population (ddof=0)",
                  "input_files": {method: [str(path) for path in paths] for method, paths in input_files.items()},
                  "overlap_policy": args.overlap,
                  "method_statistics": reports, "paired_comparison": comparisons}
        args.json_output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

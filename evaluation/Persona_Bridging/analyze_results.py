"""Summarize saved TXT/YAML results and make two plots without running models."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import re
from statistics import mean, median, stdev
import tempfile


HERE = Path(__file__).resolve().parent
MODES = ("txt", "yaml")


def numeric(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass
class Run:
    persona: int
    mode: str
    path: Path
    scores: dict[str, float]
    configuration: dict
    error: str = ""

    @property
    def overall(self) -> float | None:
        return self.scores.get("overall") if not self.error else None


def configuration(data: dict, report: dict) -> dict:
    history = data.get("conversation_history")
    return {
        "answer_model": data.get("target_model"),
        "evaluator_model": data.get("evaluator_model"),
        "embedding_model": report.get("embedding_model"),
        "embedding_source": report.get("embedding_source"),
        "scoring_method": report.get("method"),
        "questions": len(history) if isinstance(history, list) else None,
        "mask_persona_values": data.get("mask_persona_values"),
        "excluded_yaml_fields": sorted(data.get("excluded_yaml_fields") or []),
    }


def collect_runs(results_dir: Path, start: int, end: int | None) -> tuple[list[Run], int]:
    # Snapshot the file list first. New results appearing later are included next time.
    paths = list(results_dir.glob("persona_*/*/*/result.json"))
    latest = {}
    for path in paths:
        mode = path.parents[1].name
        match = re.fullmatch(r"persona_(\d+)", path.parents[2].name)
        if mode not in MODES or not match:
            continue
        persona = int(match.group(1))
        if persona < start or (end is not None and persona > end):
            continue
        key = (persona, mode)
        # Pipeline run-directory names are sortable UTC timestamps.
        if key not in latest or path.parent.name > latest[key].parent.name:
            latest[key] = path

    runs = []
    for (persona, mode), path in sorted(latest.items()):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("result.json is not an object")
            report = data.get("similarity_report")
            if not isinstance(report, dict):
                raise ValueError("Missing similarity_report object")
            raw_scores = report.get("scores", {})
            if not isinstance(raw_scores, dict):
                raise ValueError("scores is not an object")
            scores = {key: float(value) for key, value in raw_scores.items() if numeric(value)}
            error = str(report.get("error") or "")
            if "overall" not in scores:
                error = error or "Missing or nonfinite overall similarity score"
            runs.append(Run(persona, mode, path, scores, configuration(data, report), error))
        except (OSError, ValueError, TypeError) as exc:
            runs.append(Run(persona, mode, path, {}, {}, f"{type(exc).__name__}: {exc}"))
    return runs, len(paths)


def paired_runs(runs: list[Run]) -> tuple[list[tuple[Run, Run]], list[int]]:
    valid = {(run.persona, run.mode): run for run in runs if run.overall is not None}
    pairs, mismatched = [], []
    for persona in sorted({run.persona for run in runs}):
        txt, yaml = valid.get((persona, "txt")), valid.get((persona, "yaml"))
        if txt is None or yaml is None:
            continue
        if txt.configuration != yaml.configuration:
            mismatched.append(persona)
        else:
            pairs.append((txt, yaml))
    return pairs, mismatched


def describe(values: list[float]) -> dict:
    return {
        "n": len(values),
        "mean": mean(values) if values else None,
        "sd": stdev(values) if len(values) > 1 else None,
        "median": median(values) if values else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }


def fmt(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.6f}"


def stats_table(rows: list[tuple[str, list[float]]]) -> list[str]:
    width = max([10, *(len(label) for label, _ in rows)])
    lines = [f"{'Metric':<{width}} {'N':>6} {'Mean':>11} {'SD':>11} {'Median':>11} {'Min':>11} {'Max':>11}"]
    for label, values in rows:
        stats = describe(values)
        lines.append(f"{label:<{width}} {stats['n']:>6} " + " ".join(
            f"{fmt(stats[key]):>11}" for key in ("mean", "sd", "median", "min", "max")
        ))
    return lines


def ranges(numbers) -> str:
    groups = []
    for number in sorted(set(numbers)):
        if groups and number == groups[-1][-1] + 1:
            groups[-1].append(number)
        else:
            groups.append([number])
    return ", ".join(str(group[0]) if len(group) == 1 else f"{group[0]}-{group[-1]}"
                     for group in groups) or "none"


def win_counts(differences: list[float]) -> tuple[int, int, int]:
    ties = sum(math.isclose(value, 0, rel_tol=0, abs_tol=1e-9) for value in differences)
    yaml_wins = sum(value > 1e-9 for value in differences)
    return yaml_wins, len(differences) - yaml_wins - ties, ties


def build_report(runs: list[Run], pairs: list[tuple[Run, Run]], mismatched: list[int],
                 results_dir: Path, snapshot: str, scanned: int) -> str:
    valid = {mode: [run for run in runs if run.mode == mode and run.overall is not None]
             for mode in MODES}
    txt_values = [txt.overall for txt, _ in pairs]
    yaml_values = [yaml.overall for _, yaml in pairs]
    differences = [yaml - txt for txt, yaml in zip(txt_values, yaml_values)]
    yaml_wins, txt_wins, ties = win_counts(differences)
    lines = [
        "TXT VS YAML — SAVED PERSONA RESULTS",
        f"Snapshot (UTC): {snapshot}",
        f"Results directory: {results_dir}",
        f"Saved result files discovered: {scanned} (all modes/ranges, including older runs)",
        "Selection: latest saved result.json per persona/mode within the requested range.",
        "An invalid latest run is excluded; an older successful run is not substituted.",
        "Folders without result.json are ignored. The running experiment is never modified.",
        "", "COUNTS", "",
    ]
    for mode in MODES:
        saved = sum(run.mode == mode for run in runs)
        lines.append(f"{mode.upper()}: {saved} selected; {len(valid[mode])} valid; "
                     f"{saved - len(valid[mode])} failed/unreadable")
    lines += [f"Compatible scored TXT/YAML pairs: {len(pairs)}",
              f"Configuration-mismatched pairs excluded: {len(mismatched)} ({ranges(mismatched)})",
              "", "PAIRED OVERALL SCORES (PRIMARY COMPARISON; SAME PERSONAS)", ""]
    lines += stats_table([("TXT", txt_values), ("YAML", yaml_values), ("YAML - TXT", differences)])
    lines += ["", f"YAML higher: {yaml_wins}; TXT higher: {txt_wins}; ties: {ties} (tolerance 1e-9).",
              "SD is the sample standard deviation (N-1); N < 2 is reported as N/A.",
              "Overall means weight each persona equally, using the saved overall score.",
              "Failed/missing scores are excluded, not replaced with zero; real zeros are retained.",
              "", "ALL AVAILABLE VALID OVERALL SCORES (UNPAIRED; DIFFERENT SAMPLE SIZES)", ""]
    lines += stats_table([(mode.upper(), [run.overall for run in valid[mode]]) for mode in MODES])
    txt_ids = {run.persona for run in valid["txt"]}
    yaml_ids = {run.persona for run in valid["yaml"]}
    lines += ["", f"Valid TXT without valid YAML: {ranges(txt_ids - yaml_ids)}",
              f"Valid YAML without valid TXT: {ranges(yaml_ids - txt_ids)}",
              "", "INTERPRETATION", "",
              "TXT uses field names/values extracted from source text; YAML uses ontology fields.",
              "The two overall scores therefore average different reference field sets.",
              "Pairing means the same persona and matching recorded model/scoring settings;",
              "it does not guarantee identical interview questions or reference schemas.",
              "These are descriptive comparisons of saved runs; they do not isolate format alone.",
              "", "RECORDED CONFIGURATIONS (ALL VALID SELECTED RUNS)", ""]
    for mode in MODES:
        counts = Counter(json.dumps(run.configuration, sort_keys=True) for run in valid[mode])
        for config, count in sorted(counts.items()):
            lines.append(f"{mode.upper()} N={count}: {config}")
    lines += ["", "PER-FIELD SCORES WITHIN THE PAIRED SAMPLE", "",
              "Field names are kept separate by mode; missing fields do not count as zero."]
    for index, mode in enumerate(MODES):
        fields = {}
        for pair in pairs:
            for field, score in pair[index].scores.items():
                if field != "overall":
                    fields.setdefault(field, []).append(score)
        lines += ["", mode.upper(), ""] + stats_table(sorted(fields.items()))
    lines += ["", "EXCLUDED FAILED/UNREADABLE LATEST RUNS", ""]
    failed = [run for run in runs if run.overall is None]
    if not failed:
        lines.append("none")
    for run in failed:
        lines.append(f"persona_{run.persona} {run.mode}: {run.error}\n  {run.path}")
    lines += ["", "PAIRED PERSONA SCORES AND SELECTED RUNS", "",
              "Persona  TXT         YAML        YAML-TXT    TXT run ID / YAML run ID"]
    for txt, yaml in pairs:
        lines.append(f"{txt.persona:<8} {txt.overall:.6f}    {yaml.overall:.6f}    "
                     f"{yaml.overall - txt.overall:+.6f}    "
                     f"{txt.path.parent.name} / {yaml.path.parent.name}")
    lines += ["", "SELECTED RUN FILES (INCLUDING UNPAIRED AND FAILED RUNS)", ""]
    for run in runs:
        lines.append(f"persona_{run.persona} {run.mode}: {run.path}")
    return "\n".join(lines) + "\n"


def make_plots(pairs: list[tuple[Run, Run]], output_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    txt = [left.overall for left, _ in pairs]
    yaml = [right.overall for _, right in pairs]
    colors = ("#377EB8", "#139487")
    subtitle = f"{len(pairs)} paired personas · latest saved runs · matching settings"
    limits = (min([0.0, *txt, *yaml]) - 0.03, max([1.0, *txt, *yaml]) + 0.03)
    style = {"font.family": "DejaVu Sans", "font.size": 11,
             "axes.spines.top": False, "axes.spines.right": False,
             "axes.titleweight": "bold", "figure.facecolor": "white"}
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
        ax.set_title(f"TXT vs YAML: score distributions\n{subtitle}", pad=18)
        ax.set_ylabel("Overall similarity score")
        ax.set_ylim(*limits)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
        if pairs:
            box = ax.boxplot([txt, yaml], positions=[1, 2], widths=0.38,
                             patch_artist=True, showfliers=False,
                             medianprops={"color": "#263238", "linewidth": 2})
            rng = random.Random(42)
            for position, values, color, patch in zip((1, 2), (txt, yaml), colors, box["boxes"]):
                patch.set_facecolor(color)
                patch.set_alpha(0.25)
                ax.scatter([position + rng.uniform(-0.11, 0.11) for _ in values],
                           values, s=15, color=color, alpha=0.32, edgecolors="none")
                ax.scatter([position], [mean(values)], marker="D", color=color,
                           edgecolors="white", linewidths=0.8, s=70, zorder=4)
            ax.set_xticks([1, 2], [
                f"{mode}\nMean {fmt(mean(values))}\nSD {fmt(describe(values)['sd'])}"
                for mode, values in (("TXT", txt), ("YAML", yaml))
            ])
            ax.text(0.98, 0.02, "Line: median · diamond: mean\nSD: sample standard deviation",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color="#52616B")
        else:
            ax.text(0.5, 0.5, "No compatible scored TXT/YAML pairs yet",
                    transform=ax.transAxes, ha="center")
            ax.set_xticks([1, 2], ["TXT", "YAML"])
        fig.savefig(output_dir / "01_score_distributions.png", dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 7), layout="constrained")
        ax.set_title(f"TXT vs YAML: paired persona scores\n{subtitle}", pad=18)
        ax.plot(limits, limits, "--", color="#87949E", linewidth=1.2, label="Equal scores")
        if pairs:
            differences = [right - left for left, right in zip(txt, yaml)]
            wins = win_counts(differences)
            for label, color, predicate in (
                (f"YAML higher ({wins[0]})", colors[1], lambda delta: delta > 1e-9),
                (f"TXT higher ({wins[1]})", colors[0], lambda delta: delta < -1e-9),
                (f"Tie ({wins[2]})", "#87949E", lambda delta: abs(delta) <= 1e-9),
            ):
                selected = [i for i, delta in enumerate(differences) if predicate(delta)]
                if selected:
                    ax.scatter([txt[i] for i in selected], [yaml[i] for i in selected],
                               color=color, alpha=0.65, s=28, edgecolors="white",
                               linewidths=0.4, label=label)
        else:
            ax.text(0.5, 0.5, "No compatible scored TXT/YAML pairs yet",
                    transform=ax.transAxes, ha="center")
        ax.set(xlabel="TXT overall similarity", ylabel="YAML overall similarity",
               xlim=limits, ylim=limits, aspect="equal")
        ax.grid(alpha=0.18)
        ax.set_axisbelow(True)
        ax.legend(loc="upper left", frameon=False, fontsize=10)
        fig.savefig(output_dir / "02_paired_scores.png", dpi=200)
        plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=HERE / "outputs" / "personas")
    parser.add_argument("--output-dir", type=Path,
                        help="New output folder (default: outputs/analysis/<UTC timestamp>)")
    parser.add_argument("--start-number", type=int, default=1)
    parser.add_argument("--end-number", type=int)
    args = parser.parse_args()
    if args.start_number < 1 or (args.end_number is not None and args.end_number < args.start_number):
        parser.error("Require 1 <= --start-number <= --end-number")
    results_dir = args.results_dir.expanduser().resolve()
    if not results_dir.is_dir():
        parser.error(f"Results directory does not exist: {results_dir}")
    snapshot = datetime.now(timezone.utc)
    runs, scanned = collect_runs(results_dir, args.start_number, args.end_number)
    if not runs:
        parser.error("No saved TXT/YAML result.json files found in the selected range")
    pairs, mismatched = paired_runs(runs)
    report = build_report(runs, pairs, mismatched, results_dir, snapshot.isoformat(), scanned)
    output_dir = (args.output_dir or HERE / "outputs" / "analysis" /
                  snapshot.strftime("%Y%m%dT%H%M%S%fZ")).expanduser().resolve()
    if output_dir.exists():
        parser.error(f"Output directory already exists; choose a new folder: {output_dir}")
    # Use a temporary writable plotting cache; importing matplotlib never loads models.
    with tempfile.TemporaryDirectory(prefix="persona-analysis-mpl-") as cache:
        previous_cache = os.environ.get("MPLCONFIGDIR")
        previous_xdg_cache = os.environ.get("XDG_CACHE_HOME")
        os.environ.setdefault("MPLCONFIGDIR", cache)
        os.environ.setdefault("XDG_CACHE_HOME", cache)
        try:
            try:
                import matplotlib  # noqa: F401
            except ImportError:
                parser.error("Matplotlib is required; use the Persona_Bridging Python environment "
                             "with requirements.txt installed")
            output_dir.mkdir(parents=True, exist_ok=False)
            (output_dir / "summary.txt").write_text(report, encoding="utf-8")
            make_plots(pairs, output_dir)
        finally:
            if previous_cache is None:
                os.environ.pop("MPLCONFIGDIR", None)
            if previous_xdg_cache is None:
                os.environ.pop("XDG_CACHE_HOME", None)
    print(f"Paired personas: {len(pairs)}; configuration mismatches: {len(mismatched)}")
    for index, mode in enumerate(MODES):
        values = [pair[index].overall for pair in pairs]
        stats = describe(values)
        print(f"{mode.upper()}: mean={fmt(stats['mean'])}; SD={fmt(stats['sd'])}; N={stats['n']}")
    for filename in ("summary.txt", "01_score_distributions.png", "02_paired_scores.png"):
        print(f"Saved: {output_dir / filename}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Run paired TXT/YAML bridging comparisons for a chosen number of personas."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from bridging_env import DEFAULT_ENV, read_env
from persona_inputs import PERSONA_ROOT, available_pairs, load_pair


HERE = Path(__file__).resolve().parent
NUMBERED_PERSONA = re.compile(r"persona_(\d+)")


def numbered_pairs(root: Path, start_number: int, count: int):
    pairs = available_pairs(root)
    selected = []
    for name, paths in pairs.items():
        match = NUMBERED_PERSONA.fullmatch(name)
        if match and int(match.group(1)) >= start_number:
            selected.append((int(match.group(1)), name, paths))
    selected.sort(key=lambda item: (item[0], item[1]))
    if len(selected) < count:
        raise ValueError(
            f"Requested {count} matched personas starting at {start_number}, "
            f"but found only {len(selected)} in {root}"
        )
    return selected[:count]


def write_summary(output_dir: Path, rows: list[dict], settings: dict) -> None:
    complete = [row for row in rows if row["status"] == "complete"]
    def average(key: str):
        scores = [row[key] for row in complete if row[key] is not None]
        return mean(scores) if scores else None

    summary = {
        "settings": settings,
        "completed": len(complete),
        "failed": len(rows) - len(complete),
        "txt_mean_overall": average("txt_overall"),
        "yaml_mean_overall": average("yaml_overall"),
        "mean_yaml_minus_txt": average("yaml_minus_txt"),
        "personas": rows,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=(
            "persona", "status", "txt_overall", "yaml_overall", "yaml_minus_txt",
            "txt_result", "yaml_result", "comparison", "error",
        ))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, required=True,
                        help="Number of matched personas to compare")
    parser.add_argument("--start-number", type=int, default=1,
                        help="First persona number to consider (default: 1)")
    parser.add_argument("--persona-root", type=Path, default=PERSONA_ROOT,
                        help="Folder containing personas_txt/ and persona_yaml/")
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV)
    parser.add_argument("--output-dir", type=Path,
                        help="Comparison folder (default: outputs/comparisons/<timestamp>)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show selected personas and settings without loading models")
    parser.add_argument("--exclude-agent-type", action="store_true",
                        help="Remove hasAgentType from injected YAML and YAML scoring references")
    args = parser.parse_args()
    if args.count < 1 or args.start_number < 1:
        parser.error("--count and --start-number must be positive")
    args.persona_root = args.persona_root.expanduser().resolve()
    try:
        config = read_env(args.env_file)
        selected = numbered_pairs(args.persona_root, args.start_number, args.count)
        for _, name, (txt_path, yaml_path) in selected:
            try:
                load_pair(txt_path, yaml_path,
                          exclude_agent_type=args.exclude_agent_type)
            except (OSError, ValueError) as exc:
                raise ValueError(f"Invalid {name}: {exc}") from exc
    except ValueError as exc:
        parser.error(str(exc))

    def setting(key: str, default: str = "") -> str:
        return os.environ.get(key) or config.get(key) or default

    answer_model = setting("BRIDGING_ANSWER_MODEL")
    evaluator_model = setting("BRIDGING_EVALUATOR_MODEL")
    if not answer_model or not evaluator_model:
        parser.error("Set BRIDGING_ANSWER_MODEL and BRIDGING_EVALUATOR_MODEL in the .env file")
    answer_base = setting("BRIDGING_ANSWER_BASE_URL")
    evaluator_base = setting("BRIDGING_EVALUATOR_BASE_URL")
    embedding_base = setting("BRIDGING_EMBEDDING_BASE_URL")
    embedding_model = setting(
        "BRIDGING_EMBEDDING_MODEL",
        "Qwen/Qwen3-0.6B" if answer_base and not embedding_base else "",
    )
    if embedding_base and not embedding_model:
        parser.error("BRIDGING_EMBEDDING_BASE_URL requires BRIDGING_EMBEDDING_MODEL")
    device = setting("BRIDGING_DEVICE", "cpu")
    if device not in {"cpu", "cuda", "mps"}:
        parser.error("BRIDGING_DEVICE must be cpu, cuda, or mps")
    try:
        questions = int(setting("BRIDGING_QUESTIONS", "3"))
    except ValueError:
        parser.error("BRIDGING_QUESTIONS must be a positive integer")
    if questions < 1:
        parser.error("BRIDGING_QUESTIONS must be a positive integer")

    print(f"Selected {len(selected)} personas: {selected[0][1]} through {selected[-1][1]}")
    print(f"Answer: {answer_model}; evaluator: {evaluator_model}; "
          f"embedding: {embedding_model if answer_base else answer_model}")
    if args.exclude_agent_type:
        print("YAML filter: exclude hasAgentType")
    if args.dry_run:
        print("Personas: " + ", ".join(name for _, name, _ in selected))
        return 0

    output_dir = (args.output_dir or (
        HERE / "outputs" / "comparisons" /
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    )).resolve()
    if output_dir.exists():
        parser.error(f"Output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True)
    os.chdir(HERE)  # pipeline_local writes shared artifacts relative to this folder
    from pipeline_local import run_local_pipeline

    api_key = setting("BRIDGING_API_KEY")
    options = {
        "target_model_name": answer_model,
        "evaluator_model_name": evaluator_model,
        "num_questions": questions,
        "device": device,
        "answer_base_url": answer_base or None,
        "answer_api_key": setting("BRIDGING_ANSWER_API_KEY", api_key),
        "evaluator_base_url": evaluator_base or None,
        "evaluator_api_key": setting("BRIDGING_EVALUATOR_API_KEY", api_key),
        "embedding_model_name": embedding_model or None,
        "embedding_base_url": embedding_base or None,
        "embedding_api_key": setting("BRIDGING_EMBEDDING_API_KEY", api_key),
        "mask_persona_values": False,
        "exclude_agent_type": args.exclude_agent_type,
    }
    saved_settings = {
        "answer_model": answer_model, "evaluator_model": evaluator_model,
        "embedding_model": embedding_model if answer_base else answer_model,
        "questions": questions, "device": device,
        "start_number": args.start_number, "count": args.count,
        "exclude_agent_type": args.exclude_agent_type,
    }
    rows = []
    for position, (_, name, (txt_path, yaml_path)) in enumerate(selected, 1):
        print(f"\n[{position}/{len(selected)}] {name}", flush=True)
        row = {"persona": name, "status": "failed", "txt_overall": None,
               "yaml_overall": None, "yaml_minus_txt": None, "txt_result": "",
               "yaml_result": "", "comparison": "", "error": ""}
        try:
            common = {**options, "persona_txt_path": txt_path,
                      "persona_yaml_path": yaml_path}
            txt = run_local_pipeline(**common, injection_mode="txt", plan_questions=True)
            row["txt_result"] = str(Path(txt["artifact_dir"]) / "result.json")
            yaml_result = run_local_pipeline(
                **common, injection_mode="yaml", question_plan=txt["question_plan"]
            )
            row["yaml_result"] = str(Path(yaml_result["artifact_dir"]) / "result.json")
            txt_score = txt["similarity_report"].get("scores", {}).get("overall")
            yaml_score = yaml_result["similarity_report"].get("scores", {}).get("overall")
            row["txt_overall"] = txt_score
            row["yaml_overall"] = yaml_score
            row["yaml_minus_txt"] = (
                yaml_score - txt_score
                if txt_score is not None and yaml_score is not None else None
            )
            comparison = {
                "persona": name,
                "txt_result": row["txt_result"],
                "yaml_result": row["yaml_result"],
                "question_plan": txt["question_plan"],
                "txt_reference_source": txt["reference_source"],
                "yaml_reference_source": yaml_result["reference_source"],
                "txt_overall": txt_score,
                "yaml_overall": yaml_score,
                "yaml_minus_txt": row["yaml_minus_txt"],
                "txt_field_scores": txt["similarity_report"].get("scores", {}),
                "yaml_field_scores": yaml_result["similarity_report"].get("scores", {}),
            }
            comparison_path = output_dir / f"{name}.json"
            comparison_path.write_text(
                json.dumps(comparison, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            row["comparison"] = str(comparison_path)
            row["status"] = "complete" if row["yaml_minus_txt"] is not None else "failed"
            if row["status"] == "failed":
                row["error"] = "One or both runs produced no overall similarity score"
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            print(f"Failed {name}: {row['error']}", flush=True)
        rows.append(row)
        write_summary(output_dir, rows, saved_settings)
        print(f"TXT: {row['txt_overall']}; YAML: {row['yaml_overall']}; "
              f"difference: {row['yaml_minus_txt']}", flush=True)

    print(f"\nSaved comparison: {output_dir / 'summary.json'}")
    return 1 if any(row["status"] != "complete" for row in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())

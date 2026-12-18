"""Run PersonaGym with atomic per-answer and per-grading-batch checkpoints."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
import re
from pathlib import Path

import api_keys
import run as gym

SCORING_PROTOCOL = "generation_judge_then_evaluation_judge_v1"
GRADING_ATTEMPTS = 3  # per judge, before falling back to the original partial average


def input_hash(identity):
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def restore_state(checkpoint, identity, previous_endpoints=None):
    digest = input_hash(identity)
    if not checkpoint.exists():
        return {"input_hash": digest}
    state = json.loads(checkpoint.read_text())
    if state.get("input_hash") == digest:
        return state
    if previous_endpoints is not None:
        original_identity = dict(identity, **previous_endpoints)
        if state.get("input_hash") == input_hash(original_identity):
            backup = checkpoint.with_suffix(f".endpoints-{state['input_hash']}.json")
            if not backup.exists():
                write_json(backup, state)
            state["input_hash"] = digest
            write_json(checkpoint, state)
            print("  endpoint change verified; saved answers and grades retained", flush=True)
            return state
    previous_identity = dict(identity)
    previous_identity.pop("scoring_protocol")
    previous_identity["evaluators"] = [api_keys.LITELLM_MODEL_EVAL, api_keys.LITELLM_MODEL_EVAL_2]
    if state.get("input_hash") != input_hash(previous_identity):
        raise RuntimeError(f"Inputs/configuration changed for {checkpoint}; use a new run name, "
                           "or supply --previous-generation-url and --previous-evaluation-url "
                           "when only server addresses changed")
    # Keep generated answers, but never mix grades from the two judging protocols.
    backup = checkpoint.with_suffix(".previous_judges.json")
    if not backup.exists():
        write_json(backup, state)
    state = {"input_hash": digest, "answers": state.get("answers", {})}
    write_json(checkpoint, state)
    print("  judging protocol changed: reusing answers and recomputing grades", flush=True)
    return state


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    temporary.replace(path)


def valid_answers(answers, questions):
    if not isinstance(answers, dict) or set(answers) != set(questions):
        return False
    for task, expected in questions.items():
        rows = answers[task]
        if not isinstance(rows, list) or len(rows) != len(expected):
            return False
        for row, question in zip(rows, expected):
            if not isinstance(row, (list, tuple)) or len(row) != 2 or row[0] != question:
                return False
            if not isinstance(row[1], str) or not row[1].strip() or row[1].strip() == "Error":
                return False
    return True


def shard_labels(labels, shard_index, num_shards):
    """Partition the loaded personas deterministically without changing their IDs."""
    return set(labels[shard_index::num_shards])


def run_persona(persona, questions, model, state, checkpoint):
    answers = state.setdefault("answers", {})
    for task, task_questions in questions.items():
        rows = answers.setdefault(task, [])
        if len(rows) > len(task_questions) or any(row[0] != q for row, q in zip(rows, task_questions)):
            raise ValueError("Checkpoint questions do not match benchmark")
        for question in task_questions[len(rows):]:
            answer = gym.run_model(input_prompt=question, persona=persona, model_card=model)
            if not isinstance(answer, str) or not answer.strip() or answer.strip() == "Error":
                raise RuntimeError("Answer generation failed; rerun the same command to resume")
            rows.append([question, answer])
            write_json(checkpoint, state)
            print(f"  {task}: {len(rows)}/{len(task_questions)} answers", flush=True)

    grades = state.setdefault("grades", {})
    scores = {}
    for task, rows in answers.items():
        task_grades = []
        for start in range(0, len(rows), 5):
            key = f"{task}:{start}"
            if key not in grades:
                selected = rows[start:start + 5]
                rubric = Path(f"../rubrics/{task}.txt").read_text()
                system, prompt = gym.format_rubrics(persona, rubric, selected)
                judge_scores = []
                for judge, endpoint in ((gym.EVAL_1, "model"), (gym.EVAL_2, "eval")):
                    values = []
                    for attempt in range(1, GRADING_ATTEMPTS + 1):
                        raw = gym.run_model(input_prompt=prompt, temperature=0, top_p=0.1,
                                            model_card=judge, system=system, endpoint=endpoint)
                        values = [gym.parse_rubric(item) for item in gym.parse_evaluations(raw or "")]
                        if len(values) == len(selected) and all(1 <= v <= 5 for v in values):
                            break
                    else:
                        # Same rule as the original PersonaGym (calculate_modified_average):
                        # average the scores that parsed, ignoring missing/unparsable ones.
                        valid = [v for v in values if 1 <= v <= 5]
                        if not valid:
                            raise RuntimeError(f"No valid grades from {judge} for {key} after "
                                               f"{GRADING_ATTEMPTS} attempts; rerun to retry this batch")
                        state.setdefault("grading_warnings", {})[f"{key}:{judge}"] = (
                            f"{len(valid)}/{len(selected)} valid grades; averaged the valid ones")
                        print(f"  WARNING {key} {judge}: {len(valid)}/{len(selected)} valid grades, "
                              "using original PersonaGym partial average", flush=True)
                        values = valid
                    judge_scores.append(sum(values) / len(values))
                grades[key] = sum(judge_scores) / len(judge_scores)
                write_json(checkpoint, state)
                print(f"  graded {key}", flush=True)
            task_grades.append(grades[key])
        scores[task] = sum(task_grades) / len(task_grades)
    scores["PersonaScore"] = sum(scores.values()) / len(scores)
    state["scores"] = scores
    write_json(checkpoint, state)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--representation", choices=("txt", "yaml"), required=True)
    parser.add_argument("--persona-dir")
    parser.add_argument("--benchmark", default="benchmark-v1")
    parser.add_argument("--model", default=api_keys.LITELLM_MODEL)
    parser.add_argument("--model-name")
    parser.add_argument("--save-name")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate the selected personas and questions without calling models")
    parser.add_argument("--previous-generation-url",
                        help="old generation URL; verify and migrate checkpoints to current endpoints")
    parser.add_argument("--previous-evaluation-url",
                        help="old evaluation URL; use only when the served models/settings are unchanged")
    parser.add_argument("--start-number", type=int, default=1,
                        help="first persona number to include (inclusive)")
    parser.add_argument("--end-number", type=int,
                        help="last persona number to include (inclusive)")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0,
                        help="zero-based worker index; each worker needs a different index")
    parser.add_argument("--skip", nargs="*", default=[], metavar="LABEL",
                        help="persona labels to leave out, e.g. --skip persona_3 persona_17")
    args = parser.parse_args()
    if bool(args.previous_generation_url) != bool(args.previous_evaluation_url):
        parser.error("supply both --previous-generation-url and --previous-evaluation-url")
    previous_endpoints = None
    if args.previous_generation_url:
        previous_endpoints = {
            "generation_url": api_keys._normalize_base_url(args.previous_generation_url),
            "evaluation_url": api_keys._normalize_base_url(args.previous_evaluation_url),
        }
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error("require --num-shards >= 1 and 0 <= --shard-index < --num-shards")
    if args.start_number < 1 or (args.end_number is not None and args.end_number < args.start_number):
        parser.error("require 1 <= --start-number <= --end-number")
    if args.persona_dir:
        args.persona_dir = str(Path(args.persona_dir).expanduser().resolve())
    os.chdir(Path(__file__).resolve().parent)
    name = args.model_name or ("txt_full_run1" if args.representation == "txt" else "ontology_full_run1")
    save_name = args.save_name or name
    folder = args.persona_dir or ("../personaTxt" if args.representation == "txt" else "../personaOnt")
    if args.representation == "txt":
        personas, lookup, labels = gym.load_txt_personas(folder, args.benchmark)
    else:
        personas, lookup, labels = gym.load_yaml_personas(folder)
    legacy_names = Counter(gym._safe_filename(persona) for persona in personas)
    selected_labels = shard_labels(labels, args.shard_index, args.num_shards)
    selected_labels = {label for label in selected_labels
                       if args.start_number <= int(re.fullmatch(r"persona_(\d+)", label).group(1))
                       and (args.end_number is None or
                            int(re.fullmatch(r"persona_(\d+)", label).group(1)) <= args.end_number)}
    if args.dry_run:
        selected = [(label, gym.load_questions(lookup[index], args.benchmark))
                    for index, label in enumerate(labels)
                    if label in selected_labels and label not in args.skip]
        if not selected:
            parser.error("No personas matched the requested selection")
        for label, questions in selected:
            print(f"{label}: {sum(map(len, questions.values()))} questions")
        print(f"Selected {len(selected)} personas for the {args.representation} run ({name})")
        return
    if not api_keys.USE_LITELLM:
        parser.error("Set the generation endpoint and model in PersonaGym/.env")
    # Checkpoints retain the original run name; aggregate writes are worker-local.
    score_directory = Path(f"../scores/{save_name}")
    score_file = score_directory / ("scores.json" if args.num_shards == 1 else
                                   f"scores.shard-{args.shard_index}-of-{args.num_shards}.json")
    if args.start_number != 1 or args.end_number is not None:
        score_file = score_file.with_name(
            f"{score_file.stem}.range-{args.start_number}-{args.end_number or 'end'}.json")
    seed_file = score_file if score_file.exists() else score_directory / "scores.json"
    existing = json.loads(seed_file.read_text()) if seed_file.exists() else {}
    if existing and existing.get("scoring_protocol") != SCORING_PROTOCOL:
        backup = score_file.with_name(score_file.stem + ".previous_judges.json")
        if not backup.exists():
            write_json(backup, existing)
    all_scores = existing.get("per_persona", {}) if existing.get("scoring_protocol") == SCORING_PROTOCOL else {}
    all_scores = {label: scores for label, scores in all_scores.items() if label in selected_labels}
    for index, (persona, label) in enumerate(zip(personas, labels), 1):
        if label not in selected_labels:
            continue
        print(f"[{index}/{len(personas)}] {label}", flush=True)
        if label in args.skip:
            print("  skipped (--skip)", flush=True)
            all_scores.pop(label, None)
            continue
        questions = gym.load_questions(lookup[index - 1], args.benchmark)
        identity = {"persona": persona, "questions": questions, "model": args.model,
                    "representation": args.representation, "benchmark": args.benchmark,
                    "generation_url": api_keys.LITELLM_API_BASE,
                    "evaluation_url": api_keys.LITELLM_API_BASE_EVAL,
                    "evaluators": [gym.EVAL_1, gym.EVAL_2], "scoring_protocol": SCORING_PROTOCOL}
        checkpoint = Path(f"../results/{name}/checkpoints/{label}.json")
        state = restore_state(checkpoint, identity, previous_endpoints=previous_endpoints)
        if "scores" not in state and label in all_scores:
            scores = all_scores[label]
            if not isinstance(scores, dict) or not math.isfinite(float(scores.get("PersonaScore", float("nan")))):
                raise ValueError(f"Invalid saved scores for {label}")
            state["scores"] = scores
            write_json(checkpoint, state)
        if "scores" in state:
            print("  already scored; skipping", flush=True)
            scores = state["scores"]
        else:
            if "answers" not in state:
                legacy_name = gym._safe_filename(persona)
                legacy = Path(f"../results/{name}/{legacy_name}_qa.json")
                if legacy.exists() and legacy_names[legacy_name] == 1:
                    recovered = json.loads(legacy.read_text())
                    if valid_answers(recovered, questions):
                        state["answers"] = recovered
                        write_json(checkpoint, state)
                        print("  recovered saved answers; grading only", flush=True)
                elif legacy.exists():
                    print("  legacy filename shared by multiple personas; regenerating safely", flush=True)
            scores = run_persona(persona, questions, args.model, state, checkpoint)
            write_json(Path(f"../results/{name}/{label}_qa.json"), state["answers"])
        all_scores[label] = scores
        write_json(score_file, {"scoring_protocol": SCORING_PROTOCOL,
                                "PersonaScore": {key: value["PersonaScore"] for key, value in all_scores.items()},
                                "per_persona": all_scores})
    print(f"Done. Scores: {score_file.resolve()}", flush=True)


if __name__ == "__main__":
    main()

"""Run the bridging pipeline with one matched TXT/YAML persona."""

import argparse
import math
import os
from pathlib import Path

from bridging_env import DEFAULT_ENV, read_env
from persona_inputs import INJECTION_MODES, available_pairs, load_pair


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--persona", help="Persona filename stem, for example persona_1")
    selection.add_argument("--list", action="store_true", help="List matched TXT/YAML personas")
    parser.add_argument("--mode", choices=INJECTION_MODES, default="txt",
                        help="Content injected into the answer model (default: txt)")
    parser.add_argument("--answer-model", help="Override BRIDGING_ANSWER_MODEL")
    parser.add_argument("--evaluator-model", help="Override BRIDGING_EVALUATOR_MODEL")
    parser.add_argument("--questions", type=int, help="Interview turns (default: 3)")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV,
                        help="Endpoint and model settings (default: repository-root .env)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show selected models and endpoints without running them")
    parser.add_argument("--exclude-agent-type", action="store_true",
                        help="Remove hasAgentType from injected YAML and YAML scoring references")
    args = parser.parse_args()

    pairs = available_pairs()
    if args.list:
        if not pairs:
            print("No matching TXT/YAML personas found.")
        else:
            print("\n".join(pairs))
        return
    if args.persona not in pairs:
        parser.error(f"Unknown persona {args.persona!r}. Available: {', '.join(pairs) or 'none'}")
    try:
        config = read_env(args.env_file) if args.env_file.is_file() else {}
    except ValueError as exc:
        parser.error(str(exc))
    if not config and args.env_file != DEFAULT_ENV and not args.env_file.is_file():
        parser.error(f"Environment file does not exist: {args.env_file}")

    def setting(key: str, default: str = "") -> str:
        return os.environ.get(key) or config.get(key) or default

    answer_base = setting("BRIDGING_ANSWER_BASE_URL")
    evaluator_base = setting("BRIDGING_EVALUATOR_BASE_URL")
    answer_model = args.answer_model or setting("BRIDGING_ANSWER_MODEL", "Qwen/Qwen3-0.6B")
    evaluator_model = args.evaluator_model or setting("BRIDGING_EVALUATOR_MODEL", "Qwen/Qwen3-1.7B")
    if answer_base and not (args.answer_model or setting("BRIDGING_ANSWER_MODEL")):
        parser.error("Set BRIDGING_ANSWER_MODEL for the hosted answer endpoint")
    if evaluator_base and not (args.evaluator_model or setting("BRIDGING_EVALUATOR_MODEL")):
        parser.error("Set BRIDGING_EVALUATOR_MODEL for the hosted evaluator endpoint")
    embedding_base = setting("BRIDGING_EMBEDDING_BASE_URL")
    embedding_model = setting(
        "BRIDGING_EMBEDDING_MODEL",
        "Qwen/Qwen3-0.6B" if answer_base and not embedding_base else "",
    )
    if answer_base and not embedding_model:
        parser.error("Set BRIDGING_EMBEDDING_MODEL for hosted embeddings")
    device = args.device or setting("BRIDGING_DEVICE", "cpu")
    if device not in {"cpu", "cuda", "mps"}:
        parser.error("BRIDGING_DEVICE must be cpu, cuda, or mps")
    try:
        questions = args.questions if args.questions is not None else int(setting("BRIDGING_QUESTIONS", "3"))
    except ValueError:
        parser.error("BRIDGING_QUESTIONS must be a positive integer")
    if questions < 1:
        parser.error("--questions/BRIDGING_QUESTIONS must be at least 1")

    text_path, yaml_path = pairs[args.persona]
    try:
        load_pair(text_path, yaml_path, exclude_agent_type=args.exclude_agent_type)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    if args.dry_run:
        print(f"Persona: {args.persona}; mode: {args.mode}; questions: {questions}")
        print(f"Answer: {answer_model} ({answer_base or 'local'})")
        print(f"Evaluator/questions: {evaluator_model} ({evaluator_base or 'local'})")
        print(f"Similarity embeddings: {embedding_model if answer_base else answer_model} "
              f"({'server' if embedding_base else 'local'})")
        return

    # The pipeline's output paths are relative to the Persona_Bridging folder.
    os.chdir(Path(__file__).resolve().parent)
    from pipeline_local import run_local_pipeline

    results = run_local_pipeline(
        target_model_name=answer_model,
        evaluator_model_name=evaluator_model,
        num_questions=questions,
        device=device,
        persona_txt_path=text_path,
        persona_yaml_path=yaml_path,
        injection_mode=args.mode,
        exclude_agent_type=args.exclude_agent_type,
        answer_base_url=answer_base or None,
        answer_api_key=setting("BRIDGING_ANSWER_API_KEY", setting("BRIDGING_API_KEY")),
        evaluator_base_url=evaluator_base or None,
        evaluator_api_key=setting("BRIDGING_EVALUATOR_API_KEY", setting("BRIDGING_API_KEY")),
        embedding_model_name=embedding_model or None,
        embedding_base_url=embedding_base or None,
        embedding_api_key=setting("BRIDGING_EMBEDDING_API_KEY", setting("BRIDGING_API_KEY")),
    )
    report = results.get("similarity_report", {})
    score = report.get("scores", {}).get("overall")
    if (report.get("error") or not isinstance(score, (int, float))
            or isinstance(score, bool) or not math.isfinite(score)):
        raise SystemExit(
            f"Benchmark failed: {report.get('error') or 'No valid overall score'}. "
            f"Artifacts: {results.get('artifact_dir', 'unknown')}"
        )
    print(f"Overall similarity: {score:.3f}")


if __name__ == "__main__":
    main()

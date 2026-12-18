"""Run the OntoGPT persona pipeline for every .txt file in personas_txt."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv


HERE = Path(__file__).resolve().parent
PERSONA_NAME = re.compile(r"persona_(\d+)", re.IGNORECASE)


def persona_number(path: Path) -> int | None:
    match = PERSONA_NAME.fullmatch(path.stem)
    return int(match.group(1)) if match else None


def input_sort_key(path: Path) -> tuple[int, int, str]:
    number = persona_number(path)
    return (0, number, path.name) if number is not None else (1, 0, path.name)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=HERE / "personas_txt")
    parser.add_argument("--output-dir", type=Path, default=HERE / "personas_rdf")
    parser.add_argument("--env-file", type=Path, default=HERE.parent / ".env")
    parser.add_argument("--model", help="Override ONTO_MODEL from the .env file")
    parser.add_argument("--api-base", help="Override ONTO_API_BASE for an OpenAI-compatible endpoint")
    parser.add_argument("--start-number", type=int,
                        help="Start at persona_N.txt and process numbered files with N or higher")
    args = parser.parse_args()
    if args.start_number is not None and args.start_number < 1:
        parser.error("--start-number must be a positive integer")

    load_dotenv(args.env_file, override=False)
    model = args.model or os.environ.get("ONTO_MODEL")
    api_base = args.api_base or os.environ.get("ONTO_API_BASE")
    if not model:
        parser.error("Set ONTO_MODEL in the .env file or pass --model")
    if not os.environ.get("ONTO_OPENAI_API_KEY"):
        parser.error("Set ONTO_OPENAI_API_KEY in the .env file or environment")
    if not args.input_dir.is_dir():
        parser.error(f"Input folder does not exist: {args.input_dir}")
    inputs = sorted((path for path in args.input_dir.iterdir()
                     if path.is_file() and path.suffix.lower() == ".txt"),
                    key=input_sort_key)
    if not inputs:
        parser.error(f"No .txt files found in {args.input_dir}")
    if args.start_number is not None:
        inputs = [path for path in inputs
                  if (number := persona_number(path)) is not None
                  and number >= args.start_number]
        if not inputs:
            parser.error(f"No persona_N.txt files numbered {args.start_number} or higher "
                         f"found in {args.input_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    failures = 0
    for source in inputs:
        output = args.output_dir / f"{source.stem}.ttl"
        command = [sys.executable, str(HERE / "pipeline.py"), str(source), str(output),
                   "--model", model, "--env-file", str(args.env_file)]
        if api_base:
            command += ["--api-base", api_base]
        print(f"Processing {source.name} -> {output.name}", flush=True)
        if subprocess.run(command, check=False).returncode != 0:
            failures += 1
            print(f"Failed: {source.name}", file=sys.stderr)

    print(f"Finished: {len(inputs) - failures}/{len(inputs)} personas written to {args.output_dir}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

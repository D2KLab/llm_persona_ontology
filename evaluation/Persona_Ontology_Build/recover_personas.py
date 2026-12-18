"""Recover missing persona RDF and concise YAML files without rerunning complete pairs."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


HERE = Path(__file__).resolve().parent


def nonempty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def recovery_plan(input_dir: Path, rdf_dir: Path, yaml_dir: Path) -> list[tuple[Path, Path, Path]]:
    sources = [path for path in input_dir.iterdir()
               if path.is_file() and re.fullmatch(r"persona_\d+\.txt", path.name)]
    sources.sort(key=lambda path: int(path.stem.removeprefix("persona_")))
    return [(source, rdf_dir / f"{source.stem}.ttl", yaml_dir / f"{source.stem}.yaml")
            for source in sources]


def extract_rdf(source: Path, destination: Path, *, model: str, api_base: str | None,
                env_file: Path, attempts: int) -> None:
    # Stage the output so interrupted/failed extractions cannot leave a partial RDF.
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".recover-{source.stem}-",
                                     dir=destination.parent) as directory:
        staged = Path(directory) / destination.name
        for attempt in range(1, attempts + 1):
            print(f"  Extracting RDF (attempt {attempt}/{attempts})", flush=True)
            command = [sys.executable, str(HERE / "pipeline.py"), str(source), str(staged),
                       "--model", model, "--env-file", str(env_file)]
            if api_base:
                command += ["--api-base", api_base]
            result = subprocess.run(command, check=False)
            if result.returncode == 0 and nonempty_file(staged):
                staged.replace(destination)
                return
            staged.unlink(missing_ok=True)
        raise RuntimeError(f"RDF extraction failed after {attempts} attempts")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=HERE / "personas_txt")
    parser.add_argument("--rdf-dir", type=Path, default=HERE / "personas_rdf")
    parser.add_argument("--yaml-dir", type=Path, default=HERE / "persona_yaml")
    parser.add_argument("--env-file", type=Path, default=HERE.parent / ".env")
    parser.add_argument("--model", help="Override ONTO_MODEL")
    parser.add_argument("--api-base", help="Override ONTO_API_BASE")
    parser.add_argument("--attempts", type=int, default=3,
                        help="Maximum extraction attempts per missing RDF (default: 3)")
    parser.add_argument("--dry-run", action="store_true",
                        help="List missing outputs without calling models or writing files")
    args = parser.parse_args()
    if args.attempts < 1:
        parser.error("--attempts must be a positive integer")
    if not args.input_dir.is_dir():
        parser.error(f"Input folder does not exist: {args.input_dir}")
    for name in ("input_dir", "rdf_dir", "yaml_dir", "env_file"):
        setattr(args, name, getattr(args, name).resolve())

    pairs = recovery_plan(args.input_dir, args.rdf_dir, args.yaml_dir)
    if not pairs:
        parser.error(f"No persona_N.txt files found in {args.input_dir}")
    pending = [(source, rdf, yaml) for source, rdf, yaml in pairs
               if not nonempty_file(rdf) or not nonempty_file(yaml)]
    print(f"Found {len(pairs)} source personas; {len(pairs) - len(pending)} complete; "
          f"{len(pending)} to recover.", flush=True)
    if not pending:
        return 0
    if args.dry_run:
        for source, rdf, yaml in pending:
            actions = []
            if not nonempty_file(rdf):
                actions.append("extract RDF")
            if not nonempty_file(yaml):
                actions.append("convert to concise YAML")
            print(f"{source.stem}: {', '.join(actions)}")
        return 0

    # Keep discovery/dry-run usable without loading ontology/model dependencies.
    try:
        from dotenv import load_dotenv
        from ruamel.yaml import YAML

        from build_templates import ontology
        from rdf_to_yaml import convert
    except ImportError as exc:
        parser.error(f"{exc}. Install Persona_Ontology_Build/requirements.txt "
                     "in the Python environment used to run this script")
    load_dotenv(args.env_file, override=False)
    model = args.model or os.environ.get("ONTO_MODEL")
    api_base = args.api_base or os.environ.get("ONTO_API_BASE")
    if any(not nonempty_file(rdf) for _, rdf, _ in pending):
        if not model:
            parser.error("Set ONTO_MODEL in the ontology .env file or pass --model")
        if not os.environ.get("ONTO_OPENAI_API_KEY"):
            parser.error("Set ONTO_OPENAI_API_KEY in the ontology .env file or environment")
        if not Path(sys.executable).with_name("ontogpt").is_file():
            parser.error("OntoGPT is not installed in this Python environment; "
                         "install Persona_Ontology_Build/requirements.txt")
    vocabulary = ontology()

    recovered = 0
    failures = []
    for index, (source, rdf, yaml) in enumerate(pending, 1):
        print(f"\n[{index}/{len(pending)}] Recovering {source.stem}", flush=True)
        try:
            if not nonempty_file(rdf):
                extract_rdf(source, rdf, model=model, api_base=api_base,
                            env_file=args.env_file, attempts=args.attempts)
            if not nonempty_file(yaml):
                yaml.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(prefix=f".recover-{source.stem}-",
                                                 dir=yaml.parent) as directory:
                    staged = Path(directory) / yaml.name
                    convert(rdf, staged, vocabulary, lossy=True)
                    with staged.open(encoding="utf-8") as handle:
                        data = YAML(typ="safe").load(handle)
                    if not isinstance(data, dict) or not data:
                        raise ValueError("RDF conversion produced no persona fields")
                    staged.replace(yaml)
            recovered += 1
            print(f"  Ready: {rdf.name} + {yaml.name}", flush=True)
        except Exception as exc:
            # One persona's failure must not prevent recovery of the remaining ones.
            failures.append(source.stem)
            print(f"  FAILED {source.stem}: {exc}", file=sys.stderr, flush=True)

    print(f"\nRecovered {recovered}/{len(pending)} personas; {len(failures)} failed.", flush=True)
    if failures:
        print(f"Still missing: {', '.join(failures)}", file=sys.stderr)
        print("Run this script again to retry the remaining missing outputs.", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

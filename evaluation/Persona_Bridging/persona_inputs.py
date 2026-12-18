"""Load matching natural-language and ontology YAML personas for the local demo."""

from __future__ import annotations

from pathlib import Path

import yaml


PERSONA_ROOT = Path(__file__).resolve().parent.parent / "Persona_Ontology_Build"
INJECTION_MODES = ("txt", "yaml", "both")


def available_pairs(persona_root: Path | str = PERSONA_ROOT) -> dict[str, tuple[Path, Path]]:
    """Return persona IDs with both a text file and a concise YAML file."""
    root = Path(persona_root).expanduser()
    yaml_dir = root / "persona_yaml"
    text_dirs = (root / "personas_txt", root / "personas_tx")
    if not yaml_dir.is_dir():
        return {}
    pairs = {}
    for yaml_path in sorted(yaml_dir.glob("*.yaml")):
        for directory in text_dirs:
            text_path = directory / f"{yaml_path.stem}.txt"
            if text_path.is_file():
                pairs[yaml_path.stem] = (text_path, yaml_path)
                break
    return pairs


def load_pair(
    text_path: Path, yaml_path: Path, *, exclude_agent_type: bool = False
) -> tuple[str, str, dict]:
    """Load one matched pair; require concise field/value YAML."""
    if text_path.stem != yaml_path.stem:
        raise ValueError("The text and YAML files must have the same persona name")
    text = text_path.read_text(encoding="utf-8").strip()
    yaml_text = yaml_path.read_text(encoding="utf-8").strip()
    data = yaml.safe_load(yaml_text)
    if not text:
        raise ValueError(f"Empty persona text: {text_path}")
    if not isinstance(data, dict) or not data or any(not isinstance(key, str) for key in data):
        raise ValueError(
            f"Expected concise field/value YAML in {yaml_path}; "
            "run rdf_to_yaml.py --lossy first"
        )
    if exclude_agent_type and "hasAgentType" in data:
        data = {key: value for key, value in data.items() if key != "hasAgentType"}
        if not data:
            raise ValueError(f"No YAML fields remain after excluding hasAgentType: {yaml_path}")
        yaml_text = yaml.safe_dump(data, allow_unicode=True, sort_keys=False).strip()
    return text, yaml_text, data


def build_injected_prompt(mode: str, text: str, yaml_text: str) -> str:
    if mode not in INJECTION_MODES:
        raise ValueError(f"Unknown injection mode: {mode}")
    sections = []
    if mode in {"txt", "both"}:
        sections.append(f"Natural-language persona:\n{text}")
    if mode in {"yaml", "both"}:
        sections.append(f"Ontology persona (YAML):\n{yaml_text}")
    return (
        "You are roleplaying as the person described below. Use the persona as "
        "background for your answers.\n\n"
        + "\n\n".join(sections)
        + "\n\nSTRICT OUTPUT RULES:\n"
          "- Answer in exactly ONE complete sentence.\n"
          "- Do NOT include XML/angle-bracket tags or internal reasoning.\n"
          "- Do NOT start with 'As a ...' or explicitly state your job title.\n"
          "- If unsure, give your best single-sentence answer."
    )


def persona_terms(data: dict) -> list[str]:
    """Collect supplied YAML values for the existing answer redaction step."""
    found: set[str] = set()

    def visit(value: object) -> None:
        if isinstance(value, dict):
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
        elif isinstance(value, str) and len(value.strip()) >= 4:
            found.add(value.strip())

    visit(data)
    return sorted(found, key=len, reverse=True)

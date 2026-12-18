"""Build a persona reconstruction reference from source text alone."""

import json
import yaml


class _Msg:
    def __init__(self, role: str, content: str):
        self.type = role
        self.content = content


def parse_reference_yaml(text: str) -> dict:
    """Validate a reviewer-edited mapping without imposing a fixed schema."""
    data = yaml.safe_load(text)
    if not isinstance(data, dict) or not data:
        raise ValueError("Reference must be a YAML mapping with at least one field")
    for key, value in data.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Each field name must be a nonempty string")
        if isinstance(value, str) and value.strip():
            continue
        if isinstance(value, list) and value and all(
            isinstance(item, str) and item.strip() for item in value
        ):
            continue
        raise ValueError(f"{key} must contain a nonempty string or list of strings")
    return data


def extract_reference_schema(model, source_text: str) -> dict:
    """Infer field names and values using only the source persona text."""
    prompt = (
        "Read the source persona text and identify its distinct, explicit facts. "
        "Choose short, clear field names yourself; no schema is provided. "
        "Give concise values supported directly by the text. Do not infer new "
        "facts or copy the entire description into a field. Return only one JSON "
        "object mapping your field names to strings or arrays of strings.\n\n"
        f"Source persona text:\n{source_text}"
    )
    response = model.invoke([
        _Msg("system", "Extract explicit persona facts from natural language. "
             "Choose the field names and output only valid JSON."),
        _Msg("user", prompt),
    ]).content
    decoder = json.JSONDecoder()
    for index, char in enumerate(response or ""):
        if char != "{":
            continue
        try:
            candidate, _ = decoder.raw_decode(response[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and candidate:
            return parse_reference_yaml(
                yaml.safe_dump(candidate, allow_unicode=True, sort_keys=False)
            )
    raise ValueError("Model did not return a valid persona reference mapping")

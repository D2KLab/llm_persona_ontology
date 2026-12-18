"""Convert persona RDF files to YAML, one file per persona."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml_ld
from rdflib import Dataset, Graph, URIRef
from rdflib.namespace import RDFS, SKOS
from rdflib.util import guess_format
from ruamel.yaml import YAML

from build_templates import LLMP, ontology


HERE = Path(__file__).resolve().parent
RDF_SUFFIXES = {".ttl", ".rdf", ".owl", ".nt", ".nq", ".trig", ".trix"}
QUAD_FORMATS = {"nquads", "trig", "trix"}
SCHEMA_VALUE = "https://schema.org/value"
SCHEMA_MIN = "https://schema.org/minValue"
SCHEMA_MAX = "https://schema.org/maxValue"


def literal_value(item: dict) -> str | int | float | bool | None:
    value = item.get("@value")
    if value is None:
        return None
    datatype = item.get("@type", "")
    try:
        if datatype.endswith(("#integer", "#int", "#long")):
            return int(value)
        if datatype.endswith(("#decimal", "#double", "#float")):
            return float(value)
        if datatype.endswith("#boolean"):
            return str(value).lower() == "true"
    except (TypeError, ValueError):
        pass
    return value


def first_literal(node: dict, predicate: str) -> str | int | float | bool | None:
    for value in node.get(predicate, []):
        if isinstance(value, dict) and "@value" in value:
            return literal_value(value)
    return None


def readable_value(item: dict, nodes: dict[str, dict], vocabulary: Graph) -> object | None:
    if "@value" in item:
        return literal_value(item)
    uri = item.get("@id")
    if not isinstance(uri, str):
        return None
    node = nodes.get(uri, {})
    numeric = first_literal(node, SCHEMA_VALUE)
    if numeric is not None:
        return numeric
    minimum = first_literal(node, SCHEMA_MIN)
    maximum = first_literal(node, SCHEMA_MAX)
    if minimum is not None and maximum is not None:
        return f"{minimum}–{maximum}"
    for predicate in (str(RDFS.label), str(SKOS.prefLabel)):
        label = first_literal(node, predicate)
        if label is not None:
            return label
    for predicate in (SKOS.prefLabel, RDFS.label):
        label = vocabulary.value(URIRef(uri), predicate)
        if label is not None:
            return str(label)
    return None


def concise_persona(document: object, vocabulary: Graph) -> dict[str, object]:
    entries = document if isinstance(document, list) else [document]
    nodes = {entry["@id"]: entry for entry in entries
             if isinstance(entry, dict) and isinstance(entry.get("@id"), str)}
    personas = [entry for entry in nodes.values()
                if str(LLMP.LLMPersona) in entry.get("@type", [])]
    if len(personas) != 1:
        raise ValueError(f"Expected one LLMPersona in RDF, found {len(personas)}")

    result: dict[str, object] = {}
    for predicate, raw_values in sorted(personas[0].items()):
        if not predicate.startswith(str(LLMP)):
            continue
        values = []
        for item in raw_values:
            value = readable_value(item, nodes, vocabulary)
            if value is not None and value not in values:
                values.append(value)
        if values:
            values.sort(key=lambda value: str(value).casefold())
            result[predicate.removeprefix(str(LLMP))] = values[0] if len(values) == 1 else values
    return result


def convert(source: Path, destination: Path, vocabulary: Graph,
            input_format: str | None = None, lossy: bool = False) -> None:
    rdf_format = input_format or guess_format(source.name)
    if rdf_format is None:
        raise ValueError(f"Cannot detect RDF format for {source.name}")

    graph = Dataset() if rdf_format in QUAD_FORMATS else Graph()
    graph.parse(source, format=rdf_format)
    rdf_text = graph.serialize(format="nquads" if rdf_format in QUAD_FORMATS else "nt")
    document = yaml_ld.from_rdf(rdf_text)
    output_document = concise_persona(document, vocabulary) if lossy else document

    yaml = YAML(typ="safe")
    yaml.default_flow_style = False
    yaml.allow_unicode = True
    yaml.width = 1000
    with destination.open("w", encoding="utf-8") as output:
        yaml.dump(output_document, output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=HERE / "personas_rdf")
    parser.add_argument("--output-dir", type=Path, default=HERE / "persona_yaml")
    parser.add_argument("--input-format", help="Override RDFLib's format detection")
    parser.add_argument("--lossy", action="store_true",
                        help="Write only readable field values, omitting RDF IDs and metadata")
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        parser.error(f"Input folder does not exist: {args.input_dir}")
    sources = sorted(path for path in args.input_dir.iterdir()
                     if path.is_file() and path.suffix.lower() in RDF_SUFFIXES)
    if not sources:
        parser.error(f"No RDF files found in {args.input_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    vocabulary = ontology()
    for source in sources:
        destination = args.output_dir / f"{source.stem}.yaml"
        convert(source, destination, vocabulary, args.input_format, args.lossy)
        print(f"{source.name} -> {destination.name}")
    kind = "concise YAML" if args.lossy else "YAML-LD"
    print(f"Wrote {len(sources)} {kind} files to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

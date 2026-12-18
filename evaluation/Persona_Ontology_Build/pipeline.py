"""Extract one natural-language persona with OntoGPT into the LLMP RDF graph."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.parse import quote

from dotenv import load_dotenv
from rdflib import Graph, Literal, Namespace, RDF, RDFS, SKOS, URIRef, XSD
from rdflib.namespace import DCTERMS, OWL

from build_templates import (
    LLMP, SPECIAL_RANGES, STRUCTURED, build_templates, class_properties, field_name,
    is_generic_feature, is_summary_property, ontology,
    persona_properties,
)


SCHEMA = Namespace("https://schema.org/")
PROV = Namespace("http://www.w3.org/ns/prov#")
SKOS_CONCEPT = URIRef(str(SKOS.Concept))
HERE = Path(__file__).resolve().parent


def items(value: object) -> list[object]:
    if value is None:
        return []
    if isinstance(value, list):
        return [cleaned for item in value for cleaned in items(item)]
    if isinstance(value, str):
        value = value.strip()
        if not value or value.casefold() in {"[]", "[ ]", "none", "null", "n/a", "[none]", "[null]"}:
            return []
        if value.startswith("[") and value.endswith("]"):
            return [cleaned for part in value[1:-1].split(",")
                    for cleaned in items(part.strip().strip('"\''))]
    return [value]


def label_of(value: object) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        return str(value.get("label") or value.get("name") or "").strip()
    return ""


def concept_for(graph: Graph, predicate: URIRef, label: str) -> URIRef | None:
    scheme = graph.value(predicate, LLMP.recommendedConceptScheme)
    if scheme is None:
        return None
    normalized = re.sub(r"\s+", " ", label).casefold().strip()
    matches: set[URIRef] = set()
    for concept in graph.subjects(SKOS.inScheme, scheme):
        if not isinstance(concept, URIRef):
            continue
        labels = list(graph.objects(concept, SKOS.prefLabel)) + list(graph.objects(concept, SKOS.altLabel))
        if any(re.sub(r"\s+", " ", str(item)).casefold().strip() == normalized for item in labels):
            matches.add(concept)
    return next(iter(matches)) if len(matches) == 1 else None


def stable_node(base: str, kind: str, value: object) -> URIRef:
    canonical = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:20]
    return URIRef(f"{base}/{kind}/{digest}")


def datatype_literal(value: object, range_uri: URIRef | None) -> Literal | None:
    raw = str(value).strip()
    if not raw:
        return None
    if range_uri == XSD.date:
        try:
            date.fromisoformat(raw)
        except ValueError:
            return None
        return Literal(raw, datatype=XSD.date)
    if range_uri in {XSD.integer, LLMP.Range1to5}:
        try:
            number = int(raw)
        except ValueError:
            return None
        if range_uri == LLMP.Range1to5 and not 1 <= number <= 5:
            return None
        return Literal(number, datatype=XSD.integer)
    if range_uri == LLMP.Range0to1:
        try:
            number = Decimal(raw)
        except InvalidOperation:
            return None
        if not number.is_finite() or not 0 <= number <= 1:
            return None
        return Literal(number, datatype=XSD.decimal)
    return Literal(raw, lang="en")


def child_properties(graph: Graph, cls: URIRef) -> dict[str, URIRef]:
    return {field_name(prop): prop for prop in class_properties(graph, cls)}


def add_property(graph: Graph, subject: URIRef, prop: URIRef, value: object,
                 base: str, warnings: list[str]) -> None:
    if is_summary_property(graph, prop):
        return
    is_data = (prop, RDF.type, OWL.DatatypeProperty) in graph
    range_uri = SPECIAL_RANGES.get(prop) or graph.value(prop, RDFS.range)
    if is_data:
        if isinstance(value, dict):
            value = value.get("label", "")
        literal = datatype_literal(value, range_uri)
        if literal is None:
            warnings.append(f"Invalid value for {field_name(prop)}: {value!r}; omitted")
        else:
            graph.add((subject, prop, literal))
        return

    label = label_of(value)
    if not label and not isinstance(value, dict):
        return
    scheme = graph.value(prop, LLMP.recommendedConceptScheme)
    if scheme is not None:
        concept = concept_for(graph, prop, label)
        if concept is None:
            warnings.append(f"No unique SKOS match for {field_name(prop)}: {label!r}; omitted")
        else:
            graph.add((subject, prop, concept))
        return

    node = stable_node(base, field_name(prop), value)
    graph.add((subject, prop, node))
    if range_uri in STRUCTURED:
        graph.add((node, RDF.type, range_uri))
        if label:
            graph.add((node, RDFS.label, Literal(label, lang="en")))
        if isinstance(value, dict):
            if value.get("subject"):
                topic = stable_node(base, "topic", value["subject"])
                graph.add((topic, RDF.type, SCHEMA.Thing))
                graph.add((topic, RDFS.label, Literal(str(value["subject"]), lang="en")))
                graph.add((node, DCTERMS.subject, topic))
            for field, child_prop in child_properties(graph, range_uri).items():
                for child_value in items(value.get(field)):
                    add_property(graph, node, child_prop, child_value, base, warnings)
        return

    if range_uri == SKOS_CONCEPT:
        graph.add((node, RDF.type, SKOS.Concept))
        if label:
            graph.add((node, SKOS.prefLabel, Literal(label, lang="en")))
        return
    if isinstance(range_uri, URIRef):
        graph.add((node, RDF.type, range_uri))
    else:
        graph.add((node, RDF.type, SCHEMA.Thing))
    if label:
        graph.add((node, RDFS.label, Literal(label, lang="en")))
    if range_uri == SCHEMA.QuantitativeValue:
        if match := re.fullmatch(r"(?:schema:value\s+)?(\d+)", label):
            graph.add((node, SCHEMA.value, Literal(int(match[1]), datatype=XSD.integer)))
        elif match := re.fullmatch(r"(\d+)\s*[-–]\s*(\d+)", label):
            graph.add((node, SCHEMA.minValue, Literal(int(match[1]), datatype=XSD.integer)))
            graph.add((node, SCHEMA.maxValue, Literal(int(match[2]), datatype=XSD.integer)))


def add_persona(graph: Graph, extractions: dict[str, dict], persona_id: str,
                source: Path) -> tuple[URIRef, list[str]]:
    persona = URIRef(persona_id)
    warnings: list[str] = []
    graph.add((persona, RDF.type, LLMP.LLMPersona))
    graph.add((persona, PROV.wasDerivedFrom, URIRef(source.resolve().as_uri())))
    properties = persona_properties(graph)
    for pillar, props in properties.items():
        data = extractions.get(pillar, {})
        for prop in props:
            if is_generic_feature(prop) or is_summary_property(graph, prop):
                continue
            for value in items(data.get(field_name(prop))):
                add_property(graph, persona, prop, value, persona_id, warnings)
    for name in graph.objects(persona, LLMP.hasFullName):
        graph.add((persona, RDFS.label, name))
    return persona, warnings


def run_ontogpt(input_path: Path, template: Path, model: str,
                api_base: str | None, api_key: str, raw_output: Path) -> dict:
    ontogpt_executable = Path(sys.executable).with_name("ontogpt")
    if not ontogpt_executable.is_file():
        raise RuntimeError(
            f"OntoGPT is not installed for {sys.executable}; "
            f"run {sys.executable} -m pip install -r {HERE / 'requirements.txt'}"
        )
    raw_output.parent.mkdir(parents=True, exist_ok=True)
    command = [str(ontogpt_executable), "extract", "-t", str(template), "-i", str(input_path),
               "-m", model, "--no-recurse", "-O", "json", "-o", str(raw_output)]
    if api_base:
        command += ["--model-provider", "openai", "--api-base", api_base]
    subprocess.run(command, check=True,
                   env={**os.environ, "OPENAI_API_KEY": api_key})
    return load_extraction(raw_output)


def load_extraction(raw_output: Path) -> dict:
    result = json.loads(raw_output.read_text(encoding="utf-8"))
    if isinstance(result, list) and len(result) == 1:
        result = result[0]
    if not isinstance(result, dict) or not isinstance(result.get("extracted_object"), dict):
        raise ValueError(f"OntoGPT output has no extracted_object mapping: {raw_output}")
    return result["extracted_object"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="UTF-8 text file containing one persona")
    parser.add_argument("output", type=Path, help="Output RDF Turtle file")
    parser.add_argument("--model", help="OntoGPT/LiteLLM model name")
    parser.add_argument("--api-base", help="OpenAI-compatible API base URL, usually ending in /v1")
    parser.add_argument("--env-file", type=Path, default=HERE.parent / ".env",
                        help="dotenv file containing ONTO_OPENAI_API_KEY (default: repository-root .env)")
    parser.add_argument("--persona-id", help="Stable absolute URI for this persona")
    parser.add_argument("--include-ontology", action="store_true",
                        help="Include ontology and SKOS definitions in the output Turtle")
    parser.add_argument("--raw-dir", type=Path,
                        help="Directory for OntoGPT JSON responses (default: output_raw/<persona>)")
    parser.add_argument("--from-raw", action="store_true",
                        help="Rebuild RDF from saved OntoGPT JSON without calling the model")
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Input file does not exist: {args.input}")
    load_dotenv(args.env_file, override=False)
    api_key = os.environ.get("ONTO_OPENAI_API_KEY")
    if not args.from_raw and not api_key:
        parser.error(f"Set ONTO_OPENAI_API_KEY in {args.env_file} or the environment")
    if not args.from_raw and not args.model:
        parser.error("Pass --model when extracting with OntoGPT")
    source = args.input.resolve()
    raw_dir = args.raw_dir or HERE / "output_raw" / source.stem
    persona_id = args.persona_id or f"https://w3id.org/llm-persona/instance/{quote(source.stem, safe='')}"
    if not persona_id.startswith(("https://", "http://")):
        parser.error("--persona-id must be an absolute HTTP(S) URI")
    try:
        graph = ontology()
        ontology_triples = set(graph)
        with tempfile.TemporaryDirectory() as tmp:
            templates = build_templates(Path(tmp))
            extracted = {}
            for pillar, template in templates.items():
                if pillar == "general":
                    continue  # Its broad Feature fields are schema-only.
                raw_output = raw_dir / f"{pillar}.json"
                if args.from_raw:
                    print(f"Loading saved {pillar} extraction...", flush=True)
                    extracted[pillar] = load_extraction(raw_output)
                else:
                    print(f"Extracting {pillar} with OntoGPT...", flush=True)
                    extracted[pillar] = run_ontogpt(source, template, args.model,
                                                     args.api_base, api_key, raw_output)
        _, warnings = add_persona(graph, extracted, persona_id, source)
        instance_triples = set(graph) - ontology_triples
        if not any(predicate not in {RDF.type, PROV.wasDerivedFrom}
                   for _, predicate, _ in instance_triples):
            raise ValueError("No persona values were extracted; no RDF file was written")
        output_graph = graph if args.include_ontology else Graph()
        if not args.include_ontology:
            for prefix, namespace in graph.namespaces():
                output_graph.bind(prefix, namespace)
            for triple in instance_triples:
                output_graph.add(triple)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        output_graph.serialize(destination=args.output, format="turtle")
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    for warning in warnings:
        print(f"Warning: {warning}", file=sys.stderr)
    print(f"Wrote {len(instance_triples)} persona triples to {args.output}; persona: {persona_id}")
    print(f"Saved OntoGPT responses to {raw_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

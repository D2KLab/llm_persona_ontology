"""Check how completely the OntoGPT YAML files cover the LLMP ontology."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from rdflib import Graph, Namespace, RDF, RDFS, OWL, URIRef


HERE = Path(__file__).resolve().parent
LLMP = Namespace("https://w3id.org/llm-persona#")


def local_name(uri: URIRef) -> str:
    return str(uri).split("#")[-1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true",
                        help="Require every class and property to appear explicitly in YAML")
    args = parser.parse_args()

    graph = Graph()
    ontology_files = sorted((HERE.parent / "Ontology").glob("*.ttl"))
    yaml_files = sorted(HERE.glob("persona_*.yaml"))
    if not ontology_files or len(yaml_files) != 5:
        parser.error("Expected ontology TTL files and five persona_*.yaml templates")
    for path in ontology_files:
        graph.parse(path, format="turtle")

    yaml_properties: set[URIRef] = set()
    yaml_classes: set[URIRef] = set()
    for path in yaml_files:
        template = yaml.safe_load(path.read_text(encoding="utf-8"))
        for class_name, definition in template["classes"].items():
            yaml_classes.add(LLMP.LLMPersona if class_name == "Persona" else LLMP[class_name])
            for attribute in definition.get("attributes", {}).values():
                if "slot_uri" in attribute:
                    yaml_properties.add(URIRef(attribute["slot_uri"]))

    ontology_properties = {
        prop for kind in (OWL.ObjectProperty, OWL.DatatypeProperty)
        for prop in graph.subjects(RDF.type, kind)
        if isinstance(prop, URIRef) and str(prop).startswith(str(LLMP))
    }
    ontology_classes = {
        cls for cls in graph.subjects(RDF.type, OWL.Class)
        if isinstance(cls, URIRef) and str(cls).startswith(str(LLMP))
    }
    direct_properties = ontology_properties & yaml_properties
    inherited_properties = {
        prop for prop in ontology_properties - direct_properties
        if any(child in direct_properties for child in graph.transitive_subjects(RDFS.subPropertyOf, prop))
    }
    missing_properties = ontology_properties - direct_properties - inherited_properties
    unknown_properties = yaml_properties - ontology_properties
    direct_classes = ontology_classes & yaml_classes
    indirect_classes = {
        cls for cls in ontology_classes - direct_classes
        if any(child in direct_classes for child in graph.transitive_subjects(RDFS.subClassOf, cls))
        or any((prop, RDFS.range, cls) in graph for prop in direct_properties)
    }
    missing_classes = ontology_classes - direct_classes - indirect_classes
    unknown_classes = yaml_classes - ontology_classes

    print(f"Properties: {len(direct_properties)}/{len(ontology_properties)} explicit in YAML; "
          f"{len(inherited_properties)} covered by extracted subproperties; "
          f"{len(missing_properties)} uncovered")
    print(f"Classes: {len(direct_classes)}/{len(ontology_classes)} explicit in YAML; "
          f"{len(indirect_classes)} represented through subclass or property range; "
          f"{len(missing_classes)} uncovered")
    for heading, terms in (
        ("Covered through subproperties", inherited_properties),
        ("Indirectly represented classes", indirect_classes),
        ("UNCOVERED properties", missing_properties),
        ("UNCOVERED classes", missing_classes),
        ("UNKNOWN YAML properties", unknown_properties),
        ("UNKNOWN YAML classes", unknown_classes),
    ):
        if terms:
            print(f"\n{heading}: " + ", ".join(sorted(map(local_name, terms))))
    if missing_properties or missing_classes or unknown_properties or unknown_classes:
        return 1
    if args.strict and (inherited_properties or indirect_classes):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

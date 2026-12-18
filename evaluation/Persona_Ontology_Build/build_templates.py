"""Generate OntoGPT templates directly from the LLMP ontology."""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from rdflib import Graph, Literal, Namespace, RDF, RDFS, SKOS, OWL, URIRef


HERE = Path(__file__).resolve().parent
ONTOLOGY_DIR = HERE.parent / "Ontology"
LLMP = Namespace("https://w3id.org/llm-persona#")
SCHEMA = Namespace("https://schema.org/")
PILLARS = {
    "general": {LLMP.hasPersonaFeature, LLMP.hasPersonaLiteralFeature},
    "identity": {LLMP.hasIdentityFeature, LLMP.hasIdentityLiteralFeature},
    "behavior": {LLMP.hasBehaviorFeature, LLMP.hasBehaviorLiteralFeature},
    "cognition": {LLMP.hasCognitiveFeature, LLMP.hasCognitiveLiteralFeature},
    "communication": {LLMP.hasCommunicationFeature, LLMP.hasCommunicationLiteralFeature},
}
STRUCTURED = {
    LLMP.Community, LLMP.Goal, LLMP.Need, LLMP.PreferenceStatement, LLMP.TraitAssessment,
    LLMP.DomainUnderstanding, LLMP.CognitiveBias, LLMP.CognitiveLimitation,
    LLMP.CommunicativeTenor, LLMP.Stance,
}
SPECIAL_RANGES = {
    LLMP.hasCommunity: LLMP.Community,
    LLMP.hasInterest: LLMP.PreferenceStatement,
    LLMP.hasPreferredInteractionMode: LLMP.PreferenceStatement,
}
MULTIVALUED = {
    "hasAlias", "hasAffiliation", "hasCareerPosition", "hasCommunity",
    "hasGoal", "hasNeed", "hasPreference", "hasInterest",
    "hasPreferredInteractionMode", "hasCognitiveBias", "hasCognitiveLimitation",
    "hasDomainUnderstanding", "hasStance", "hasTraitAssessment",
    "hasRelationship", "hasLifeEvent", "hasAchievementEvent",
    "hasEducationTrainingEvent", "hasFormativeExperience", "hasRelationshipEvent",
    "hasResidenceEvent", "hasSocialRole", "hasOccupation", "mayDo", "mustDo",
    "mustNotDo", "shouldDo", "shouldNotDo", "usesDecisionCriterion",
    "hasSignatureExpression", "followsSocialNorm", "hasSocialBoundary",
}


def field_name(uri: URIRef) -> str:
    name = str(uri).split("#")[-1]
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def is_generic_feature(uri: URIRef) -> bool:
    return str(uri).split("#")[-1].endswith("Feature")


def is_summary_property(graph: Graph, prop: URIRef) -> bool:
    """Identify narrative summary slots from ontology names and relationships."""
    return (field_name(prop).endswith("_description")
            or SCHEMA.description in ancestors(graph, prop))


def ontology() -> Graph:
    graph = Graph()
    for path in sorted(ONTOLOGY_DIR.glob("*.ttl")):
        graph.parse(path, format="turtle")
    return graph


def ancestors(graph: Graph, prop: URIRef) -> set[URIRef]:
    found: set[URIRef] = set()
    pending = [prop]
    while pending:
        current = pending.pop()
        for parent in graph.objects(current, RDFS.subPropertyOf):
            if isinstance(parent, URIRef) and parent not in found:
                found.add(parent)
                pending.append(parent)
    return found


def class_properties(graph: Graph, cls: URIRef) -> list[URIRef]:
    classes = {cls} | {parent for parent in graph.transitive_objects(cls, RDFS.subClassOf)
                       if isinstance(parent, URIRef)}
    return sorted({prop for owner in classes for prop in graph.subjects(RDFS.domain, owner)
                   if isinstance(prop, URIRef) and str(prop).startswith(str(LLMP))}, key=field_name)


def persona_properties(graph: Graph) -> dict[str, list[URIRef]]:
    result: dict[str, list[URIRef]] = {name: [] for name in PILLARS}
    properties = set(graph.subjects(RDF.type, OWL.ObjectProperty)) | set(graph.subjects(RDF.type, OWL.DatatypeProperty))
    for prop in properties:
        if not isinstance(prop, URIRef) or not str(prop).startswith(str(LLMP)):
            continue
        if (prop, RDFS.domain, LLMP.LLMPersona) not in graph:
            continue
        ancestry = ancestors(graph, prop)
        matches = [name for name, roots in PILLARS.items() if prop in roots or ancestry & roots]
        if len(matches) > 1 and "general" in matches:
            matches.remove("general")
        if prop == LLMP.hasCognitiveBiasType:  # This direct property has no subproperty chain.
            matches = ["cognition"]
        if len(matches) != 1:
            raise ValueError(f"Cannot assign ontology property to one pillar: {prop}")
        result[matches[0]].append(prop)
    return {name: sorted(props, key=field_name) for name, props in result.items()}


def attribute(graph: Graph, prop: URIRef, flat: bool = False) -> dict:
    comments = [str(x) for x in graph.objects(prop, RDFS.comment) if isinstance(x, Literal) and x.language in (None, "en")]
    description = comments[0] if comments else f"Value of {field_name(prop)}."
    scheme = graph.value(prop, LLMP.recommendedConceptScheme)
    if scheme:
        labels = sorted({str(label) for concept in graph.subjects(SKOS.inScheme, scheme)
                         for label in graph.objects(concept, SKOS.prefLabel)})
        if labels:
            description += " Use one of these exact labels when supported: " + "; ".join(labels) + "."
    description += " Extract only what is explicit in the input; leave absent values empty."
    skip_prompt = is_generic_feature(prop) or is_summary_property(graph, prop)
    if flat and not skip_prompt:
        description += (" Return a list of concise plain strings, or [] if absent. "
                        "For structured values, use a short label rather than a nested object.")
    result: dict = {"description": description, "slot_uri": str(prop)}
    if skip_prompt:
        result["annotations"] = {"prompt.skip": True}
    if flat and not skip_prompt:
        result["range"] = "string"
        result["multivalued"] = True
    elif str(prop).split("#")[-1] in MULTIVALUED:
        result["multivalued"] = True
    range_uri = SPECIAL_RANGES.get(prop) or graph.value(prop, RDFS.range)
    if not flat and range_uri in STRUCTURED:
        result["range"] = str(range_uri).split("#")[-1]
    return result


def build_templates(output_dir: Path | None = None) -> dict[str, Path]:
    graph = ontology()
    destination = output_dir or HERE
    destination.mkdir(parents=True, exist_ok=True)
    result: dict[str, Path] = {}
    for pillar, properties in persona_properties(graph).items():
        classes: dict = {
            "LLMPersona": {
                "tree_root": True,
                "description": f"Explicit {pillar} facts about one LLM persona. Do not invent missing facts.",
                "attributes": {field_name(prop): attribute(graph, prop, flat=True)
                               for prop in properties},
            }
        }
        for prop in properties:
            range_uri = SPECIAL_RANGES.get(prop) or graph.value(prop, RDFS.range)
            if range_uri not in STRUCTURED:
                continue
            class_name = str(range_uri).split("#")[-1]
            if class_name in classes:
                continue
            attrs = {"label": {"description": "Short phrase identifying this item, stated in the input."}}
            if range_uri in {LLMP.DomainUnderstanding, LLMP.Stance, LLMP.CognitiveLimitation}:
                attrs["subject"] = {"description": "Topic or subject of this item, if explicitly stated."}
            for child in class_properties(graph, range_uri):
                attrs[field_name(child)] = attribute(graph, child)
            classes[class_name] = {"attributes": attrs}
        if pillar == "behavior":
            classes["PrioritizableBehaviorItem"] = {
                "attributes": {
                    "label": {"description": "Short phrase identifying this item, stated in the input."},
                    **{field_name(prop): attribute(graph, prop)
                       for prop in class_properties(graph, LLMP.PrioritizableBehaviorItem)},
                }
            }
        template = {
            "id": f"https://w3id.org/llm-persona/extraction/{pillar}",
            "name": f"llmp_{pillar}_extraction",
            "title": f"LLMP {pillar.title()} Extraction",
            "description": "Extract facts explicitly stated in a natural-language persona.",
            "prefixes": {"linkml": "https://w3id.org/linkml/", "llmp": str(LLMP)},
            "default_prefix": "llmp", "default_range": "string",
            "imports": ["linkml:types", "core"], "classes": classes,
        }
        path = destination / f"persona_{pillar}.yaml"
        path.write_text(yaml.safe_dump(template, sort_keys=False, allow_unicode=True), encoding="utf-8")
        result[pillar] = path
    return result


if __name__ == "__main__":
    for name, path in build_templates().items():
        print(f"{name}: {path}")

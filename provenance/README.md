# Literature provenance

The **LLM Persona Ontology (LLMP)** is informed by research on AI-based personas and by complementary literature from psychology, cognitive science, linguistics, and conversation analysis. This directory documents the scientific grounding of its conceptual model and makes the connections between persona characteristics and their supporting literature accessible and traceable.

## Literature sources

The bibliography comprises 33 references, organised into two categories:

- **Literature review (S1–S27):** 27 publications identified through the literature review on AI-based personas, covering persona generation, representation, interaction, and evaluation.
- **Foundational literature (F1–F6):** six complementary theoretical references selected to describe and refine persona characteristics, particularly in cognition and communication.

These categories reflect how the references were selected, rather than their relative strength as scientific evidence. The mapping also identifies literature relevant to ontology implementation (O-I), including graph-based representations of personas. O-I is an analytical category, not a bibliographic identifier.

## Literature mapping

The mapping follows the four pillars of LLMP:

| Pillar | Scope |
| --- | --- |
| **Identity** | Personal, social, and biographical characteristics. |
| **Behavior** | Personality traits, goals, needs, preferences, decision-making, and behavioral patterns. |
| **Cognition** | Reasoning, information processing, mental models, and cognitive dispositions. |
| **Communication** | Register, lexico-syntactic features, discourse, rhetoric, interaction, and affective-pragmatic features. |

Each component is associated with relevant publications and a description of the nature of the supporting evidence. The distinction between literature-review and foundational sources makes it possible to identify characteristics grounded in the reviewed corpus, complementary theories, or both.

## Available resources

| File | Description |
| --- | --- |
| [`sources.csv`](sources.csv) | Bibliographic registry with source identifiers, citations, persistent bibliographic links, and source categories. |
| [`literature-mapping.md`](literature-mapping.md) | Human-readable mapping of 57 component-level entries to their supporting literature, including evidence descriptions. |
| [`literature-mapping.csv`](literature-mapping.csv) | Structured mapping connecting the conceptual components and their sources to candidate OWL entities and SKOS concept schemes, with association-level review status. |

The CSV files can be joined using the `source_id` field. The `entity_iri` field identifies the corresponding ontology resource where a candidate association is available. The structured mapping preserves the original component-level evidence descriptions; candidate associations are distinguished from confirmed entity-level references by their review status.

## RDF provenance

LLMP uses [Dublin Core Terms](https://www.dublincore.org/specifications/dublin-core/dcmi-terms/) to express bibliographic provenance:

- `dcterms:source` identifies resources from which an ontology component is derived.
- `dcterms:references` identifies publications that provide conceptual, empirical, methodological, or application-related support.

Together, the bibliography and literature mapping support the transparency, interpretability, and reproducibility of LLMP's conceptual design.
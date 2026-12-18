# LLM Persona Ontology

The **LLM Persona Ontology (LLMP)** provides a structured model for representing personas used to guide, configure, describe, or evaluate LLM-based agents.

<p align="center">
  <img src="res/img/llmp_logo.png" alt="LLM Persona Ontology logo" width="300">
</p>

<p align="center">
  <a href="https://w3id.org/llm-persona/"><img src="https://img.shields.io/badge/%F0%9F%93%96%20Documentation-2E7D32?style=for-the-badge" alt="Read the documentation"></a>
  <a href="https://llmp.tools.eurecom.fr"><img src="https://img.shields.io/badge/%F0%9F%A7%AA%20LLM%20Persona%20Playground-6F42C1?style=for-the-badge" alt="Open the LLM Persona Playground"></a>
</p>

Rather than representing a persona as an opaque natural-language prompt, LLMP models persona characteristics as structured RDF knowledge. This makes personas easier to query, compare, validate, reuse, edit, and potentially translate into prompts or other agent configurations.

LLMP organises persona information around four main pillars:

- **Identity** — personal, social, and biographical characteristics
- **Behaviour** — personality, goals, needs, preferences, decision-making, and behavioural tendencies
- **Cognition** — reasoning, information processing, mental models, cognitive dispositions, biases, and limitations
- **Communication** — register, discourse, interactional behaviour, rhetorical style, language use, affect, and stance

## Model overview

```text
LLMPersona
├── Identity
│   ├── Personal identity
│   ├── Social identity
│   └── Biographical identity
│
├── Behaviour
│   ├── Personality traits
│   ├── Goals and needs
│   ├── Preferences
│   ├── Decision behaviour
│   └── Task behaviour and constraints
│
├── Cognition
│   ├── Reasoning
│   ├── Information processing
│   ├── Mental models
│   ├── Cognitive dispositions
│   └── Learning style
│
└── Communication
    ├── Register and communicative tenor
    ├── Discourse
    ├── Interactional style
    ├── Rhetorical style
    ├── Lexico-syntactic style
    └── Affective and pragmatic style
```

The four pillars are primarily organised through **property hierarchies**, rather than through profile wrapper classes.

For example, `llmp:hasCognitiveFeature` groups properties describing cognitive characteristics, while `llmp:hasReasoningFeature` further organises reasoning-related properties.

## Modelling principles

### Structured features where needed

Simple characteristics can be represented directly:

```turtle
:persona
    a llmp:LLMPersona ;
    llmp:hasReasoningMode llmpv:analyticalReasoning .
```

Features requiring additional qualification are represented through intermediate resources.

For example:

```turtle
:persona
    a llmp:LLMPersona ;
    llmp:hasCognitiveLimitation :limitation .

:limitation
    a llmp:CognitiveLimitation ;
    llmp:hasLimitationArea llmpv:domainExpertise ;
    dcterms:subject :SemanticWeb ;
    llmp:hasLimitationSeverity llmpv:low .
```

This pattern is used for features such as goals, needs, preferences, trait assessments, domain understanding, cognitive biases, cognitive limitations, stances, and communicative tenor.

### Controlled vocabularies

Controlled values are represented as **SKOS concepts** in separate vocabularies.

Ontology properties generally use `skos:Concept` as their range, while `llmp:recommendedConceptScheme` identifies the SKOS scheme recommended for that property:

```turtle
llmp:hasStanceStyle
    rdfs:range skos:Concept ;
    llmp:recommendedConceptScheme llmpv:StanceStyleScheme .
```

Recommended schemes are intentionally not closed constraints: applications may use compatible concepts from other vocabularies when appropriate.

Ordinal vocabularies are represented using `skos:OrderedCollection` and `skos:memberList`.

### Reuse of existing vocabularies

LLMP reuses established Semantic Web vocabularies where suitable, including:

- **FOAF** for agents, people, groups, and organisations
- **Schema.org** for common identity-related concepts
- **BIO** for biographical events
- **REL** for interpersonal relationships
- **PROV-O** for provenance-oriented modelling
- **SKOS** for controlled vocabularies
- **Dublin Core Terms** for generic metadata, descriptions, and subject relations

## Namespaces

| Prefix | Namespace |
| --- | --- |
| `llmp:` | `https://w3id.org/llm-persona#` |
| `llmpv:` | `https://w3id.org/llm-persona/vocab/` |

Ontology IRI:

```text
https://w3id.org/llm-persona
```

The general naming convention is:

- OWL classes: `UpperCamelCase`
- SKOS concept schemes and collections: `UpperCamelCase`
- properties: `lowerCamelCase`
- SKOS concepts: `lowerCamelCase`

For example:

```text
llmp:CognitiveBias
llmp:hasCognitiveBias

llmpv:CognitiveBiasScheme
llmpv:confirmationBias
```

Concept IRIs may include a contextual suffix when useful for disambiguation, for example `enthusiasticTone` and `enthusiasticStance`.

## Repository structure

```text
.
├── src/          Ontology and controlled-vocabulary sources
├── docs/         Generated ontology documentation
├── evaluation/   Ontology evaluation and validation material
├── res/          Resources and templates used for documentation
├── config.json   Documentation-generation configuration
├── LICENSE
└── README.md
```

The ontology sources include:

```text
llmp-ontology.ttl
llmp-identity-skos.ttl
llmp-behavior-skos.ttl
llmp-cognitive-skos.ttl
llmp-communication-skos.ttl
llmp-common-skos.ttl
```

The pillar-specific SKOS files contain controlled values for the corresponding part of the ontology. The common vocabulary contains concepts shared across multiple pillars, such as generic qualitative levels.

## Example

The following example describes Elena Rossi, a fictional journalist living in Milan. The persona is represented with a number of straightforward identity features, such as name, gender, nationality, occupation, and location. It also includes two more structured characteristics: an advanced understanding of climate policy and a cautious stance toward the use of generative AI in journalism.

```turtle
@prefix : <https://example.org/persona/> .
@prefix llmp: <https://w3id.org/llm-persona#> .
@prefix llmpv: <https://w3id.org/llm-persona/vocab/> .
@prefix dcterms: <http://purl.org/dc/terms/> .
@prefix schema: <https://schema.org/> .

:elena
    a llmp:LLMPersona ;
    llmp:hasFullName "Elena Rossi"@en ;
    llmp:hasAgentType llmpv:naturalPerson ;
    llmp:hasGender llmpv:woman ;
    llmp:hasNationality :Italy ;
    llmp:hasOccupation :Journalist ;
    llmp:hasHomeLocation :Milan ;
    llmp:hasDomainUnderstanding :climateUnderstanding ;
    llmp:hasStance :aiStance .

:Italy
    a schema:Country ;
    schema:name "Italy"@en .

:Journalist
    a schema:Occupation ;
    schema:name "Journalist"@en .

:Milan
    a schema:Place ;
    schema:name "Milan"@en .

:climateUnderstanding
    a llmp:DomainUnderstanding ;
    dcterms:subject :ClimatePolicy ;
    llmp:hasUnderstandingLevel llmpv:advancedUnderstanding .

:aiStance
    a llmp:Stance ;
    dcterms:subject :UseOfGenerativeAIInJournalism ;
    llmp:hasStanceStyle llmpv:cautiousStance .
```

The example combines straightforward identity characteristics with structured features whose meaning depends on additional context. `DomainUnderstanding` qualifies the persona's level of understanding with respect to a particular subject, while `Stance` represents an attitude toward a specific topic.

## Documentation

The ontology documentation is generated using [OWL Coat](https://github.com/lambdamusic/Owl-Coat).

Install OWL Coat with:

```bash
npm install -g owl-coat
```

After editing the ontology or the documentation template in `res/`, regenerate the documentation with:

```bash
owlcoat generate
```

Generated documentation is stored in `docs/`.

### Publishing a release

Official releases are created by the **Publish ontology and vocabularies**
GitHub Actions workflow:

1. Update `owl:versionIRI` and `owl:versionInfo` in
   `src/llmp-ontology.ttl` to the semantic version to publish, then merge
   the changes into the default branch.
2. Open the workflow in the GitHub Actions tab and choose **Run workflow** on
   the default branch.
3. Enter the same semantic version in the optional `release_version` input,
   and run the workflow.

The workflow runs `scripts/publish_ontology.py --release VERSION`. It verifies
that both ontology version properties match the requested version and refuses
to continue if the release snapshot, `vVERSION` tag, or GitHub release already
exists. It then commits and pushes the generated current files and immutable
snapshot, deploys GitHub Pages, tags the resulting commit as `vVERSION`, and
creates a regular GitHub release with automatically generated notes. Zenodo
archival remains managed by the repository's existing GitHub-Zenodo
integration.

## Evaluation

Ontology evaluation and validation material is stored in the `evaluation/` directory.

Automated ontology-quality tools are useful for identifying potential modelling issues, but their results should be interpreted in the context of LLMP's modelling choices and reused external vocabularies.

## Citation

If you use this ontology, please cite ([bibtex](sillano2026persona_ontology.bib)):

Sillano, Andrea, Lisena, Pasquale, Troncy, Raphaël and De Russis, Luigi. **Formalising personas for large language models: An ontological approach**. In: *25th International Semantic Web Conference (ISWC 2026)*, Posters and Demos Track, 25-29 October 2026, Bari, Italy

Read the paper: https://www.eurecom.fr/en/publication/8935

## License

This work is licensed under a
[Creative Commons Attribution 4.0 International License][cc-by].

[![CC BY 4.0][cc-by-image]][cc-by]

[cc-by]: http://creativecommons.org/licenses/by/4.0/
[cc-by-image]: https://i.creativecommons.org/l/by/4.0/88x31.png
[cc-by-shield]: https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg

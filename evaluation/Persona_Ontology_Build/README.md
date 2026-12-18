# Persona Ontology Build

This pipeline uses OntoGPT and the [LLM Persona Ontology](../Ontology/) to turn plain-text persona descriptions into RDF Turtle and YAML for [Persona Bridging](../Persona_Bridging/). The 500 ElitePersonas descriptions are in [`personas_txt/`](personas_txt/). The default output directories, `personas_rdf/` and `persona_yaml/`, are generated locally and ignored by Git.

## Setup

From `evaluation/Persona_Ontology_Build/`, create a Python environment and install the dependencies.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Create `../.env` from [`.env.example`](../.env.example) if needed. Set `ONTO_MODEL`, `ONTO_API_BASE`, and `ONTO_OPENAI_API_KEY` for your OpenAI-compatible extraction endpoint.

## Build one persona

```bash
python pipeline.py personas_txt/persona_1.txt personas_rdf/persona_1.ttl \
  --model YOUR_MODEL_ID --api-base https://YOUR_ENDPOINT/v1 \
  --raw-dir personas_rdf/raw/persona_1
```

Use the same model ID and endpoint URL you set in `../.env`. Convert the Turtle files in `personas_rdf/` to readable YAML with the following command.

```bash
python rdf_to_yaml.py --lossy
```

To extract all 500 personas using the settings in `../.env`, run `python run_personas.py` before converting to YAML.

## References

- [OntoGPT software repository](https://github.com/monarch-initiative/ontogpt)
- Caufield JH et al. (2024). [Structured prompt interrogation and recursive extraction of semantics (SPIRES): a method for populating knowledge bases using zero-shot learning](https://doi.org/10.1093/bioinformatics/btae104). *Bioinformatics*, 40(3), btae104.

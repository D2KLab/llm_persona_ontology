# LLMp Persona Ontology Benchmark

LLMp compares how language models use the same persona when given a natural-language description (TXT) or an ontology-derived YAML profile.

## Experiments

- **Persona Bridging** measures how well an interviewer can reconstruct the persona from a model's answers and the implicit relationships between them. The experiment uses 500 matched ElitePersonas profiles. [Setup and analysis](Persona_Bridging/README.md)
- **PersonaGym** measures how well a model acts as the persona across five evaluation tasks. Both conditions use the same benchmark questions for each of the 200 matched personas. [Setup and analysis](PersonaGym/README.md)

After following the setup guide for each experiment, preview a run from the `LLMp` directory:

```bash
./run.sh persona_1 yaml --exclude-agent-type --dry-run
./PersonaGym/run.sh yaml --end-number 1 --dry-run
```

## Data and ontology

- [Ontology/](Ontology/) contains the LLM Persona Ontology and its SKOS vocabularies. The ontology declares CC BY 4.0.
- [datasets/PersonaHub/](datasets/PersonaHub/) contains the 1,000-record ElitePersonas preview and the 500 descriptions nearest its mean word count, in original source order. The upstream dataset card records CC BY-NC-SA 4.0. [PersonaHub](https://huggingface.co/datasets/proj-persona/PersonaHub) · [Bundled dataset card](datasets/PersonaHub/DATASET_CARD.md)
- [Persona_Ontology_Build/](Persona_Ontology_Build/) contains the shared extraction pipeline and the 500 matched TXT, RDF Turtle, and YAML profiles used by Persona Bridging.
- [PersonaGym/](PersonaGym/) contains 200 matched TXT, RDF Turtle, and YAML profiles, plus the benchmark questions and scoring rubrics.

## Rebuild personas

The bundled representations are ready to use. To extract a new persona, set the `ONTO_*` entries in `.env`, then run these commands. The example uses a separate output directory so the bundled representations are available for comparison.

```bash
python3.13 -m venv Persona_Ontology_Build/.venv
Persona_Ontology_Build/.venv/bin/python -m pip install -r Persona_Ontology_Build/requirements.txt
mkdir -p outputs
Persona_Ontology_Build/.venv/bin/python Persona_Ontology_Build/pipeline.py \
  Persona_Ontology_Build/personas_txt/persona_1.txt outputs/rdf/persona_1.ttl \
  --model YOUR_MODEL_ID --api-base https://YOUR_ENDPOINT/v1
Persona_Ontology_Build/.venv/bin/python Persona_Ontology_Build/rdf_to_yaml.py \
  --input-dir outputs/rdf --output-dir outputs/yaml --lossy
```

Use the build environment's Python to run `Persona_Ontology_Build/run_personas.py --help` for batch extraction or `Persona_Ontology_Build/elite_preview_to_txt.py --help` to regenerate the numbered TXT inputs.


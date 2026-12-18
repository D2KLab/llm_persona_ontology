# PersonaGym

This adaptation of [PersonaGym](https://arxiv.org/abs/2407.18416) evaluates the same 200 personas conditioned on either their original TXT description or labeled attributes from their ontology YAML. Both conditions use the published benchmark questions, matched by the original description. The bundled RDF files record the ontology representation. See [LICENSE](LICENSE) for the upstream license.

## Run

From the `PersonaGym` directory, with Python 3.13 and Bash:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
```

Set the endpoint, model ID, and API key in `.env`. The generation model also acts as the first judge. Configure the optional evaluation endpoint for a separate second judge.

```bash
./run.sh yaml --end-number 1 --dry-run
./run.sh txt --end-number 1
./run.sh yaml --end-number 1
```

Omit `--end-number 1` for the full benchmark. The runner saves answers and checkpoints under `results/` and aggregate scores under `scores/`. Rerun the same command with the same inputs and endpoints to resume. Use new `--model-name` and `--save-name` values when changing the model configuration. Run `./run.sh yaml --help` for range and shard options.

After completing both full conditions, run `.venv/bin/python code/calculate_score_statistics.py` to print paired statistics and write plots under `scores/plots/`. For a pilot or sharded run, pass the generated files using `--text-scores` and `--ontology-scores`. Use `code/compare_persona_lengths.py` to compare the bundled input lengths.

## Rebuild ontology personas

The experiment uses the bundled YAML by default. To rebuild a PersonaGym profile, use the shared ontology pipeline from the parent `LLMp` directory. Install its environment and configure `ONTO_*` in the root `.env` using the [LLMp setup guide](../README.md#rebuild-personas).

```bash
Persona_Ontology_Build/.venv/bin/python Persona_Ontology_Build/pipeline.py \
  PersonaGym/personaTxt/persona_1.txt PersonaGym/outputs/ontology/rdf/persona_1.ttl \
  --model YOUR_MODEL_ID --api-base https://YOUR_ENDPOINT/v1 \
  --persona-id https://w3id.org/llm-persona/instance/personagym/persona_1 \
  --raw-dir PersonaGym/outputs/ontology/raw/persona_1
Persona_Ontology_Build/.venv/bin/python Persona_Ontology_Build/rdf_to_yaml.py \
  --input-dir PersonaGym/outputs/ontology/rdf \
  --output-dir PersonaGym/outputs/ontology/yaml --lossy
```

Pass `--persona-dir PersonaGym/outputs/ontology/yaml` to `./PersonaGym/run.sh yaml` from `LLMp` to evaluate the rebuilt profile.

**Citation.** Samuel et al., *PersonaGym: Evaluating Persona Agents and LLMs*, Findings of EMNLP 2025, arXiv:2407.18416.

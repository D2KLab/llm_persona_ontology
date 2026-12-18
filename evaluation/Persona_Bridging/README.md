# Persona Bridging

This experiment adapts the Persona-Discovering Agent (PD-Agent) method. It interviews a persona-conditioned model and uses implicit relationships between concepts in the dialogue to infer the persona's attributes. [Original paper](https://doi.org/10.1007/978-3-032-31438-3_6) · [Upstream implementation](https://github.com/JiSoo-Yang/Persona_Bridging)

## What we changed

- **Persona inputs.** We compare the same 500 ElitePersonas in two conditions. The answer model gets either the original TXT description or concise YAML generated through the ontology build pipeline. [Bundled inputs](../Persona_Ontology_Build/)
- **Interview setup.** We use separate answer and evaluator models. The standard runs use seven adaptive questions per interview and mask literal persona values in answers. The YAML runs omit `hasAgentType` from the prompt and scoring reference.
- **Scoring and analysis.** The evaluator extracts reference fields from the source text for TXT. YAML uses the bundled ontology fields. We report the paired YAML minus TXT similarity score for each persona and examine how the difference varies with input length and YAML complexity. Each condition's overall score averages its own reference fields.

## Citation

Yang, J., Ryu, J., Ma, M., Pham, T. X., & Kim, J. (2026). *The Pragmatic Persona: Discovering LLM Persona Through Bridging Inference*. In *Pattern Recognition (ICPR 2026)*, pp. 76–90. Springer. [Published paper](https://doi.org/10.1007/978-3-032-31438-3_6) · [Open-access preprint](https://arxiv.org/abs/2604.24079)

## Run

From the parent `LLMp` directory, with Python 3.13 and Bash:

```bash
python3.13 -m venv Persona_Bridging/.venv
Persona_Bridging/.venv/bin/python -m pip install -r Persona_Bridging/requirements.txt
cp .env.example .env
```

Set the answer and evaluator endpoint URLs, model IDs, and API keys in the root `.env`. The default embedding model, `Qwen/Qwen3-0.6B`, downloads on first use. Set the optional embedding endpoint, model, and key to use hosted embeddings.

```bash
./run.sh persona_1 yaml --exclude-agent-type --dry-run
./run.sh persona_1 txt --exclude-agent-type
./run.sh persona_1 yaml --exclude-agent-type
```

Use `all` in place of `persona_1` for a full condition. Add `--start-number N` to an `all` run to start at persona N. The template sets seven questions per interview. Results are saved under `Persona_Bridging/outputs/personas/`.


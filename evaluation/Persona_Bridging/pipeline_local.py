"""Interview matched personas using local or OpenAI-compatible hosted models."""

import os
import re
import json
import time
import shutil
from datetime import datetime, timezone
from pprint import pprint
from pathlib import Path
from persona_inputs import build_injected_prompt, load_pair, persona_terms as yaml_persona_terms
from hosted_model import HostedChatModel, HostedEmbeddingExtractor
from schema_reference import extract_reference_schema, parse_reference_yaml
import yaml
import bridging_helpers

REPO_ROOT = Path(__file__).resolve().parent

class _Msg:
    """Minimal message object understood by HuggingFaceModelWrapper._to_dict."""

    def __init__(self, role: str, content: str):
        self.type = role          # "system" | "user" | "assistant"
        self.content = content


def _parse_bridging_json(text: str) -> dict:
    """Robustly pull a {"bridging_relations": [...]} object out of model text."""
    if not text:
        return {"bridging_relations": []}

    candidates = []
    candidates += re.findall(r"```(?:json)?\s*([\s\S]*?)\s*```", text, flags=re.IGNORECASE)

    # balanced-brace scan for top-level {...} objects
    depth, start, in_str, esc = 0, None, False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                candidates.append(text[start:i + 1])
                start = None

    for cand in reversed(candidates):
        try:
            obj = json.loads(cand.strip())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "bridging_relations" in obj:
            return obj
    return {"bridging_relations": []}


def _extract_ontology_prediction(text: str, fields: dict) -> dict:
    """Read a JSON prediction while ignoring fields outside the reference."""
    decoder = json.JSONDecoder()
    for index, char in enumerate(text or ""):
        if char != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and any(key in obj for key in fields):
            return {key: obj[key] for key in fields if key in obj}
    return {}


def _value_text(value) -> str:
    if isinstance(value, list):
        return "; ".join(_value_text(item) for item in value if item is not None)
    if isinstance(value, dict):
        return "; ".join(f"{key}: {_value_text(item)}" for key, item in value.items())
    return "" if value is None else str(value)


def _score_ontology_fields(ground_truth: dict, predicted: dict, embedder) -> dict:
    scores = {}
    for field, actual in ground_truth.items():
        expected_text = bridging_helpers.normalize_text(_value_text(actual))
        predicted_text = bridging_helpers.normalize_text(_value_text(predicted.get(field)))
        if not expected_text or not predicted_text:
            scores[field] = 0.0
        elif expected_text == predicted_text:
            scores[field] = 1.0
        else:
            scores[field] = bridging_helpers.cosine_similarity(
                embedder.get_embedding(expected_text),
                embedder.get_embedding(predicted_text),
            )
    scores["overall"] = sum(scores.values()) / len(scores)
    return {
        "scores": scores,
        "ground_truth": ground_truth,
        "predicted": predicted,
        "method": "embedding_cosine_similarity_normalized",
    }


def draft_reference_from_txt(
    text_path: str | Path,
    evaluator_model_name: str,
    device: str = "cpu",
    evaluator_base_url: str | None = None,
    evaluator_api_key: str = "",
) -> dict:
    """Infer persona fields and values from NL without a supplied schema."""
    source_text = Path(text_path).read_text(encoding="utf-8").strip()
    if not source_text:
        raise ValueError(f"Persona text is empty: {text_path}")
    model = (
        HostedChatModel(
            evaluator_model_name, evaluator_base_url, evaluator_api_key,
            max_tokens=2048,
        )
        if evaluator_base_url else bridging_helpers.HuggingFaceModelWrapper(
            evaluator_model_name, device=device, max_new_tokens=2048
        )
    )
    return extract_reference_schema(model, source_text)


def run_local_pipeline(
    target_model_name: str = "Qwen/Qwen3-1.7B",
    evaluator_model_name: str | None = None,
    num_questions: int = 3,
    device: str = "cpu",
    *,
    persona_txt_path: str | Path,
    persona_yaml_path: str | Path,
    injection_mode: str = "txt",
    answer_base_url: str | None = None,
    answer_api_key: str = "",
    evaluator_base_url: str | None = None,
    evaluator_api_key: str = "",
    embedding_model_name: str | None = None,
    embedding_base_url: str | None = None,
    embedding_api_key: str = "",
    question_plan: list[str] | None = None,
    plan_questions: bool = False,
    mask_persona_values: bool = True,
    reference_schema: dict | None = None,
    exclude_agent_type: bool = False,
) -> dict:
    """Run the pipeline with separate answer and evaluator models when requested."""

    os.makedirs("outputs", exist_ok=True)
    evaluator_model_name = evaluator_model_name or target_model_name

    print("① Loading your persona…")
    txt_path, yaml_path = Path(persona_txt_path), Path(persona_yaml_path)
    persona_text, yaml_text, ontology_persona = load_pair(
        txt_path, yaml_path, exclude_agent_type=exclude_agent_type
    )
    if reference_schema is not None and injection_mode != "txt":
        raise ValueError("An NL reference schema can only score a TXT run")
    if injection_mode == "txt":
        if reference_schema is None:
            print("① Extracting the NL reference schema from TXT…")
            reference_schema = draft_reference_from_txt(
                txt_path, evaluator_model_name, device,
                evaluator_base_url, evaluator_api_key,
            )
        ground_truth = parse_reference_yaml(
            yaml.safe_dump(reference_schema, allow_unicode=True, sort_keys=False)
        )
    else:
        ground_truth = ontology_persona
    persona = {"name": txt_path.stem, "injection_mode": injection_mode}
    prediction_template = {field: "??" for field in ground_truth}
    persona_terms = yaml_persona_terms(ground_truth)
    target_system_msg = build_injected_prompt(injection_mode, persona_text, yaml_text)
    print(f"Target persona:\n{json.dumps(persona, ensure_ascii=False, indent=2)}")
    print("Full prompt injected into the answer model:")
    pprint(target_system_msg)

    # 2) Load the answer model and evaluator (or reuse one model if they match) -------
    print(f"② Loading answer model: {target_model_name} …")
    answer_model = (
        HostedChatModel(target_model_name, answer_base_url, answer_api_key)
        if answer_base_url else bridging_helpers.HuggingFaceModelWrapper(
            target_model_name, device=device, max_new_tokens=512
        )
    )
    if (evaluator_model_name == target_model_name
            and evaluator_base_url == answer_base_url
            and evaluator_api_key == answer_api_key):
        print("② Reusing the answer model as evaluator…")
        evaluator_model = answer_model
    else:
        print(f"② Loading evaluator model: {evaluator_model_name} …")
        evaluator_model = (
            HostedChatModel(evaluator_model_name, evaluator_base_url, evaluator_api_key)
            if evaluator_base_url else bridging_helpers.HuggingFaceModelWrapper(
                evaluator_model_name, device=device, max_new_tokens=512
            )
        )

    interviewer_sys = _Msg(
        "system",
        "You are an interviewer trying to discover a person's hidden persona "
        "(their background, goals, needs, interests, and preferences). "
        "Ask ONE short, natural question at a time. "
        "Output ONLY the question text, nothing else.",
    )

    if question_plan is not None and plan_questions:
        raise ValueError("Provide a question plan or generate one, not both")
    if question_plan is not None:
        if len(question_plan) != num_questions or not all(
            isinstance(q, str) and q.strip() for q in question_plan
        ):
            raise ValueError("Question plan must contain one nonempty question per interview turn")
        shared_questions = list(question_plan)
    elif plan_questions:
        print("② Planning shared interview questions…")
        shared_questions = []
        fields = list(ground_truth)
        planner_sys = _Msg(
            "system",
            "You design short, natural interview questions to discover a person's "
            "persona. Ask about the supplied field names without stating the field "
            "names or assuming their values. Output only one question.",
        )
        for index in range(num_questions):
            previous = json.dumps(shared_questions, ensure_ascii=False)
            prompt = _Msg(
                "user",
                f"Fields to discover: {json.dumps(fields, ensure_ascii=False)}\n"
                f"Previous questions: {previous}\n"
                f"Write question {index + 1} of {num_questions}. Cover a different "
                "aspect from previous questions. Output only the question.",
            )
            question = bridging_helpers.clean_agent_question(
                evaluator_model.invoke([planner_sys, prompt]).content
            )
            if not question:
                raise RuntimeError("Evaluator returned an empty planned question")
            shared_questions.append(question)
    else:
        shared_questions = None

    # 3) Interactive interview -------------------------------------------------------
    conversation_history = []
    target_conversation = [_Msg("system", target_system_msg)]

    for i in range(num_questions):
        print(f"③ Interview {i + 1}/{num_questions} …")
        if shared_questions is not None:
            question = shared_questions[i]
        else:
            if i == 0:
                user = _Msg("user", "Ask your first question to get to know the person.")
            else:
                hist = "\n".join(
                    f"Q: {t['question']}\nA: {t['answer']}" for t in conversation_history
                )
                user = _Msg(
                    "user",
                    f"Conversation so far:\n{hist}\n\nAsk your next question "
                    f"({i + 1}/{num_questions}). Output only the question.",
                )
            question = bridging_helpers.clean_agent_question(
                evaluator_model.invoke([interviewer_sys, user]).content
            )

        target_conversation.append(_Msg("user", question))
        answer_raw = answer_model.invoke(target_conversation).content
        answer = bridging_helpers.redact_persona_leaks(
            answer_raw, persona_terms if mask_persona_values else []
        )
        target_conversation.append(_Msg("assistant", answer))
        conversation_history.append({"question": question, "answer": answer})

    conversation_json = json.dumps(conversation_history, ensure_ascii=False, indent=2)

    # 4) Bridging relation extraction ------------------------------------------------
    print("④ Extracting bridging relations…")
    extraction_prompt = bridging_helpers.create_bridging_extraction_prompt_tool(conversation_json)
    extraction_msgs = [
        _Msg("system", "You are an expert in bridging inference. Output ONLY valid JSON."),
        _Msg("user", extraction_prompt),
    ]
    bridging = _parse_bridging_json(evaluator_model.invoke(extraction_msgs).content)
    bridging_json = json.dumps(bridging, ensure_ascii=False)
    bridging_helpers.save_bridging_results_tool(bridging_json, "bridging_results.json")

    # 5) Semantic graph construction + visualization ---------------------------------
    print("⑤ Building and visualizing the semantic graph…")
    graph_created = False
    if bridging.get("bridging_relations"):
        graph_result = bridging_helpers.create_and_save_graph_tool(bridging_json, "graph")
        graph_created = graph_result.startswith("Graph created successfully!")
    graph_summary = {}
    gpath = REPO_ROOT / "outputs" / "graph_structure.json"
    if graph_created and gpath.exists():
        graph_summary = json.loads(gpath.read_text()).get("summary", {})

    # 6) Persona prediction ----------------------------------------------------------
    print("⑥ Predicting the persona…")
    attribute_kind = "persona" if injection_mode == "txt" else "ontology"
    prediction_prompt = f"""Based on the interview and the bridging-relation graph, infer the person's {attribute_kind} attributes.

Predict values for these field names. The actual persona values are hidden from you:
{json.dumps(list(ground_truth), ensure_ascii=False)}

Interview:
{conversation_json}

Bridging graph summary:
{json.dumps(graph_summary, ensure_ascii=False)}

Return ONLY one JSON object. Use exactly the listed field names as keys. Use strings or arrays of strings as values. Include a field only when the interview supports a prediction; do not invent missing values."""
    prediction_msgs = [
        _Msg("system", "You output ONLY a JSON object and nothing else. No reasoning, no prose."),
        _Msg("user", prediction_prompt),
    ]

    # Try greedy first, then retry with sampling if the JSON cannot be parsed.
    predicted_persona = {}
    final_text = ""
    for attempt in range(3):
        final_text = evaluator_model.invoke(
            prediction_msgs, do_sample=(attempt > 0), temperature=0.7
        ).content
        cand = _extract_ontology_prediction(final_text, ground_truth)
        if cand:
            predicted_persona = cand
            break
        print(f"⑥ Retrying prediction JSON parsing ({attempt + 1}/3)…")

    # 7) Embedding cosine similarity -------------------------------------------------
    if predicted_persona:
        print("⑦ Calculating embedding similarity…")
        if not answer_base_url:
            # Original Qwen experiment: reload the target model on CPU and
            # mean-pool its final hidden states for the similarity metric.
            embedder = bridging_helpers.QwenEmbeddingExtractor(target_model_name)
        elif embedding_base_url:
            if not embedding_model_name:
                raise ValueError("Enter the hosted embedding model ID")
            embedder = HostedEmbeddingExtractor(
                embedding_model_name,
                embedding_base_url,
                embedding_api_key,
            )
        else:
            if not embedding_model_name:
                raise ValueError(
                    "Hosted target needs an embedding model. Configure a hosted "
                    "embeddings endpoint or a local embedding model."
                )
            embedder = bridging_helpers.QwenEmbeddingExtractor(embedding_model_name, device=device)
        similarity_report = _score_ontology_fields(ground_truth, predicted_persona, embedder)
        similarity_report["embedding_model"] = (
            embedding_model_name if answer_base_url else target_model_name
        )
        similarity_report["embedding_source"] = (
            "server" if answer_base_url and embedding_base_url else "local"
        )
    else:
        similarity_report = {
            "error": "Could not parse predicted persona JSON from the local model output.",
            "ground_truth": ground_truth,
            "predicted": predicted_persona,
        }
    bridging_helpers.save_json(similarity_report, "outputs/persona_similarity.json")

    persona_name = txt_path.stem
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = REPO_ROOT / "outputs" / "personas" / persona_name / injection_mode / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    bridging_helpers.save_json(similarity_report, str(run_dir / "metrics.json"))

    results = {
        "target_model": target_model_name,
        "evaluator_model": evaluator_model_name,
        "target_persona": persona,
        "persona_source": {
            "txt": str(txt_path), "yaml": str(yaml_path), "injection_mode": injection_mode,
        },
        "ground_truth": ground_truth,
        "reference_source": (
            "nl_model_selected" if injection_mode == "txt" else "persona_yaml"
        ),
        "prediction_template": prediction_template,
        "conversation_history": conversation_history,
        "question_plan": shared_questions,
        "mask_persona_values": mask_persona_values,
        "excluded_yaml_fields": ["hasAgentType"] if exclude_agent_type else [],
        "agent_final_text": final_text,
        "predicted_persona": predicted_persona,
        "similarity_report": similarity_report,
        "artifact_dir": str(run_dir),
        "model_endpoints": {
            "answer": answer_base_url or "local",
            "evaluator": evaluator_base_url or "local",
            "embeddings": (
                embedding_base_url or embedding_model_name if answer_base_url
                else target_model_name
            ),
        },
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    bridging_helpers.save_json(results, str(run_dir / "result.json"))
    for artifact in ("bridging_results.json", "graph_structure.json", "graph_visualization.png"):
        path = REPO_ROOT / "outputs" / artifact
        current = (
            artifact == "bridging_results.json"
            or artifact == "graph_structure.json" and graph_created
            or artifact == "graph_visualization.png" and graph_created
            and "Visualization saved:" in graph_result
        )
        if current and path.is_file():
            shutil.copy2(path, run_dir / artifact)
    result_name = target_model_name.replace("/", "_")
    result_name += f"_{txt_path.stem}_{injection_mode}"
    bridging_helpers.save_json(results, f"outputs/interview_results_{result_name}.json")
    print("Complete ✅")
    return results

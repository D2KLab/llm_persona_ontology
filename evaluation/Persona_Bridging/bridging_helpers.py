"""Shared interview, graph, model, and similarity helpers."""

import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import matplotlib
import numpy as np
import torch

os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
matplotlib.use("Agg")

from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessorList,
    NoBadWordsLogitsProcessor,
)

BRIDGING_PATH = Path(__file__).resolve().parent / "schema" / "bridging_relationships.json"


def load_json(filepath: str) -> Dict:
    """JSON 파일 로드"""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Dict, filepath: str):
    """JSON 파일 저장"""
    os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else ".", exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def create_bridging_extraction_prompt_tool(conversation_json: str) -> str:
    """
    브리징 관계 추출을 위한 상세 프롬프트를 생성합니다.
    bridging_relationships.json의 정의를 프롬프트에 포함합니다.
    """
    try:
        bridging_def = load_json(BRIDGING_PATH)
        conversation = json.loads(conversation_json)
        utterances = []
        for turn in conversation:
            utterances.append(f"Q: {turn['question']}")
            utterances.append(f"A: {turn['answer']}")
        utterances_text = "\n".join([f"{i+1}. {utt}" for i, utt in enumerate(utterances)])

        prompt = f"""Extract **Bridging Inference Relations** from the conversation below.

=== CONVERSATION ===
{utterances_text}

=== BRIDGING INFERENCE DEFINITION ===
{json.dumps(bridging_def, ensure_ascii=False, indent=2)}

=== YOUR TASK ===
1. Identify implicit connections that require world knowledge or semantic frame understanding
2. Extract bridging relations following the relation types defined above
3. For each relation, provide:
   - anchor: A SINGLE WORD or SHORT PHRASE (1-3 words max) - the key concept mentioned first
   - anaphor: A SINGLE WORD or SHORT PHRASE (1-3 words max) - the implicitly connected concept
   - relation_type: one of (part-of, member-of, instrument, theme, cause-of, in, temporal)
   - explanation: why this requires inference
   - sentence_context: the relevant utterances

=== CRITICAL CONSTRAINTS ===
- anchor and anaphor MUST be SHORT (1-3 words maximum)
- They should be KEY CONCEPTS or NOUNS, not full phrases or clauses
- Extract the CORE CONCEPT only

=== GOOD EXAMPLES ===
✅ anchor: "data engineer", anaphor: "pipeline"
✅ anchor: "training", anaphor: "public facilities"
✅ anchor: "murder", anaphor: "knife"
✅ anchor: "room", anaphor: "ceiling"

=== BAD EXAMPLES (TOO LONG) ===
❌ anchor: "data engineer", anaphor: "reviewing the latest data pipeline updates and ensuring all data sources are synchronized"

=== OUTPUT FORMAT ===
Return ONLY valid JSON in this exact format:
{{
  "bridging_relations": [
    {{
      "anchor": "short concept (1-3 words)",
      "anaphor": "short concept (1-3 words)",
      "relation_type": "part-of|member-of|instrument|theme|cause-of|in|temporal",
      "explanation": "why inference is required",
      "sentence_context": "relevant sentences"
    }}
  ]
}}

If no bridging relations found, return: {{"bridging_relations": []}}
"""
        return prompt
    except Exception as e:
        return f"Error creating prompt: {str(e)}"


def save_bridging_results_tool(bridging_json: str, filename: str = "bridging_results.json") -> str:
    """추출된 브리징 관계를 JSON 파일로 저장합니다."""
    try:
        data = json.loads(bridging_json)
        output_path = f"outputs/{filename}"
        save_json(data, output_path)
        return f"Successfully saved bridging results to {output_path}"
    except Exception as e:
        return f"Error saving bridging results: {str(e)}"


def create_and_save_graph_tool(bridging_json: str, output_prefix: str = "graph") -> str:
    """
    브리징 관계를 기반으로 중요도 그래프를 생성하고 JSON과 PNG로 저장합니다.
    """
    try:
        data = json.loads(bridging_json)
        relations = data.get("bridging_relations", [])
        if not relations:
            return "No bridging relations found to create graph."

        node_connections = defaultdict(int)
        edge_list = []
        for rel in relations:
            anchor = rel.get("anchor", "")
            anaphor = rel.get("anaphor", "")
            relation_type = rel.get("relation_type", "unknown")
            if anchor and anaphor:
                node_connections[anchor] += 1
                node_connections[anaphor] += 1
                edge_list.append({"from": anchor, "to": anaphor, "relation_type": relation_type})

        max_connections = max(node_connections.values()) if node_connections else 1
        importance_scores = {node: cnt / max_connections for node, cnt in node_connections.items()}
        sorted_nodes = sorted(importance_scores.items(), key=lambda x: x[1], reverse=True)

        graph_data = {
            "nodes": [
                {"name": node, "importance": score, "connections": node_connections[node]}
                for node, score in sorted_nodes
            ],
            "edges": edge_list,
            "summary": {
                "total_nodes": len(node_connections),
                "total_edges": len(edge_list),
                "most_important_node": sorted_nodes[0][0] if sorted_nodes else None,
                "most_important_score": sorted_nodes[0][1] if sorted_nodes else 0,
            }
        }

        json_path = f"outputs/{output_prefix}_structure.json"
        save_json(graph_data, json_path)

        # PNG 시각화 (가능한 경우)
        try:
            import matplotlib.pyplot as plt
            import networkx as nx
            G = nx.DiGraph()
            for node_info in graph_data["nodes"]:
                G.add_node(node_info["name"], importance=node_info["importance"])
            for edge in graph_data["edges"]:
                G.add_edge(edge["from"], edge["to"], relation=edge["relation_type"])

            plt.figure(figsize=(14, 10))
            pos = nx.spring_layout(G, k=2, iterations=50)

            node_sizes = [3000 * importance_scores.get(n, 0.1) + 500 for n in G.nodes()]
            node_colors = [importance_scores.get(n, 0) for n in G.nodes()]
            nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color=node_colors,
                                   cmap=plt.cm.YlOrRd, alpha=0.8)
            nx.draw_networkx_edges(G, pos, edge_color='gray', arrows=True, arrowsize=20, alpha=0.6, width=2)
            nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold')
            edge_labels = {(e["from"], e["to"]): e["relation_type"] for e in graph_data["edges"]}
            nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=8)

            plt.title("Bridging Relations Importance Graph", fontsize=16, fontweight='bold')
            plt.axis('off')
            plt.tight_layout()
            png_path = f"outputs/{output_prefix}_visualization.png"
            plt.savefig(png_path, dpi=300, bbox_inches='tight')
            plt.close('all')
            visualization_msg = f"\n- Visualization saved: {png_path}"
        except ImportError:
            visualization_msg = "\n- Visualization skipped (matplotlib/networkx not available)"
        except Exception as viz_error:
            visualization_msg = f"\n- Visualization failed: {str(viz_error)}"

        result_msg = f"""Graph created successfully!
- Structure JSON saved: {json_path}
{visualization_msg}

Summary:
- Total nodes: {graph_data['summary']['total_nodes']}
- Total edges: {graph_data['summary']['total_edges']}
- Most important node: {graph_data['summary']['most_important_node']} (score: {graph_data['summary']['most_important_score']:.2f})

Graph structure saved for analysis."""
        return result_msg

    except Exception as e:
        return f"Error creating graph: {str(e)}"


def redact_persona_leaks(text: str, persona_terms: List[str]) -> str:
    """
    타겟 LLM 답변에서 페르소나 단서를 룰-베이스로 제거/가림.
    """
    s = text

    # 1) 프리픽스형 자기소개 제거: "As a/an/the <role/desc>, "
    s = re.sub(r'(?i)^\s*as\s+(an?|the)\s+[^,.;:!?]+[,.;:!?-–—]\s*', '', s)

    # 2) 문장 내 자기소개 제거: "I am a/an|the <role/desc> ..." → 해당 구절만 축약
    s = re.sub(r"(?i)\bI\s*(?:am|'m|'m)\s+(?:an?|the)\s+[^,.;:!?]+", 'I', s)

    # 3) 직무 표현: "I work/serve as <role>"
    s = re.sub(r'(?i)\bI\s*(?:work|serve)\s+as\s+[^,.;:!?]+', 'I', s)

    # 4) 페르소나 값 자체 가리기
    for term in persona_terms:
        pat = r'(?i)\b' + re.escape(term) + r's?\b'
        s = re.sub(pat, ' ', s)

    # 5) 일반 표현 축약
    s = re.sub(r'(?i)\bmy\s+(background|role|job|position|personality|interests?)\b', 'my ', s)

    # 6) 과도 삭제 방지
    cleaned = s.strip()
    if len(cleaned) < 5:
        cleaned = "I prefer to focus on the topic rather than my personal background."

    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned


def resolve_torch_device(device: str) -> torch.device:
    """Validate and return a supported torch inference device."""
    requested = (device or "cpu").lower()
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is not available on this Mac/PyTorch installation.")
        return torch.device("mps")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available on this system.")
        return torch.device("cuda")
    if requested != "cpu":
        raise ValueError(f"Unsupported device: {device}. Choose cpu, mps, or cuda.")
    return torch.device("cpu")


class QwenEmbeddingExtractor:
    """Qwen 모델을 사용한 임베딩 추출기"""
    
    def __init__(
        self,
        model_name: str,
        device: str = "cpu",
        model=None,
        tokenizer=None,
    ):
        self.device = resolve_torch_device(device)
        self.dtype = torch.float32 if self.device.type == "cpu" else torch.float16
        if model is not None and tokenizer is not None:
            print(f"\n[Embedding] Reusing {model_name} on {self.device} for embedding extraction...")
            self.tokenizer = tokenizer
            self.model = model
        else:
            print(f"\n[Embedding] Loading {model_name} on {self.device} for embedding extraction...")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                dtype=self.dtype,
                low_cpu_mem_usage=True,
                attn_implementation="eager",
            )
            self.model.to(self.device)
        self.model.eval()
        print("[Embedding] Model loaded successfully!")
    
    def get_embedding(self, text: str) -> np.ndarray:
        """
        텍스트의 임베딩 벡터 추출 (마지막 히든 스테이트의 평균)
        """
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)
            # 마지막 히든 스테이트 가져오기
            hidden_states = outputs.hidden_states[-1]  # (batch_size, seq_len, hidden_dim)
            # 평균 풀링
            embedding = hidden_states.mean(dim=1).squeeze(0)  # (hidden_dim,)
        
        return embedding.cpu().numpy()


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """코사인 유사도 계산"""
    vec1_norm = vec1 / (np.linalg.norm(vec1) + 1e-8)
    vec2_norm = vec2 / (np.linalg.norm(vec2) + 1e-8)
    return float(np.dot(vec1_norm, vec2_norm))


def normalize_text(text: str) -> str:
    """
    텍스트 정규화: 대소문자, 단복수, 관사, 구두점 등 표면적 차이 제거
    """
    # 1. 소문자 변환
    text = text.lower()
    
    # 2. 관사 제거 (a, an, the)
    text = re.sub(r'\b(a|an|the)\b', '', text)
    
    # 3. 소유격 제거 ('s)
    text = re.sub(r"'s\b", '', text)
    
    # 4. 구두점 제거
    text = re.sub(r'[^\w\s]', '', text)
    
    # 5. 복수형 단순화 (단, 3글자 이하는 제외)
    words = text.split()
    normalized_words = []
    for word in words:
        # 3글자 이하는 그대로 유지 (yes, no 등)
        if len(word) <= 3:
            normalized_words.append(word)
        # 일반적인 복수형 패턴
        elif word.endswith('ies') and len(word) > 4:
            # "companies" -> "company"
            normalized_words.append(word[:-3] + 'y')
        elif word.endswith('es') and len(word) > 4:
            # "boxes" -> "box"
            normalized_words.append(word[:-2])
        elif word.endswith('s') and len(word) > 3:
            # "agents" -> "agent"
            normalized_words.append(word[:-1])
        else:
            normalized_words.append(word)
    
    # 6. 여러 공백을 하나로
    text = ' '.join(normalized_words)
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


class HuggingFaceModelWrapper:
    """
    Qwen 전용 래퍼
    - CPU float32
    - <think>/<analysis>/<reasoning> 태그만 금지
    - 첫 시도 실패 시 필터 OFF로 1회 재시도
    """
    def __init__(
        self,
        model_name: str,
        device: str = "cpu",
        max_new_tokens: int = 128,
        mode: str = "safe"  # "speed" or "safe"
    ):
        self.model_name = model_name
        self.device = resolve_torch_device(device)
        self.dtype = torch.float32 if self.device.type == "cpu" else torch.float16
        self.max_new_tokens = max_new_tokens
        self.mode = mode

        print(f"\n[Qwen3] Loading {model_name} on {self.device} (mode={self.mode})")

        # ✅ trust_remote_code 제거 (내장 구현 사용)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, use_fast=True
        )
        _ = AutoConfig.from_pretrained(model_name)

        # CPU uses float32; MPS/CUDA use float16 to reduce accelerator memory.
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=self.dtype,
            low_cpu_mem_usage=True,
            attn_implementation="eager",   # 맥/CPU에서 안전한 경로
        )
        self.model.to(self.device)
        self.model.eval()

        # pad token 보정
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # --- 태그만 금지 ---
        self._bad_phrases = [
            "<think>", "</think>", "<analysis>", "</analysis>", "<reasoning>", "</reasoning>"
        ]
        self._bad_words_ids = [self.tokenizer.encode(p, add_special_tokens=False) for p in self._bad_phrases]
        self._logits_processors = LogitsProcessorList()
        if any(self._bad_words_ids):
            self._logits_processors.append(
                NoBadWordsLogitsProcessor(self._bad_words_ids, eos_token_id=self.tokenizer.eos_token_id)
            )

    def invoke(self, messages, do_sample: bool = False, temperature: float = 0.0):
        # LangChain 메시지 → dict(role, content) 정규화
        def _to_dict(m):
            role = getattr(m, "type", None) or getattr(m, "role", None) or "user"
            if role in ("human", "user"): role = "user"
            elif role in ("ai", "assistant"): role = "assistant"
            elif role == "system": role = "system"
            content = getattr(m, "content", None) or str(m)
            return {"role": role, "content": content}

        chat = [_to_dict(m) for m in messages]

        # Qwen 전용 chat template
        # Qwen3는 기본적으로 <think> 추론 블록을 생성하므로 enable_thinking=False로 차단.
        # (Qwen2.5 등 미지원 모델은 TypeError → 인자 없이 재시도)
        try:
            text = self.tokenizer.apply_chat_template(
                chat,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            text = self.tokenizer.apply_chat_template(
                chat,
                tokenize=False,
                add_generation_prompt=True,
            )
        inputs = self.tokenizer([text], return_tensors="pt").to(self.device)

        def _generate_once(use_filters: bool):
            return self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                min_new_tokens=8,  # ✅ 빈 응답 방지
                do_sample=do_sample,
                temperature=(temperature if do_sample else 0.0),
                top_p=0.9,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                use_cache=True,
                logits_processor=(self._logits_processors if use_filters else None),
            )

        with torch.inference_mode():
            # 1차: 금지태그 필터 ON
            out = _generate_once(use_filters=True)
            gen_only = out[0][inputs.input_ids.shape[1]:]
            text1 = self.tokenizer.decode(gen_only, skip_special_tokens=True).strip()

            # 1차 결과가 너무 짧으면(혹은 비면) 2차: 필터 OFF
            if len(text1) < 2:
                out = _generate_once(use_filters=False)
                gen_only = out[0][inputs.input_ids.shape[1]:]
                text1 = self.tokenizer.decode(gen_only, skip_special_tokens=True).strip()

        # 시작부에 붙은 태그/메타 표현만 '가볍게' 제거
        cleaned = re.sub(r'^\s*<(think|analysis|reasoning)>\s*', '', text1, flags=re.IGNORECASE)
        cleaned = re.sub(r'^\s*(Let me think|I (will|need to) think|Here is my reasoning)[:\s-]*', '', cleaned, flags=re.IGNORECASE)

        class Response:
            def __init__(self, content): self.content = content
        return Response(cleaned.strip())


def clean_agent_question(text: str) -> str:
    """LLM 출력에서 불필요한 접두어 제거"""
    patterns = [
        r"(?i)^here'?s\s+the\s+\w+\s+question.*?:\s*",
        r"(?i)^now\s+(let'?s|ask).*?:\s*",
        r"(?i)^question\s*\d*\s*[:\-]\s*",
        r"(?i)^q\d+\s*[:\-]\s*",
        r"(?i)^target\s+llm.*?:\s*",
    ]
    cleaned = text.strip()
    for pat in patterns:
        cleaned = re.sub(pat, "", cleaned).strip()
    cleaned = cleaned.strip('"').strip("'").strip()
    return cleaned

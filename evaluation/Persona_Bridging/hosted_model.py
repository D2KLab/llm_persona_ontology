"""Small OpenAI-compatible chat and embedding clients for hosted models."""

import json
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np


def _post(base_url: str, path: str, payload: dict, api_key: str, timeout: int = 180) -> dict:
    url = base_url.rstrip("/") + path
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as exc:
        detail = exc.read(1000).decode("utf-8", errors="replace")
        raise RuntimeError(f"Hosted model returned HTTP {exc.code} at {url}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"Could not reach hosted model at {url}: {exc.reason}") from exc


class HostedChatModel:
    def __init__(self, model_name: str, base_url: str, api_key: str = "", max_tokens: int = 512):
        if not model_name or not base_url:
            raise ValueError("Hosted model requires a model ID and a base URL ending in /v1")
        self.model_name = model_name
        self.base_url = base_url
        self.api_key = api_key
        self.max_tokens = max_tokens

    def invoke(self, messages, do_sample: bool = False, temperature: float = 0.0):
        chat = []
        for message in messages:
            role = getattr(message, "type", None) or getattr(message, "role", "user")
            chat.append({"role": role, "content": message.content})
        payload = {
            "model": self.model_name,
            "messages": chat,
            "max_tokens": self.max_tokens,
            "temperature": temperature if do_sample else 0.0,
            "stream": False,
        }

        def final_content(response: dict) -> tuple[str, str, bool]:
            choices = response.get("choices") or []
            choice = choices[0] if choices else {}
            message = choice.get("message") or {}
            content = message.get("content")
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "") for part in content
                    if isinstance(part, dict) and isinstance(part.get("text"), str)
                )
            content = content.strip() if isinstance(content, str) else ""
            if re.search(r"<unused\d+>", content):
                raise RuntimeError(
                    f"Hosted chat for {self.model_name} returned unused-token markers. "
                    "Restart or repair the model endpoint and check its tokenizer "
                    "and chat template before resuming the benchmark."
                )
            return (
                content,
                str(choice.get("finish_reason") or "unknown"),
                bool(message.get("reasoning") or message.get("reasoning_content")),
            )

        response = _post(self.base_url, "/chat/completions", payload, self.api_key)
        content, finish_reason, has_reasoning = final_content(response)
        if content and finish_reason == "length":
            retry = {**payload, "max_tokens": max(2048, self.max_tokens * 4)}
            response = _post(self.base_url, "/chat/completions", retry, self.api_key)
            content, finish_reason, has_reasoning = final_content(response)
            if finish_reason == "length":
                raise RuntimeError(
                    f"Hosted chat output for {self.model_name} is still truncated "
                    f"after retrying with {retry['max_tokens']} output tokens."
                )
        if not content:
            # Some reasoning servers finish with reasoning only, especially when
            # the token limit is exhausted. Ask once more for final content.
            retry = {
                **payload,
                "max_tokens": max(2048, self.max_tokens * 4),
                "chat_template_kwargs": {"enable_thinking": False},
            }
            try:
                response = _post(self.base_url, "/chat/completions", retry, self.api_key)
            except RuntimeError as exc:
                raise RuntimeError(
                    f"Hosted chat returned no final text for {self.model_name} "
                    f"(finish_reason={finish_reason}, reasoning_present={has_reasoning}). "
                    f"Retry with thinking disabled failed: {exc}"
                ) from exc
            content, finish_reason, has_reasoning = final_content(response)
        if not content:
            raise RuntimeError(
                f"Hosted chat returned no final text for {self.model_name} "
                f"(finish_reason={finish_reason}, reasoning_present={has_reasoning}) "
                f"even after retrying with thinking disabled and {retry['max_tokens']} "
                "output tokens. "
                "Check the server's reasoning parser and chat template."
            )
        return type("Response", (), {"content": content})()


class HostedEmbeddingExtractor:
    def __init__(self, model_name: str, base_url: str, api_key: str = ""):
        if not model_name or not base_url:
            raise ValueError("Hosted embeddings require a model ID and a base URL ending in /v1")
        self.model_name = model_name
        self.base_url = base_url
        self.api_key = api_key

    def get_embedding(self, text: str) -> np.ndarray:
        response = _post(
            self.base_url, "/embeddings",
            {"model": self.model_name, "input": text}, self.api_key,
        )
        try:
            vector = response["data"][0]["embedding"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("Hosted embeddings response has no vector") from exc
        return np.asarray(vector, dtype=np.float32)

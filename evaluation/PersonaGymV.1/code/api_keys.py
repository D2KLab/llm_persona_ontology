import os
from pathlib import Path
from typing import Optional

try:
    from dotenv import load_dotenv
except ImportError:  # optional dependency
    load_dotenv = None

# PersonaGym/.env and overrides supplied by the calling environment
_ROOT = Path(__file__).resolve().parent.parent
if load_dotenv is not None:
    load_dotenv(_ROOT / ".env")


def _normalize_base_url(url: Optional[str]) -> Optional[str]:
    if not url:
        return None
    url = url.rstrip("/")
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    return url


def _strip_litellm_prefix(model: Optional[str]) -> Optional[str]:
    if not model:
        return model
    if model.startswith("openai/"):
        return model[len("openai/") :]
    return model


# Legacy provider keys (unused when LiteLLM proxy is configured)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "Insert OpenAI key here")
CLAUDE_API_KEY = os.getenv("CLAUDE_API_KEY", "Insert Claude key here")
LLAMA_API_KEY = os.getenv("LLAMA_API_KEY", "Insert Llama key here")

# OpenAI-compatible generation endpoint
LITELLM_API_BASE = _normalize_base_url(os.getenv("LITELLM_API_BASE"))
_PROXY_KEY = os.getenv("LITELLM_API_KEY")
if not _PROXY_KEY and OPENAI_API_KEY and "Insert" not in OPENAI_API_KEY:
    _PROXY_KEY = OPENAI_API_KEY
# OpenAI's client requires a nonempty key even for unauthenticated local servers.
LITELLM_API_KEY = _PROXY_KEY or "not-needed"
LITELLM_MODEL = _strip_litellm_prefix(
    os.getenv("LITELLM_MODEL", "Qwen/Qwen3.6-27B")
)
# Evaluation can use an independent OpenAI-compatible server and credentials.
LITELLM_API_BASE_EVAL = _normalize_base_url(
    os.getenv("LITELLM_API_BASE_EVAL") or LITELLM_API_BASE
)
LITELLM_API_KEY_EVAL = os.getenv("LITELLM_API_KEY_EVAL") or LITELLM_API_KEY
LITELLM_MODEL_EVAL = _strip_litellm_prefix(
    os.getenv("LITELLM_MODEL_EVAL") or LITELLM_MODEL
)
LITELLM_MODEL_EVAL_2 = _strip_litellm_prefix(
    os.getenv("LITELLM_MODEL_EVAL_2") or LITELLM_MODEL_EVAL
)
# Qwen3 thinking/reasoning mode (vLLM chat_template_kwargs.enable_thinking)
_LITELLM_THINKING = os.getenv("LITELLM_ENABLE_THINKING", "false").strip().lower()
LITELLM_ENABLE_THINKING = _LITELLM_THINKING in ("1", "true", "yes", "on")
USE_LITELLM = bool(LITELLM_API_BASE and (os.getenv("LITELLM_API_BASE") or _PROXY_KEY))

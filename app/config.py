"""Environment-based configuration for the OpenAI-compatible Cloud AI Gateway."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field


def _bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _json_dict_env(name: str, default: dict[str, str]) -> dict[str, str]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return dict(default)
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return {str(k): str(v) for k, v in parsed.items()}
    except json.JSONDecodeError:
        pass
    return dict(default)


@dataclass
class Settings:
    host: str = field(default_factory=lambda: os.getenv("HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: int(os.getenv("PORT", "8080")))
    upstream_base_url: str = field(
        default_factory=lambda: os.getenv("UPSTREAM_BASE_URL", "http://ollama:11434/v1").rstrip("/")
    )
    upstream_api_key: str = field(default_factory=lambda: os.getenv("UPSTREAM_API_KEY", "").strip())
    gateway_api_key: str = field(default_factory=lambda: os.getenv("GATEWAY_API_KEY", "").strip())
    default_model: str = field(default_factory=lambda: os.getenv("DEFAULT_MODEL", "qwen2.5:7b-instruct"))
    model_aliases: dict[str, str] = field(
        default_factory=lambda: _json_dict_env(
            "MODEL_ALIASES",
            {
                "default": os.getenv("DEFAULT_MODEL", "qwen2.5:7b-instruct"),
                "fast": os.getenv("FAST_MODEL", "qwen2.5:3b-instruct"),
                "smart": os.getenv("SMART_MODEL", "qwen2.5:14b-instruct"),
            },
        )
    )
    system_prompt: str = field(
        default_factory=lambda: os.getenv(
            "SYSTEM_PROMPT",
            "당신은 클라우드 AI 서버 위에서 동작하는 친절하고 정확한 한국어 AI 어시스턴트입니다. 핵심을 명확하고 간결하게 답변하세요.",
        )
    )
    cors_origins: list[str] = field(
        default_factory=lambda: [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
    )
    max_requests_per_min: int = field(default_factory=lambda: int(os.getenv("MAX_REQUESTS_PER_MIN", "60")))
    request_timeout_sec: float = field(default_factory=lambda: float(os.getenv("REQUEST_TIMEOUT_SEC", "120")))
    free_only_models: bool = field(default_factory=lambda: _bool_env("FREE_ONLY_MODELS", False))
    mock_mode: bool = field(default_factory=lambda: _bool_env("MOCK_MODE", False))
    mock_chunk_delay_sec: float = field(default_factory=lambda: float(os.getenv("MOCK_CHUNK_DELAY_SEC", "0.025")))

    def resolve_model(self, requested: str | None) -> str:
        if not requested:
            return self.default_model
        return self.model_aliases.get(requested, requested)

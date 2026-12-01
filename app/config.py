"""
Central configuration for NOTEORIOUS.

Every value can be overridden with an environment variable so the same
code runs on a laptop (MPS/CPU), a lab machine (CUDA) or in CI (no models).
"""

import os
from dataclasses import dataclass, field


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    return float(value) if value else default


@dataclass
class Settings:
    # ---------------- LLM ----------------
    # "ollama" (local) or a cloud API with an OpenAI-compatible endpoint:
    # "groq", "gemini", "openai", "openrouter", or "custom" (set base URL).
    llm_provider: str = field(
        default_factory=lambda: os.getenv("NOTEORIOUS_LLM_PROVIDER", "ollama").lower()
    )
    llm_api_key: str = field(
        default_factory=lambda: os.getenv("NOTEORIOUS_LLM_API_KEY", "")
    )
    llm_base_url: str = field(
        default_factory=lambda: os.getenv("NOTEORIOUS_LLM_BASE_URL", "")
    )
    # Client-side cap on requests per minute (free tiers are ~30). 0 = none.
    llm_rpm: float = field(
        default_factory=lambda: _env_float("NOTEORIOUS_LLM_RPM", 0.0)
    )

    ollama_url: str = field(
        default_factory=lambda: os.getenv(
            "NOTEORIOUS_OLLAMA_URL", "http://localhost:11434"
        )
    )
    # Empty = the provider's default (see app/llm.py PROVIDERS).
    llm_model: str = field(
        default_factory=lambda: os.getenv("NOTEORIOUS_LLM_MODEL", "")
    )
    llm_timeout: float = field(
        default_factory=lambda: _env_float("NOTEORIOUS_LLM_TIMEOUT", 120.0)
    )
    use_llm: bool = field(
        default_factory=lambda: _env_bool("NOTEORIOUS_USE_LLM", True)
    )

    # Individual LLM stages (each falls back to rules if disabled/unavailable)
    llm_ocr_correction: bool = field(
        default_factory=lambda: _env_bool("NOTEORIOUS_LLM_CORRECTION", True)
    )
    llm_relation_extraction: bool = field(
        default_factory=lambda: _env_bool("NOTEORIOUS_LLM_EXTRACTION", True)
    )
    llm_fact_check: bool = field(
        default_factory=lambda: _env_bool("NOTEORIOUS_LLM_FACT_CHECK", True)
    )

    # A correction that changes more than this fraction of characters is
    # rejected as a probable hallucination and the raw OCR text is kept.
    max_correction_change: float = field(
        default_factory=lambda: _env_float("NOTEORIOUS_MAX_CORRECTION", 0.35)
    )

    # ---------------- Models ----------------
    embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "NOTEORIOUS_EMBEDDING_MODEL", "all-MiniLM-L6-v2"
        )
    )
    trocr_model: str = field(
        default_factory=lambda: os.getenv(
            "NOTEORIOUS_TROCR_MODEL", "microsoft/trocr-base-handwritten"
        )
    )

    # ---------------- Pipeline ----------------
    preprocess: bool = field(
        default_factory=lambda: _env_bool("NOTEORIOUS_PREPROCESS", False)
    )
    crop_padding_x: int = 80
    crop_padding_y: int = 40

    # ---------------- Storage ----------------
    db_path: str = field(
        default_factory=lambda: os.getenv(
            "NOTEORIOUS_DB", "data/noteorious.db"
        )
    )
    upload_dir: str = field(
        default_factory=lambda: os.getenv(
            "NOTEORIOUS_UPLOAD_DIR", "data/uploads"
        )
    )


settings = Settings()

"""
LLM clients.

* `OllamaLLM`  - local model through Ollama (no data leaves the machine).
* `OpenAICompatibleLLM` - any cloud API that speaks the OpenAI chat format:
  Groq, Google Gemini, OpenAI, OpenRouter, or a custom base URL.

Design rules:
  * Every caller must work when the LLM is unavailable. `get_llm()` returns
    `None` in that case and callers fall back to rule-based behaviour.
  * We ask for JSON wherever the output is consumed by code, and parse it
    defensively (models sometimes wrap JSON in prose or code fences).
  * Free cloud tiers are rate-limited, so requests are spaced out and
    429/5xx responses are retried with back-off before giving up.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from typing import Any, Optional, Protocol

import requests

from app.config import settings


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    """Anything with these methods can be used as the pipeline's LLM."""

    name: str
    model: str

    def generate(self, prompt: str, system: str = "", temperature: float = 0.2) -> str: ...

    def generate_json(self, prompt: str, system: str = "", temperature: float = 0.0) -> Any: ...


def parse_json_loose(text: str) -> Any:
    """Parse JSON from a model response that may contain extra text."""

    text = text.strip()

    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                continue

    raise LLMError(f"Model did not return valid JSON: {text[:200]!r}")


# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------

# name -> base URL, default model ("" = pick from the provider's model list),
#         env var holding the key, default requests/minute for free tiers
PROVIDERS: dict[str, dict] = {
    "ollama": {"label": "Ollama (local)", "base_url": "", "model": "llama3.1:8b",
               "key_env": "", "rpm": 0},
    "groq": {"label": "Groq (free tier)", "base_url": "https://api.groq.com/openai/v1",
             "model": "llama-3.3-70b-versatile", "key_env": "GROQ_API_KEY", "rpm": 25,
             "signup": "https://console.groq.com/keys"},
    "gemini": {"label": "Google Gemini (free tier)",
               "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
               "model": "", "key_env": "GEMINI_API_KEY", "rpm": 8,
               "signup": "https://aistudio.google.com/apikey"},
    "openrouter": {"label": "OpenRouter", "base_url": "https://openrouter.ai/api/v1",
                   "model": "meta-llama/llama-3.3-70b-instruct:free",
                   "key_env": "OPENROUTER_API_KEY", "rpm": 15,
                   "signup": "https://openrouter.ai/keys"},
    "openai": {"label": "OpenAI (paid API)", "base_url": "https://api.openai.com/v1",
               "model": "", "key_env": "OPENAI_API_KEY", "rpm": 0,
               "signup": "https://platform.openai.com/api-keys"},
    "custom": {"label": "Custom OpenAI-compatible", "base_url": "", "model": "",
               "key_env": "", "rpm": 0},
}

# Model-name fragments that are never chat models.
_NON_CHAT = ("embed", "tts", "whisper", "audio", "image", "guard", "moderation",
             "dall-e", "transcribe", "realtime", "live", "aqa", "imagen")


def pick_default_model(provider: str, models: list[str]) -> Optional[str]:
    chat = [m for m in models if not any(x in m.lower() for x in _NON_CHAT)]
    if not chat:
        return None
    preferences = {
        "gemini": ("flash",),
        "openai": ("mini",),
        "groq": ("llama-3.3-70b", "gpt-oss-120b", "llama-4-maverick", "llama-4-scout",
                 "70b", "gpt-oss", "llama"),
        "openrouter": (":free",),
    }.get(provider, ())
    for fragment in preferences:
        for m in chat:
            if fragment in m.lower() and "lite" not in m.lower():
                return m
    return chat[0]


class _RateLimiter:
    def __init__(self, rpm: float):
        self.interval = 60.0 / rpm if rpm and rpm > 0 else 0.0
        self.next_time = 0.0
        self.lock = threading.Lock()

    def wait(self):
        if not self.interval:
            return
        with self.lock:
            now = time.monotonic()
            if now < self.next_time:
                time.sleep(self.next_time - now)
                now = self.next_time
            self.next_time = now + self.interval


# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------

class OllamaLLM:

    provider = "ollama"

    def __init__(self, model: Optional[str] = None, base_url: Optional[str] = None,
                 timeout: Optional[float] = None):
        self.model = model or settings.llm_model or PROVIDERS["ollama"]["model"]
        self.base_url = (base_url or settings.ollama_url).rstrip("/")
        self.timeout = timeout or settings.llm_timeout
        self.name = f"ollama:{self.model}"

    def list_models(self) -> list[str]:
        response = requests.get(f"{self.base_url}/api/tags", timeout=3)
        response.raise_for_status()
        return [m["name"] for m in response.json().get("models", [])]

    def is_available(self) -> bool:
        try:
            models = self.list_models()
        except (requests.RequestException, ValueError, KeyError):
            return False
        wanted = self.model if ":" in self.model else f"{self.model}:latest"
        return wanted in models or self.model in models

    def _chat(self, prompt, system, temperature, json_mode) -> str:
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        payload: dict[str, Any] = {
            "model": self.model, "messages": messages, "stream": False,
            "options": {"temperature": temperature},
        }
        if json_mode:
            payload["format"] = "json"
        try:
            response = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
            response.raise_for_status()
            return response.json()["message"]["content"]
        except (requests.RequestException, KeyError, ValueError) as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc

    def generate(self, prompt: str, system: str = "", temperature: float = 0.2) -> str:
        return self._chat(prompt, system, temperature, json_mode=False).strip()

    def generate_json(self, prompt: str, system: str = "", temperature: float = 0.0) -> Any:
        return parse_json_loose(self._chat(prompt, system, temperature, json_mode=True))


# ---------------------------------------------------------------------------
# OpenAI-compatible cloud APIs
# ---------------------------------------------------------------------------

class OpenAICompatibleLLM:

    MAX_RETRIES = 4
    MAX_WAIT = 30.0  # longest single back-off, seconds

    def __init__(
        self,
        provider: str = "groq",
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        rpm: Optional[float] = None,
        timeout: Optional[float] = None,
    ):
        if provider not in PROVIDERS or provider == "ollama":
            raise ValueError(f"Unknown cloud provider {provider!r}")
        preset = PROVIDERS[provider]
        self.provider = provider
        self.base_url = (base_url or settings.llm_base_url or preset["base_url"]).rstrip("/")
        if not self.base_url:
            raise ValueError("Set NOTEORIOUS_LLM_BASE_URL for a custom provider.")
        self.api_key = (api_key or settings.llm_api_key
                        or (os.getenv(preset["key_env"], "") if preset["key_env"] else ""))
        # A model the user chose explicitly must exist; the preset default is
        # only a preference and is replaced if the provider has retired it.
        self.model_explicit = bool(model or settings.llm_model)
        self.model = model or settings.llm_model or preset["model"]
        self.timeout = timeout or min(settings.llm_timeout, 60.0)
        self.limiter = _RateLimiter(rpm if rpm is not None else (settings.llm_rpm or preset["rpm"]))
        self._json_mode_supported = True
        self.name = f"{provider}:{self.model or '?'}"

    # ---------------- HTTP ----------------

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def _post(self, path: str, payload: dict) -> dict:
        last_error = "unknown error"
        for attempt in range(self.MAX_RETRIES):
            self.limiter.wait()
            try:
                response = requests.post(f"{self.base_url}{path}", json=payload,
                                         headers=self._headers(), timeout=self.timeout)
            except requests.RequestException as exc:
                last_error = str(exc)
                time.sleep(min(self.MAX_WAIT, 2 ** attempt))
                continue

            if response.status_code == 429 or response.status_code >= 500:
                last_error = f"HTTP {response.status_code}: {response.text[:200]}"
                retry_after = response.headers.get("retry-after")
                try:
                    wait = float(retry_after) if retry_after else 2 ** (attempt + 1)
                except ValueError:
                    wait = 2 ** (attempt + 1)
                time.sleep(min(self.MAX_WAIT, wait))
                continue

            if response.status_code >= 400:
                raise LLMError(f"HTTP {response.status_code}: {response.text[:300]}")

            try:
                return response.json()
            except ValueError as exc:
                raise LLMError(f"Invalid JSON from API: {exc}") from exc

        raise LLMError(f"{self.provider} request failed after retries: {last_error}")

    # ---------------- Health ----------------

    def list_models(self) -> list[str]:
        if not self.api_key:
            raise LLMError("No API key")
        response = requests.get(f"{self.base_url}/models", headers=self._headers(), timeout=10)
        if response.status_code in (401, 403):
            raise LLMError("API key rejected")
        response.raise_for_status()
        ids = [m.get("id", "") for m in response.json().get("data", [])]
        return sorted(i.removeprefix("models/") for i in ids if i)

    def is_available(self) -> bool:
        if not self.api_key:
            return False
        try:
            models = self.list_models()
        except (requests.RequestException, LLMError, ValueError):
            return False
        if models and self.model not in models:
            if self.model_explicit:
                return False
            self.model = ""
        if not self.model:
            self.model = pick_default_model(self.provider, models) or ""
            self.name = f"{self.provider}:{self.model}"
        return bool(self.model)

    # ---------------- Generation ----------------

    def _chat(self, prompt: str, system: str, temperature: float, json_mode: bool) -> str:
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        payload: dict[str, Any] = {"model": self.model, "messages": messages,
                                   "temperature": temperature}
        if json_mode and self._json_mode_supported:
            payload["response_format"] = {"type": "json_object"}

        try:
            data = self._post("/chat/completions", payload)
        except LLMError as exc:
            # Some endpoints reject response_format; retry once without it.
            if "response_format" in payload and "HTTP 400" in str(exc):
                self._json_mode_supported = False
                payload.pop("response_format")
                data = self._post("/chat/completions", payload)
            else:
                raise

        try:
            return data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected API response: {str(data)[:200]}") from exc

    def generate(self, prompt: str, system: str = "", temperature: float = 0.2) -> str:
        return self._chat(prompt, system, temperature, json_mode=False).strip()

    def generate_json(self, prompt: str, system: str = "", temperature: float = 0.0) -> Any:
        return parse_json_loose(self._chat(prompt, system, temperature, json_mode=True))


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def make_client(provider: Optional[str] = None, model: Optional[str] = None,
                api_key: Optional[str] = None):
    provider = (provider or settings.llm_provider or "ollama").lower()
    if provider == "ollama":
        return OllamaLLM(model=model)
    return OpenAICompatibleLLM(provider=provider, model=model, api_key=api_key)


_cached: dict[tuple, Any] = {}


def get_llm(model: Optional[str] = None, refresh: bool = False,
            provider: Optional[str] = None, api_key: Optional[str] = None):
    """
    Return a ready LLM client, or None if LLM use is disabled or the
    server/model/key is not usable.
    """
    if not settings.use_llm:
        return None

    provider = (provider or settings.llm_provider or "ollama").lower()
    cache_key = (provider, model or settings.llm_model, hash(api_key or settings.llm_api_key))

    if refresh or cache_key not in _cached:
        try:
            client = make_client(provider, model, api_key)
        except ValueError:
            client = None
        _cached[cache_key] = client if client and client.is_available() else None

    return _cached[cache_key]

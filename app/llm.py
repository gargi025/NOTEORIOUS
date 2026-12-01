"""
Thin client for a local Ollama server.

Design rules:
  * Every caller must work when the LLM is unavailable. `get_llm()` returns
    `None` in that case and callers fall back to rule-based behaviour.
  * We ask for JSON wherever the output is consumed by code, and parse it
    defensively (models sometimes wrap JSON in prose or code fences).
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional, Protocol

import requests

from app.config import settings


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    """Anything with these two methods can be used as the pipeline's LLM."""

    name: str

    def generate(
        self, prompt: str, system: str = "", temperature: float = 0.2
    ) -> str: ...

    def generate_json(
        self, prompt: str, system: str = "", temperature: float = 0.0
    ) -> Any: ...


def parse_json_loose(text: str) -> Any:
    """Parse JSON from a model response that may contain extra text."""

    text = text.strip()

    # Strip ```json fences
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Fall back to the first balanced-looking object or array.
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                continue

    raise LLMError(f"Model did not return valid JSON: {text[:200]!r}")


class OllamaLLM:

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: Optional[float] = None,
    ):
        self.model = model or settings.llm_model
        self.base_url = (base_url or settings.ollama_url).rstrip("/")
        self.timeout = timeout or settings.llm_timeout
        self.name = f"ollama:{self.model}"

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    def list_models(self) -> list[str]:
        response = requests.get(f"{self.base_url}/api/tags", timeout=3)
        response.raise_for_status()
        return [m["name"] for m in response.json().get("models", [])]

    def is_available(self) -> bool:
        try:
            models = self.list_models()
        except (requests.RequestException, ValueError, KeyError):
            return False
        # Ollama lists "llama3.1:8b"; users often configure "llama3.1".
        wanted = self.model if ":" in self.model else f"{self.model}:latest"
        return wanted in models or self.model in models

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def _chat(
        self,
        prompt: str,
        system: str,
        temperature: float,
        json_mode: bool,
    ) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }
        if json_mode:
            payload["format"] = "json"

        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout,
            )
            response.raise_for_status()
            return response.json()["message"]["content"]
        except (requests.RequestException, KeyError, ValueError) as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc

    def generate(
        self, prompt: str, system: str = "", temperature: float = 0.2
    ) -> str:
        return self._chat(prompt, system, temperature, json_mode=False).strip()

    def generate_json(
        self, prompt: str, system: str = "", temperature: float = 0.0
    ) -> Any:
        raw = self._chat(prompt, system, temperature, json_mode=True)
        return parse_json_loose(raw)


_cached: dict[str, Optional[OllamaLLM]] = {}


def get_llm(model: Optional[str] = None, refresh: bool = False):
    """
    Return a ready OllamaLLM, or None if LLM use is disabled or the
    server/model is not reachable.
    """

    if not settings.use_llm:
        return None

    key = model or settings.llm_model

    if refresh or key not in _cached:
        client = OllamaLLM(model=key)
        _cached[key] = client if client.is_available() else None

    return _cached[key]

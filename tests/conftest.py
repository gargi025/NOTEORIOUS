"""
Lightweight stand-ins for the heavy models so the suite runs anywhere
(no PaddleOCR, TrOCR, sentence-transformers or Ollama needed).
"""

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.llm import LLMError  # noqa: E402


class FakeDetector:
    """Returns one box per expected line, stacked vertically."""

    def __init__(self, n_lines):
        self.n_lines = n_lines

    def detect(self, image_path):
        return [(10, 10 + 60 * i, 400, 50 + 60 * i) for i in range(self.n_lines)]


class FakeRecognizer:
    """Returns pre-set (text, confidence) pairs in order."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0

    def recognize(self, image):
        text, conf = self.outputs[self.calls]
        self.calls += 1
        return {"text": text, "confidence": conf, "token_confidences": [conf]}


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder (normalised)."""

    dim = 64

    def embed(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                h = int(hashlib.md5(word.encode()).hexdigest(), 16)
                out[row, h % self.dim] += 1.0
            norm = np.linalg.norm(out[row])
            if norm:
                out[row] /= norm
        return out


class FakeLLM:
    """
    Scripted LLM. `handler(prompt, system)` returns either a python object
    (for generate_json) or a string. Records every prompt it receives.
    """

    name = "fake"

    def __init__(self, handler=None, fail=False):
        self.handler = handler or (lambda prompt, system: {})
        self.fail = fail
        self.prompts = []

    def generate(self, prompt, system="", temperature=0.2):
        self.prompts.append(prompt)
        if self.fail:
            raise LLMError("offline")
        result = self.handler(prompt, system)
        return result if isinstance(result, str) else json.dumps(result)

    def generate_json(self, prompt, system="", temperature=0.0):
        self.prompts.append(prompt)
        if self.fail:
            raise LLMError("offline")
        return self.handler(prompt, system)


SOLAR_LINES = [
    "The Sun is a star.",
    "Earth is the third planet from the Sun.",
    "Earth revolves around the Sun.",
    "Earth has the Moon.",
    "Mars is the fourth planet from the Sun.",
]


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def solar_lines():
    return list(SOLAR_LINES)

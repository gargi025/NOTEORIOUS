"""Tests for the OpenAI-compatible cloud client (Groq, Gemini, ...)."""

import pytest
import requests

from app import llm as llm_module
from app.llm import LLMError, OpenAICompatibleLLM, get_llm, pick_default_model


class _Resp:
    def __init__(self, status=200, payload=None, headers=None, text=""):
        self.status_code = status
        self._payload = payload or {}
        self.headers = headers or {}
        self.text = text

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


def _ok(content):
    return _Resp(200, {"choices": [{"message": {"content": content}}]})


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    slept = []
    monkeypatch.setattr(llm_module.time, "sleep", lambda s: slept.append(s))
    return slept


def _client(**kw):
    return OpenAICompatibleLLM(provider="groq", api_key="k", rpm=0, **kw)


def test_groq_preset_and_json_mode(monkeypatch):
    sent = {}

    def post(url, json, headers, timeout):
        sent.update(url=url, body=json, headers=headers)
        return _ok('{"verdict": "SUPPORTED"}')

    monkeypatch.setattr(llm_module.requests, "post", post)
    c = _client()
    assert c.generate_json("Return JSON", system="s") == {"verdict": "SUPPORTED"}
    assert sent["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert sent["body"]["model"] == "llama-3.3-70b-versatile"
    assert sent["body"]["response_format"] == {"type": "json_object"}
    assert sent["headers"]["Authorization"] == "Bearer k"


def test_retries_on_429_using_retry_after(monkeypatch, no_sleep):
    responses = iter([_Resp(429, headers={"retry-after": "3"}), _Resp(503), _ok("hi")])
    monkeypatch.setattr(llm_module.requests, "post", lambda *a, **k: next(responses))
    assert _client().generate("x") == "hi"
    assert no_sleep[:2] == [3.0, 4]


def test_gives_up_after_retries(monkeypatch):
    monkeypatch.setattr(llm_module.requests, "post", lambda *a, **k: _Resp(429))
    with pytest.raises(LLMError):
        _client().generate("x")


def test_client_errors_are_not_retried(monkeypatch):
    calls = []
    monkeypatch.setattr(llm_module.requests, "post",
                        lambda *a, **k: calls.append(1) or _Resp(401, text="bad key"))
    with pytest.raises(LLMError):
        _client().generate("x")
    assert len(calls) == 1


def test_json_mode_rejected_falls_back(monkeypatch):
    bodies = []

    def post(url, json, headers, timeout):
        bodies.append(dict(json))
        if "response_format" in json:
            return _Resp(400, text="response_format not supported")
        return _ok('Sure: {"a": 1}')

    monkeypatch.setattr(llm_module.requests, "post", post)
    c = _client()
    assert c.generate_json("Return JSON") == {"a": 1}
    assert c.generate_json("Return JSON") == {"a": 1}
    assert len(bodies) == 3            # second call skips response_format


def test_availability_needs_key_and_picks_model(monkeypatch):
    assert not OpenAICompatibleLLM(provider="gemini", api_key="", rpm=0).is_available()

    monkeypatch.setattr(llm_module.requests, "get", lambda *a, **k: _Resp(200, {"data": [
        {"id": "models/text-embedding-004"}, {"id": "models/gemini-x-flash-lite"},
        {"id": "models/gemini-x-flash"}, {"id": "models/gemini-x-pro"}]}))
    c = OpenAICompatibleLLM(provider="gemini", api_key="k", rpm=0)
    assert c.is_available() and c.model == "gemini-x-flash"


def test_rejected_key_is_unavailable(monkeypatch):
    monkeypatch.setattr(llm_module.requests, "get", lambda *a, **k: _Resp(401))
    assert not _client().is_available()


def test_pick_default_model_skips_non_chat():
    assert pick_default_model("openai", ["text-embedding-3", "tts-1", "gpt-x-mini", "gpt-x"]) == "gpt-x-mini"
    assert pick_default_model("groq", ["whisper-large", "llama-guard", "llama-3"]) == "llama-3"
    assert pick_default_model("groq", ["whisper"]) is None


def test_key_from_provider_env(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "from-env")
    monkeypatch.setattr(llm_module.settings, "llm_api_key", "")
    assert OpenAICompatibleLLM(provider="groq", rpm=0).api_key == "from-env"


def test_get_llm_cloud_provider(monkeypatch):
    llm_module._cached.clear()
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(llm_module.settings, "llm_api_key", "")
    monkeypatch.setattr(llm_module.requests, "get",
                        lambda *a, **k: _Resp(200, {"data": [{"id": "llama-3.3-70b-versatile"}]}))
    client = get_llm(provider="groq", api_key="k")
    assert client is not None and client.name == "groq:llama-3.3-70b-versatile"
    assert get_llm(provider="groq", api_key="", refresh=True) is None   # no key -> rules
    assert get_llm(provider="nonsense") is None


def test_rate_limiter_spaces_requests(monkeypatch, no_sleep):
    clock = [100.0]
    monkeypatch.setattr(llm_module.time, "monotonic", lambda: clock[0])
    lim = llm_module._RateLimiter(rpm=30)        # one request every 2 s
    lim.wait()
    lim.wait()
    assert no_sleep == [pytest.approx(2.0)]


def test_retired_preset_model_is_replaced(monkeypatch):
    monkeypatch.setattr(llm_module.settings, "llm_model", "")
    monkeypatch.setattr(llm_module.requests, "get", lambda *a, **k: _Resp(200, {"data": [
        {"id": "whisper-large-v3"}, {"id": "openai/gpt-oss-120b"}, {"id": "llama-3.1-8b-instant"}]}))
    c = OpenAICompatibleLLM(provider="groq", api_key="k", rpm=0)
    assert c.is_available() and c.model == "openai/gpt-oss-120b"


def test_explicit_missing_model_is_unavailable(monkeypatch):
    monkeypatch.setattr(llm_module.requests, "get",
                        lambda *a, **k: _Resp(200, {"data": [{"id": "llama-3.1-8b-instant"}]}))
    c = OpenAICompatibleLLM(provider="groq", api_key="k", model="does-not-exist", rpm=0)
    assert not c.is_available()

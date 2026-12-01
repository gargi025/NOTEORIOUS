"""Tests for the LLM-backed stages and the full pipeline (with fakes)."""

import pytest
import requests
from PIL import Image

from app import llm as llm_module
from app.correction import OCRCorrector
from app.domain_consistency import LLMFactChecker
from app.extraction import LLMExtractor
from app.llm import LLMError, OllamaLLM, parse_json_loose
from app.pipeline import HandwritingPipeline
from tests.conftest import FakeDetector, FakeEmbedder, FakeLLM, FakeRecognizer

# ---------------------------------------------------------------- JSON parsing


@pytest.mark.parametrize(
    "raw",
    [
        '{"a": 1}',
        '```json\n{"a": 1}\n```',
        'Sure! Here you go: {"a": 1} hope that helps',
    ],
)
def test_parse_json_loose(raw):
    assert parse_json_loose(raw) == {"a": 1}


def test_parse_json_loose_rejects_garbage():
    with pytest.raises(LLMError):
        parse_json_loose("no json here")


# ---------------------------------------------------------------- Ollama client


class _Resp:
    def __init__(self, payload, status=200):
        self.payload, self.status_code = payload, status

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


def test_ollama_generate_json(monkeypatch):
    captured = {}

    def fake_post(url, json, timeout):
        captured.update(url=url, body=json)
        return _Resp({"message": {"content": '{"ok": true}'}})

    monkeypatch.setattr(llm_module.requests, "post", fake_post)
    client = OllamaLLM(model="m", base_url="http://x")
    assert client.generate_json("hi", system="sys") == {"ok": True}
    assert captured["url"] == "http://x/api/chat"
    assert captured["body"]["format"] == "json"
    assert captured["body"]["messages"][0] == {"role": "system", "content": "sys"}


def test_ollama_unavailable(monkeypatch):
    def boom(*a, **k):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(llm_module.requests, "get", boom)
    monkeypatch.setattr(llm_module.requests, "post", boom)
    client = OllamaLLM(model="m", base_url="http://x")
    assert not client.is_available()
    with pytest.raises(LLMError):
        client.generate("hi")


def test_ollama_model_tag_matching(monkeypatch):
    monkeypatch.setattr(
        llm_module.requests, "get",
        lambda *a, **k: _Resp({"models": [{"name": "llama3.1:latest"}]}),
    )
    assert OllamaLLM(model="llama3.1", base_url="http://x").is_available()
    assert not OllamaLLM(model="qwen2.5:7b", base_url="http://x").is_available()


# ---------------------------------------------------------------- extractor


def test_llm_extractor_grounding_and_fallback():
    llm = FakeLLM(lambda p, s: {"triples": [
        {"subject": "Chlorophyll", "relation": "absorbs", "object": "light"},
        {"subject": "Plants", "relation": "need", "object": "unicorns"},  # not in text
    ]})
    triples = LLMExtractor(llm).extract("Chlorophyll absorbs light.")
    assert [(t.subject, t.relation, t.object, t.source) for t in triples] == [
        ("Chlorophyll", "absorbs", "light", "llm")
    ]

    offline = LLMExtractor(FakeLLM(fail=True)).extract("Earth has the Moon.")
    assert offline[0].source == "rule"


# ---------------------------------------------------------------- correction


def test_ocr_correction_applies_small_fixes_and_rejects_rewrites():
    llm = FakeLLM(lambda p, s: {"lines": [
        "Mars is the fourth planet from the Sun.",         # small fix
        "Completely different invented sentence here.",   # rewrite
    ]})
    out = OCRCorrector(llm, max_change=0.35).correct([
        "Mars is the fourth planet from the seen.",
        "Earth has the Moon.",
    ])
    assert out[0]["corrected"] and out[0]["text"].endswith("Sun.")
    assert out[0]["raw"].endswith("seen.")
    assert out[1]["rejected"] and out[1]["text"] == "Earth has the Moon."


def test_ocr_correction_ignores_misaligned_output():
    llm = FakeLLM(lambda p, s: {"lines": ["only one"]})
    out = OCRCorrector(llm).correct(["a.", "b."])
    assert not any(o["corrected"] for o in out)


# ---------------------------------------------------------------- fact checker


def test_llm_fact_checker_verdicts():
    llm = FakeLLM(lambda p, s: {
        "verdict": "contradicted",
        "explanation": "Water boils at 100 C at sea level.",
        "correction": "Water boils at 100 degrees Celsius.",
    })
    r = LLMFactChecker(llm).check("Water boils at 50 degrees.", [])
    assert r["verdict"] == "CONTRADICTED" and r["score"] == 0.0
    assert r["conflicts"][0]["correction"].startswith("Water boils")


def test_llm_fact_checker_bad_verdict_is_unverifiable():
    r = LLMFactChecker(FakeLLM(lambda p, s: {"verdict": "maybe"})).check("x", [])
    assert r["verdict"] == "UNVERIFIABLE"


def test_llm_fact_checker_falls_back_to_rules():
    r = LLMFactChecker(FakeLLM(fail=True)).check("x", [])
    assert r["checker"] == "rules"


# ---------------------------------------------------------------- pipeline


def _pipeline(outputs, llm=None, **kw):
    return HandwritingPipeline(
        detector=FakeDetector(len(outputs)),
        recognizer=FakeRecognizer(outputs),
        embedder=FakeEmbedder(),
        llm=llm,
        preprocess=False,
        **kw,
    )


def _page():
    return Image.new("RGB", (800, 600), "white")


def test_pipeline_rules_only_end_to_end():
    outputs = [
        ("The Sun is a star.", 0.95),
        ("Earth is the third", 0.90),
        ("planet from the Sun.", 0.40),
        ("Earth revolves around the Moon.", 0.85),
    ]
    out = _pipeline(outputs).process(_page())

    texts = [l["text"] for l in out["lines"]]
    assert texts == [
        "The Sun is a star.",
        "Earth is the third planet from the Sun.",
        "Earth revolves around the Moon.",
    ]
    # Confidence alignment: sentence 3 uses line 4 (0.85), not line 3 (0.40).
    assert out["lines"][2]["confidence"] == pytest.approx(0.85)
    assert out["lines"][1]["source_lines"] == [1, 2]

    wrong = out["lines"][2]
    assert wrong["domain_verdict"] == "CONTRADICTED"
    assert wrong["action"] != "ACCEPT"
    assert out["graph"].number_of_nodes() >= 4
    assert out["llm"] is None


def test_pipeline_with_llm_uses_all_llm_stages():
    def handler(prompt, system):
        if "OCR mistakes" in prompt:
            return {"lines": ["Plants make food.", "Earth orbits the Sun."]}
        if "triple" in prompt:
            if "Plants" in prompt:
                return {"triples": [{"subject": "Plants", "relation": "make", "object": "food"}]}
            return {"triples": [{"subject": "Earth", "relation": "orbits", "object": "Sun"}]}
        if "textbook knowledge" in prompt:
            return {"verdict": "SUPPORTED", "explanation": "ok", "correction": ""}
        return {}

    llm = FakeLLM(handler)
    out = _pipeline(
        [("Plants rnake food.", 0.6), ("Earth orbits the Sun.", 0.95)], llm=llm
    ).process(_page())

    first = out["lines"][0]
    assert first["text"] == "Plants make food."
    assert first["raw_text"] == "Plants rnake food."
    assert first["corrected"]
    assert first["triples"][0]["source"] == "llm"
    assert all(l["domain_verdict"] == "SUPPORTED" for l in out["lines"])
    assert out["extractor"].startswith("llm")


def test_pipeline_survives_llm_going_offline():
    out = _pipeline(
        [("Earth has the Moon.", 0.9)], llm=FakeLLM(fail=True)
    ).process(_page())
    line = out["lines"][0]
    assert line["text"] == "Earth has the Moon."
    assert line["domain_checker"] == "rules"


def test_analyse_text_without_image():
    p = _pipeline([])
    out = p.analyse_text("The Sun is a star.\nEarth has the Moon.")
    assert len(out["lines"]) == 2
    assert out["lines"][0]["confidence"] == 1.0


def test_empty_page():
    out = _pipeline([]).process(_page())
    assert out["lines"] == [] and out["graph"].number_of_nodes() == 0


def test_process_pages_keeps_page_index_and_provenance():
    p = _pipeline([("Sun is a star", 0.9), ("Earth has the Moon.", 0.8)])
    p.detector = FakeDetector(1)  # one line per page
    out = p.process_pages([_page(), _page()])
    assert [l["page"] for l in out["physical_lines"]] == [0, 1]
    assert [l["index"] for l in out["physical_lines"]] == [0, 1]
    assert [s["source_lines"] for s in out["lines"]] == [[0], [1]]
    assert len(out["pages"]) == 2


def test_load_pages_png_and_pdf(tmp_path):
    from app.documents import load_pages

    img = Image.new("RGB", (300, 200), "white")
    png = tmp_path / "a.png"
    img.save(png)
    assert len(load_pages(str(png))) == 1

    pdf = tmp_path / "a.pdf"
    img.save(pdf, save_all=True, append_images=[img])
    pages = load_pages(pdf.read_bytes())
    assert len(pages) == 2 and pages[0].mode == "RGB"


def test_crop_region_scales_and_avoids_neighbours():
    from app.pipeline import crop_region

    boxes = [(100, 100, 900, 150), (100, 160, 900, 210), (100, 220, 900, 270)]
    x1, top, x2, bottom = crop_region(boxes[1], boxes, (1200, 800), pad_y_ratio=0.12, pad_x_ratio=0.5)
    # 50 px line: 6 px vertical padding, 25 px horizontal; never into neighbours
    assert (top, bottom) == (154, 216)
    assert (x1, x2) == (75, 925)
    # Old fixed 40 px padding would have reached y=120..250, i.e. both neighbours.


def test_crop_region_clamped_by_overlapping_neighbour():
    from app.pipeline import crop_region

    boxes = [(100, 100, 900, 165), (100, 160, 900, 220)]   # descenders overlap
    _, top, _, bottom = crop_region(boxes[1], boxes, (1200, 800))
    assert top == 160          # cannot pad upward into the line above
    _, top0, _, bottom0 = crop_region(boxes[0], boxes, (1200, 800))
    assert bottom0 == 165


def test_ocr_artefacts_cleaned():
    from app.text_merger import merge_logical_lines, normalize_ocr_text

    assert normalize_ocr_text('" Jupiter has many moons....') == "Jupiter has many moons."
    assert merge_logical_lines(['Mars is the fourth planet from the', 'Sun', '.']) == \
        ["Mars is the fourth planet from the Sun."]
    assert merge_logical_lines(['Earth is round', '.', '"']) == ["Earth is round."]

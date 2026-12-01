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
    conf = [{"text": w, "confidence": 0.9} for w in "Mars is the fourth planet from the".split()]
    conf.append({"text": "seen.", "confidence": 0.3})     # TrOCR unsure of "seen"
    out = OCRCorrector(llm, max_change=0.35, words=frozenset()).correct([
        "Mars is the fourth planet from the seen.",
        "Earth has the Moon.",
    ], word_confidences=[conf, []])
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
        if "read by OCR" in prompt:
            return {"lines": ["Plants make food.", "Earth orbits the Sun."]}
        if "Sentences:" in prompt:
            return {"results": [
                {"id": 1, "triples": [{"subject": "Plants", "relation": "make", "object": "food"}]},
                {"id": 2, "triples": [{"subject": "Earth", "relation": "orbits", "object": "Sun"}]},
            ]}
        if "Statements from one page" in prompt:
            return {"results": [{"id": i, "verdict": "SUPPORTED", "explanation": "ok"} for i in (1, 2)]}
        return {}

    llm = FakeLLM(handler)
    p = _pipeline([("Plants rnake food.", 0.6), ("Earth orbits the Sun.", 0.95)], llm=llm)
    # "rnake" is not a word and TrOCR was unsure of it -> correction allowed
    p.recognizer.outputs[0] = ("Plants rnake food.", 0.6)
    out = p.process(_page())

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



# ---------------------------------------------------------------- correction guard

WORDS = frozenset("earth revolves around the moon sun even is third planet from a star "
                  "shape plants make food water waken photosynthesis cell mitochondria are".split())


def _guard(raw, proposed, confs):
    from app.correction import guarded_merge
    return guarded_merge(raw, proposed, confs, WORDS)


def test_guard_keeps_students_factual_mistake():
    text, blocked = _guard("Earth revolves around the moon.", "Earth revolves around the Sun.",
                           [0.9, 0.9, 0.95, 0.9, 0.92])
    assert text == "Earth revolves around the moon."
    assert blocked[0]["from"] == "moon." and blocked[0]["to"] == "Sun."


def test_guard_allows_low_confidence_and_nonword_fixes():
    assert _guard("Even is the third planet from the sun.", "Earth is the third planet from the sun.",
                  [0.35] + [0.9] * 7)[0].startswith("Earth")
    text, blocked = _guard("Mitrochondria is the powerhouse of the cell.",
                           "Mitochondria are the powerhouse of the cell.", [0.9] * 7)
    assert text == "Mitochondria is the powerhouse of the cell."      # grammar edit blocked
    assert blocked == [{"from": "is", "to": "are", "reason": "confidently read word", "confidence": 0.9}]


def test_guard_allows_spelling_sized_fix_without_confidence():
    assert _guard("Plants make food using sunlight and waken.",
                  "Plants make food using sunlight and water.", [None] * 7)[0].endswith("water.")


def test_guard_blocks_added_words_and_keeps_heading_punctuation():
    text, blocked = _guard("Earth revolves around the moon.", "Earth revolves around the bright moon.",
                           [0.9] * 5)
    assert text == "Earth revolves around the moon." and blocked[0]["reason"] == "added words"
    assert _guard("Photosynthesis", "Photosynthesis.", [0.9])[0] == "Photosynthesis"
    assert _guard("cell:", "Cell.", [0.9])[0] == "Cell:"


def test_word_confidences_from_bpe_tokens():
    from app.ocr import word_confidences

    class Tok:
        all_special_ids = [0, 2]
        vocab = {5: "ĠEarth", 6: "Ġrev", 7: "olves", 8: "Ġmoon", 9: "."}

        def convert_ids_to_tokens(self, i):
            return self.vocab[i]

        def convert_tokens_to_string(self, toks):
            return "".join(toks).replace("Ġ", " ")

    words = word_confidences(Tok(), [5, 6, 7, 8, 9, 2], [0.9, 0.8, 0.4, 0.95, 0.7, 0.99])
    assert words == [{"text": "Earth", "confidence": 0.9},
                     {"text": "revolves", "confidence": 0.4},
                     {"text": "moon.", "confidence": 0.7}]


def test_batched_llm_calls_per_page():
    def handler(prompt, system):
        if "OCR" in prompt:
            return {"lines": []}          # misaligned -> ignored
        if "Sentences:" in prompt:
            return {"results": [{"id": 1, "triples": [{"subject": "Earth", "relation": "orbits", "object": "Sun"}]},
                                {"id": 2, "triples": []}]}
        if "Statements from one page" in prompt:
            return {"results": [{"id": 1, "verdict": "SUPPORTED", "explanation": "ok"},
                                {"id": 2, "verdict": "CONTRADICTED", "explanation": "no",
                                 "correction": "Water boils at 100 C."}]}
        return {}

    llm = FakeLLM(handler)
    out = _pipeline([("Earth orbits the Sun.", 0.9), ("Water boils at 50 C.", 0.9)], llm=llm).process(_page())
    assert len(llm.prompts) == 3          # correction + 1 extraction + 1 fact-check
    assert out["lines"][0]["triples"][0]["source"] == "llm"
    assert out["lines"][1]["domain_verdict"] == "CONTRADICTED"
    assert out["lines"][1]["action"] != "ACCEPT"


def test_batched_fact_check_falls_back_for_missing_ids():
    def handler(prompt, system):
        if "Statements from one page" in prompt:
            return {"results": [{"id": 1, "verdict": "SUPPORTED"}]}       # id 2 missing
        if "Statement from the notes" in prompt:
            return {"verdict": "CONTRADICTED", "explanation": "single"}
        return {"results": []}

    from app.domain_consistency import LLMFactChecker, check_batch
    out = check_batch(LLMFactChecker(FakeLLM(handler)), ["a", "b"], [[], []])
    assert [o["verdict"] for o in out] == ["SUPPORTED", "CONTRADICTED"]



def test_lowercase_short_headings_and_capitalised_statements():
    from app.text_merger import merge_logical_lines_with_sources

    units = merge_logical_lines_with_sources(
        ["photosynthesis.", "Plants make food.", "chlorophyll is green.", "cell .", "-cells contain DNA."])
    assert [(u.section, u.text) for u in units] == [
        ("photosynthesis", "Plants make food."),
        ("photosynthesis", "Chlorophyll is green."),
        ("cell", "Cells contain DNA."),
    ]


def test_apply_suggestions():
    from app.ui_helpers import apply_suggestions

    assert apply_suggestions("The sun is a stove.", [{"from": "stove.", "to": "star."}]) == "The sun is a star."
    assert apply_suggestions("gravity: force that pulls effects together.",
                             [{"from": "effects", "to": "objects"}, {"from": "", "to": "x"}]) == \
        "gravity: force that pulls objects together."

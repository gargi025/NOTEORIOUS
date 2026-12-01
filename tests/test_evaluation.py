"""Tests for evaluation metrics and the evaluation runner."""

import json
import os

import pytest

from app import evaluation as ev
from app.eval_runner import run
from app.pipeline import HandwritingPipeline
from tests.conftest import FakeDetector, FakeEmbedder, FakeRecognizer

SAMPLE = os.path.join(os.path.dirname(__file__), "..", "eval", "sample", "annotations.json")


def test_edit_distance_and_rates():
    assert ev.edit_distance("kitten", "sitting") == 3
    assert ev.cer(["abcd"], ["abxd"]) == pytest.approx(0.25)
    assert ev.wer(["the sun is a star"], ["the son is star"]) == pytest.approx(2 / 5)
    assert ev.cer(["Sun"], ["sun"]) == pytest.approx(1 / 3)
    assert ev.cer(["Sun"], ["sun"], lower=True) == 0.0
    assert ev.cer([""], [""]) == 0.0


def test_iou_and_detection():
    assert ev.iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert ev.iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
    r = ev.detection_prf([(0, 0, 10, 10), (50, 50, 60, 60)], [(1, 1, 10, 10)])
    assert (r["tp"], r["precision"], r["recall"]) == (1, 0.5, 1.0)


def test_triple_prf_normalises():
    r = ev.triple_prf([("The Earth", "Orbits", "the Sun"), ("x", "y", "z")],
                      [["Earth", "orbits", "Sun"]])
    assert r["triples"]["tp"] == 1 and r["triples"]["precision"] == 0.5


def test_align_one_to_one():
    m = ev.align(["Sun is a star.", "garbage xyz"], ["Earth is round", "The Sun is a star"])
    assert m == [1, None]


def test_auroc_and_calibration():
    assert ev.auroc([0.9, 0.8, 0.1], [True, True, False]) == 1.0
    assert ev.auroc([0.5, 0.5], [True, False]) == 0.5
    assert ev.auroc([0.1], [True]) is None
    c = ev.calibration([0.95, 0.95, 0.15, 0.15], [True, True, False, False])
    assert c["ece"] == pytest.approx(0.1)
    assert c["auroc"] == 1.0


def test_action_quality():
    q = ev.action_quality(["ACCEPT", "ACCEPT", "VERIFY", "ASK"], [True, False, False, True])
    assert q["accept_precision"] == 0.5 and q["error_recall"] == 0.5 and q["accept_rate"] == 0.5


def test_tuning_finds_informative_signal():
    feats = [{"ocr": o, "semantic": 0.5, "kg": 1.0, "domain": 0.5} for o in (0.95, 0.9, 0.85, 0.3, 0.2)]
    labels = [True, True, True, False, False]
    t = ev.tune_reliability(feats, labels)
    assert t["auroc"] == 1.0 and t["weights"]["ocr"] > 0
    scores = ev.score_with(t["weights"], feats)
    accepted = [l for s, l in zip(scores, labels) if s >= t["accept_threshold"]]
    assert accepted and all(accepted)


def test_tuning_needs_both_labels():
    with pytest.raises(ValueError):
        ev.tune_reliability([{"ocr": 1, "semantic": 1, "kg": 1, "domain": 1}], [True])


def test_split_by_writer_is_disjoint_and_balanced():
    items = [{"writer": f"w{i % 4}", "id": i} for i in range(20)]
    val, test = ev.split_items(items)
    assert {i["writer"] for i in val}.isdisjoint({i["writer"] for i in test})
    assert len(val) == len(test) == 10


def test_runner_on_sample_set(tmp_path):
    p = HandwritingPipeline(detector=FakeDetector(0), recognizer=FakeRecognizer([]),
                            embedder=FakeEmbedder(), llm=None)
    out = run(SAMPLE, p, str(tmp_path))
    s = out["summary"]
    assert s["pages"] == 7 and s["modes"] == ["text"]
    assert s["extraction"]["triples"]["f1"] > 0.7
    assert s["fact_check"]["gold"] == 7 and s["fact_check"]["tp"] >= 2   # solar rules catch 2
    assert s["reliability_default"]["n"] == 35
    assert {"results.json", "report.md", "reliability.png"} <= set(os.listdir(tmp_path))
    json.load(open(tmp_path / "results.json"))


def test_runner_image_mode_computes_ocr_metrics(tmp_path):
    from PIL import Image

    Image.new("RGB", (400, 200), "white").save(tmp_path / "p.png")
    ann = {"pages": [{"id": "p", "image": "p.png",
                      "lines": [{"text": "Earth has the Moon.", "box": [10, 10, 400, 50]}],
                      "statements": [{"text": "Earth has the Moon.", "correct": True,
                                      "triples": [["Earth", "has", "Moon"]]}]}]}
    path = tmp_path / "ann.json"
    path.write_text(json.dumps(ann))

    p = HandwritingPipeline(detector=FakeDetector(1),
                            recognizer=FakeRecognizer([("Earth has the Mon.", 0.7)]),
                            embedder=FakeEmbedder(), llm=None)
    s = run(str(path), p, str(tmp_path / "out"), tune=False)["summary"]
    assert s["ocr"]["cer_raw"] == pytest.approx(1 / 19)
    assert s["detection"]["recall"] == 1.0

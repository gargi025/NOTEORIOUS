"""
Check that every real component loads and runs on this machine.
Run this first after `pip install -r requirements.txt`:

    python scripts/check_setup.py [path/to/handwritten_page.jpg]

Each stage is tested independently and reported as OK / FAIL / SKIP, so a
broken component is easy to pinpoint before a demo.
"""

import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RESULTS = []


def stage(name):
    def wrap(fn):
        start = time.time()
        try:
            detail = fn()
            RESULTS.append((name, "OK", f"{detail or ''} ({time.time() - start:.1f}s)"))
        except SkipStage as exc:
            RESULTS.append((name, "SKIP", str(exc)))
        except Exception as exc:  # noqa: BLE001
            RESULTS.append((name, "FAIL", f"{type(exc).__name__}: {exc}"))
            traceback.print_exc()
        return fn
    return wrap


class SkipStage(Exception):
    pass


image_path = sys.argv[1] if len(sys.argv) > 1 else None
state = {}


def sample_line_image():
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (900, 120), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 56)
    except OSError:
        font = ImageFont.load_default()
    draw.text((20, 25), "Earth revolves around the Sun", fill="black", font=font)
    return img


@stage("Python packages")
def _():
    import importlib

    names = ["cv2", "networkx", "numpy", "PIL", "pypdfium2", "streamlit", "torch", "transformers"]
    modules = {n: importlib.import_module(n) for n in names}
    return f"torch {modules['torch'].__version__}, transformers {modules['transformers'].__version__}"


@stage("Compute device")
def _():
    from app.ocr import pick_device
    return pick_device()


@stage("TrOCR recognition")
def _():
    from app.ocr import get_recognizer
    out = get_recognizer().recognize(sample_line_image())
    state["trocr"] = True
    return f"read '{out['text']}' (confidence {out['confidence']:.2f}) from a typed test line"


@stage("PaddleOCR detection")
def _():
    from app.line_detector import TextLineDetector
    import tempfile

    detector = TextLineDetector()
    state["detector"] = detector
    path = image_path
    if not path:
        path = tempfile.mktemp(suffix=".png")
        sample_line_image().save(path)
    boxes = detector.detect(path)
    return f"{len(boxes)} region(s)"


@stage("Sentence embeddings (MiniLM)")
def _():
    from app.semantic_consistency import get_embedder, semantic_score
    e = get_embedder()
    s = semantic_score(e, "Earth orbits the Sun.", "The Sun is a star. Mars orbits the Sun.")
    return f"context similarity {s:.2f}"


@stage("Ollama LLM")
def _():
    from app.config import settings
    from app.llm import OllamaLLM
    client = OllamaLLM()
    try:
        models = client.list_models()
    except Exception as exc:
        raise SkipStage(f"server not reachable at {settings.ollama_url} ({exc}); app will use rules")
    if not client.is_available():
        raise SkipStage(f"model '{settings.llm_model}' not pulled; have {models}. "
                        f"Run: ollama pull {settings.llm_model}")
    data = client.generate_json('Return JSON {"ok": true}')
    state["llm"] = client
    return f"{settings.llm_model} answered {data}"


@stage("LLM fact check")
def _():
    if "llm" not in state:
        raise SkipStage("no LLM")
    from app.domain_consistency import LLMFactChecker
    good = LLMFactChecker(state["llm"]).check("Water boils at 100 degrees Celsius at sea level.", [])
    bad = LLMFactChecker(state["llm"]).check("Sound travels faster than light.", [])
    return f"true statement -> {good['verdict']}, false statement -> {bad['verdict']}"


@stage("Full pipeline on your image")
def _():
    if not image_path:
        raise SkipStage("pass an image path to run this")
    if "detector" not in state or "trocr" not in state:
        raise SkipStage("detector or TrOCR failed above")
    from app.pipeline import HandwritingPipeline
    p = HandwritingPipeline(detector=state["detector"], llm=state.get("llm"))
    out = p.process(image_path)
    for line in out["lines"]:
        print(f"  [{line['action']:6}] {line['reliability_score']:.2f}  {line['text']}")
    return f"{len(out['physical_lines'])} lines -> {len(out['lines'])} statements"


print("\nNOTEORIOUS setup check")
print("=" * 70)
for name, status, detail in RESULTS:
    print(f"{status:5} {name:30} {detail}")
failed = [r for r in RESULTS if r[1] == "FAIL"]
print("=" * 70)
print("All required components work." if not failed else f"{len(failed)} stage(s) failed, see tracebacks above.")
sys.exit(1 if failed else 0)

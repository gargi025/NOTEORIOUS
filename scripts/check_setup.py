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
        except WarnStage as exc:
            RESULTS.append((name, "WARN", f"{exc} ({time.time() - start:.1f}s)"))
        except Exception as exc:  # noqa: BLE001
            RESULTS.append((name, "FAIL", f"{type(exc).__name__}: {exc}"))
            traceback.print_exc()
        return fn
    return wrap


class SkipStage(Exception):
    pass


class WarnStage(Exception):
    pass


image_path = sys.argv[1] if len(sys.argv) > 1 else None
state = {}


SAMPLE_TEXT = "Earth revolves around the Sun"


def _font(size):
    from PIL import ImageFont

    # Linux, macOS and Windows font names; PIL searches the system font dirs.
    for name in ("DejaVuSans.ttf", "Arial.ttf", "Helvetica.ttc",
                 "/System/Library/Fonts/Supplemental/Arial.ttf",
                 "/System/Library/Fonts/Helvetica.ttc", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)   # Pillow >= 10.1
    except TypeError:
        raise SkipStage("no scalable font found to draw the test line")


def sample_line_image():
    from PIL import Image, ImageDraw

    font = _font(56)
    img = Image.new("RGB", (1000, 110), "white")
    ImageDraw.Draw(img).text((20, 20), SAMPLE_TEXT, fill="black", font=font)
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
    from difflib import SequenceMatcher

    out = get_recognizer().recognize(sample_line_image())
    state["trocr"] = True
    sim = SequenceMatcher(None, out["text"].lower().strip(". "), SAMPLE_TEXT.lower()).ratio()
    detail = f"read '{out['text']}' (confidence {out['confidence']:.2f}, {sim:.0%} match)"
    if sim < 0.7:
        raise WarnStage(detail + " - the model loads but misread a clear typed line; "
                        "try it on a real handwritten crop before the demo")
    return detail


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


@stage("LLM")
def _():
    from app.config import settings
    from app.llm import PROVIDERS, LLMError, make_client

    provider = settings.llm_provider
    try:
        client = make_client(provider)
    except ValueError as exc:
        raise SkipStage(str(exc))
    try:
        models = client.list_models()
    except LLMError as exc:
        key_env = PROVIDERS.get(provider, {}).get("key_env") or "NOTEORIOUS_LLM_API_KEY"
        raise SkipStage(f"{provider}: {exc}. Set {key_env} (or NOTEORIOUS_LLM_API_KEY); app will use rules")
    except Exception as exc:
        where = settings.ollama_url if provider == "ollama" else client.base_url
        raise SkipStage(f"{provider} not reachable at {where} ({exc}); app will use rules")
    if not client.is_available():
        hint = (f"Run: ollama pull {client.model}" if provider == "ollama"
                else "set NOTEORIOUS_LLM_MODEL to one of: " + ", ".join(models[:12]))
        raise SkipStage(f"model '{client.model}' not available. {hint}")
    data = client.generate_json('Return JSON {"ok": true}')
    state["llm"] = client
    return f"{client.name} answered {data}"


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
        print(f"  [{line['action']:6}] {line['reliability_score']:.2f}  {line['text']}"
              f"   (fact check: {line['domain_verdict']})")
        if line["corrected"]:
            print(f"           OCR read: {line['raw_text']}")
    blocked = [b for l in out["physical_lines"] for b in l.get("blocked_changes", [])]
    if blocked:
        print("  LLM changes blocked (would alter what was written): " + "; ".join(
            f"'{b['from']}' -> '{b['to']}'"
            + (f" [TrOCR confidence {b['confidence']:.2f}]" if b.get("confidence") is not None else "")
            for b in blocked))
    return f"{len(out['physical_lines'])} lines -> {len(out['lines'])} statements"


print("\nNOTEORIOUS setup check")
print("=" * 70)
for name, status, detail in RESULTS:
    print(f"{status:5} {name:30} {detail}")
failed = [r for r in RESULTS if r[1] == "FAIL"]
warned = [r for r in RESULTS if r[1] == "WARN"]
print("=" * 70)
if failed:
    print(f"{len(failed)} stage(s) failed, see tracebacks above.")
elif warned:
    print("Everything loads, but check the WARN lines.")
else:
    print("All required components work.")
sys.exit(1 if failed else 0)

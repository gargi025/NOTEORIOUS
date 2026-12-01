"""Manual check that needs real models. Run from the repo root:
    python scripts/manual/run_line_detector.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.line_detector import TextLineDetector


IMAGE_PATH = sys.argv[1] if len(sys.argv) > 1 else "data/samples/full_page.jpg"


detector = TextLineDetector()

boxes = detector.detect(IMAGE_PATH)

print(f"\nDetected {len(boxes)} text regions:\n")

for i, box in enumerate(boxes):
    print(f"Line {i + 1}: {box}")
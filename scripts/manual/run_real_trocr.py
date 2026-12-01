"""Manual check that needs real models. Run from the repo root:
    python scripts/manual/run_real_trocr.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from PIL import Image

from app.ocr import recognize_handwriting


image = Image.open(
    "data/samples/because_line.png"
).convert("RGB")


result = recognize_handwriting(image)


print("\nTrOCR result:")
print("Text:", result["text"])
print("Confidence:", result["confidence"])

print("\nToken confidences:")

for confidence in result["token_confidences"]:
    print(f"{confidence:.4f}")
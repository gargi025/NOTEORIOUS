"""Manual check that needs real models. Run from the repo root:
    python scripts/manual/run_semantic.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.semantic_consistency import calculate_semantic_consistency


candidate = "Earth revolves around the Sun."

context = """
Earth is the third planet from the Sun.
The Sun is a star.
Mars is the fourth planet from the Sun.
"""


score = calculate_semantic_consistency(
    candidate,
    context
)


print("=" * 60)
print("SEMANTIC CONSISTENCY TEST")
print("=" * 60)

print("\nCandidate:")
print(candidate)

print("\nContext:")
print(context)

print(f"\nSemantic score: {score:.4f}")

print("=" * 60)

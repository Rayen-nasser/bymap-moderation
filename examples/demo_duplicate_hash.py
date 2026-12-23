#!/usr/bin/env python3
"""Manual demo of perceptual-hash duplicate detection.

Run from the repository root:

    python examples/demo_duplicate_hash.py

The graded, reproducible evaluation lives in ``visual/evaluate_duplicates.py``;
this script is only a quick interactive check.
"""

import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visual.duplicate_detection import (
    DUPLICATE_DISTANCE_THRESHOLD,
    image_distance,
    is_duplicate
)


SAMPLE_DIR = Path("visual/synthetic_samples")
PAIRS = [
    ("01_french_poster.png", "01_french_poster.png"),
    ("01_french_poster.png", "06_arabizi_offer.png"),
    ("09_arabic_poster.png", "03_french_dark.png"),
]


def main():
    print(f"Threshold: {DUPLICATE_DISTANCE_THRESHOLD} bits "
          "(dHash 8x8 = 64 bits)\n")

    for first, second in PAIRS:
        path_a = SAMPLE_DIR / first
        path_b = SAMPLE_DIR / second
        if not path_a.exists() or not path_b.exists():
            print(f"Skipping missing sample: {first} / {second}")
            continue

        distance = image_distance(path_a, path_b)
        print(f"{first}  vs  {second}")
        print(f"  Hamming distance: {distance}")
        print(f"  Duplicate: {is_duplicate(path_a, path_b)}")
        print()


if __name__ == "__main__":
    main()

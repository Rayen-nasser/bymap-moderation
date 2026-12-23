"""Evaluate perceptual-hash duplicate detection on self-made variants.

Five original poster images are transformed into cropped, resized, and
recompressed versions. Every original/variant pair is a positive; every pair
of images derived from two different originals is a negative. The script then
sweeps Hamming-distance thresholds and picks the most permissive threshold
that produces no false merge on this set.

Run from the repository root:

    python -m visual.evaluate_duplicates
"""

import json
from io import BytesIO
from itertools import combinations
from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps

from visual.duplicate_detection import (
    DEFAULT_HASH_SIZE,
    HASH_FRACTIONS,
    image_distance,
    hash_distance,
    get_multiscale_hash
)


ROOT = Path(__file__).parent
SAMPLE_DIR = ROOT / "synthetic_samples"
VARIANT_DIR = ROOT / "duplicate_samples" / "variants"
OUTPUT_PATH = Path("evaluation/results/duplicate_evaluation.json")

ORIGINALS = [
    "01_french_poster.png",
    "03_french_dark.png",
    "06_arabizi_offer.png",
    "08_arabizi_edge.png",
    "09_arabic_poster.png"
]
MAX_THRESHOLD = DEFAULT_HASH_SIZE ** 2


def recompress(image, quality):
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return decoded.convert("RGB")


def resize(image, scale):
    return image.resize(
        (round(image.width * scale), round(image.height * scale)),
        Image.Resampling.LANCZOS
    )


def crop_border(image, fraction):
    width, height = image.size
    dx = round(width * fraction)
    dy = round(height * fraction)
    return image.crop((dx, dy, width - dx, height - dy))


def adjust_brightness(image, factor):
    return ImageEnhance.Brightness(image).enhance(factor)


VARIANTS = {
    "jpeg_q30": (lambda image: recompress(image, 30), ".jpg"),
    "jpeg_q10": (lambda image: recompress(image, 10), ".jpg"),
    "resized_half": (lambda image: resize(image, 0.5), ".png"),
    "resized_large": (lambda image: resize(image, 1.5), ".png"),
    "cropped_8pct": (lambda image: crop_border(image, 0.08), ".png"),
    "brighter": (lambda image: adjust_brightness(image, 1.2), ".png")
}


def build_variants():
    """Write every variant to disk and return their file paths."""

    VARIANT_DIR.mkdir(parents=True, exist_ok=True)
    paths = {}

    for filename in ORIGINALS:
        with Image.open(SAMPLE_DIR / filename) as source:
            original = ImageOps.exif_transpose(source).convert("RGB")

        stem = Path(filename).stem
        for variant_name, (transform, suffix) in VARIANTS.items():
            variant = transform(original)
            path = VARIANT_DIR / f"{stem}__{variant_name}{suffix}"
            if suffix == ".jpg":
                # The transform already applied the lossy compression; save at
                # high quality so the stored variant keeps those artefacts.
                variant.save(path, format="JPEG", quality=90)
            else:
                variant.save(path, format="PNG")
            paths[(filename, variant_name)] = path

    return paths


def threshold_sweep(positives, negatives):
    rows = []
    for threshold in range(0, MAX_THRESHOLD + 1):
        true_positives = sum(
            distance <= threshold for distance in positives
        )
        false_positives = sum(
            distance <= threshold for distance in negatives
        )
        rows.append({
            "threshold": threshold,
            "true_positives": true_positives,
            "positives": len(positives),
            "true_positive_rate": true_positives / len(positives),
            "false_positives": false_positives,
            "negatives": len(negatives),
            "false_positive_rate": false_positives / len(negatives)
        })
    return rows


def select_threshold(rows):
    """Most permissive threshold with zero observed false merges."""

    safe = [row for row in rows if row["false_positives"] == 0]
    return max(safe, key=lambda row: (row["true_positives"], row["threshold"]))


def main():
    variant_paths = build_variants()
    positives = []

    for filename in ORIGINALS:
        for variant_name in VARIANTS:
            positives.append({
                "original": filename,
                "variant": variant_name,
                "distance": image_distance(
                    SAMPLE_DIR / filename,
                    variant_paths[(filename, variant_name)]
                )
            })

    image_paths = {filename: SAMPLE_DIR / filename for filename in ORIGINALS}
    image_paths.update({
        path.name: path for path in variant_paths.values()
    })
    hashes = {
        name: get_multiscale_hash(path)
        for name, path in image_paths.items()
    }

    negatives = []
    for name_a, name_b in combinations(sorted(hashes), 2):
        original_a = name_a.split("__")[0].split(".")[0]
        original_b = name_b.split("__")[0].split(".")[0]
        if original_a == original_b:
            continue
        negatives.append({
            "image_a": name_a,
            "image_b": name_b,
            "distance": hash_distance(hashes[name_a], hashes[name_b])
        })

    positive_distances = [row["distance"] for row in positives]
    negative_distances = [row["distance"] for row in negatives]
    rows = threshold_sweep(positive_distances, negative_distances)
    selected = select_threshold(rows)

    results = {
        "hash": (
            "multi-scale dHash 8x8 (64 bits per scale), scales "
            f"{list(HASH_FRACTIONS)}, distance = min over pairs"
        ),
        "originals": ORIGINALS,
        "variants": list(VARIANTS),
        "threshold_selection": {
            "criterion": (
                "Most permissive threshold that produces zero false merges "
                "on the self-made negative pairs."
            ),
            "selected_threshold": selected["threshold"],
            "true_positive_rate": selected["true_positive_rate"],
            "false_positive_rate": selected["false_positive_rate"],
            "maximum_positive_distance": max(positive_distances),
            "minimum_negative_distance": min(negative_distances),
            "candidates": rows
        },
        "positives": positives,
        "negatives": negatives
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print(json.dumps({
        "positives": len(positives),
        "negatives": len(negatives),
        "selected_threshold": selected["threshold"],
        "true_positive_rate": selected["true_positive_rate"],
        "false_positive_rate": selected["false_positive_rate"],
        "maximum_positive_distance": max(positive_distances),
        "minimum_negative_distance": min(negative_distances)
    }, indent=2))


if __name__ == "__main__":
    main()

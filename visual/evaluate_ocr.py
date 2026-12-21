import csv
import json
import unicodedata
from pathlib import Path

import pytesseract
from PIL import Image, ImageOps

from visual.ocr import extract_text


ROOT = Path(__file__).parent
SAMPLE_DIR = ROOT / "synthetic_samples"
MANIFEST_PATH = SAMPLE_DIR / "references.csv"
OUTPUT_PATH = Path("evaluation/results/ocr_evaluation.json")
LANGUAGE = "fra+ara+eng"


def normalize(text):
    text = unicodedata.normalize("NFC", text).casefold()
    return " ".join(text.split())


def edit_distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for row, ref_char in enumerate(reference, start=1):
        current = [row]
        for column, hyp_char in enumerate(hypothesis, start=1):
            current.append(min(
                current[-1] + 1,
                previous[column] + 1,
                previous[column - 1] + (ref_char != hyp_char)
            ))
        previous = current
    return previous[-1]


def error_rate(reference, hypothesis):
    reference = normalize(reference)
    hypothesis = normalize(hypothesis)
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return edit_distance(reference, hypothesis) / len(reference)


def word_error_rate(reference, hypothesis):
    reference = normalize(reference).split()
    hypothesis = normalize(hypothesis).split()
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return edit_distance(reference, hypothesis) / len(reference)


def evaluate_sample(sample):
    image_path = SAMPLE_DIR / sample["filename"]
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        baseline_text = pytesseract.image_to_string(
            image,
            lang=LANGUAGE,
            config="--oem 3 --psm 6"
        )

    improved = extract_text(str(image_path), language=LANGUAGE)
    reference = sample["reference_text"]
    baseline_normalized = normalize(baseline_text)
    improved_normalized = normalize(improved["extracted_text"])

    return {
        "filename": sample["filename"],
        "language": sample["language"],
        "reference_text": reference,
        "baseline_text": baseline_text.strip(),
        "improved_text": improved["extracted_text"],
        "baseline_cer": error_rate(reference, baseline_text),
        "improved_cer": error_rate(reference, improved["extracted_text"]),
        "baseline_wer": word_error_rate(reference, baseline_text),
        "improved_wer": word_error_rate(reference, improved["extracted_text"]),
        "baseline_detected": bool(baseline_normalized),
        "improved_detected": bool(improved_normalized),
        "ocr_confidence": improved["confidence"],
        "preprocessing": improved["preprocessing"],
        "psm": improved["psm"]
    }


def aggregate(rows, prefix):
    count = len(rows)
    if not count:
        return {
            "count": 0,
            "cer": None,
            "wer": None,
            "detection_rate": None
        }
    return {
        "count": count,
        "cer": sum(row[f"{prefix}_cer"] for row in rows) / count,
        "wer": sum(row[f"{prefix}_wer"] for row in rows) / count,
        "detection_rate": sum(
            row[f"{prefix}_detected"] for row in rows
        ) / count
    }


def main():
    with MANIFEST_PATH.open(encoding="utf-8", newline="") as file:
        samples = list(csv.DictReader(file))
    if len(samples) < 10:
        raise ValueError("The OCR evaluation requires at least 10 images.")

    results = [evaluate_sample(sample) for sample in samples]
    metrics = {
        "sample_count": len(results),
        "baseline": aggregate(results, "baseline"),
        "improved": aggregate(results, "improved"),
        "by_language": {},
        "samples": results
    }

    for language in sorted({row["language"] for row in results}):
        subset = [row for row in results if row["language"] == language]
        metrics["by_language"][language] = {
            "count": len(subset),
            "baseline_cer": sum(r["baseline_cer"] for r in subset) / len(subset),
            "improved_cer": sum(r["improved_cer"] for r in subset) / len(subset),
            "baseline_wer": sum(r["baseline_wer"] for r in subset) / len(subset),
            "improved_wer": sum(r["improved_wer"] for r in subset) / len(subset),
            "baseline_detection_rate": sum(
                r["baseline_detected"] for r in subset
            ) / len(subset),
            "improved_detection_rate": sum(
                r["improved_detected"] for r in subset
            ) / len(subset)
        }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

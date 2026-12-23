"""Measure per-request latency of the moderation service.

Reports in-process cascade latency over the whole dataset, API latency for
``POST /moderate/text`` through FastAPI's test client, and OCR latency for one
French and one Arabic poster. Results are written to
``evaluation/results/latency.json``.

Run from the repository root:

    python -m evaluation.measure_latency
    python -m evaluation.measure_latency --skip-ocr
"""

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from app.moderation import moderate_text
from visual.ocr import extract_text


DATA_PATH = Path("data/dataset.csv")
OUTPUT_PATH = Path("evaluation/results/latency.json")
OCR_SAMPLES = [
    "visual/synthetic_samples/01_french_poster.png",
    "visual/synthetic_samples/09_arabic_poster.png"
]

# Proposed service targets on a single small CPU instance. Text moderation is
# a synchronous, sub-100 ms call; image moderation is slower (OCR) and should
# be treated as an asynchronous job in production.
TEXT_P95_TARGET_MS = 100.0
IMAGE_P95_TARGET_MS = 15_000.0


def percentile(values, fraction):
    ordered = sorted(values)
    index = min(len(ordered) - 1, round(fraction * (len(ordered) - 1)))
    return ordered[index]


def summarize(milliseconds):
    return {
        "requests": len(milliseconds),
        "mean_ms": round(statistics.fmean(milliseconds), 3),
        "p50_ms": round(percentile(milliseconds, 0.50), 3),
        "p95_ms": round(percentile(milliseconds, 0.95), 3),
        "p99_ms": round(percentile(milliseconds, 0.99), 3),
        "max_ms": round(max(milliseconds), 3)
    }


def measure_text_cascade(texts):
    for text in texts[:10]:
        moderate_text(text)

    timings = []
    for text in texts:
        started = time.perf_counter()
        moderate_text(text)
        timings.append((time.perf_counter() - started) * 1000)

    return summarize(timings)


def measure_text_api(texts):
    client = TestClient(app)
    payloads = [{"text": text} for text in texts[:30]]

    for payload in payloads[:5]:
        client.post("/moderate/text", json=payload)

    timings = []
    for payload in payloads:
        started = time.perf_counter()
        response = client.post("/moderate/text", json=payload)
        timings.append((time.perf_counter() - started) * 1000)
        response.raise_for_status()

    return summarize(timings)


def measure_ocr():
    results = {}
    for sample in OCR_SAMPLES:
        started = time.perf_counter()
        extract_text(sample)
        results[Path(sample).name] = round(
            (time.perf_counter() - started) * 1000,
            1
        )
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-ocr",
        action="store_true",
        help="Only measure text moderation latency."
    )
    arguments = parser.parse_args()

    data = pd.read_csv(DATA_PATH)
    texts = data["text"].tolist()

    results = {
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "processor": platform.processor() or "unknown"
        },
        "targets_ms": {
            "text_p95": TEXT_P95_TARGET_MS,
            "image_p95": IMAGE_P95_TARGET_MS,
            "rationale": (
                "Text moderation must feel synchronous (<100 ms p95). Image "
                "moderation runs OCR and should be queued asynchronously; a "
                "15 s p95 budget keeps a worker responsive."
            )
        },
        "text_cascade": measure_text_cascade(texts),
        "text_api": measure_text_api(texts),
        "ocr_single_image_ms": (
            {} if arguments.skip_ocr else measure_ocr()
        )
    }

    results["meets_targets"] = {
        "text_cascade": (
            results["text_cascade"]["p95_ms"] <= TEXT_P95_TARGET_MS
        ),
        "text_api": results["text_api"]["p95_ms"] <= TEXT_P95_TARGET_MS
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

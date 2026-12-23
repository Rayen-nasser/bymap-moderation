import json
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from visual.duplicate_detection import (
    DUPLICATE_DISTANCE_THRESHOLD,
    UnsupportedImageFormatError,
    compute_phash,
    get_image_hash,
    hamming_distance,
    image_distance,
    is_duplicate,
)


def make_image(variant=0, size=(320, 200)):
    """Two visually different posters drawn deterministically."""

    image = Image.new("RGB", size, (250, 240, 220))
    draw = ImageDraw.Draw(image)

    if variant == 0:
        draw.rectangle((20, 20, 160, 120), fill=(30, 90, 60))
        draw.rectangle((180, 40, 300, 90), fill=(120, 40, 40))
        draw.line((20, 160, 300, 180), fill=(20, 20, 20), width=6)
    else:
        draw.ellipse((40, 40, 200, 160), fill=(20, 60, 160))
        draw.rectangle((220, 20, 300, 180), fill=(240, 200, 20))
        draw.line((40, 180, 220, 60), fill=(10, 10, 10), width=4)

    return image


def test_hash_is_64_bits_and_identical_images_match():
    image = make_image()

    hash_a = compute_phash(image)
    hash_b = compute_phash(image.copy())

    assert len(hash_a) == 64
    assert hamming_distance(hash_a, hash_b) == 0
    assert is_duplicate(image, image.copy(), threshold=0) is True


def test_cropped_and_compressed_variants_stay_within_threshold():
    image = make_image()

    width, height = image.size
    cropped = image.crop((20, 16, width - 20, height - 16))
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=30)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        compressed = decoded.convert("RGB")

    assert is_duplicate(image, cropped) is True
    assert is_duplicate(image, compressed) is True


def test_different_images_are_not_duplicates():
    distance = image_distance(make_image(0), make_image(1))

    assert distance > DUPLICATE_DISTANCE_THRESHOLD
    assert is_duplicate(make_image(0), make_image(1)) is False


def test_get_image_hash_accepts_path_bytes_and_pil(tmp_path):
    image = make_image()
    path = tmp_path / "poster.png"
    image.save(path)

    buffer = BytesIO()
    image.save(buffer, format="PNG")

    expected = compute_phash(image)
    assert get_image_hash(path) == expected
    assert get_image_hash(buffer.getvalue()) == expected
    assert get_image_hash(image) == expected


def test_get_image_hash_rejects_unsupported_and_missing_files(tmp_path):
    unsupported = tmp_path / "poster.bmp"
    make_image().save(unsupported, format="BMP")

    with pytest.raises(UnsupportedImageFormatError):
        get_image_hash(unsupported)

    with pytest.raises(FileNotFoundError):
        get_image_hash(tmp_path / "missing.png")


def test_measured_threshold_matches_evaluation_artifact():
    artifact = (
        Path(__file__).parents[1]
        / "evaluation"
        / "results"
        / "duplicate_evaluation.json"
    )
    if not artifact.exists():
        pytest.skip("Run python -m visual.evaluate_duplicates first.")

    results = json.loads(artifact.read_text(encoding="utf-8"))
    selected = results["threshold_selection"]["selected_threshold"]

    assert selected == DUPLICATE_DISTANCE_THRESHOLD
    assert results["threshold_selection"]["false_positive_rate"] == 0.0

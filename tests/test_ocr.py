from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from visual.ocr import (
    MAX_IMAGE_PIXELS,
    extract_text,
    extract_text_from_bytes,
    preprocess_image,
)


def image_bytes(image_format="PNG", size=(80, 40)):
    image = Image.new("RGB", size, "white")
    output = BytesIO()
    image.save(output, format=image_format)
    return output.getvalue()


def test_preprocessing_pads_edges_and_rejects_unknown_method():
    image = Image.new("RGB", (100, 40), "white")

    processed = preprocess_image(image)

    assert processed.width > image.width * 2
    assert processed.height > image.height * 2
    with pytest.raises(ValueError, match="Unsupported preprocessing method"):
        preprocess_image(image, "unknown")


def test_extract_text_from_bytes_preserves_line_breaks(monkeypatch):
    def fake_osd(*args, **kwargs):
        return {"rotate": 0, "orientation_conf": 0}

    def fake_data(*args, **kwargs):
        return {
            "text": ["Bonjour", "Tunis", "offre", "valable"],
            "conf": ["90", "88", "85", "80"],
            "block_num": [1, 1, 1, 1],
            "par_num": [1, 1, 1, 1],
            "line_num": [1, 1, 2, 2]
        }

    monkeypatch.setattr("visual.ocr.pytesseract.image_to_osd", fake_osd)
    monkeypatch.setattr("visual.ocr.pytesseract.image_to_data", fake_data)

    result = extract_text_from_bytes(image_bytes())

    assert result["extracted_text"] == "Bonjour Tunis\noffre valable"
    assert result["confidence"] == 85.75
    assert len(result["attempts"]) == 10


def test_extract_text_from_bytes_rejects_invalid_and_unsupported_images():
    with pytest.raises(Image.UnidentifiedImageError):
        extract_text_from_bytes(b"not an image")

    with pytest.raises(ValueError, match="Unsupported image format: BMP"):
        extract_text_from_bytes(image_bytes("BMP"))


def test_extract_text_from_bytes_rejects_oversized_images(monkeypatch):
    monkeypatch.setattr("visual.ocr.MAX_IMAGE_PIXELS", 100)

    with pytest.raises(ValueError, match="pixel limit"):
        extract_text_from_bytes(image_bytes(size=(11, 10)))


@pytest.mark.parametrize(
    ("filename", "expected_text"),
    [
        ("01_french_poster.png", "PROMOTION"),
        ("06_arabizi_offer.png", "salem"),
        ("09_arabic_poster.png", "عرض"),
    ]
)
def test_real_ocr_recognizes_each_writing_format(filename, expected_text):
    sample_path = (
        Path(__file__).parents[1]
        / "visual"
        / "synthetic_samples"
        / filename
    )

    result = extract_text(str(sample_path))

    assert expected_text in result["extracted_text"]


def test_arabic_line_fallback_recovers_low_confidence_missing_poster_line():
    sample_path = (
        Path(__file__).parents[1]
        / "visual"
        / "synthetic_samples"
        / "09_arabic_poster.png"
    )

    result = extract_text(str(sample_path))

    assert result["preprocessing"] == "arabic-line-segmentation"
    assert "تخفيضات على زيت الزيتون" in result["extracted_text"]

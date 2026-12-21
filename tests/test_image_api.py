from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app

client = TestClient(app)


def image_bytes(image_format="PNG"):
    image = Image.new("RGB", (20, 20), "white")
    output = BytesIO()
    image.save(output, format=image_format)
    return output.getvalue()


def test_image_moderation_uses_shared_text_cascade(monkeypatch):
    extracted_text = "Envoyez de l'argent pour recevoir un cadeau garanti."
    monkeypatch.setattr(
        "app.main.extract_text_from_bytes",
        lambda content: {"extracted_text": extracted_text}
    )
    moderation_result = {
        "label": "scam_or_fraud",
        "score": None,
        "deciding_step": "rule",
        "reason": "Money request combined with a promised reward.",
        "needs_review": True
    }
    moderated_texts = []

    def moderate(text):
        moderated_texts.append(text)
        return moderation_result

    monkeypatch.setattr("app.main.moderate_text", moderate)

    response = client.post(
        "/moderate/image",
        files={"image": ("poster.png", image_bytes(), "image/png")}
    )

    assert response.status_code == 200
    assert response.json() == {
        **moderation_result,
        "extracted_text": extracted_text
    }
    assert moderated_texts == [extracted_text]


def test_image_moderation_rejects_non_image_upload():
    response = client.post(
        "/moderate/image",
        files={"image": ("message.txt", b"not an image", "text/plain")}
    )

    assert response.status_code == 415


def test_image_moderation_runs_real_ocr_and_moderation():
    sample_path = (
        Path(__file__).parents[1]
        / "visual"
        / "synthetic_samples"
        / "01_french_poster.png"
    )
    with sample_path.open("rb") as sample:
        response = client.post(
            "/moderate/image",
            files={"image": ("poster.png", sample, "image/png")}
        )

    assert response.status_code == 200
    data = response.json()
    assert "PROMOTION" in data["extracted_text"]
    assert data["label"] in {
        "acceptable",
        "hateful_or_insulting",
        "scam_or_fraud",
        "spam"
    }
    assert {"score", "deciding_step", "reason", "needs_review"} <= data.keys()


def test_image_moderation_rejects_invalid_image_bytes():
    response = client.post(
        "/moderate/image",
        files={"image": ("broken.png", b"not an image", "image/png")}
    )

    assert response.status_code == 422


def test_image_moderation_rejects_unsupported_image_format():
    response = client.post(
        "/moderate/image",
        files={"image": ("poster.bmp", image_bytes("BMP"), "image/bmp")}
    )

    assert response.status_code == 415


def test_image_moderation_reports_empty_ocr_result(monkeypatch):
    monkeypatch.setattr(
        "app.main.extract_text_from_bytes",
        lambda content: {"extracted_text": "  "}
    )

    response = client.post(
        "/moderate/image",
        files={"image": ("blank.png", image_bytes(), "image/png")}
    )

    assert response.status_code == 422
    assert "No readable text" in response.json()["detail"]


def test_image_moderation_reports_ocr_engine_failure(monkeypatch):
    import pytesseract

    def fail(_content):
        raise pytesseract.TesseractError(1, "failed")

    monkeypatch.setattr("app.main.extract_text_from_bytes", fail)

    response = client.post(
        "/moderate/image",
        files={"image": ("poster.png", image_bytes(), "image/png")}
    )

    assert response.status_code == 503
    assert "OCR is unavailable" in response.json()["detail"]


def test_image_moderation_rejects_large_upload():
    from app.main import MAX_IMAGE_BYTES

    response = client.post(
        "/moderate/image",
        files={
            "image": (
                "large.png",
                b"x" * (MAX_IMAGE_BYTES + 1),
                "image/png"
            )
        }
    )

    assert response.status_code == 413

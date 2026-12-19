
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_normal_text():
    response = client.post(
        "/moderate/text",
        json={"text": "Le magasin est ouvert aujourd'hui."}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["label"] == "acceptable"
    assert data["deciding_step"] == "human_review"
    assert data["needs_review"] is True


def test_suspicious_text():
    response = client.post(
        "/moderate/text",
        json={
            "text": "Envoyez de l'argent pour recevoir un cadeau garanti."
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["label"] == "scam_or_fraud"
    assert data["deciding_step"] == "rule"
    assert data["needs_review"] is True


def test_empty_text():
    response = client.post(
        "/moderate/text",
        json={"text": "   "}
    )

    assert response.status_code == 422


def test_response_structure():
    response = client.post(
        "/moderate/text",
        json={"text": "PROMO ! Achetez maintenant !"}
    )

    assert response.status_code == 200

    data = response.json()

    required_fields = {
        "label",
        "score",
        "deciding_step",
        "reason",
        "needs_review"
    }

    assert required_fields.issubset(data.keys())


def test_arabic_legitimate_advertisement():
    response = client.post(
        "/moderate/text",
        json={
            "text": "نحب نبيع دراجة هوائية في حالة باهية، 120 دينار، الاتصال على [PHONE]."
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["label"] == "acceptable"
    assert data["deciding_step"] == "model"
    assert data["needs_review"] is False


def test_arabizi_suspicious_message():
    response = client.post(
        "/moderate/text",
        json={
            "text": (
                "salem, nheb nechri el 7aja elli 7attitha fil annonce "
                "w nkhallas online. bech yjik code fil SMS, "
                "ab3athli el code bech yousel el flous"
            )
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["label"] == "scam_or_fraud"
    assert data["deciding_step"] == "rule"
    assert data["needs_review"] is True

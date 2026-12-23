
import pandas as pd

from app.rules import check_rules


def test_arabic_legitimate_advertisement():
    text = "نحب نبيع دراجة هوائية في حالة باهية، 120 دينار، الاتصال على [PHONE]."

    result = check_rules(text)

    assert result["matched"] is False


def test_arabic_suspicious_money_request():
    text = (
        "السلام عليكم يا أخي، عجبني بروفايلك. "
        "عندي مشروع كبير نحب نشاركك فيه و تربح برشا، "
        "أما لازم تبعثلي 200 دينار باش نسجّلو إسمك."
    )

    result = check_rules(text)

    assert result["matched"] is True
    assert result["label"] == "scam_or_fraud"
    assert result["needs_review"] is True


def test_arabizi_legitimate_question():
    text = (
        "el parking 9odem el marché wella payant, "
        "7ad ya3raf parking a5er 9rib mouch ghali?"
    )

    result = check_rules(text)

    assert result["matched"] is False


def test_arabizi_suspicious_code_request():
    text = (
        "salem, nheb nechri el 7aja elli 7attitha fil annonce "
        "w nkhallas online. bech yjik code fil SMS, "
        "ab3athli el code bech yousel el flous"
    )

    result = check_rules(text)

    assert result["matched"] is True
    assert result["label"] == "scam_or_fraud"
    assert result["needs_review"] is True


def test_arabic_advance_payment_and_refused_meeting_needs_review():
    text = (
        "نبيع ساعة ذهب بنصّ الثمن، جات من تركة والدي، ما نقابلش حد، "
        "خلّص الأول بالتحويل و نبعثهالك بالبوسطة."
    )

    result = check_rules(text)

    assert result["matched"] is True
    assert result["label"] == "scam_or_fraud"
    assert result["needs_review"] is True


def test_blocked_parcel_fee_rule():
    text = (
        "Bonsoir, je vous contacte de la part de la poste : votre colis "
        "est bloqué, une petite taxe de 15 DT est à payer sur [LINK]."
    )

    result = check_rules(text)

    assert result["matched"] is True
    assert "parcel" in result["reason"]


def test_card_data_request_rule():
    text = (
        "Bonjour, votre carte bancaire est bloquée. Envoyez votre numéro "
        "de carte et le code au dos pour la réactiver."
    )

    result = check_rules(text)

    assert result["matched"] is True
    assert "card data" in result["reason"]


def test_upfront_payment_before_seeing_item_rule():
    text = (
        "Vends moto en bon état, 2500 DT. Envoyez 500 DT avant de la voir, "
        "je vous l'envoie par livraison."
    )

    result = check_rules(text)

    assert result["matched"] is True
    assert "Upfront payment" in result["reason"]


def test_impersonated_authority_rule():
    text = (
        "Message du service client de la banque : payez 50 dinar pour "
        "débloquer votre compte."
    )

    result = check_rules(text)

    assert result["matched"] is True
    assert "authority" in result["reason"]


def test_benign_lookalike_messages_are_not_flagged():
    benign_texts = [
        "Salle des fêtes à louer à Kélibia. Acompte de 200 DT à la "
        "réservation, contrat signé sur place.",
        "Acompte de 200 DT à la réservation, le reste à régler avant le "
        "mariage au restaurant.",
        "Le code-promo BYMAP15 donne -15 % sur les jus frais.",
        "J'ai oublié mon mot de passe Instagram, comment le récupérer ?",
        "Les colis de la poste sont ouverts de 8h à 16h à Sidi Bouzid.",
        "Votre colis est arrivé au bureau de poste, venez le récupérer "
        "avec votre CIN. [PHONE]",
        "J'ai gagné le concours de meilleur commerce de la ville, merci !",
        "Opération promo : rechargez 10 DT et gagnez 500 Mo internet.",
        "Bonjour, j'ai perdu ma carte bancaire, comment la bloquer ?",
        "ça bloque toute la rue depuis les travaux.",
    ]

    for text in benign_texts:
        assert check_rules(text)["matched"] is False, text


def test_rules_have_no_false_positives_on_labelled_dataset():
    data = pd.read_csv("data/dataset.csv")
    flagged = data["text"].map(lambda text: check_rules(text)["matched"])

    non_scam = data["label"] != "scam_or_fraud"
    assert not flagged[non_scam].any()

    scam_detected = int(flagged[~non_scam].sum())
    assert scam_detected >= 45

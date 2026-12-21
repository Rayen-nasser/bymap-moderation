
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

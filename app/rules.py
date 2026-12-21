
import re


def check_rules(text: str) -> dict:
    """
    Detect strong suspicious patterns in French, Arabic and Arabizi.

    A rule match is sent for human review.
    It does not automatically block the post.
    """

    text = text.lower()

    # 1. Money requests
    money_patterns = [
        # French
        r"envoyez.*argent",
        r"transferez.*argent",
        r"virement.*avant",

        # English
        r"send.*money",
        r"transfer.*money",

        # Arabic
        r"(?:ابعثلي|تبعثلي|ابعث).*?(?:فلوس|دينار)",
        r"حوّل.*(?:فلوس|أموال)",

        # Tunisian Arabizi
        r"ab3athli.*(?:flous|dinar)",
        r"ab3ath.*(?:flous|dinar)",
        r"ba3athli.*(?:flous|dinar)",
    ]

    # 2. Promises of rewards or benefits
    reward_patterns = [
        # French
        r"cadeau garanti",
        r"gain garanti",
        r"prix garanti",
        r"récompense",

        # English
        r"guaranteed prize",
        r"guaranteed gift",

        # Arabic
        r"تربح برشا",
        r"ربح مضمون",
        r"جائزة مضمونة",
        r"هدية مضمونة",

        # Tunisian Arabizi
        r"tarba7 barcha",
        r"rab7 ma8moun",
        r"rab7 madmoun",
    ]

    # 3. Requests for verification codes linked to money
    code_patterns = [
        r"ab3athli.*code",
        r"send.*verification code",
        r"ابعثلي.*(?:كود|رمز)",
        r"أرسل.*(?:كود|رمز)",
    ]
    advance_payment_patterns = [
        r"pay.{0,30}(?:first|in advance|before)",
        r"transfer.{0,30}(?:first|in advance|before)",
        r"(?:خلّص|اخلص|ادفع).{0,25}(?:الأول|قبل|مسبق).{0,25}(?:تحويل|فلوس|دينار)",
        r"(?:تحويل|بالتحويل).{0,25}(?:قبل|الأول|مسبق)",
    ]

    money_found = any(
        re.search(pattern, text)
        for pattern in money_patterns
    )

    reward_found = any(
        re.search(pattern, text)
        for pattern in reward_patterns
    )

    code_found = any(
        re.search(pattern, text)
        for pattern in code_patterns
    )

    # Strong combination: money request + promised reward
    if money_found and reward_found:
        return {
            "matched": True,
            "label": "scam_or_fraud",
            "reason": "Money request combined with a promised reward.",
            "needs_review": True
        }

    # Suspicious combination: verification code request + money context
    if code_found and re.search(r"flous|money|argent|فلوس|أموال", text):
        return {
            "matched": True,
            "label": "scam_or_fraud",
            "reason": "Verification code request linked to money.",
            "needs_review": True
        }

    advance_payment_found = any(
        re.search(pattern, text)
        for pattern in advance_payment_patterns
    )
    refuses_meeting = re.search(
        r"ما\s+نقابلش\s+حد|no\s+meet(?:ing)?|no\s+in[ -]person\s+handover",
        text
    )
    ships_item = re.search(
        r"بالبوسطة|نبعثهالك|نرسلها|delivery|ship(?:ment)?",
        text
    )
    if advance_payment_found and refuses_meeting and ships_item:
        return {
            "matched": True,
            "label": "scam_or_fraud",
            "reason": (
                "Advance payment, refusal to meet, and shipping are combined."
            ),
            "needs_review": True
        }

    return {
        "matched": False,
        "label": None,
        "reason": None,
        "needs_review": False
    }

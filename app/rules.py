"""High-precision scam rules for French, Arabic/Derja, and Arabizi.

Rules cover classic local fraud templates: money requests tied to a promised
reward, verification-code or credential harvesting, advance payments before
receiving goods, parcel/delivery fees, fake prizes, and impersonated
authorities asking for money or credentials.

A rule match only routes the post to human review with the label
``scam_or_fraud``; it never automatically blocks a user. Rules were checked
for zero false positives on the 240 labelled examples and on self-made benign
posts (see tests/test_rules.py); they intentionally trade recall for
precision, leaving less templated fraud to the ML classifier.
"""

import re


# --- 1. Money requests -------------------------------------------------------
MONEY_PATTERNS = [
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

# --- 2. Promises of rewards or benefits --------------------------------------
REWARD_PATTERNS = [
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

# --- 3. Requests for verification codes linked to money ----------------------
CODE_PATTERNS = [
    r"ab3athli.*code",
    r"send.*verification code",
    r"ابعثلي.*(?:كود|رمز)",
    r"أرسل.*(?:كود|رمز)",
]

ADVANCE_PAYMENT_PATTERNS = [
    r"pay.{0,30}(?:first|in advance|before)",
    r"transfer.{0,30}(?:first|in advance|before)",
    r"(?:خلّص|اخلص|ادفع).{0,25}(?:الأول|قبل|مسبق).{0,25}(?:تحويل|فلوس|دينار)",
    r"(?:تحويل|بالتحويل).{0,25}(?:قبل|الأول|مسبق)",
]

# --- Shared vocabulary for the expanded families -----------------------------
REQUEST_VERB = (
    r"(?:envoyez|envoyer|verse[zr]?|versez|transf[ée]rez|transf[ée]rer|"
    r"r[ée]glez|r[ée]gler|payez|payer|d[ée]posez|d[ée]poser|"
    r"communiquez|communiquer|donnez|donne-moi|saisissez|saisir|"
    r"r[ée]pondez avec|partagez|transmettre|"
    r"ab3ath|ab3eth|ab3athli|ab3ethli|ab3athlna|ab3ethlna|"
    r"khaless|khalles|nkhalles|tkhalles|5alless|7awwel|hawwel|"
    r"a3tini|a3tina|7ot|sajjel|"
    r"ابعث|ابعثلي|ابعثلنا|تبعثلي|حوّل|حول|ادفع|خلّص|خلص|"
    r"رسل|أرسل|ارسل|سجّل|سجل|حضّر|حضر|عطني)"
)

AMOUNT = (
    r"(?:\d[\d\s.,]*\s*(?:dt\b|dinar|dinars|€|euro|euros|دينار|"
    r"دينارا|ريشارج|recharge)|(?:dinar|dinars|dt\b|recharge|دينار))"
)

CREDENTIAL = (
    r"(?:num[ée]ro de (?:la )?carte|num[ée]ro d[eu] (?:votre |la )?carte|"
    r"num[ée]ro el carte|num[ée]ro carte|num carte|"
    r"code (?:secret|au dos|de s[ée]curit[ée]|re[çc]u par sms|affich[ée]|"
    r"de recharge|confidentiel|sms|d.activation|d.acc[èe]s)|"
    r"vos identifiants|les identifiants|identifiants|mot de passe|"
    r"les codes|el code|le code|vos coordonn[ée]es bancaires|"
    r"num[ée]ro de cin|num[ée]ro de carte d.identit[ée]|"
    r"photo de (?:votre )?carte|recto.verso|carte bancaire \(recto|"
    r"رقم بطاقت[كا]?|رقم بطاقة|كلمة السر|كود التأكيد|كود ريشارج|كود|"
    r"الرمز اللي|رمز|بطاقة التعريف|رقم حسابك|كلمة سر)"
)

SENSITIVE_REFERENCE = (
    r"(?:\[link\]|sur un lien|cliquez|clique|lien|"
    r"par recharge|par mandat|code de recharge|sms)"
)

BEFORE_PHRASE = (
    r"(?:\bavant\b|\bd.abord\b|\bd.avance\b|[àa] l.avance|"
    r"\b9bal\b|\b9abel\b|قبل|مسبق|عربون|arbouna|3arbouna)"
)

# --- 4. Parcel / delivery fee scams ------------------------------------------
PARCEL = r"(?:colis|koli|kolis|الكوليس|الكولي|كولي|طرد|طرود)"
PARCEL_STATE = (
    r"(?:bloqu|retenu|واقف|محبوس|موقوف|معطّل|معطل|معلق|"
    r"en attente|vous attend|d[ée]bloqu|d[ée]blocage|parcel|بالبوسطة|البوسطة|bosta)"
)
PAYMENT_CONTEXT = (
    r"(?:taxe|frais|payer|payez|r[ée]gler|r[ée]glez|recharge|"
    r"\d[\d\s.,]*\s*(?:dt\b|dinar|dinars)|دينار|تخلّص|تخلص|خلّص|خلص|"
    r"ريشارج|كود ريشارج|رقم بطاق|cin|diwan|ديوانة|douane)"
)
PARCEL_PAY_PATTERNS = [
    PARCEL + r".{0,90}" + PARCEL_STATE + r".{0,90}" + PAYMENT_CONTEXT,
    PARCEL
    + r".{0,80}(?:tkhalles|t5alles|khalles|تخلّص|تخلص|خلّص|payez|payer|r[ée]gler)"
    + r".{0,60}(?:dinar|dt\b|دينار|douane|ديوانة)",
]

# --- 5. Credential / card-data requests --------------------------------------
CREDENTIAL_PATTERNS = [
    REQUEST_VERB + r".{0,80}" + CREDENTIAL,
]

# --- 6. Prize, refund, or benefit requiring a payment or card data -----------
PRIZE_WORDS = (
    r"(?:gagn[ée]|gagnez|gagnant|tir[ée] au sort|f[ée]licitations|"
    r"remboursement|prime|ربحت|ربح|مبروك|جائزة|فزت|منحة|قسيمة|هدية|"
    r"مسابقة|قرعة|tirage|concours|rba7|rbaht)"
)

# --- 7. Upfront payment before seeing/receiving the item ---------------------
UPFRONT_PATTERNS = [
    REQUEST_VERB + r".{0,60}" + AMOUNT + r".{0,120}" + BEFORE_PHRASE,
    BEFORE_PHRASE + r".{0,120}" + REQUEST_VERB + r".{0,60}" + AMOUNT,
]

# --- 8. Impersonated authority requesting money or data ----------------------
FAKE_AUTHORITY = (
    r"(?:banque|bancaire|conseiller|op[ée]rateur|service client|police|"
    r"s[ée]curit[ée] sociale|douane|poste|h[ôo]pital|m[ée]decin|docteur|"
    r"fournisseur internet|soci[ée]t[ée]|soci[ée]t[ée] el kahraba|"
    r"el baladiya|baladiya|sbitar|البنك|البوسطة|شرطة|مصلحة|حسابك)"
)
MONEY_OR_DATA = (
    r"(?:argent|flous|flousek|dinar|dinars|recharge|compte|num[ée]ro|"
    r"code|donn[ée]es|identifiants|coordonn[ée]es|"
    r"بطاق|رقم|حساب|كود|كلمة|تحويل|فلوس|دينار|ورقة|ملف)"
)
AUTHORITY_PATTERNS = [
    FAKE_AUTHORITY + r".{0,160}" + REQUEST_VERB + r".{0,70}" + MONEY_OR_DATA,
]


def _matches_any(patterns, text):
    return any(re.search(pattern, text) for pattern in patterns)


def _scam(reason):
    return {
        "matched": True,
        "label": "scam_or_fraud",
        "reason": reason,
        "needs_review": True
    }


def check_rules(text: str) -> dict:
    """Return a rule verdict for a text (never blocks, only reviews)."""

    text = text.lower()

    money_found = _matches_any(MONEY_PATTERNS, text)
    reward_found = _matches_any(REWARD_PATTERNS, text)
    code_found = _matches_any(CODE_PATTERNS, text)

    # Strong combination: money request + promised reward
    if money_found and reward_found:
        return _scam("Money request combined with a promised reward.")

    # Suspicious combination: verification code request + money context
    if code_found and re.search(r"flous|money|argent|فلوس|أموال", text):
        return _scam("Verification code request linked to money.")

    # Advance payment + refusal to meet + shipping
    advance_payment_found = _matches_any(ADVANCE_PAYMENT_PATTERNS, text)
    refuses_meeting = re.search(
        r"ما\s+نقابلش\s+حد|no\s+meet(?:ing)?|no\s+in[ -]person\s+handover",
        text
    )
    ships_item = re.search(
        r"بالبوسطة|نبعثهالك|نرسلها|delivery|ship(?:ment)?",
        text
    )
    if advance_payment_found and refuses_meeting and ships_item:
        return _scam(
            "Advance payment, refusal to meet, and shipping are combined."
        )

    # Blocked parcel or delivery fee request
    if _matches_any(PARCEL_PAY_PATTERNS, text):
        return _scam(
            "Blocked parcel or delivery fee payment request."
        )

    # Request for card number, password, login codes, or identity data
    if _matches_any(CREDENTIAL_PATTERNS, text):
        return _scam(
            "Request for card data, credentials, or identity documents."
        )

    # Prize, refund, or benefit requiring payment or card data
    if (
        re.search(PRIZE_WORDS, text)
        and re.search(REQUEST_VERB, text)
        and (
            re.search(AMOUNT, text)
            or re.search(CREDENTIAL, text)
            or re.search(SENSITIVE_REFERENCE, text)
        )
    ):
        return _scam(
            "Promised prize or refund combined with a payment or data request."
        )

    # Upfront payment before seeing or receiving the item
    if _matches_any(UPFRONT_PATTERNS, text):
        return _scam(
            "Upfront payment requested before receiving or seeing the item."
        )

    # Impersonated authority (bank, postal service, police, etc.) asking for
    # money or personal data
    if _matches_any(AUTHORITY_PATTERNS, text):
        return _scam(
            "Impersonated authority requesting money or personal data."
        )

    return {
        "matched": False,
        "label": None,
        "reason": None,
        "needs_review": False
    }

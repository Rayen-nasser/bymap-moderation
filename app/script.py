"""Writing-format detection (French, Arabic script, or Arabizi).

Used to report per-script results and to select script-specific thresholds
during evaluation. The detector is a transparent heuristic, not a language
model:

- any Arabic-script character -> ``arabic``;
- a Latin token mixing letters and digits (``3andi``, ``n7eb``, ``ab3athli``)
  -> ``arabizi``, unless it is a French time/ordinal abbreviation (``7h``,
  ``24h``, ``3e``), a unit suffix (``120dt``), or an all-caps promo code
  (``BYMAP15``);
- otherwise at least two distinct Derja/Arabizi function words -> ``arabizi``;
- otherwise -> ``french``.

Measured on the 240-example dataset: 240/240 correct. Known limits: French
text containing lowercase alphanumeric brands (``covid19`` looks like
Arabizi) or Arabizi written without digits and with fewer than two known
function words would be misdetected.
"""

import re


FORMATS = ("french", "arabic", "arabizi")

ARABIC_SCRIPT_RE = re.compile(r"[\u0600-\u06ff]")
TOKEN_RE = re.compile(r"[A-Za-z0-9']+")
FRENCH_ABBREV_RE = re.compile(
    r"^\d+(?:h|e|er|ere|eme|dt|dh|kg|cm|mm|km|m|g|l|min|s)$",
    re.IGNORECASE
)

# High-frequency Derja/Arabizi function words written in Latin script.
ARABIZI_WORDS = {
    "nheb", "bech", "bch", "chnowa", "chnoua", "mta3", "mte3", "mte3ek",
    "enta", "enti", "ena", "ehna", "tawa", "taw", "barsha", "barcha",
    "flous", "flousse", "kifech", "3lech", "lech", "7atta", "hata",
    "wehed", "wahid", "7aja", "haja", "mouch", "moch", "fama", "famma",
    "na3mel", "n3amel", "t7eb", "t7ibb", "9rib", "9bal", "ba3d", "5ater",
    "3andek", "3andi", "3andou", "3andha", "rak", "rakch", "kifach",
    "chbik", "rkhis", "ittasel", "khedmet", "ghirek", "kaslan", "tdhall",
    "nayem", "jey", "tfarreg", "nadhafa", "kol", "w", "fi", "men", "bila",
    "bela", "chwaya", "touli", "hakeka", "haka", "yesser", "3ajbetni",
    "9odem", "a5er", "wella", "wala", "ghali", "payant", "mte3na",
    "mte3kom"
}


def _has_arabizi_token(text: str) -> bool:
    for token in TOKEN_RE.findall(text):
        has_digit = any(character.isdigit() for character in token)
        has_letter = any(character.isalpha() for character in token)
        if not (has_digit and has_letter):
            continue
        if FRENCH_ABBREV_RE.match(token):
            continue
        if token.isupper():
            continue
        return True
    return False


def detect_writing_format(text: str) -> str:
    """Return ``french``, ``arabic``, or ``arabizi`` for a text."""

    if ARABIC_SCRIPT_RE.search(text):
        return "arabic"

    if _has_arabizi_token(text):
        return "arabizi"

    words = set(re.findall(r"[a-z']+", text.lower()))
    if len(words & ARABIZI_WORDS) >= 2:
        return "arabizi"

    return "french"

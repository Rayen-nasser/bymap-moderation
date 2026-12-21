from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline


LABELS = [
    "acceptable",
    "hateful_or_insulting",
    "scam_or_fraud",
    "spam"
]
FORMATS = ["french", "arabic", "arabizi"]
RANDOM_SEED = 42
CONFIDENCE_THRESHOLDS = [
    0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 1.0
]
MAX_VALIDATION_AUTO_ERROR_RATE = 0.10


def build_model(variant):
    word = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=10000,
        sublinear_tf=True
    )
    transformers = [("word", word)]

    if variant in {"word_char", "word_char_wb"}:
        analyzer = "char" if variant == "word_char" else "char_wb"
        transformers.append((
            "char",
            TfidfVectorizer(
                analyzer=analyzer,
                ngram_range=(2, 5),
                max_features=15000,
                sublinear_tf=True
            )
        ))
    elif variant != "word_only":
        raise ValueError(f"Unknown model variant: {variant}")

    return Pipeline([
        ("features", FeatureUnion(transformers)),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_SEED
        ))
    ])


def choose_confidence_threshold(y_true, predictions, confidence):
    errors = predictions != y_true
    rows = []

    for threshold in CONFIDENCE_THRESHOLDS:
        automatic = confidence >= threshold
        automatic_count = int(automatic.sum())
        automatic_errors = int((errors & automatic).sum())
        error_rate = (
            automatic_errors / automatic_count if automatic_count else 0.0
        )
        rows.append({
            "threshold": threshold,
            "automatic_count": automatic_count,
            "review_count": len(y_true) - automatic_count,
            "automatic_errors": automatic_errors,
            "automatic_error_rate": error_rate
        })

    acceptable = [
        row for row in rows
        if row["automatic_count"] > 0
        and row["automatic_error_rate"] <= MAX_VALIDATION_AUTO_ERROR_RATE
    ]
    if not acceptable:
        return 1.0, rows

    selected = max(
        acceptable,
        key=lambda row: (row["automatic_count"], row["threshold"])
    )
    return selected["threshold"], rows

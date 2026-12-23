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


def threshold_rows(y_true, predictions, confidence):
    """Validation curve for one group: coverage vs observed error rate."""

    y_true = list(y_true)
    predictions = list(predictions)
    confidence = list(confidence)
    errors = [true != pred for true, pred in zip(y_true, predictions)]
    rows = []

    for threshold in CONFIDENCE_THRESHOLDS:
        automatic_count = 0
        automatic_errors = 0
        for is_error, score in zip(errors, confidence):
            if score >= threshold:
                automatic_count += 1
                automatic_errors += int(is_error)
        rows.append({
            "threshold": threshold,
            "automatic_count": automatic_count,
            "review_count": len(y_true) - automatic_count,
            "automatic_errors": automatic_errors,
            "automatic_error_rate": (
                automatic_errors / automatic_count
                if automatic_count
                else 0.0
            )
        })

    return rows


def select_threshold(rows):
    """Most automatic coverage with validation error at or below the cap."""

    acceptable = [
        row for row in rows
        if row["automatic_count"] > 0
        and row["automatic_error_rate"] <= MAX_VALIDATION_AUTO_ERROR_RATE
    ]
    if not acceptable:
        return 1.0
    return max(
        acceptable,
        key=lambda row: (row["automatic_count"], row["threshold"])
    )["threshold"]


def choose_confidence_threshold(y_true, predictions, confidence):
    """Single global threshold shared by every prediction."""

    rows = threshold_rows(y_true, predictions, confidence)
    return select_threshold(rows), rows


def choose_class_thresholds(y_true, predictions, confidence):
    """One threshold per predicted label (applied to that prediction)."""

    y_true = list(y_true)
    predictions = list(predictions)
    confidence = list(confidence)
    thresholds = {}
    curves = {}

    for label in LABELS:
        indices = [
            index for index, predicted in enumerate(predictions)
            if predicted == label
        ]
        if not indices:
            thresholds[label] = 1.0
            curves[label] = []
            continue
        rows = threshold_rows(
            [y_true[index] for index in indices],
            [predictions[index] for index in indices],
            [confidence[index] for index in indices]
        )
        curves[label] = rows
        thresholds[label] = select_threshold(rows)

    return thresholds, curves


def choose_script_thresholds(
    y_true,
    predictions,
    confidence,
    detected_scripts
):
    """One threshold per detected writing format."""

    y_true = list(y_true)
    predictions = list(predictions)
    confidence = list(confidence)
    detected_scripts = list(detected_scripts)
    thresholds = {}
    curves = {}

    for script in FORMATS:
        indices = [
            index for index, detected in enumerate(detected_scripts)
            if detected == script
        ]
        if not indices:
            thresholds[script] = 1.0
            curves[script] = []
            continue
        rows = threshold_rows(
            [y_true[index] for index in indices],
            [predictions[index] for index in indices],
            [confidence[index] for index in indices]
        )
        curves[script] = rows
        thresholds[script] = select_threshold(rows)

    return thresholds, curves

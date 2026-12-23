import os

import joblib

from app.rules import check_rules
from app.script import detect_writing_format


# Load the trained model once
model = joblib.load("models/classifier.joblib")

# Thresholds per predicted label, selected on the validation split only by
# `python -m evaluation.evaluate_models` (seed 42, maximum validation automatic
# error 10%). The one global threshold scheme (0.35) maximised validation
# automatic coverage (40/48, 3 errors) compared with per-class thresholds
# (39/48, 2 errors) and per-script thresholds (37/48, 2 errors). It is applied
# uniformly to every class. Values must match
# evaluation/results/model_evaluation.json (enforced by a test).
CLASS_CONFIDENCE_THRESHOLDS = {
    "acceptable": 0.35,
    "hateful_or_insulting": 0.35,
    "scam_or_fraud": 0.35,
    "spam": 0.35
}

# Optional single override for every class (e.g. an operator wants more or
# fewer automatic decisions without retraining).
_OVERRIDE = os.getenv("MODERATION_CONFIDENCE_THRESHOLD")
if _OVERRIDE:
    CLASS_CONFIDENCE_THRESHOLDS = {
        label: float(_OVERRIDE)
        for label in CLASS_CONFIDENCE_THRESHOLDS
    }


def threshold_for(prediction: str) -> float:
    """Review threshold for a predicted label (defaults to full review)."""

    return CLASS_CONFIDENCE_THRESHOLDS.get(prediction, 1.0)


def moderate_text(text: str) -> dict:

    # Step 1: Check rules
    rule_result = check_rules(text)

    if rule_result["matched"]:
        return {
            "label": rule_result["label"],
            "score": None,
            "deciding_step": "rule",
            "reason": rule_result["reason"],
            "needs_review": True
        }

    # Step 2: ML prediction
    prediction = model.predict([text])[0]

    probabilities = model.predict_proba([text])[0]
    confidence = float(max(probabilities))

    # Step 3: Class-specific confidence check
    threshold = threshold_for(prediction)

    if confidence < threshold:
        detected_format = detect_writing_format(text)
        return {
            "label": prediction,
            "score": confidence,
            "deciding_step": "human_review",
            "reason": (
                f"Low confidence ({confidence:.2f} < {threshold:.2f}) for "
                f"predicted label '{prediction}' in {detected_format} text. "
                "Human review required."
            ),
            "needs_review": True
        }

    return {
        "label": prediction,
        "score": confidence,
        "deciding_step": "model",
        "reason": (
            f"Predicted by the ML classifier above its threshold "
            f"({threshold:.2f})."
        ),
        "needs_review": False
    }

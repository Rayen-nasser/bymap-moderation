import joblib

from app.rules import check_rules


# Load the trained model once
model = joblib.load("models/classifier.joblib")

# Candidate threshold from our validation experiment
CONFIDENCE_THRESHOLD = 0.45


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

    # Step 3: Confidence check
    if confidence < CONFIDENCE_THRESHOLD:
        return {
            "label": prediction,
            "score": confidence,
            "deciding_step": "human_review",
            "reason": "Low model confidence. Human review required.",
            "needs_review": True
        }

    return {
        "label": prediction,
        "score": confidence,
        "deciding_step": "model",
        "reason": "Predicted by the ML classifier.",
        "needs_review": False
    }
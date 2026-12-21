from app import moderation


class FixedModel:
    def __init__(self, probabilities):
        self.probabilities = probabilities

    def predict(self, texts):
        return ["acceptable"]

    def predict_proba(self, texts):
        return [self.probabilities]


def test_low_confidence_prediction_goes_to_human_review(monkeypatch):
    monkeypatch.setattr(
        moderation,
        "model",
        FixedModel([0.34, 0.30, 0.20, 0.16])
    )

    result = moderation.moderate_text("A normal community question.")

    assert result["deciding_step"] == "human_review"
    assert result["needs_review"] is True
    assert result["score"] == 0.34


def test_prediction_at_validation_threshold_is_automatic(monkeypatch):
    monkeypatch.setattr(
        moderation,
        "model",
        FixedModel([0.35, 0.30, 0.20, 0.15])
    )

    result = moderation.moderate_text("A normal community question.")

    assert result["deciding_step"] == "model"
    assert result["needs_review"] is False

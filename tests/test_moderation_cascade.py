import json
from pathlib import Path

from app import moderation


class FixedModel:
    def __init__(self, probabilities, label="acceptable"):
        self.probabilities = probabilities
        self.label = label

    def predict(self, texts):
        return [self.label]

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


def test_global_threshold_applies_to_every_class(monkeypatch):
    # The selected global threshold (0.35) is applied uniformly, so the same
    # score routes to review regardless of the predicted class.
    probabilities = [0.34, 0.30, 0.20, 0.16]

    monkeypatch.setattr(
        moderation,
        "model",
        FixedModel(probabilities, label="acceptable")
    )
    acceptable_result = moderation.moderate_text("Plain community post.")

    monkeypatch.setattr(
        moderation,
        "model",
        FixedModel(probabilities, label="hateful_or_insulting")
    )
    hateful_result = moderation.moderate_text("Plain community post.")

    assert acceptable_result["deciding_step"] == "human_review"
    assert acceptable_result["needs_review"] is True
    assert hateful_result["deciding_step"] == "human_review"
    assert hateful_result["needs_review"] is True


def test_low_confidence_reason_reports_detected_format(monkeypatch):
    monkeypatch.setattr(
        moderation,
        "model",
        FixedModel([0.34, 0.30, 0.20, 0.16], label="acceptable")
    )

    result = moderation.moderate_text("نحب نبيع دراجة هوائية.")

    assert result["deciding_step"] == "human_review"
    assert "arabic" in result["reason"]


def test_service_thresholds_match_validation_selection():
    results = json.loads(
        Path("evaluation/results/model_evaluation.json").read_text(
            encoding="utf-8"
        )
    )
    selected_model = results["selected_model"]
    selection = results["threshold_selection"]["models"][selected_model]

    assert selected_model == "word_char"
    assert selection["selected_scheme"] == "global"
    assert (
        set(moderation.CLASS_CONFIDENCE_THRESHOLDS.values())
        == {selection["selected_thresholds"]["all"]}
    )

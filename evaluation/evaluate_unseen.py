import json
from pathlib import Path

from sklearn.metrics import classification_report, confusion_matrix

from app.moderation import moderate_text
from app.moderation import model as classifier
from evaluation.modeling import FORMATS, LABELS


DATA_PATH = Path("data/unseen_test.json")
OUTPUT_PATH = Path("evaluation/results/unseen_evaluation.json")


def model_metrics(y_true, predictions, formats):
    report = classification_report(
        y_true,
        predictions,
        labels=LABELS,
        output_dict=True,
        zero_division=0
    )
    by_format = {}
    for writing_format in FORMATS:
        indices = [
            index for index, item_format in enumerate(formats)
            if item_format == writing_format
        ]
        format_true = [y_true[index] for index in indices]
        format_pred = [predictions[index] for index in indices]
        format_report = classification_report(
            format_true,
            format_pred,
            labels=LABELS,
            output_dict=True,
            zero_division=0
        )
        acceptable_indices = [
            position for position, label in enumerate(format_true)
            if label == "acceptable"
        ]
        acceptable_fpr = None
        if acceptable_indices:
            acceptable_fpr = sum(
                format_pred[position] != "acceptable"
                for position in acceptable_indices
            ) / len(acceptable_indices)
        by_format[writing_format] = {
            "macro_f1": float(format_report["macro avg"]["f1-score"]),
            "acceptable_false_positive_rate": acceptable_fpr
        }

    return {
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "accuracy": float(report["accuracy"]),
        "per_class": {
            label: {
                "precision": float(report[label]["precision"]),
                "recall": float(report[label]["recall"]),
                "f1": float(report[label]["f1-score"]),
                "support": int(report[label]["support"])
            }
            for label in LABELS
        },
        "confusion_matrix": confusion_matrix(
            y_true, predictions, labels=LABELS
        ).tolist(),
        "confusion_matrix_labels": LABELS,
        "by_format": by_format
    }


def main():
    probe = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    examples = probe["examples"]
    texts = [example["text"] for example in examples]
    true_labels = [example["label"] for example in examples]
    formats = [example["format"] for example in examples]

    probabilities = classifier.predict_proba(texts)
    model_predictions = [str(label) for label in classifier.predict(texts)]
    confidences = [float(max(row)) for row in probabilities]

    cascade_results = [moderate_text(text) for text in texts]
    automatic = [
        result["deciding_step"] != "human_review"
        for result in cascade_results
    ]
    automatic_errors = sum(
        1
        for is_automatic, true_label, result in zip(
            automatic, true_labels, cascade_results
        )
        if is_automatic and result["label"] != true_label
    )
    automatic_count = sum(automatic)
    step_counts = {}
    for result in cascade_results:
        step = result["deciding_step"]
        step_counts[step] = step_counts.get(step, 0) + 1

    evaluation_results = json.loads(
        Path("evaluation/results/model_evaluation.json").read_text(
            encoding="utf-8"
        )
    )
    results = {
        "probe": probe["name"],
        "examples": len(examples),
        "note": (
            "Self-made probe not used for training, validation, threshold "
            "selection, or the held-out test split."
        ),
        "model": {
            "selected_model": evaluation_results["selected_model"],
            **model_metrics(true_labels, model_predictions, formats),
            "errors": [
                {
                    "id": example["id"],
                    "format": example["format"],
                    "text": example["text"],
                    "true_label": example["label"],
                    "predicted_label": prediction,
                    "confidence": confidence
                }
                for example, prediction, confidence in zip(
                    examples, model_predictions, confidences
                )
                if example["label"] != prediction
            ]
        },
        "cascade": {
            "automatic_count": automatic_count,
            "review_count": len(examples) - automatic_count,
            "automatic_errors": automatic_errors,
            "automatic_error_rate": (
                automatic_errors / automatic_count
                if automatic_count
                else 0.0
            ),
            "by_deciding_step": step_counts,
            "errors": [
                {
                    "id": example["id"],
                    "format": example["format"],
                    "text": example["text"],
                    "true_label": example["label"],
                    "predicted_label": result["label"],
                    "deciding_step": result["deciding_step"],
                    "score": result["score"]
                }
                for example, result in zip(examples, cascade_results)
                if result["label"] != example["label"]
            ]
        }
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

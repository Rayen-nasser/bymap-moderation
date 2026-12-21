import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score
)
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold

from evaluation.modeling import (
    FORMATS,
    LABELS,
    MAX_VALIDATION_AUTO_ERROR_RATE,
    RANDOM_SEED,
    build_model,
    choose_confidence_threshold
)


DATA_PATH = Path("data/dataset.csv")
OUTPUT_PATH = Path("evaluation/results/model_evaluation.json")
VARIANTS = ["word_only", "word_char", "word_char_wb"]


def make_splits(data):
    groups = data["label"].astype(str) + "__" + data["format"].astype(str)
    train_validation, test = train_test_split(
        data,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=groups
    )
    validation_groups = (
        train_validation["label"].astype(str)
        + "__"
        + train_validation["format"].astype(str)
    )
    train, validation = train_test_split(
        train_validation,
        test_size=0.25,
        random_state=RANDOM_SEED + 1,
        stratify=validation_groups
    )
    return train, validation, test


def metrics_for(y_true, predictions, writing_formats):
    report = classification_report(
        y_true,
        predictions,
        labels=LABELS,
        output_dict=True,
        zero_division=0
    )
    confusion = confusion_matrix(y_true, predictions, labels=LABELS)
    by_format = {}

    for writing_format in FORMATS:
        mask = writing_format == writing_formats
        format_report = classification_report(
            y_true[mask],
            predictions[mask],
            labels=LABELS,
            output_dict=True,
            zero_division=0
        )
        by_format[writing_format] = {
            "macro_f1": float(format_report["macro avg"]["f1-score"]),
            "f1_by_class": {
                label: float(format_report[label]["f1-score"])
                for label in LABELS
            },
            "acceptable_false_positive_rate": None
        }
        format_acceptable = mask & (y_true == "acceptable")
        count = int(format_acceptable.sum())
        if count:
            by_format[writing_format][
                "acceptable_false_positive_rate"
            ] = float(
                (predictions[format_acceptable] != "acceptable").sum() / count
            )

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
        "confusion_matrix": confusion.tolist(),
        "confusion_matrix_labels": LABELS,
        "by_format": by_format
    }


def out_of_fold_errors(data, variant):
    groups = data["label"].astype(str) + "__" + data["format"].astype(str)
    splitter = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_SEED
    )
    errors = []
    for train_indices, held_out_indices in splitter.split(data["text"], groups):
        fold_train = data.iloc[train_indices]
        held_out = data.iloc[held_out_indices]
        model = build_model(variant)
        model.fit(fold_train["text"], fold_train["label"])
        predictions = model.predict(held_out["text"])
        confidence = model.predict_proba(held_out["text"]).max(axis=1)

        for index, row in enumerate(held_out.itertuples(index=False)):
            if row.label != predictions[index]:
                errors.append({
                    "id": int(row.id),
                    "format": row.format,
                    "text": row.text,
                    "true_label": row.label,
                    "predicted_label": predictions[index],
                    "confidence": float(confidence[index])
                })
    return sorted(errors, key=lambda error: error["id"])


def main():
    data = pd.read_csv(DATA_PATH)
    train, validation, test = make_splits(data)
    results = {
        "seed": RANDOM_SEED,
        "split_sizes": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test)
        },
        "threshold_selection": {
            "criterion": (
                "Maximize validation automatic coverage while keeping "
                "automatic error rate at or below 10%."
            ),
            "maximum_validation_auto_error_rate": (
                MAX_VALIDATION_AUTO_ERROR_RATE
            ),
            "models": {}
        },
        "validation_model_scores": {},
        "models": {},
        "test_errors": {},
        "out_of_fold_errors": {}
    }
    test_formats = test["format"].to_numpy()
    validation_labels = validation["label"].to_numpy()
    validation_metrics = {}

    for variant in VARIANTS:
        model = build_model(variant)
        model.fit(train["text"], train["label"])
        validation_predictions = model.predict(validation["text"])
        validation_confidence = model.predict_proba(
            validation["text"]
        ).max(axis=1)
        threshold, threshold_rows = choose_confidence_threshold(
            validation_labels,
            validation_predictions,
            validation_confidence
        )
        validation_metrics[variant] = (
            f1_score(
                validation_labels,
                validation_predictions,
                labels=LABELS,
                average="macro",
                zero_division=0
            ),
            min(
                f1_score(
                    validation.loc[
                        validation["format"] == writing_format, "label"
                    ],
                    validation_predictions[
                        validation["format"].to_numpy() == writing_format
                    ],
                    labels=LABELS,
                    average="macro",
                    zero_division=0
                )
                for writing_format in FORMATS
            )
        )
        validation_by_format = {
            writing_format: float(f1_score(
                validation.loc[
                    validation["format"] == writing_format, "label"
                ],
                validation_predictions[
                    validation["format"].to_numpy() == writing_format
                ],
                labels=LABELS,
                average="macro",
                zero_division=0
            ))
            for writing_format in FORMATS
        }
        results["validation_model_scores"][variant] = {
            "overall_macro_f1": float(validation_metrics[variant][0]),
            "minimum_format_macro_f1": float(validation_metrics[variant][1]),
            "format_macro_f1": validation_by_format
        }
        results["threshold_selection"]["models"][variant] = {
            "selected_threshold": threshold,
            "validation_curve": threshold_rows
        }

    # Select model variant using validation only: strongest weakest-format
    # macro F1 first, then overall macro F1 as a tie-breaker.
    selected_variant = max(
        VARIANTS,
        key=lambda name: validation_metrics[name]
    )
    results["selected_model"] = selected_variant

    for variant in VARIANTS:
        model = build_model(variant)
        fit_data = pd.concat([train, validation])
        model.fit(fit_data["text"], fit_data["label"])
        predictions = model.predict(test["text"])
        confidence = model.predict_proba(test["text"]).max(axis=1)
        results["models"][variant] = metrics_for(
            test["label"].to_numpy(),
            predictions,
            test_formats
        )
        threshold = results["threshold_selection"]["models"][variant][
            "selected_threshold"
        ]
        automatic = confidence >= threshold
        errors = predictions != test["label"].to_numpy()
        automatic_count = int(automatic.sum())
        automatic_errors = int((automatic & errors).sum())
        results["models"][variant]["test_cascade"] = {
            "confidence_threshold": threshold,
            "automatic_count": automatic_count,
            "review_count": len(test) - automatic_count,
            "automatic_errors": automatic_errors,
            "automatic_error_rate": (
                automatic_errors / automatic_count if automatic_count else 0.0
            )
        }
        results["test_errors"][variant] = [
            {
                "id": int(row.id),
                "format": row.format,
                "text": row.text,
                "true_label": row.label,
                "predicted_label": predictions[index],
                "confidence": float(confidence[index])
            }
            for index, row in enumerate(test.itertuples(index=False))
            if row.label != predictions[index]
        ]

    results["out_of_fold_errors"][selected_variant] = out_of_fold_errors(
        data,
        selected_variant
    )
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

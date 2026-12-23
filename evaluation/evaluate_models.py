import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score
)
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold

from app.script import detect_writing_format
from evaluation.modeling import (
    FORMATS,
    LABELS,
    MAX_VALIDATION_AUTO_ERROR_RATE,
    RANDOM_SEED,
    build_model,
    choose_class_thresholds,
    choose_confidence_threshold,
    choose_script_thresholds
)


DATA_PATH = Path("data/dataset.csv")
OUTPUT_PATH = Path("evaluation/results/model_evaluation.json")
VARIANTS = ["word_only", "word_char", "word_char_wb"]
THRESHOLD_SCHEMES = ["global", "class", "script"]

# The original 240 rows keep the fixed seed-42 validation/test split. Rows added
# later (IDs above 240) are legitimate commercial examples added to training
# only, so the held-out evaluation benchmark stays unchanged.
ORIGINAL_DATASET_ROWS = 240


def make_splits(data):
    original = data[data["id"] <= ORIGINAL_DATASET_ROWS]
    added_training = data[data["id"] > ORIGINAL_DATASET_ROWS]
    groups = (
        original["label"].astype(str) + "__" + original["format"].astype(str)
    )
    train_validation, test = train_test_split(
        original,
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
    train = pd.concat([train, added_training], ignore_index=True)
    return train, validation, test


def metrics_for(y_true, predictions, writing_formats):
    y_true = np.asarray(y_true)
    predictions = np.asarray(predictions)
    writing_formats = np.asarray(writing_formats)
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


def automatic_mask(predictions, confidence, detected_scripts, scheme, thresholds):
    """Boolean mask of decisions taken automatically under a scheme."""

    mask = []
    for prediction, score, script in zip(
        predictions, confidence, detected_scripts
    ):
        if scheme == "global":
            threshold = thresholds
        elif scheme == "class":
            threshold = thresholds[prediction]
        else:
            threshold = thresholds[script]
        mask.append(bool(score >= threshold))
    return mask


def cascade_summary(y_true, predictions, mask):
    automatic_count = sum(mask)
    automatic_errors = sum(
        1
        for true, predicted, automatic in zip(y_true, predictions, mask)
        if automatic and true != predicted
    )
    return {
        "automatic_count": automatic_count,
        "review_count": len(mask) - automatic_count,
        "automatic_errors": automatic_errors,
        "automatic_error_rate": (
            automatic_errors / automatic_count if automatic_count else 0.0
        )
    }


def select_scheme(y_true, predictions, confidence, detected_scripts):
    """Compare global, class, and script thresholds on validation only."""

    global_threshold, global_rows = choose_confidence_threshold(
        y_true, predictions, confidence
    )
    class_thresholds, class_curves = choose_class_thresholds(
        y_true, predictions, confidence
    )
    script_thresholds, script_curves = choose_script_thresholds(
        y_true, predictions, confidence, detected_scripts
    )

    schemes = {
        "global": {
            "thresholds": {"all": global_threshold},
            "curves": {"all": global_rows}
        },
        "class": {
            "thresholds": class_thresholds,
            "curves": class_curves
        },
        "script": {
            "thresholds": script_thresholds,
            "curves": script_curves
        }
    }
    for scheme, thresholds in (
        ("global", global_threshold),
        ("class", class_thresholds),
        ("script", script_thresholds)
    ):
        mask = automatic_mask(
            predictions, confidence, detected_scripts, scheme, thresholds
        )
        schemes[scheme]["validation"] = cascade_summary(
            y_true, predictions, mask
        )

    eligible = [
        scheme for scheme in THRESHOLD_SCHEMES
        if schemes[scheme]["validation"]["automatic_count"] > 0
        and schemes[scheme]["validation"]["automatic_error_rate"]
        <= MAX_VALIDATION_AUTO_ERROR_RATE
    ]
    if not eligible:
        selected = "global"
        schemes["global"]["thresholds"] = {"all": 1.0}
        schemes["global"]["validation"] = cascade_summary(
            y_true, predictions, [False] * len(predictions)
        )
    else:
        selected = max(
            eligible,
            key=lambda scheme: (
                schemes[scheme]["validation"]["automatic_count"],
                -schemes[scheme]["validation"]["automatic_errors"],
                -THRESHOLD_SCHEMES.index(scheme)
            )
        )

    return selected, schemes


def main():
    data = pd.read_csv(DATA_PATH)
    train, validation, test = make_splits(data)
    dataset_scripts = [detect_writing_format(text) for text in data["text"]]
    confusion = confusion_matrix(
        data["format"], dataset_scripts, labels=FORMATS
    )
    results = {
        "seed": RANDOM_SEED,
        "split_sizes": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
            "training_only_additions": int(
                (data["id"] > ORIGINAL_DATASET_ROWS).sum()
            )
        },
        "script_detection": {
            "method": "app.script.detect_writing_format",
            "examples": len(data),
            "correct": int(
                sum(
                    predicted == actual
                    for predicted, actual in zip(
                        dataset_scripts, data["format"]
                    )
                )
            ),
            "accuracy": float(
                sum(
                    predicted == actual
                    for predicted, actual in zip(
                        dataset_scripts, data["format"]
                    )
                ) / len(data)
            ),
            "labels": FORMATS,
            "confusion_matrix": confusion.tolist()
        },
        "threshold_selection": {
            "criterion": (
                "Select thresholds on validation only to maximize automatic "
                "coverage with observed automatic error at or below 10%. "
                "Compare one global threshold, thresholds per predicted "
                "class, and thresholds per detected writing format; pick the "
                "scheme with the most automatic decisions, then fewest "
                "errors, then the simpler scheme."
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
    test_scripts = [detect_writing_format(text) for text in test["text"]]
    validation_labels = validation["label"].to_numpy()
    validation_scripts = [
        detect_writing_format(text) for text in validation["text"]
    ]
    validation_metrics = {}

    for variant in VARIANTS:
        model = build_model(variant)
        model.fit(train["text"], train["label"])
        validation_predictions = list(model.predict(validation["text"]))
        validation_confidence = [
            float(value)
            for value in model.predict_proba(validation["text"]).max(axis=1)
        ]
        selected_scheme, schemes = select_scheme(
            validation_labels,
            validation_predictions,
            validation_confidence,
            validation_scripts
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
                    [
                        predicted
                        for predicted, script in zip(
                            validation_predictions, validation["format"]
                        )
                        if script == writing_format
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
                [
                    predicted
                    for predicted, script in zip(
                        validation_predictions, validation["format"]
                    )
                    if script == writing_format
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
            "selected_scheme": selected_scheme,
            "selected_thresholds": schemes[selected_scheme]["thresholds"],
            "schemes": schemes
        }

    # Select model variant using validation only: strongest weakest-format
    # macro F1 first, then overall macro F1 as a tie-breaker.
    selected_variant = max(
        VARIANTS,
        key=lambda name: (
            validation_metrics[name][1],
            validation_metrics[name][0]
        )
    )
    results["selected_model"] = selected_variant

    for variant in VARIANTS:
        model = build_model(variant)
        fit_data = pd.concat([train, validation])
        model.fit(fit_data["text"], fit_data["label"])
        test_predictions = list(model.predict(test["text"]))
        test_confidence = [
            float(value)
            for value in model.predict_proba(test["text"]).max(axis=1)
        ]
        results["models"][variant] = metrics_for(
            test["label"].to_numpy(),
            test_predictions,
            test_formats
        )
        selection = results["threshold_selection"]["models"][variant]
        by_scheme = {}
        for scheme_name in THRESHOLD_SCHEMES:
            scheme = selection["schemes"][scheme_name]
            thresholds = scheme["thresholds"]
            if scheme_name == "global":
                thresholds = thresholds["all"]
            scheme_mask = automatic_mask(
                test_predictions,
                test_confidence,
                test_scripts,
                scheme_name,
                thresholds
            )
            by_scheme[scheme_name] = {
                "thresholds": scheme["thresholds"],
                **cascade_summary(
                    test["label"].to_numpy(),
                    test_predictions,
                    scheme_mask
                )
            }
        results["models"][variant]["test_cascade_by_scheme"] = by_scheme
        selected_thresholds = selection["selected_thresholds"]
        if selection["selected_scheme"] == "global":
            selected_thresholds = selected_thresholds["all"]
        mask = automatic_mask(
            test_predictions,
            test_confidence,
            test_scripts,
            selection["selected_scheme"],
            selected_thresholds
        )
        cascade = {
            "scheme": selection["selected_scheme"],
            "thresholds": selection["selected_thresholds"],
            **cascade_summary(
                test["label"].to_numpy(), test_predictions, mask
            ),
            "by_script": {
                script: cascade_summary(
                    [label for label, s in zip(test["label"], test_scripts)
                     if s == script],
                    [pred for pred, s in zip(test_predictions, test_scripts)
                     if s == script],
                    [auto for auto, s in zip(mask, test_scripts)
                     if s == script]
                )
                for script in FORMATS
            }
        }
        results["models"][variant]["test_cascade"] = cascade
        results["test_errors"][variant] = [
            {
                "id": int(row.id),
                "format": row.format,
                "text": row.text,
                "true_label": row.label,
                "predicted_label": test_predictions[index],
                "confidence": test_confidence[index],
                "automatic": mask[index]
            }
            for index, row in enumerate(test.itertuples(index=False))
            if row.label != test_predictions[index]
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

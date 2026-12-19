
import pandas as pd

import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

# 1. Load dataset
df = pd.read_csv("data/dataset.csv")

X = df["text"]
y = df["label"]


# 2. Split dataset while preserving label-format combinations

split_groups = (
    df["label"].astype(str) + "_" +
    df["format"].astype(str)
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=split_groups
)

# 3. Combine word and character features
features = FeatureUnion([
    (
        "word",
        TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            max_features=10000,
            sublinear_tf=True
        )
    ),
    (
        "char",
        TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 5),
            max_features=15000,
            sublinear_tf=True
        )
    )
])

# 4. Build classifier
model = Pipeline([
    ("features", features),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ))
])

# 5. Train
model.fit(X_train, y_train)

# Save the complete trained pipeline
joblib.dump(model, "models/classifier.joblib")

print("\nModel saved successfully!")

# 6. Predict
y_pred = model.predict(X_test)

# 7. Evaluate
print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, y_pred, labels=model.classes_))

print("\nCLASS ORDER")
print(model.classes_)


# 8. Evaluation by format

test_results = df.loc[X_test.index, ["id", "text", "format"]].copy()
test_results["true_label"] = y_test
test_results["predicted_label"] = y_pred

print("\nEVALUATION BY FORMAT")

for fmt in ["french", "arabic", "arabizi"]:

    subset = test_results[test_results["format"] == fmt]

    print(f"\n--- {fmt.upper()} ---")

    print(
        classification_report(
            subset["true_label"],
            subset["predicted_label"],
            labels=model.classes_,
            zero_division=0
        )
    )

    # Acceptable posts incorrectly flagged for moderation
    acceptable = subset[subset["true_label"] == "acceptable"]

    if len(acceptable) > 0:
        false_positive_rate = (
            acceptable["predicted_label"] != "acceptable"
        ).mean()

        print(
            f"Acceptable false-positive rate: "
            f"{false_positive_rate:.2%}"
        )


# 9. Inspect prediction confidence

probabilities = model.predict_proba(X_test)

test_results["confidence"] = probabilities.max(axis=1)

errors = test_results[
    test_results["true_label"] != test_results["predicted_label"]
].copy()

print("\nCLASSIFICATION ERRORS WITH CONFIDENCE")

if errors.empty:
    print("No errors found.")
else:
    print(
        errors[
            [
                "id",
                "format",
                "text",
                "true_label",
                "predicted_label",
                "confidence"
            ]
        ].to_string(index=False)
    )

print("\nCONFIDENCE SUMMARY")

print(
    test_results.groupby(
        test_results["true_label"] == test_results["predicted_label"]
    )["confidence"].describe()
)

# 10. Simulate human-review thresholds

print("\nHUMAN REVIEW THRESHOLD ANALYSIS")

thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70]

for threshold in thresholds:

    needs_review = test_results["confidence"] < threshold

    review_count = needs_review.sum()
    automatic_count = len(test_results) - review_count

    automatic_errors = (
        (test_results["true_label"] != test_results["predicted_label"])
        & (~needs_review)
    ).sum()

    print(
        f"Threshold: {threshold:.2f} | "
        f"Human review: {review_count}/{len(test_results)} | "
        f"Automatic decisions: {automatic_count} | "
        f"Automatic errors: {automatic_errors}"
    )



import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("data/dataset.csv")

X = df["text"]
y = df["label"]

# Preserve all label-format combinations
groups = df["label"] + "_" + df["format"]

# First: separate final test set (20%)
X_dev, X_test, y_dev, y_test, groups_dev, groups_test = (
    train_test_split(
        X, y, groups,
        test_size=0.20,
        random_state=42,
        stratify=groups
    )
)

# Second: separate validation set (20% of total)
X_train, X_val, y_train, y_val = train_test_split(
    X_dev,
    y_dev,
    test_size=0.25,
    random_state=42,
    stratify=groups_dev
)

# Build the model
features = FeatureUnion([
    ("word", TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=10000,
        sublinear_tf=True
    )),
    ("char", TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        max_features=15000,
        sublinear_tf=True
    ))
])

model = Pipeline([
    ("features", features),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ))
])

# Train only on training data
model.fit(X_train, y_train)

# Evaluate confidence on validation data
probabilities = model.predict_proba(X_val)
predictions = model.predict(X_val)
confidence = probabilities.max(axis=1)

print("DATASET SPLIT")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Final test:", len(X_test))

print("\nVALIDATION THRESHOLD ANALYSIS")

for threshold in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70]:

    needs_review = confidence < threshold

    errors = (predictions != y_val.to_numpy())

    automatic_errors = (errors & ~needs_review).sum()

    print(
        f"Threshold: {threshold:.2f} | "
        f"Review: {needs_review.sum()}/{len(X_val)} | "
        f"Automatic errors: {automatic_errors}"
    )

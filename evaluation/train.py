import joblib
import pandas as pd

from evaluation.evaluate_models import make_splits
from evaluation.modeling import build_model


DATA_PATH = "data/dataset.csv"
MODEL_PATH = "models/classifier.joblib"
MODEL_VARIANT = "word_char"


def main():
    data = pd.read_csv(DATA_PATH)
    train, validation, test = make_splits(data)
    fit_data = pd.concat([train, validation])

    model = build_model(MODEL_VARIANT)
    model.fit(fit_data["text"], fit_data["label"])
    joblib.dump(model, MODEL_PATH)

    print(f"Saved {MODEL_VARIANT} classifier to {MODEL_PATH}.")
    print(
        f"Training examples: {len(fit_data)} "
        f"(held-out test examples not used: {len(test)})."
    )


if __name__ == "__main__":
    main()

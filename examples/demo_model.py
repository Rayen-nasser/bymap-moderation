import sys
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Load the trained model
model = joblib.load("models/classifier.joblib")

# New posts that the model has never seen
posts = [
    "Le magasin est ouvert aujourd'hui.",
    "Envoyez de l'argent pour recevoir un cadeau garanti.",
    "PROMO ! Achetez maintenant ! PROMO !",
    "Votre service est vraiment mauvais."
]

# Predict labels
predictions = model.predict(posts)

# Get confidence scores
probabilities = model.predict_proba(posts)

# Display results
for post, prediction, probability in zip(
    posts, predictions, probabilities
):
    confidence = max(probability)

    print("\nPost:", post)
    print("Prediction:", prediction)
    print(f"Confidence: {confidence:.2f}")
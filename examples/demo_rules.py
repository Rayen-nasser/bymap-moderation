
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.rules import check_rules


examples = [
    "Vente téléphone, 300 DT, contactez-moi.",
    "Promotion: livraison gratuite aujourd'hui.",
    "Envoyez de l'argent pour recevoir un cadeau garanti."
]

for text in examples:
    result = check_rules(text)

    print("\nPost:", text)
    print("Result:", result)

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.moderation import moderate_text

posts = [
    "Le magasin est ouvert aujourd'hui.",
    "Envoyez de l'argent pour recevoir un cadeau garanti.",
    "PROMO ! Achetez maintenant ! PROMO !",
    "Votre service est vraiment mauvais."
]

for post in posts:
    result = moderate_text(post)

    print("\nPost:", post)
    print("Result:", result)
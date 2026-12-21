import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).parent
OUTPUT_DIR = ROOT / "synthetic_samples"
MANIFEST_PATH = OUTPUT_DIR / "references.csv"
FONT_PATH = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")

SAMPLES = [
    {
        "filename": "01_french_poster.png",
        "language": "french",
        "text": "PROMOTION\nHuile d'olive locale\nLivraison a Sidi Bouzid",
        "background": (250, 239, 211),
        "foreground": (34, 57, 48),
        "font_size": 48
    },
    {
        "filename": "02_french_offer.png",
        "language": "french",
        "text": "COURS DE SOUTIEN\nMaths et physique\nPremier cours gratuit",
        "background": (227, 239, 250),
        "foreground": (25, 52, 94),
        "font_size": 46
    },
    {
        "filename": "03_french_dark.png",
        "language": "french",
        "text": "OUVERT AUJOURD'HUI\nCafe du centre\nDe 8h a 20h",
        "background": (39, 43, 58),
        "foreground": (255, 236, 160),
        "font_size": 44
    },
    {
        "filename": "04_french_edge.png",
        "language": "french",
        "text": "Vente de livres\nPrix reduits",
        "background": (247, 247, 247),
        "foreground": (26, 26, 26),
        "font_size": 38,
        "edge_aligned": True
    },
    {
        "filename": "05_french_small.png",
        "language": "french",
        "text": "Marche local\nFruits frais\nBienvenue",
        "background": (238, 247, 233),
        "foreground": (38, 84, 49),
        "font_size": 17,
        "size": (420, 180)
    },
    {
        "filename": "06_arabizi_offer.png",
        "language": "arabizi",
        "text": "salem, 3andi promo\nzit zitoun beldi\nlivraison disponible",
        "background": (254, 228, 213),
        "foreground": (100, 43, 33),
        "font_size": 43
    },
    {
        "filename": "07_arabizi_service.png",
        "language": "arabizi",
        "text": "Cours anglais\npour enfants\nprix raisonnable",
        "background": (227, 243, 244),
        "foreground": (18, 83, 91),
        "font_size": 44
    },
    {
        "filename": "08_arabizi_edge.png",
        "language": "arabizi",
        "text": "7aja jdida\nsoumha behi",
        "background": (255, 250, 220),
        "foreground": (65, 53, 24),
        "font_size": 38,
        "edge_aligned": True
    },
    {
        "filename": "09_arabic_poster.png",
        "language": "arabic",
        "text": "عرض اليوم\nتخفيضات على زيت الزيتون",
        "background": (238, 229, 248),
        "foreground": (63, 38, 94),
        "font_size": 48,
        "rtl": True
    },
    {
        "filename": "10_arabic_offer.png",
        "language": "arabic",
        "text": "نحب نبيع دراجة\nبحالة باهية ب 120 دينار",
        "background": (224, 240, 222),
        "foreground": (34, 82, 42),
        "font_size": 44,
        "rtl": True
    }
]


def main():
    if not FONT_PATH.exists():
        raise FileNotFoundError(
            f"DejaVu Sans was not found at {FONT_PATH}. "
            "Set FONT_PATH to an installed Arabic-capable font."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    references = []

    for sample in SAMPLES:
        width, height = sample.get("size", (1000, 400))
        image = Image.new("RGB", (width, height), sample["background"])
        draw = ImageDraw.Draw(image)
        font = ImageFont.truetype(FONT_PATH, sample["font_size"])
        lines = sample["text"].splitlines()
        line_height = sample["font_size"] + 20
        top = 4 if sample.get("edge_aligned") else (
            height - len(lines) * line_height
        ) // 2
        right_to_left = sample.get("rtl", False)

        for index, line in enumerate(lines):
            position = (
                (width - 4, top + index * line_height)
                if right_to_left
                else (4 if sample.get("edge_aligned") else width // 2,
                      top + index * line_height)
            )
            draw.text(
                position,
                line,
                fill=sample["foreground"],
                font=font,
                anchor="rt" if right_to_left else (
                    "lt" if sample.get("edge_aligned") else "mt"
                ),
                direction="rtl" if right_to_left else "ltr",
                language="ar" if right_to_left else None
            )

        image.save(OUTPUT_DIR / sample["filename"])
        references.append({
            "filename": sample["filename"],
            "language": sample["language"],
            "reference_text": sample["text"].replace("\n", " ")
        })

    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["filename", "language", "reference_text"],
            lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(references)

    print(f"Generated {len(references)} synthetic OCR images in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

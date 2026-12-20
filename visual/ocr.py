
from pathlib import Path

import pytesseract
from pytesseract import Output
from PIL import Image, ImageOps, ImageEnhance


def preprocess_image(image, method="original"):
    image = ImageOps.grayscale(image)

    # Enlarge image
    image = image.resize(
        (image.width * 2, image.height * 2)
    )

    if method == "enhanced":
        image = ImageEnhance.Contrast(image).enhance(2)

    elif method == "binary":
        image = ImageEnhance.Contrast(image).enhance(2)
        image = image.point(
            lambda pixel: 255 if pixel > 120 else 0
        )

    return image


def extract_text(image_path: str, language="fra+ara+eng"):

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    with Image.open(image_path) as original:

        original = ImageOps.exif_transpose(original).convert("RGB")

        methods = ["original", "enhanced", "binary"]
        modes = [3, 6, 11]

        best_result = None
        best_confidence = -1

        attempts = []

        for method in methods:

            processed = preprocess_image(
                original.copy(),
                method
            )

            for psm in modes:

                data = pytesseract.image_to_data(
                    processed,
                    lang=language,
                    config=f"--oem 3 --psm {psm}",
                    output_type=Output.DICT
                )

                words = []
                confidences = []

                for word, confidence in zip(
                    data["text"],
                    data["conf"]
                ):

                    word = word.strip()

                    try:
                        confidence = float(confidence)
                    except ValueError:
                        continue

                    if word and confidence >= 0:
                        words.append(word)
                        confidences.append(confidence)

                if not words:
                    continue

                average = sum(confidences) / len(confidences)

                candidate = {
                    "text": " ".join(words),
                    "confidence": round(average, 2),
                    "preprocessing": method,
                    "psm": psm
                }

                attempts.append(candidate)

                if average > best_confidence:
                    best_confidence = average
                    best_result = candidate

        return {
            "image": str(image_path),
            "extracted_text": (
                best_result["text"] if best_result else ""
            ),
            "confidence": (
                best_result["confidence"] if best_result else 0
            ),
            "preprocessing": (
                best_result["preprocessing"] if best_result else None
            ),
            "psm": best_result["psm"] if best_result else None,
            "attempts": attempts
        }

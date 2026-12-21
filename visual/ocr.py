
from io import BytesIO
from pathlib import Path
import re

import cv2
import numpy as np
import pytesseract
from pytesseract import Output
from PIL import Image, ImageOps, ImageEnhance

MAX_IMAGE_PIXELS = 12_000_000
SUPPORTED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}


class UnsupportedImageFormatError(ValueError):
    pass


class ImageTooLargeError(ValueError):
    pass


def preprocess_image(image, method="original"):
    image = ImageOps.grayscale(image)
    padding = max(12, round(min(image.size) * 0.02))
    image = ImageOps.expand(image, border=padding, fill=255)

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
    elif method != "original":
        raise ValueError(f"Unsupported preprocessing method: {method}")

    return image


def _arabic_text_bands(image):
    pixels = np.asarray(image.convert("RGB"))
    grayscale = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    threshold, binary = cv2.threshold(
        grayscale,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    border = np.concatenate((
        grayscale[0, :],
        grayscale[-1, :],
        grayscale[:, 0],
        grayscale[:, -1]
    ))
    if float(np.median(border)) > threshold:
        foreground = cv2.bitwise_not(binary)
    else:
        foreground = binary

    row_counts = np.count_nonzero(foreground, axis=1)
    minimum_pixels = max(2, round(image.width * 0.005))
    active_rows = np.flatnonzero(row_counts > minimum_pixels)
    if not len(active_rows):
        return []

    gap_limit = max(2, round(image.height * 0.02))
    groups = [[int(active_rows[0])]]
    for row in active_rows[1:]:
        row = int(row)
        if row - groups[-1][-1] > gap_limit:
            groups.append([row])
        else:
            groups[-1].append(row)

    return [(group[0], group[-1] + 1) for group in groups]


def _read_arabic_text_bands(image):
    bands = _arabic_text_bands(image)
    if len(bands) < 2:
        return []

    lines = []
    for top, bottom in bands:
        band_height = bottom - top
        crop_top = max(0, top - round(band_height * 0.6))
        crop_bottom = min(
            image.height,
            bottom + round(band_height * 0.4)
        )
        crop = image.crop((0, crop_top, image.width, crop_bottom))
        scale = 2 if crop.width * crop.height <= 3_000_000 else 1
        if scale > 1:
            crop = crop.resize(
                (crop.width * scale, crop.height * scale)
            )

        data = pytesseract.image_to_data(
            crop,
            lang="ara",
            config="--oem 3 --psm 11",
            output_type=Output.DICT
        )
        words = []
        confidences = []
        for word, confidence in zip(data["text"], data["conf"]):
            word = word.strip()
            try:
                confidence = float(confidence)
            except ValueError:
                continue
            if word and confidence >= 0:
                words.append(word)
                confidences.append(confidence)

        if not confidences:
            continue
        text = " ".join(words)
        if not re.search(r"[\u0600-\u06ff]", text):
            continue
        confidence = sum(confidences) / len(confidences)
        if confidence >= 60:
            lines.append({
                "top": top,
                "text": text,
                "confidence": confidence
            })

    return lines


def _merge_arabic_lines(result, image):
    if not re.search(r"[\u0600-\u06ff]", result["text"]):
        return result

    detected_lines = _read_arabic_text_bands(image)
    if not detected_lines:
        return result

    base_lines = result["line_records"]
    unmatched_base = list(base_lines)
    extra_lines = []

    for detected in detected_lines:
        match = next(
            (
                line for line in unmatched_base
                if line["text"] == detected["text"]
            ),
            None
        )
        if match:
            unmatched_base.remove(match)
        else:
            extra_lines.append(detected)

    base_arabic_words = re.findall(r"[\u0600-\u06ff]+", result["text"])
    combined_arabic_words = base_arabic_words + [
        word
        for line in extra_lines
        for word in re.findall(r"[\u0600-\u06ff]+", line["text"])
    ]
    if len(combined_arabic_words) <= len(base_arabic_words):
        return result

    records = sorted(base_lines + extra_lines, key=lambda line: line["top"])
    result["text"] = "\n".join(line["text"] for line in records)
    result["confidence"] = round(
        sum(line["confidence"] for line in records) / len(records),
        2
    )
    result["preprocessing"] = "arabic-line-segmentation"
    result["psm"] = 11
    return result


def _extract_text(image, image_name, language):
    if image.width * image.height > MAX_IMAGE_PIXELS:
        raise ImageTooLargeError(
            f"Image exceeds the {MAX_IMAGE_PIXELS:,}-pixel limit."
        )

    image = ImageOps.exif_transpose(image).convert("RGB")

    try:
        orientation = pytesseract.image_to_osd(
            image,
            output_type=Output.DICT
        )
    except pytesseract.TesseractError:
        orientation = {}

    rotate = int(orientation.get("rotate", 0))
    orientation_confidence = float(orientation.get("orientation_conf", 0))
    if rotate and orientation_confidence >= 8:
        image = image.rotate(-rotate, expand=True)

    methods = ["original", "enhanced", "binary"]
    modes = [3, 6, 11]
    best_result = None
    best_confidence = -1
    attempts = []
    configurations = [("raw", 6)]
    configurations.extend(
        (method, psm) for method in methods for psm in modes
    )

    padding = max(12, round(min(image.size) * 0.02))
    for method, psm in configurations:
        processed = (
            image if method == "raw"
            else preprocess_image(image.copy(), method)
        )
        data = pytesseract.image_to_data(
            processed,
            lang=language,
            config=f"--oem 3 --psm {psm}",
            output_type=Output.DICT
        )

        lines = {}
        confidences = []

        for index, (word, confidence) in enumerate(zip(
            data["text"],
            data["conf"]
        )):
            word = word.strip()

            try:
                confidence = float(confidence)
            except ValueError:
                continue

            if not word or confidence < 0:
                continue

            line_key = (
                data["block_num"][index],
                data["par_num"][index],
                data["line_num"][index]
            )
            line = lines.setdefault(
                line_key,
                {
                    "words": [],
                    "top": (
                        data.get("top", [0] * len(data["text"]))[index]
                        if method == "raw"
                        else (
                            data.get("top", [0] * len(data["text"]))[index]
                            / 2 - padding
                        )
                    ),
                    "confidences": []
                }
            )
            line["words"].append(word)
            line["confidences"].append(confidence)
            confidences.append(confidence)

        if not confidences:
            continue

        line_records = sorted([
            {
                "top": line["top"],
                "text": " ".join(line["words"]),
                "confidence": (
                    sum(line["confidences"]) / len(line["confidences"])
                )
            }
            for line in lines.values()
        ], key=lambda line: line["top"])
        text = "\n".join(line["text"] for line in line_records)
        average = sum(confidences) / len(confidences)
        candidate = {
            "text": text,
            "confidence": round(average, 2),
            "preprocessing": method,
            "psm": psm,
            "line_records": line_records
        }
        attempts.append(candidate)

        if average > best_confidence:
            best_confidence = average
            best_result = candidate

    if best_result and "ara" in language.split("+"):
        best_result = _merge_arabic_lines(best_result, image)

    return {
        "image": image_name,
        "extracted_text": best_result["text"] if best_result else "",
        "confidence": best_result["confidence"] if best_result else 0,
        "preprocessing": best_result["preprocessing"] if best_result else None,
        "psm": best_result["psm"] if best_result else None,
        "attempts": attempts
    }


def extract_text_from_bytes(content: bytes, language="fra+ara+eng"):
    with Image.open(BytesIO(content)) as image:
        if image.format not in SUPPORTED_IMAGE_FORMATS:
            raise UnsupportedImageFormatError(
                f"Unsupported image format: {image.format or 'unknown'}."
            )
        return _extract_text(image, "<upload>", language)


def extract_text(image_path: str, language="fra+ara+eng"):
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    with Image.open(image_path) as image:
        if image.format not in SUPPORTED_IMAGE_FORMATS:
            raise UnsupportedImageFormatError(
                f"Unsupported image format: {image.format or 'unknown'}."
            )
        return _extract_text(image, str(image_path), language)

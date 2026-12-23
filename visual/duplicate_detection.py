"""Perceptual-hash duplicate detection for reused ByMap images.

Each image is described by three 64-bit difference hashes (dHash): the full
image and two central crops (90% and 80% of each dimension). The distance
between two images is the smallest Hamming distance over all hash pairs, which
makes the comparison tolerant to border crops while staying cheap.

``DUPLICATE_DISTANCE_THRESHOLD`` is justified empirically by
``python -m visual.evaluate_duplicates`` (see the report, section 5b).
"""

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


SUPPORTED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
DEFAULT_HASH_SIZE = 8
HASH_FRACTIONS = (1.0, 0.9, 0.8)

# Measured on the self-made evaluation set: every cropped/compressed variant
# was at distance <= 6, while distinct posters were at distance >= 7. Re-run
# visual.evaluate_duplicates after changing the hash implementation.
DUPLICATE_DISTANCE_THRESHOLD = 6


class UnsupportedImageFormatError(ValueError):
    pass


def compute_phash(
    image: Image.Image,
    hash_size: int = DEFAULT_HASH_SIZE
) -> str:
    """Return a ``hash_size ** 2``-bit dHash string for a PIL image."""

    if hash_size < 2:
        raise ValueError("hash_size must be at least 2.")

    image = ImageOps.exif_transpose(image).convert("L")
    image = image.resize(
        (hash_size + 1, hash_size),
        Image.Resampling.LANCZOS
    )
    pixels = np.asarray(image, dtype=np.int16)
    bits = pixels[:, 1:] > pixels[:, :-1]
    return "".join("1" if bit else "0" for bit in bits.flatten())


def crop_center(image: Image.Image, fraction: float) -> Image.Image:
    """Keep the central ``fraction`` of the image on both axes."""

    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1].")

    width, height = image.size
    dx = round(width * (1 - fraction) / 2)
    dy = round(height * (1 - fraction) / 2)
    return image.crop((dx, dy, width - dx, height - dy))


def compute_multiscale_hash(
    image: Image.Image,
    fractions: tuple = HASH_FRACTIONS
) -> tuple:
    """dHash for the full image and each central crop."""

    return tuple(
        compute_phash(crop_center(image, fraction))
        for fraction in fractions
    )


def hamming_distance(hash1: str, hash2: str) -> int:
    """Number of differing bits between two equal-length hash strings."""

    if len(hash1) != len(hash2):
        raise ValueError("Hashes must have the same length.")
    return sum(bit1 != bit2 for bit1, bit2 in zip(hash1, hash2))


def _load_image(image_source) -> Image.Image:
    if isinstance(image_source, (str, Path)):
        path = Path(image_source)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        with Image.open(path) as image:
            _check_format(image)
            return image.copy()

    if isinstance(image_source, (bytes, bytearray)):
        with Image.open(BytesIO(image_source)) as image:
            _check_format(image)
            return image.copy()

    if isinstance(image_source, Image.Image):
        return image_source.copy()

    raise TypeError("Unsupported image source type.")


def _check_format(image: Image.Image) -> None:
    if image.format and image.format not in SUPPORTED_IMAGE_FORMATS:
        raise UnsupportedImageFormatError(
            f"Unsupported image format: {image.format}."
        )


def get_image_hash(image_source) -> str:
    """Single dHash of the full image (path, raw bytes, or PIL image)."""

    return compute_phash(_load_image(image_source))


def get_multiscale_hash(image_source) -> tuple:
    """Full-image plus central-crop dHashes (path, bytes, or PIL image)."""

    return compute_multiscale_hash(_load_image(image_source))


def hash_distance(hashes_a: tuple, hashes_b: tuple) -> int:
    """Smallest Hamming distance across two sets of hashes."""

    return min(
        hamming_distance(hash_a, hash_b)
        for hash_a in hashes_a
        for hash_b in hashes_b
    )


def image_distance(image_a, image_b) -> int:
    """Multi-scale perceptual distance between two image sources."""

    return hash_distance(
        get_multiscale_hash(image_a),
        get_multiscale_hash(image_b)
    )


def is_duplicate(
    image_a,
    image_b,
    threshold: int = DUPLICATE_DISTANCE_THRESHOLD
) -> bool:
    """True when two images are identical or near-duplicates."""

    return image_distance(image_a, image_b) <= threshold

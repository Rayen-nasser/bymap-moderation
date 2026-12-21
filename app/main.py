
from typing import Literal

import pytesseract
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field, field_validator

from app.moderation import moderate_text
from visual.ocr import (
    ImageTooLargeError,
    UnsupportedImageFormatError,
    extract_text_from_bytes
)

MAX_IMAGE_BYTES = 10 * 1024 * 1024

app = FastAPI(
    title="ByMap Text Moderation API",
    description="API for moderating text posts and text extracted from images.",
    version="1.0.0"
)


class ModerationRequest(BaseModel):
    text: str = Field(
        min_length=1,
        description="The text post to moderate."
    )

    @field_validator("text")
    @classmethod
    def validate_text(cls, value):
        if not value.strip():
            raise ValueError("Text cannot be empty or contain only spaces.")
        return value.strip()


class ModerationResponse(BaseModel):
    label: Literal[
        "acceptable",
        "hateful_or_insulting",
        "scam_or_fraud",
        "spam"
    ]

    score: float | None
    deciding_step: Literal["rule", "model", "human_review"]
    reason: str
    needs_review: bool


@app.post(
    "/moderate/text",
    response_model=ModerationResponse
)
def moderate(request: ModerationRequest):

    result = moderate_text(request.text)

    return result


class ImageModerationResponse(ModerationResponse):
    extracted_text: str


@app.post(
    "/moderate/image",
    response_model=ImageModerationResponse
)
async def moderate_image(image: UploadFile = File(...)):
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(
            status_code=415,
            detail="Upload a supported image file."
        )

    content = await image.read(MAX_IMAGE_BYTES + 1)
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds the {MAX_IMAGE_BYTES // (1024 * 1024)} MB limit."
        )
    if not content:
        raise HTTPException(status_code=422, detail="Image file is empty.")

    try:
        ocr_result = extract_text_from_bytes(content)
    except UnsupportedImageFormatError as error:
        raise HTTPException(status_code=415, detail=str(error)) from error
    except ImageTooLargeError as error:
        raise HTTPException(status_code=413, detail=str(error)) from error
    except (
        Image.DecompressionBombError,
        UnidentifiedImageError,
        OSError
    ) as error:
        raise HTTPException(
            status_code=422,
            detail="The uploaded file is not a valid supported image."
        ) from error
    except (
        pytesseract.TesseractError,
        pytesseract.TesseractNotFoundError
    ) as error:
        raise HTTPException(
            status_code=503,
            detail="OCR is unavailable; image moderation could not be completed."
        ) from error

    extracted_text = ocr_result["extracted_text"].strip()
    if not extracted_text:
        raise HTTPException(
            status_code=422,
            detail="No readable text was detected in the image."
        )

    result = moderate_text(extracted_text)
    return {
        **result,
        "extracted_text": extracted_text
    }

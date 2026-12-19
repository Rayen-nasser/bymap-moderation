
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

from app.moderation import moderate_text


# Create the FastAPI application
app = FastAPI(
    title="ByMap Text Moderation API",
    description="API for moderating text posts.",
    version="1.0.0"
)


# Define the request structure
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


# Define the response structure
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


# Define the required endpoint
@app.post(
    "/moderate/text",
    response_model=ModerationResponse
)
def moderate(request: ModerationRequest):

    result = moderate_text(request.text)

    return result

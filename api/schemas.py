"""Pydantic schemas for the extraction API."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from src.config import MAX_INPUT_TEXT_LENGTH


class ExtractRequest(BaseModel):
    """Request body for POST /extract (JSON)."""

    text: str = Field(..., description="Fashion product description text.")

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        if value is None:
            raise ValueError("Field 'text' is required.")
        if not value.strip():
            raise ValueError("Text must not be empty or whitespace-only.")
        if len(value) > MAX_INPUT_TEXT_LENGTH:
            raise ValueError(
                f"Text exceeds maximum length of {MAX_INPUT_TEXT_LENGTH} characters."
            )
        return value


class ExtractResponse(BaseModel):
    """Structured product attributes extracted from description text."""

    category: list[str] = Field(default_factory=list)
    silhouette: list[str] = Field(default_factory=list)
    fabric: list[str] = Field(default_factory=list)
    neckline: list[str] = Field(default_factory=list)
    sleeve: list[str] = Field(default_factory=list)
    length: list[str] = Field(default_factory=list)
    embellishment: list[str] = Field(default_factory=list)
    color: list[str] = Field(default_factory=list)


class ExtractResultItem(ExtractResponse):
    """Single description extraction result (includes source text)."""

    text: str


class ExtractFileResponse(BaseModel):
    """Response when a PDF or TXT file is uploaded."""

    filename: str
    count: int
    results: list[ExtractResultItem]


class HealthResponse(BaseModel):
    """Response body for GET /health."""

    status: str
    model_loaded: bool

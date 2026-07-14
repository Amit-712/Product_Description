"""FastAPI application for product attribute extraction."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, status

from api.dependencies import get_extractor
from api.schemas import (
    ExtractFileResponse,
    ExtractRequest,
    ExtractResponse,
    ExtractResultItem,
    HealthResponse,
)
from src.file_loader import load_descriptions_from_upload
from src.inference import ProductAttributeExtractor

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the ML model once at startup."""
    logger.info("Loading ProductAttributeExtractor...")
    get_extractor()
    logger.info("Model loaded successfully.")
    yield


app = FastAPI(
    title="Product Attribute Extraction API",
    description=(
        "Extract fashion product attributes using a fine-tuned DistilBERT NER model. "
        "Send JSON text via POST /extract or upload a .pdf / .txt file via POST /extract/file."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health(extractor: ProductAttributeExtractor = Depends(get_extractor)) -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(status="ok", model_loaded=extractor is not None)


@app.post("/extract", response_model=ExtractResponse)
def extract_attributes(
    request: ExtractRequest,
    extractor: ProductAttributeExtractor = Depends(get_extractor),
) -> ExtractResponse:
    """Extract structured attributes from a single product description (JSON body)."""
    try:
        result = extractor.extract(request.text)
        return ExtractResponse(**result)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Extraction failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Attribute extraction failed.",
        ) from exc


@app.post("/extract/file", response_model=ExtractFileResponse)
async def extract_from_file(
    file: UploadFile = File(..., description="PDF or TXT file with product descriptions."),
    extractor: ProductAttributeExtractor = Depends(get_extractor),
) -> ExtractFileResponse:
    """Extract attributes from each description in an uploaded PDF or TXT file."""
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Uploaded file must have a filename.",
        )

    try:
        content = await file.read()
        descriptions = load_descriptions_from_upload(file.filename, content)

        results: list[ExtractResultItem] = []
        for description in descriptions:
            attributes = extractor.extract(description)
            results.append(ExtractResultItem(text=description, **attributes))

        return ExtractFileResponse(
            filename=file.filename,
            count=len(results),
            results=results,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("File extraction failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="File attribute extraction failed.",
        ) from exc

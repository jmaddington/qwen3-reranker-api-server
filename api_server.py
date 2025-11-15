#!/usr/bin/env python3
"""
Cohere-compatible Rerank API server using Qwen3-Reranker models
Implements the Cohere Rerank v2 API specification
"""

from fastapi import FastAPI, HTTPException, Header, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Union, Dict, Any
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import uuid
import time
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Qwen3 Reranker API",
    description="Cohere-compatible Rerank API using Qwen3-Reranker models",
    version="2.0.0"
)

# Global model cache
model_cache = {}

# Available models
AVAILABLE_MODELS = {
    "qwen-reranker-0.6b": "Qwen/Qwen3-Reranker-0.6B",
    "qwen-reranker-4b": "Qwen/Qwen3-Reranker-4B",
    "qwen-reranker-8b": "Qwen/Qwen3-Reranker-8B",
}

DEFAULT_MODEL = "qwen-reranker-4b"

# Pydantic models for request/response

class RerankRequest(BaseModel):
    """Cohere Rerank v2 API request format"""
    model: Optional[str] = Field(
        default=DEFAULT_MODEL,
        description="The identifier of the model to use"
    )
    query: str = Field(
        ...,
        description="The search query to compare documents against",
        min_length=1
    )
    documents: List[Union[str, Dict[str, Any]]] = Field(
        ...,
        description="A list of texts or objects to be compared to the query",
        min_items=1,
        max_items=1000
    )
    top_n: Optional[int] = Field(
        default=None,
        description="Limits the number of returned rerank results",
        ge=1
    )
    max_tokens_per_doc: Optional[int] = Field(
        default=512,
        description="Maximum tokens per document (will truncate if exceeded)",
        ge=1,
        le=4096
    )
    return_documents: Optional[bool] = Field(
        default=False,
        description="Whether to return the documents in the response"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "model": "qwen-reranker-4b",
                "query": "What is machine learning?",
                "documents": [
                    "Machine learning is a subset of AI.",
                    "The weather is sunny today.",
                    "Python is a programming language."
                ],
                "top_n": 3,
                "max_tokens_per_doc": 512
            }
        }


class RerankResult(BaseModel):
    """Individual rerank result"""
    index: int = Field(
        description="The index of the document in the original list"
    )
    relevance_score: float = Field(
        description="Relevance score in range [0, 1]",
        ge=0.0,
        le=1.0
    )
    document: Optional[Union[str, Dict[str, Any]]] = Field(
        default=None,
        description="The document text (if return_documents=True)"
    )


class ApiVersion(BaseModel):
    version: str = "2"


class BilledUnits(BaseModel):
    search_units: int = 1


class MetaInfo(BaseModel):
    api_version: ApiVersion
    billed_units: BilledUnits


class RerankResponse(BaseModel):
    """Cohere Rerank v2 API response format"""
    id: str = Field(
        description="Unique identifier for this rerank request"
    )
    results: List[RerankResult] = Field(
        description="Ranked list of documents with relevance scores"
    )
    meta: MetaInfo = Field(
        description="Metadata about the API call"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "id": "8f734bd2-2473-4f07-94e1-0d9f0e68ebfa",
                "results": [
                    {
                        "index": 0,
                        "relevance_score": 0.9845
                    },
                    {
                        "index": 2,
                        "relevance_score": 0.7234
                    }
                ],
                "meta": {
                    "api_version": {"version": "2"},
                    "billed_units": {"search_units": 1}
                }
            }
        }


class ErrorResponse(BaseModel):
    """Error response format"""
    message: str
    error_type: str


# Helper functions

def load_model(model_name: str):
    """Load model and tokenizer with caching"""
    # Map model name to actual model path
    model_path = AVAILABLE_MODELS.get(model_name)

    if not model_path:
        raise ValueError(f"Unknown model: {model_name}. Available models: {list(AVAILABLE_MODELS.keys())}")

    # Check cache
    if model_path in model_cache:
        logger.info(f"Using cached model: {model_path}")
        return model_cache[model_path]

    logger.info(f"Loading model: {model_path}")
    start_time = time.time()

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            cache_dir="./models",
            trust_remote_code=True
        )

        model = AutoModelForSequenceClassification.from_pretrained(
            model_path,
            cache_dir="./models",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16
        )

        # Move to appropriate device
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        model = model.to(device)
        model.eval()

        load_time = time.time() - start_time
        logger.info(f"Model loaded in {load_time:.2f}s on device: {device}")

        # Cache the model
        model_cache[model_path] = (tokenizer, model, device)

        return tokenizer, model, device

    except Exception as e:
        logger.error(f"Error loading model {model_path}: {str(e)}")
        raise


def normalize_score(raw_score: float, min_score: float = -5.0, max_score: float = 5.0) -> float:
    """
    Normalize raw model scores to [0, 1] range
    Uses sigmoid-like transformation for better distribution
    """
    # Clip to expected range
    clipped = max(min_score, min(max_score, raw_score))

    # Apply sigmoid transformation: 1 / (1 + e^(-x))
    normalized = 1 / (1 + torch.exp(torch.tensor(-clipped)).item())

    return round(normalized, 6)


def extract_text_from_document(doc: Union[str, Dict[str, Any]]) -> str:
    """Extract text from document (string or structured object)"""
    if isinstance(doc, str):
        return doc
    elif isinstance(doc, dict):
        # If it's a dict, try to find text field or convert to YAML-like format
        if 'text' in doc:
            return doc['text']
        else:
            # Convert dict to YAML-like string (Cohere recommendation)
            lines = []
            for key, value in doc.items():
                lines.append(f"{key}: {value}")
            return "\n".join(lines)
    else:
        return str(doc)


def rerank_documents(
    query: str,
    documents: List[Union[str, Dict[str, Any]]],
    model_name: str,
    top_n: Optional[int] = None,
    max_tokens: int = 512,
    return_documents: bool = False
) -> List[RerankResult]:
    """
    Rerank documents using the specified model
    """
    # Load model
    tokenizer, model, device = load_model(model_name)

    # Extract text from documents
    doc_texts = [extract_text_from_document(doc) for doc in documents]

    # Score each document
    scores = []

    for idx, doc_text in enumerate(doc_texts):
        # Tokenize
        inputs = tokenizer(
            query,
            doc_text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_tokens
        )

        # Move to device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # Get score
        with torch.no_grad():
            outputs = model(**inputs)
            raw_score = outputs.logits[0][0].item()

        scores.append((idx, raw_score))

    # Sort by score (descending)
    scores.sort(key=lambda x: x[1], reverse=True)

    # Apply top_n if specified
    if top_n is not None:
        scores = scores[:top_n]

    # Create results with normalized scores
    results = []
    for idx, raw_score in scores:
        result = RerankResult(
            index=idx,
            relevance_score=normalize_score(raw_score)
        )

        # Add document if requested
        if return_documents:
            result.document = documents[idx]

        results.append(result)

    return results


# API endpoints

@app.get("/", tags=["info"])
async def root():
    """Root endpoint - API information"""
    return {
        "name": "Qwen3 Reranker API",
        "version": "2.0.0",
        "description": "Cohere-compatible Rerank API using Qwen3-Reranker models",
        "endpoints": {
            "rerank": "/v2/rerank",
            "models": "/v2/models",
            "health": "/health"
        }
    }


@app.get("/health", tags=["info"])
async def health():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "loaded_models": list(model_cache.keys())
    }


@app.get("/v2/models", tags=["models"])
async def list_models():
    """List available models"""
    return {
        "models": [
            {
                "name": name,
                "model_path": path,
                "loaded": path in model_cache
            }
            for name, path in AVAILABLE_MODELS.items()
        ]
    }


@app.post("/v2/rerank", response_model=RerankResponse, tags=["rerank"])
async def rerank(
    request: RerankRequest,
    authorization: Optional[str] = Header(None)
):
    """
    Rerank documents by relevance to a query

    Compatible with Cohere Rerank v2 API format for use with LiteLLM.
    """
    try:
        logger.info(f"Rerank request: model={request.model}, query_len={len(request.query)}, docs={len(request.documents)}")

        # Validate model
        if request.model not in AVAILABLE_MODELS:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid model: {request.model}. Available models: {list(AVAILABLE_MODELS.keys())}"
            )

        # Perform reranking
        start_time = time.time()

        results = rerank_documents(
            query=request.query,
            documents=request.documents,
            model_name=request.model,
            top_n=request.top_n,
            max_tokens=request.max_tokens_per_doc,
            return_documents=request.return_documents
        )

        processing_time = time.time() - start_time
        logger.info(f"Reranking completed in {processing_time:.3f}s, returned {len(results)} results")

        # Create response
        response = RerankResponse(
            id=str(uuid.uuid4()),
            results=results,
            meta=MetaInfo(
                api_version=ApiVersion(version="2"),
                billed_units=BilledUnits(search_units=1)
            )
        )

        return response

    except ValueError as e:
        logger.error(f"Validation error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))

    except Exception as e:
        logger.error(f"Internal error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


# Startup event to preload default model
@app.on_event("startup")
async def startup_event():
    """
    Preload default model on startup
    Auto-download models if needed and HF_TOKEN is available
    """
    logger.info("Starting Qwen3 Reranker API Server")
    logger.info(f"Available models: {list(AVAILABLE_MODELS.keys())}")

    # Check if any models are downloaded
    from download_models import is_model_downloaded, download_model, get_hf_token

    models_available = []
    for model_name in ["0.6b", "4b", "8b"]:
        if is_model_downloaded(model_name):
            models_available.append(model_name)

    if models_available:
        logger.info(f"Found downloaded models: {', '.join(models_available)}")
    else:
        logger.warning("No models found locally")

        # Try to auto-download default model if HF_TOKEN is available
        hf_token = get_hf_token()
        if hf_token:
            logger.info("HF_TOKEN found in environment - attempting to download default model")
            logger.info(f"Downloading default model: {DEFAULT_MODEL.replace('qwen-reranker-', '')}...")

            try:
                model_size = DEFAULT_MODEL.replace("qwen-reranker-", "")
                success = download_model(model_size, cache_dir="./models", token=hf_token)

                if success:
                    logger.info(f"✓ Successfully downloaded {DEFAULT_MODEL}")
                else:
                    logger.error(f"✗ Failed to download {DEFAULT_MODEL}")
                    logger.error("API may not function correctly without models")
            except Exception as e:
                logger.error(f"Error during auto-download: {str(e)}")
                logger.error("API may not function correctly without models")
        else:
            logger.warning("No HF_TOKEN found in environment")
            logger.warning("Models must be downloaded manually:")
            logger.warning("  python download_models.py --token YOUR_HF_TOKEN")
            logger.warning("Or set HF_TOKEN environment variable and restart")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )

"""Single-tenant RAG API. Deploy privately; require an API key in production."""
import logging
import os
import tempfile
import time
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from src.api.safety import matches_key, read_bounded, safe_filename
from src.api.schemas import ChatRequest, ChatResponse, StatsResponse, UploadResponse
from src.config import config
from src.document_processor import DocumentProcessor
from src.rag_chain import RAGChain
from src.vector_store import VectorStoreManager

logger = logging.getLogger(__name__)
api_key = os.getenv("NEURO_API_KEY", "")
production = os.getenv("NEURO_ENV", "development").lower() == "production"
if production and len(api_key) < 32:
    raise RuntimeError("NEURO_API_KEY must contain at least 32 characters in production")

app = FastAPI(title="Neuro-Agent RAG API", description="Single-tenant document intelligence")
origins = [value.strip() for value in os.getenv("NEURO_CORS_ORIGINS", "").split(",") if value.strip()]
if origins:
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False,
                       allow_methods=["GET", "POST", "DELETE"], allow_headers=["Content-Type", "X-API-Key"])


def require_key(x_api_key: str | None = Header(default=None)):
    if api_key and not matches_key(api_key, x_api_key):
        raise HTTPException(status_code=401, detail="API key required")


doc_processor = DocumentProcessor()
vector_store = VectorStoreManager()
rag_chain = RAGChain(vector_store)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/upload", response_model=UploadResponse, dependencies=[Depends(require_key)])
def upload_file(file: UploadFile = File(...)):
    start = time.monotonic()
    try:
        name, suffix = safe_filename(file.filename or "", config.ALLOWED_EXTENSIONS)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        payload = read_bounded(file.file, config.MAX_UPLOAD_SIZE_MB * 1024 * 1024)
    except ValueError as exc:
        raise HTTPException(status_code=413 if "size limit" in str(exc) else 400,
                            detail=str(exc)) from exc
    try:
        with tempfile.TemporaryDirectory(prefix="neuro-upload-") as temp_dir:
            source = Path(temp_dir) / ("document" + suffix)
            source.write_bytes(payload)
            docs = (doc_processor.load_pdf(str(source)) if suffix == ".pdf"
                    else doc_processor.load_text(str(source)))
            for doc in docs:
                doc.metadata["source"] = name
            chunks = doc_processor.split_documents(docs)
            if not chunks:
                raise HTTPException(status_code=422, detail="No extractable text")
            if len(chunks) > 10000:
                raise HTTPException(status_code=413, detail="Document contains too many chunks")
            vector_store.add_documents(chunks)
    except HTTPException:
        raise
    except Exception:
        logger.exception("Document indexing failed")
        raise HTTPException(status_code=422, detail="Document could not be processed") from None
    return {"filename": name, "message": "File processed and indexed successfully",
            "chunks_added": len(chunks), "processing_time": time.monotonic() - start}


@app.post("/chat", response_model=ChatResponse, dependencies=[Depends(require_key)])
def chat(request: ChatRequest):
    start = time.monotonic()
    question = request.question.strip()
    if not question or len(question) > 2000:
        raise HTTPException(status_code=422, detail="Question must be 1–2000 characters")
    try:
        result = rag_chain.answer(question)
    except Exception:
        logger.exception("Answer generation failed")
        raise HTTPException(status_code=503, detail="Answer generation unavailable") from None
    return {"answer": result["answer"], "sources": result["sources"],
            "processing_time": time.monotonic() - start}


@app.get("/stats", response_model=StatsResponse, dependencies=[Depends(require_key)])
def get_stats():
    return {"document_count": vector_store.get_collection_stats()["document_count"]}


@app.delete("/reset", dependencies=[Depends(require_key)])
def reset_db():
    if os.getenv("NEURO_ALLOW_RESET", "").lower() != "true":
        raise HTTPException(status_code=403, detail="Reset is disabled by default")
    vector_store.delete_collection()
    return {"message": "Vector store reset successfully"}

"""
ResearchGPT: AI-Powered Research Assistant
For document analysis, information retrieval, and intelligent QA using RAG and LLMs.
"""

import os
import json
import asyncio
import uuid
import hashlib
from datetime import datetime
from typing import Dict, List, Any, Optional, Literal
from dataclasses import dataclass, field
from enum import Enum
from contextlib import asynccontextmanager
from io import BytesIO

from fastapi import FastAPI, HTTPException, BackgroundTasks, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn
import openai
from dotenv import load_dotenv
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime, Float, Boolean, JSON
from sqlalchemy.orm import declarative_base, sessionmaker
from prometheus_client import Counter, Histogram, Gauge, generate_latest
from fastapi.responses import Response

# Document processing
import tiktoken
from pypdf import PdfReader
from docx import Document as DocxDocument

# Vector store
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

load_dotenv()

app = FastAPI(
    title="ResearchGPT",
    description="AI-Powered Research Assistant for Document Analysis and QA",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///researchgpt.db")
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()

DOCUMENTS_PROCESSED = Counter('researchgpt_documents_processed_total', 'Documents processed', ['status'])
QUERIES_EXECUTED = Counter('researchgpt_queries_total', 'Queries executed', ['status'])
QUERY_LATENCY = Histogram('researchgpt_query_latency_seconds', 'Query latency')
ACTIVE_JOBS = Gauge('researchgpt_active_jobs', 'Active processing jobs')
VECTOR_STORE_SIZE = Gauge('researchgpt_vector_store_size', 'Vector store document count')


class DocumentStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class DocumentType(str, Enum):
    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"
    MD = "md"
    HTML = "html"


@dataclass
class Document:
    id: str
    filename: str
    file_type: DocumentType
    content: str
    chunks: List[Dict[str, Any]]
    metadata: Dict[str, Any]
    status: DocumentStatus = DocumentStatus.PENDING
    created_at: datetime = field(default_factory=datetime.now)
    processed_at: Optional[datetime] = None
    error: Optional[str] = None
    vector_ids: List[str] = field(default_factory=list)


@dataclass
class QueryResult:
    question: str
    answer: str
    sources: List[Dict[str, Any]]
    confidence: float
    tokens_used: int
    latency_ms: float


class DocumentUploadResponse(BaseModel):
    document_id: str
    status: str
    message: str


class QueryRequest(BaseModel):
    question: str
    document_ids: Optional[List[str]] = None
    top_k: int = 5
    temperature: float = 0.3
    model: str = "gpt-4o-mini"


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[Dict[str, Any]]
    confidence: float
    tokens_used: int
    latency_ms: float


class DocumentSearchRequest(BaseModel):
    query: str
    document_ids: Optional[List[str]] = None
    top_k: int = 10


class CollectionCreate(BaseModel):
    name: str
    description: Optional[str] = None


class CollectionResponse(BaseModel):
    id: str
    name: str
    description: Optional[str]
    document_count: int
    created_at: str


documents_db: Dict[str, Document] = {}
collections_db: Dict[str, Dict] = {}

chroma_client = None
embedding_model = None
openai_client = None


def get_openai_client():
    global openai_client
    if openai_client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if api_key:
            openai_client = openai.AsyncOpenAI(api_key=api_key)
    return openai_client


def get_chroma_client():
    global chroma_client
    if chroma_client is None:
        persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
        chroma_client = chromadb.PersistentClient(path=persist_dir, settings=Settings(anonymized_telemetry=False))
    return chroma_client


def get_embedding_model():
    global embedding_model
    if embedding_model is None:
        model_name = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        embedding_model = SentenceTransformer(model_name)
    return embedding_model


def get_collection(name: str = "default"):
    client = get_chroma_client()
    try:
        return client.get_collection(name)
    except:
        return client.create_collection(name, metadata={"hnsw:space": "cosine"})


def extract_text_from_pdf(file_bytes: bytes) -> str:
    reader = PdfReader(BytesIO(file_bytes))
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text


def extract_text_from_docx(file_bytes: bytes) -> str:
    doc = DocxDocument(BytesIO(file_bytes))
    text = ""
    for para in doc.paragraphs:
        text += para.text + "\n"
    return text


def extract_text_from_txt(file_bytes: bytes) -> str:
    return file_bytes.decode("utf-8", errors="ignore")


def chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[str]:
    encoder = tiktoken.get_encoding("cl100k_base")
    tokens = encoder.encode(text)

    chunks = []
    for i in range(0, len(tokens), chunk_size - chunk_overlap):
        chunk_tokens = tokens[i:i + chunk_size]
        chunk_text = encoder.decode(chunk_tokens)
        chunks.append(chunk_text)

    return chunks


async def process_document(doc_id: str):
    doc = documents_db.get(doc_id)
    if not doc:
        return

    ACTIVE_JOBS.inc()
    doc.status = DocumentStatus.PROCESSING

    try:
        chunks = chunk_text(doc.content)
        doc.chunks = [
            {"index": i, "text": chunk, "token_count": len(tiktoken.get_encoding("cl100k_base").encode(chunk))}
            for i, chunk in enumerate(chunks)
        ]

        collection = get_collection("documents")
        embedding_model = get_embedding_model()

        texts = [chunk["text"] for chunk in doc.chunks]
        embeddings = embedding_model.encode(texts).tolist()

        ids = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]
        metadatas = [
            {
                "document_id": doc_id,
                "filename": doc.filename,
                "chunk_index": i,
                "token_count": chunk["token_count"]
            }
            for i, chunk in enumerate(doc.chunks)
        ]

        collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas
        )

        doc.vector_ids = ids
        doc.status = DocumentStatus.COMPLETED
        doc.processed_at = datetime.now()

        VECTOR_STORE_SIZE.set(collection.count())
        DOCUMENTS_PROCESSED.labels(status="success").inc()

    except Exception as e:
        doc.status = DocumentStatus.FAILED
        doc.error = str(e)
        DOCUMENTS_PROCESSED.labels(status="error").inc()
    finally:
        ACTIVE_JOBS.dec()


async def retrieve_context(question: str, document_ids: Optional[List[str]], top_k: int) -> List[Dict[str, Any]]:
    collection = get_collection("documents")
    embedding_model = get_embedding_model()

    query_embedding = embedding_model.encode([question]).tolist()[0]

    where_filter = {}
    if document_ids:
        where_filter["document_id"] = {"$in": document_ids}

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where_filter if where_filter else None
    )

    sources = []
    if results["documents"]:
        for i, doc in enumerate(results["documents"][0]):
            sources.append({
                "text": doc,
                "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                "distance": results["distances"][0][i] if results["distances"] else 0,
                "id": results["ids"][0][i] if results["ids"] else ""
            })

    return sources


async def generate_answer(question: str, sources: List[Dict[str, Any]], temperature: float, model: str) -> tuple:
    client = get_openai_client()
    if not client:
        return "OpenAI API not configured. Please set OPENAI_API_KEY.", 0.0, 0

    context = "\n\n".join([f"Source {i+1}: {s['text']}" for i, s in enumerate(sources)])

    system_prompt = f"""You are a research assistant. Answer the question based on the provided sources.

    Guidelines:
    - Use only information from the sources
    - Cite sources using [Source X] format
    - If sources don't contain the answer, say so
    - Be concise but comprehensive
    - Include confidence level in your response"""

    user_prompt = f"""Question: {question}

    Sources:
    {context}

    Provide a well-cited answer."""

    try:
        response = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=temperature,
            max_tokens=1500
        )

        answer = response.choices[0].message.content
        tokens_used = response.usage.total_tokens

        confidence = 1.0 - min(s["distance"] for s in sources) if sources else 0.0

        return answer, confidence, tokens_used
    except Exception as e:
        return f"Error generating answer: {str(e)}", 0.0, 0


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_chroma_client()
    get_embedding_model()
    get_collection("documents")
    print("ResearchGPT started")
    yield
    print("ResearchGPT stopped")


app = FastAPI(
    title="ResearchGPT",
    description="AI-Powered Research Assistant for Document Analysis and QA",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {
        "name": "ResearchGPT",
        "version": "1.0.0",
        "description": "AI-Powered Research Assistant",
        "endpoints": {
            "upload": "/api/documents/upload",
            "documents": "/api/documents",
            "query": "/api/query",
            "search": "/api/search",
            "collections": "/api/collections",
            "analytics": "/api/analytics"
        }
    }


@app.get("/metrics")
async def metrics():
    return Response(content=generate_latest(), media_type="text/plain")


@app.post("/api/documents/upload", response_model=DocumentUploadResponse)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    collection: str = Form("default")
):
    file_bytes = await file.read()

    file_ext = file.filename.split(".")[-1].lower()
    file_type_map = {
        "pdf": DocumentType.PDF,
        "docx": DocumentType.DOCX,
        "txt": DocumentType.TXT,
        "md": DocumentType.MD,
        "html": DocumentType.HTML
    }
    file_type = file_type_map.get(file_ext, DocumentType.TXT)

    if file_type == DocumentType.PDF:
        content = extract_text_from_pdf(file_bytes)
    elif file_type == DocumentType.DOCX:
        content = extract_text_from_docx(file_bytes)
    else:
        content = extract_text_from_txt(file_bytes)

    doc_id = f"doc_{str(uuid.uuid4())[:8]}"

    doc = Document(
        id=doc_id,
        filename=file.filename,
        file_type=file_type,
        content=content,
        chunks=[],
        metadata={
            "original_filename": file.filename,
            "file_size": len(file_bytes),
            "collection": collection,
            "char_count": len(content),
            "word_count": len(content.split())
        }
    )

    documents_db[doc_id] = doc
    background_tasks.add_task(process_document, doc_id)

    return DocumentUploadResponse(
        document_id=doc_id,
        status=doc.status.value,
        message="Document uploaded and processing started"
    )


@app.get("/api/documents")
async def list_documents(
    status: Optional[DocumentStatus] = None,
    collection: Optional[str] = None,
    limit: int = 50
):
    filtered = list(documents_db.values())

    if status:
        filtered = [d for d in filtered if d.status == status]
    if collection:
        filtered = [d for d in filtered if d.metadata.get("collection") == collection]

    filtered.sort(key=lambda x: x.created_at, reverse=True)

    return {
        "documents": [
            {
                "id": d.id,
                "filename": d.filename,
                "file_type": d.file_type.value,
                "status": d.status.value,
                "chunk_count": len(d.chunks),
                "word_count": d.metadata.get("word_count", 0),
                "created_at": d.created_at.isoformat(),
                "processed_at": d.processed_at.isoformat() if d.processed_at else None,
                "error": d.error
            }
            for d in filtered[:limit]
        ],
        "total": len(filtered)
    }


@app.get("/api/documents/{document_id}")
async def get_document(document_id: str):
    doc = documents_db.get(document_id)
    if not doc:
        raise HTTPException(404, "Document not found")

    return {
        "id": doc.id,
        "filename": doc.filename,
        "file_type": doc.file_type.value,
        "content_preview": doc.content[:500] + "..." if len(doc.content) > 500 else doc.content,
        "chunks": doc.chunks[:5],
        "total_chunks": len(doc.chunks),
        "metadata": doc.metadata,
        "status": doc.status.value,
        "created_at": doc.created_at.isoformat(),
        "processed_at": doc.processed_at.isoformat() if doc.processed_at else None,
        "error": doc.error
    }


@app.delete("/api/documents/{document_id}")
async def delete_document(document_id: str):
    doc = documents_db.get(document_id)
    if not doc:
        raise HTTPException(404, "Document not found")

    if doc.vector_ids:
        collection = get_collection("documents")
        collection.delete(ids=doc.vector_ids)
        VECTOR_STORE_SIZE.set(collection.count())

    del documents_db[document_id]
    return {"message": "Document deleted", "document_id": document_id}


@app.post("/api/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    start_time = datetime.now()

    sources = await retrieve_context(request.question, request.document_ids, request.top_k)

    if not sources:
        return QueryResponse(
            question=request.question,
            answer="No relevant documents found. Please upload documents first.",
            sources=[],
            confidence=0.0,
            tokens_used=0,
            latency_ms=0
        )

    answer, confidence, tokens_used = await generate_answer(
        request.question, sources, request.temperature, request.model
    )

    latency_ms = (datetime.now() - start_time).total_seconds() * 1000

    QUERIES_EXECUTED.labels(status="success").inc()
    QUERY_LATENCY.observe(latency_ms / 1000)

    return QueryResponse(
        question=request.question,
        answer=answer,
        sources=sources,
        confidence=confidence,
        tokens_used=tokens_used,
        latency_ms=latency_ms
    )


@app.post("/api/search")
async def search(request: DocumentSearchRequest):
    sources = await retrieve_context(request.query, request.document_ids, request.top_k)

    return {
        "query": request.query,
        "results": [
            {
                "text": s["text"][:300] + "..." if len(s["text"]) > 300 else s["text"],
                "metadata": s["metadata"],
                "relevance_score": 1.0 - s["distance"],
                "chunk_id": s["id"]
            }
            for s in sources
        ],
        "total_results": len(sources)
    }


@app.post("/api/collections", response_model=CollectionResponse)
async def create_collection(request: CollectionCreate):
    collection_id = f"col_{str(uuid.uuid4())[:8]}"
    client = get_chroma_client()

    try:
        coll = client.create_collection(request.name, metadata={"description": request.description or ""})
        collections_db[collection_id] = {
            "id": collection_id,
            "name": request.name,
            "description": request.description,
            "chroma_name": request.name,
            "created_at": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(400, f"Collection creation failed: {str(e)}")

    return CollectionResponse(
        id=collection_id,
        name=request.name,
        description=request.description,
        document_count=0,
        created_at=collections_db[collection_id]["created_at"]
    )


@app.get("/api/collections")
async def list_collections():
    client = get_chroma_client()
    chroma_collections = client.list_collections()

    return {
        "collections": [
            {
                "id": f"col_{hashlib.md5(c.name.encode()).hexdigest()[:8]}",
                "name": c.name,
                "document_count": c.count(),
                "metadata": c.metadata
            }
            for c in chroma_collections
        ]
    }


@app.delete("/api/collections/{collection_name}")
async def delete_collection(collection_name: str):
    client = get_chroma_client()
    client.delete_collection(collection_name)
    return {"message": f"Collection {collection_name} deleted"}


@app.get("/api/analytics")
async def get_analytics():
    total_docs = len(documents_db)
    processed = sum(1 for d in documents_db.values() if d.status == DocumentStatus.COMPLETED)
    failed = sum(1 for d in documents_db.values() if d.status == DocumentStatus.FAILED)
    pending = sum(1 for d in documents_db.values() if d.status in [DocumentStatus.PENDING, DocumentStatus.PROCESSING])

    total_chunks = sum(len(d.chunks) for d in documents_db.values())
    total_words = sum(d.metadata.get("word_count", 0) for d in documents_db.values())

    by_type = {}
    for d in documents_db.values():
        by_type[d.file_type.value] = by_type.get(d.file_type.value, 0) + 1

    client = get_chroma_client()
    collections = client.list_collections()
    total_vectors = sum(c.count() for c in collections)

    return {
        "total_documents": total_docs,
        "processed": processed,
        "failed": failed,
        "pending": pending,
        "total_chunks": total_chunks,
        "total_words": total_words,
        "total_vectors": total_vectors,
        "by_file_type": by_type,
        "collections": len(collections)
    }


@app.get("/api/dashboard/summary")
async def dashboard_summary():
    client = get_chroma_client()
    collections = client.list_collections()

    return {
        "documents": len(documents_db),
        "vectors": sum(c.count() for c in collections),
        "collections": len(collections),
        "active_jobs": ACTIVE_JOBS._value.get() if hasattr(ACTIVE_JOBS, '_value') else 0,
        "queries_today": 0
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8007)

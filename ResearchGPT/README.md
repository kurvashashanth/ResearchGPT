# ResearchGPT 🔬

An AI-powered research assistant for document analysis, information retrieval, and intelligent question answering using RAG (Retrieval-Augmented Generation) and LLMs.

## Features

- **Multi-Format Document Support**: PDF, DOCX, TXT, Markdown, HTML
- **RAG Pipeline**: Automatic chunking, embedding, and vector storage
- **Semantic Search**: Vector-based similarity search with ChromaDB
- **Intelligent QA**: GPT-4o powered answers with source citations
- **Collections**: Organize documents into research collections
- **Async Processing**: Background document processing
- **Analytics Dashboard**: Processing stats and usage metrics
- **Prometheus Metrics**: Built-in monitoring

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  Documents  │────▶│  Chunking & │────▶│  Embeddings │
│  (PDF/DOCX/ │     │  Extraction │     │  (Sentence  │
│   TXT/MD)   │     │             │     │ Transformers)│
└─────────────┘     └─────────────┘     └─────────────┘
                                           │
                                           ▼
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Answer    │◀────│  LLM QA     │◀────│  Retrieval  │
│  Generation │     │  (GPT-4o)   │     │  (ChromaDB) │
└─────────────┘     └─────────────┘     └─────────────┘
```

## Installation

```bash
git clone https://github.com/kurvashashanth/ResearchGPT.git
cd ResearchGPT

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# Edit .env with your API keys
```

## Configuration

Create `.env` file:

```env
OPENAI_API_KEY=your_openai_key
DATABASE_URL=sqlite:///researchgpt.db
CHROMA_PERSIST_DIR=./chroma_db
EMBEDDING_MODEL=all-MiniLM-L6-v2
# Or: EMBEDDING_MODEL=text-embedding-3-small (requires OpenAI)
```

## Usage

### Start the Server

```bash
python main.py
```

Server runs at `http://localhost:8007`

API Documentation: `http://localhost:8007/docs`

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check |
| GET | `/metrics` | Prometheus metrics |
| POST | `/api/documents/upload` | Upload document |
| GET | `/api/documents` | List documents |
| GET | `/api/documents/{id}` | Get document details |
| DELETE | `/api/documents/{id}` | Delete document |
| POST | `/api/query` | Ask a question |
| POST | `/api/search` | Semantic search |
| POST | `/api/collections` | Create collection |
| GET | `/api/collections` | List collections |
| GET | `/api/analytics` | Analytics dashboard |
| GET | `/api/dashboard/summary` | Summary stats |

### Example: Upload a Document

```bash
curl -X POST http://localhost:8007/api/documents/upload \
  -F "file=@research_paper.pdf" \
  -F "collection=research"
```

Response:
```json
{
  "document_id": "doc_a1b2c3d4",
  "status": "pending",
  "message": "Document uploaded and processing started"
}
```

### Check Document Status

```bash
curl http://localhost:8007/api/documents/doc_a1b2c3d4
```

### Example: Ask a Question

```bash
curl -X POST http://localhost:8007/api/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What are the main findings of the climate change study?",
    "top_k": 5,
    "temperature": 0.3,
    "model": "gpt-4o-mini"
  }'
```

Response:
```json
{
  "question": "What are the main findings of the climate change study?",
  "answer": "Based on the documents, the main findings are: [Source 1] Global temperatures have risen 1.1°C since pre-industrial times. [Source 2] Sea levels are rising at 3.3mm per year. [Source 3] Extreme weather events have increased in frequency and intensity.",
  "sources": [
    {
      "text": "Global temperatures have risen 1.1°C since pre-industrial times...",
      "metadata": {"document_id": "doc_a1b2c3d4", "filename": "climate_study.pdf", "chunk_index": 3},
      "relevance_score": 0.92
    }
  ],
  "confidence": 0.92,
  "tokens_used": 450,
  "latency_ms": 1250
}
```

### Example: Semantic Search

```bash
curl -X POST http://localhost:8007/api/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "machine learning optimization techniques",
    "top_k": 10
  }'
```

### Example: Create a Collection

```bash
curl -X POST http://localhost:8007/api/collections \
  -H "Content-Type: application/json" \
  -d '{
    "name": "climate_research",
    "description": "Climate change research papers"
  }'
```

### Example: Upload to Collection

```bash
curl -X POST http://localhost:8007/api/documents/upload \
  -F "file=@paper.pdf" \
  -F "collection=climate_research"
```

### Query Specific Collection

```bash
curl -X POST http://localhost:8007/api/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the projected temperature rise by 2100?",
    "document_ids": ["doc_a1b2c3d4", "doc_e5f6g7h8"]
  }'
```

## Document Processing Pipeline

1. **Upload**: File received via multipart/form-data
2. **Extraction**: Text extracted based on file type
3. **Chunking**: Text split into ~1000 token chunks with 200 token overlap
4. **Embedding**: Sentence Transformers generate vector embeddings
5. **Storage**: Vectors stored in ChromaDB with metadata
6. **Indexing**: Document marked as completed

## Chunking Strategy

- **Chunk Size**: 1000 tokens (~750 words)
- **Overlap**: 200 tokens
- **Tokenizer**: cl100k_base (GPT-4 compatible)
- **Metadata**: Document ID, filename, chunk index, token count

## Embedding Models

| Model | Dimensions | Speed | Quality | Use Case |
|-------|------------|-------|---------|----------|
| `all-MiniLM-L6-v2` | 384 | Fast | Good | General purpose |
| `all-mpnet-base-v2` | 768 | Medium | Better | Higher accuracy |
| `text-embedding-3-small` | 1536 | Fast* | Best* | OpenAI (cost) |
| `text-embedding-3-large` | 3072 | Slow* | Best* | OpenAI (cost) |

*Requires OpenAI API

## Supported File Types

| Extension | Type | Parser |
|-----------|------|--------|
| `.pdf` | PDF | PyPDF |
| `.docx` | Word | python-docx |
| `.txt` | Plain Text | Native |
| `.md` | Markdown | Native |
| `.html` | HTML | Native |

## Project Structure

```
ResearchGPT/
├── main.py              # FastAPI application
├── requirements.txt     # Dependencies
├── .env.example         # Environment template
├── researchgpt.db       # SQLite database
├── chroma_db/           # ChromaDB vector store
└── README.md
```

## Deployment

### Docker

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "main.py"]
```

```bash
docker build -t researchgpt .
docker run -p 8007:8007 -v ./chroma_db:/app/chroma_db --env-file .env researchgpt
```

### With Persistent Storage

```yaml
# docker-compose.yml
version: '3.8'
services:
  researchgpt:
    build: .
    ports:
      - "8007:8007"
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - CHROMA_PERSIST_DIR=/data/chroma_db
    volumes:
      - chroma_data:/data/chroma_db
      - ./researchgpt.db:/app/researchgpt.db
volumes:
  chroma_data:
```

## Monitoring

Prometheus metrics at `/metrics`:

- `researchgpt_documents_processed_total` - Documents by status
- `researchgpt_queries_total` - Queries by status
- `researchgpt_query_latency_seconds` - Query latency
- `researchgpt_active_jobs` - Processing jobs
- `researchgpt_vector_store_size` - Vector count

## Cost Optimization

- Use local embeddings (Sentence Transformers) for free
- Limit `top_k` to 3-5 for most queries
- Use `gpt-4o-mini` for cost-effective QA
- Cache frequent queries
- Batch document uploads

## Extending

### Custom Chunking

```python
def custom_chunk(text: str, strategy: str = "semantic") -> List[str]:
    if strategy == "semantic":
        # Use spaCy for sentence boundaries
        pass
    elif strategy == "fixed":
        # Fixed token count
        pass
    return chunks
```

### Custom Retrieval

```python
async def hybrid_retrieve(query: str, top_k: int):
    # Combine vector + keyword search
    vector_results = await retrieve_context(query, None, top_k)
    keyword_results = await keyword_search(query, top_k)
    return merge_results(vector_results, keyword_results)
```

### Multi-Modal Support

```python
# Add image/table extraction
async def extract_multimodal(file_bytes: bytes):
    # Use vision models for charts/diagrams
    pass
```

## Contributing

1. Fork the repository
2. Create feature branch
3. Add tests
4. Run linting
5. Submit PR

## License

MIT License

## Author

**Kurva Shashanth** - [GitHub](https://github.com/kurvashashanth)

---

*ResearchGPT: Your AI research companion.*
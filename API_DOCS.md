# Qwen3 Reranker API Documentation

Cohere-compatible Rerank API v2 using Qwen3-Reranker models.

## Quick Start

### Start the Server

```bash
# Activate virtual environment
source venv/bin/activate

# Start the API server
python api_server.py
```

Server will start on `http://localhost:8000`

### Test the API

```bash
# Run the test suite
python test_api.py
```

## API Endpoints

### Health Check

```http
GET /health
```

Returns server health status and loaded models.

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2025-11-15T17:09:28.158781",
  "loaded_models": []
}
```

### List Models

```http
GET /v2/models
```

Lists all available reranker models.

**Response:**
```json
{
  "models": [
    {
      "name": "rerank-qwen-0.6b",
      "model_path": "Qwen/Qwen3-Reranker-0.6B",
      "loaded": false
    },
    ...
  ]
}
```

### Rerank Documents (Main Endpoint)

```http
POST /v2/rerank
```

Ranks documents by relevance to a query, compatible with Cohere's Rerank v2 API.

## Request Format

### Headers

```http
Content-Type: application/json
Authorization: Bearer <token>  # Optional
```

### Request Body

```json
{
  "model": "rerank-qwen-4b",
  "query": "What is machine learning?",
  "documents": [
    "Machine learning is a subset of AI...",
    "Python is a programming language...",
    "The weather is sunny today..."
  ],
  "top_n": 3,
  "max_tokens_per_doc": 512,
  "return_documents": false
}
```

### Parameters

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `model` | string | No | `rerank-qwen-4b` | Model identifier to use for reranking |
| `query` | string | Yes | - | The search query to compare documents against |
| `documents` | array | Yes | - | List of texts or objects to rank (max 1000) |
| `top_n` | integer | No | all | Limit number of returned results |
| `max_tokens_per_doc` | integer | No | 512 | Maximum tokens per document (truncates if exceeded) |
| `return_documents` | boolean | No | false | Whether to include documents in response |

### Structured Documents

Documents can be strings or objects. Objects will be converted to YAML-like format:

```json
{
  "documents": [
    {
      "title": "Document Title",
      "content": "Document content here",
      "category": "technology"
    }
  ]
}
```

## Response Format

```json
{
  "id": "8f734bd2-2473-4f07-94e1-0d9f0e68ebfa",
  "results": [
    {
      "index": 0,
      "relevance_score": 0.9845,
      "document": "Machine learning is..." // Only if return_documents=true
    },
    {
      "index": 2,
      "relevance_score": 0.7234
    }
  ],
  "meta": {
    "api_version": {
      "version": "2"
    },
    "billed_units": {
      "search_units": 1
    }
  }
}
```

### Response Fields

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Unique identifier for this request |
| `results` | array | Ranked list of documents |
| `results[].index` | integer | Original position in input documents array |
| `results[].relevance_score` | float | Relevance score in range [0, 1] |
| `results[].document` | string/object | Original document (if `return_documents=true`) |
| `meta` | object | Metadata about the API call |

## Available Models

### Qwen Models

| Model Name | Model Path | Size | Speed | Quality |
|------------|------------|------|-------|---------|
| `rerank-qwen-0.6b` | Qwen/Qwen3-Reranker-0.6B | 1.12 GB | Fastest | Good |
| `rerank-qwen-4b` | Qwen/Qwen3-Reranker-4B | 7.51 GB | Medium | Better |
| `rerank-qwen-8b` | Qwen/Qwen3-Reranker-8B | 15.27 GB | Slower | Best |

### Cohere-Compatible Aliases

For drop-in compatibility with Cohere API clients:

| Alias | Maps To | Notes |
|-------|---------|-------|
| `rerank-v3.5` | `rerank-qwen-8b` | Best quality model |
| `rerank-v3.0` | `rerank-qwen-4b` | Balanced performance |
| `rerank-english-v3.0` | `rerank-qwen-4b` | Same as v3.0 |
| `rerank-multilingual-v3.0` | `rerank-qwen-4b` | Supports 100+ languages |

## Usage Examples

### Python (requests)

```python
import requests

response = requests.post(
    "http://localhost:8000/v2/rerank",
    json={
        "model": "rerank-qwen-4b",
        "query": "best wireless headphones under $200",
        "documents": [
            "Sony WH-1000XM4 - $249.99",
            "Anker Soundcore Q30 - $79.99",
            "Samsung Galaxy Buds Pro - $199.99"
        ],
        "top_n": 2
    }
)

print(response.json())
```

### Python (Cohere SDK)

Drop-in replacement for Cohere API:

```python
import cohere

# Point to local server instead of Cohere
co = cohere.Client(api_key="dummy", base_url="http://localhost:8000/v2")

results = co.rerank(
    model="rerank-v3.5",
    query="machine learning algorithms",
    documents=[
        "Neural networks are used in deep learning.",
        "The weather forecast shows rain.",
        "Random forests are ensemble learning methods."
    ],
    top_n=2
)

for result in results.results:
    print(f"Document {result.index}: {result.relevance_score}")
```

### cURL

```bash
curl -X POST http://localhost:8000/v2/rerank \
  -H "Content-Type: application/json" \
  -d '{
    "model": "rerank-qwen-4b",
    "query": "authentication methods",
    "documents": [
      "JWT tokens provide stateless authentication",
      "OAuth 2.0 is an authorization framework",
      "Python is a programming language"
    ],
    "top_n": 2,
    "return_documents": true
  }'
```

### JavaScript/TypeScript

```javascript
const response = await fetch('http://localhost:8000/v2/rerank', {
  method: 'POST',
  headers: {
    'Content-Type': 'application/json',
  },
  body: JSON.stringify({
    model: 'rerank-qwen-4b',
    query: 'climate change effects',
    documents: [
      'Global temperatures are rising',
      'Stock market shows gains',
      'Arctic ice is melting'
    ],
    top_n: 2
  })
});

const data = await response.json();
console.log(data.results);
```

## API Features

### Model Caching

Models are cached in memory after first load for fast subsequent requests:
- First request: ~1-2s load time
- Subsequent requests: <100ms

### Score Normalization

Raw model scores are normalized to [0, 1] using sigmoid transformation:
- **0.9 - 1.0**: Highly relevant
- **0.7 - 0.9**: Relevant
- **0.5 - 0.7**: Somewhat relevant
- **0.0 - 0.5**: Not very relevant

### Device Support

Automatically uses best available compute:
- **MPS** (Metal Performance Shaders) on Apple Silicon
- **CPU** fallback on other platforms

## Error Handling

### Error Response Format

```json
{
  "detail": "Error message here"
}
```

### Common Errors

| Status Code | Description | Solution |
|-------------|-------------|----------|
| 400 | Invalid request parameters | Check request format |
| 400 | Unknown model | Use a valid model name |
| 500 | Internal server error | Check server logs |

## Performance

### Latency Benchmarks

Tested on Apple Silicon (M-series):

| Model | First Request | Cached Request | Throughput |
|-------|---------------|----------------|------------|
| 0.6B | ~1.5s | ~100ms/doc | ~10 docs/sec |
| 4B | ~2.5s | ~200ms/doc | ~5 docs/sec |
| 8B | ~3.5s | ~400ms/doc | ~2.5 docs/sec |

### Optimization Tips

1. **Use smaller models** for development (`rerank-qwen-0.6b`)
2. **Batch documents** when possible (up to 1000 per request)
3. **Adjust `max_tokens_per_doc`** to reduce processing time
4. **Use `top_n`** to limit results and speed up response
5. **Keep server running** to benefit from model caching

## Interactive Documentation

FastAPI provides automatic interactive documentation:

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## Monitoring

### Server Logs

The server logs all requests with timing information:

```
INFO:__main__:Rerank request: model=rerank-qwen-4b, query_len=25, docs=5
INFO:__main__:Loading model: Qwen/Qwen3-Reranker-4B
INFO:__main__:Model loaded in 2.15s on device: mps
INFO:__main__:Reranking completed in 1.234s, returned 3 results
```

### Health Monitoring

Check `/health` endpoint for:
- Server status
- Loaded models
- Current timestamp

## Production Deployment

### Environment Variables

```bash
# Optional: Set these before starting
export TOKENIZERS_PARALLELISM=false
export LOG_LEVEL=info
```

### Docker Deployment

```dockerfile
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY api_server.py .
COPY models/ ./models/

EXPOSE 8000

CMD ["python", "api_server.py"]
```

### Reverse Proxy (Nginx)

```nginx
server {
    listen 80;
    server_name rerank.example.com;

    location / {
        proxy_pass http://localhost:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

## Differences from Cohere API

### Compatible Features

- ✅ `/v2/rerank` endpoint
- ✅ Request/response format
- ✅ `model`, `query`, `documents` parameters
- ✅ `top_n`, `max_tokens_per_doc` parameters
- ✅ `return_documents` parameter
- ✅ Structured documents support
- ✅ Score normalization to [0, 1]

### Differences

| Feature | Cohere | This API |
|---------|--------|----------|
| Authentication | Required | Optional (accepted but not enforced) |
| Rate limiting | Yes | No (implement at proxy level) |
| Billing | Real | Fake (`search_units: 1`) |
| Models | Cohere models | Qwen3 models |
| Max documents | 1000 | 1000 |
| Max tokens | 4096 | Configurable (default 512) |

## Troubleshooting

### Model Not Loading

**Issue**: Model fails to load
**Solution**: Check that models are downloaded in `./models/` directory

```bash
python simple_test.py  # Verifies models are present
```

### Slow First Request

**Issue**: First request takes 2-5 seconds
**Solution**: This is normal - model is loading. Subsequent requests are fast.

### Out of Memory

**Issue**: Server crashes with OOM error
**Solution**:
- Use smaller model (`rerank-qwen-0.6b`)
- Reduce `max_tokens_per_doc`
- Process fewer documents per request

### Port Already in Use

**Issue**: Port 8000 already in use
**Solution**: Change port in `api_server.py`:

```python
uvicorn.run(app, host="0.0.0.0", port=8001)
```

## Contributing

See main README.md for project information and contribution guidelines.

## License

Apache 2.0 - Same as Qwen3 models

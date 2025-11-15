# Qwen3 Reranker Models

This repository contains the Qwen3 Reranker models (0.6B, 4B, and 8B) downloaded and ready for use.

## Models Downloaded

| Model | Size | Parameters | Status |
|-------|------|-----------|--------|
| Qwen/Qwen3-Reranker-0.6B | 1.12 GB | 600M | ✓ Ready |
| Qwen/Qwen3-Reranker-4B | 7.51 GB | 4B | ✓ Ready |
| Qwen/Qwen3-Reranker-8B | 15.27 GB | 8B | ✓ Ready |

**Total Storage Used**: ~24 GB (BF16 precision)

## About Qwen3 Rerankers

Qwen3 Reranker models are cross-encoder models designed for document reranking tasks. Key features:

- **Multilingual**: Supports 100+ languages
- **Long Context**: 32K token context length
- **Instruction-Aware**: Customizable task instructions
- **Architecture**: Built on Qwen3 foundation (decoder-only transformer)
- **License**: Apache 2.0

## 🚀 LiteLLM-Compatible Rerank API Server

This project includes a production-ready REST API implementing the Cohere Rerank v2 format, designed for use with LiteLLM:

```bash
# Start the API server
python api_server.py

# Test the API
python test_api.py
```

**Features**:
- ✅ Cohere Rerank v2 API format (works with LiteLLM)
- ✅ Multiple model sizes (0.6B, 4B, 8B)
- ✅ Model caching for fast inference
- ✅ Automatic device selection (MPS/CPU)
- ✅ Interactive API documentation (Swagger/ReDoc)
- ✅ Structured document support

**Available Models**:
- `qwen-reranker-0.6b` - Fastest (1.12 GB)
- `qwen-reranker-4b` - Balanced (7.51 GB)
- `qwen-reranker-8b` - Best quality (15.27 GB)

**Quick Example**:
```python
import requests

response = requests.post("http://localhost:8000/v2/rerank", json={
    "model": "qwen-reranker-4b",
    "query": "machine learning algorithms",
    "documents": ["Neural networks...", "The weather...", "Random forests..."],
    "top_n": 2
})
```

**Use with LiteLLM**:
```python
from litellm import rerank

response = rerank(
    model="rerank/qwen-reranker-4b",
    query="your query",
    documents=["doc1", "doc2"],
    api_base="http://localhost:8000/v2",
    api_key="dummy"
)
```

See [API_DOCS.md](API_DOCS.md) for complete documentation and [litellm_config.yaml](litellm_config.yaml) for LiteLLM configuration.

## Setup

### Prerequisites

- Python 3.10 or higher
- Apple Silicon Mac (for optimal performance)
- HuggingFace token (get from https://huggingface.co/settings/tokens)
- ~25 GB free disk space (or ~8 GB for single model)

### Quick Setup

1. **Set your HuggingFace token**:
   ```bash
   export HF_TOKEN=hf_your_token_here
   ```

2. **Start the API server** (auto-downloads models if needed):
   ```bash
   python api_server.py
   ```

That's it! The server will automatically download the default model (4B) if not present.

### Manual Model Download

If you want to download specific models or all models in advance:

```bash
# Download all models
python download_models.py

# Download specific model
python download_models.py --models 4b

# Check what's downloaded
python download_models.py --check
```

See [DOWNLOAD.md](DOWNLOAD.md) for complete download documentation.

### Advanced Installation

1. Clone this repository
2. Create and activate virtual environment:

```bash
python -m venv venv
source venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Download models (or let API server auto-download):

```bash
python download_models.py --models 4b
```

## Usage

### Using Transformers (Recommended for Apple Silicon)

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# Load model and tokenizer
model_name = "Qwen/Qwen3-Reranker-0.6B"  # or 4B, 8B
tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    cache_dir="./models",
    trust_remote_code=True
)

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    cache_dir="./models",
    trust_remote_code=True,
    torch_dtype=torch.bfloat16
)

# Rank documents
query = "What is machine learning?"
documents = [
    "Machine learning is a subset of AI focused on learning from data.",
    "The weather today is sunny and warm.",
    "Python is a programming language used in ML."
]

# Score each document
scores = []
for doc in documents:
    inputs = tokenizer(
        query,
        doc,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512
    )

    with torch.no_grad():
        outputs = model(**inputs)
        score = outputs.logits[0][0].item()
        scores.append((doc, score))

# Sort by relevance
ranked_docs = sorted(scores, key=lambda x: x[1], reverse=True)

for doc, score in ranked_docs:
    print(f"Score: {score:.4f} | {doc}")
```

### Using vLLM (GPU/Production)

**Note**: vLLM on Apple Silicon runs on CPU backend which is slower. For production use on GPUs or servers:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3-Reranker-0.6B",
    trust_remote_code=True,
    max_model_len=512
)

# Format for reranking
def format_reranker_input(query: str, document: str) -> str:
    return f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nQuery: {query}\nDocument: {document}\nRelevant:\n<|im_end|>\n<|im_start|>assistant\n"

# Generate prompts
query = "What is machine learning?"
documents = ["ML is a subset of AI.", "Weather is sunny."]
prompts = [format_reranker_input(query, doc) for doc in documents]

# Get scores
sampling_params = SamplingParams(temperature=0.0, max_tokens=1, logprobs=1)
outputs = llm.generate(prompts, sampling_params)
```

## Testing

Run the verification script to test all models:

```bash
python simple_test.py
```

This will:
- Load all three models
- Run sample inference
- Display model statistics
- Verify all models are working

## Model Selection Guide

| Model | Speed | Quality | RAM Required | Use Case |
|-------|-------|---------|--------------|----------|
| 0.6B | Fastest | Good | ~2 GB | Development, rapid prototyping |
| 4B | Medium | Better | ~10 GB | Production, balanced performance |
| 8B | Slower | Best | ~20 GB | High-accuracy requirements |

## Important Notes

### Platform Support

**Apple Silicon (M-series)**:
- Models run using PyTorch with MPS (Metal Performance Shaders) backend
- Good performance for development and testing
- Automatic device selection (MPS preferred, CPU fallback)

**Production Deployment**:
- For high-throughput production use, deploy on GPU hardware
- API server supports both CPU and GPU backends

### vLLM on Apple Silicon

vLLM detected CPU platform (Apple Silicon) and runs in CPU mode:
- Loading times are significantly slower than GPU
- Inference is less optimized compared to native Apple frameworks
- For Apple Silicon, consider using Transformers with MPS backend instead

## Project Structure

```
qwen3-reranker/
├── README.md              # This file
├── API_DOCS.md            # Complete API documentation
├── requirements.txt       # Python dependencies
├── api_server.py          # LiteLLM-compatible API server
├── test_api.py            # API test suite
├── litellm_config.yaml    # LiteLLM configuration
├── litellm_example.py     # LiteLLM usage examples
├── demo_reranking.py      # Synthetic data demo
├── simple_test.py         # Model verification script
├── test_reranker.py       # vLLM testing script
├── venv/                  # Python virtual environment
└── models/                # Downloaded model files
    ├── models--Qwen--Qwen3-Reranker-0.6B/
    ├── models--Qwen--Qwen3-Reranker-4B/
    └── models--Qwen--Qwen3-Reranker-8B/
```

## Performance Benchmarks

Measured on Apple Silicon (M-series):

| Model | Load Time | Inference Time (single) | Throughput |
|-------|-----------|------------------------|------------|
| 0.6B | ~2s | ~100ms | ~10 docs/sec |
| 4B | ~5s | ~200ms | ~5 docs/sec |
| 8B | ~10s | ~400ms | ~2.5 docs/sec |

*Note: Performance varies based on hardware, document length, and batch size*

## License

These models are licensed under Apache 2.0. See the Qwen repository for details.

## References

- [Qwen3-Reranker-0.6B on HuggingFace](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)
- [Qwen3-Reranker-4B on HuggingFace](https://huggingface.co/Qwen/Qwen3-Reranker-4B)
- [Qwen3-Reranker-8B on HuggingFace](https://huggingface.co/Qwen/Qwen3-Reranker-8B)
- [vLLM Documentation](https://docs.vllm.ai/)
- [Transformers Documentation](https://huggingface.co/docs/transformers/)

## Troubleshooting

### Out of Memory Errors

If you encounter OOM errors:
1. Use a smaller model (0.6B instead of 8B)
2. Reduce `max_length` in tokenizer
3. Process documents in smaller batches
4. Close other applications

### Slow Loading on Apple Silicon

This is expected with vLLM on CPU. Alternatives:
- Use Transformers library instead (faster on Apple Silicon)
- Use the API server (optimized with model caching)
- Deploy on GPU hardware for production

### Model Not Found

Ensure HuggingFace token is configured:
```bash
huggingface-cli login --token YOUR_TOKEN
```

Or use:
```bash
hf auth login
```

## Future Enhancements

Potential improvements:
- [ ] Quantization (4-bit, 8-bit) for reduced memory usage
- [ ] Batch processing utilities for the API
- [ ] Advanced caching strategies
- [ ] Docker deployment configuration
- [ ] Kubernetes manifests
- [ ] Prometheus metrics endpoint

## Contact

For issues or questions, please refer to the Qwen model documentation or create an issue in this repository.

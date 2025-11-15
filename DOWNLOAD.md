# Model Download Guide

This guide explains how to download the Qwen3 Reranker models.

## Quick Start

### Option 1: Download All Models

```bash
# Set your HuggingFace token
export HF_TOKEN=hf_...

# Download all models (0.6B, 4B, 8B)
python download_models.py
```

### Option 2: Download Specific Models

```bash
# Download only the 4B model (recommended default)
python download_models.py --models 4b

# Download multiple specific models
python download_models.py --models 0.6b 8b
```

### Option 3: Auto-Download on API Server Startup

If you start the API server without any models downloaded:
1. Server detects no models are present
2. If `HF_TOKEN` environment variable is set
3. Automatically downloads the default model (4B)

```bash
export HF_TOKEN=hf_...
python api_server.py
# Will auto-download qwen-reranker-4b if no models found
```

## Available Models

| Size | Model Name | Disk Space | Speed | Quality | Use Case |
|------|-----------|------------|-------|---------|----------|
| 0.6B | `qwen-reranker-0.6b` | 1.2 GB | Fastest | Good | Development, testing |
| 4B | `qwen-reranker-4b` | 8 GB | Medium | Better | Production, recommended |
| 8B | `qwen-reranker-8b` | 16 GB | Slower | Best | High-accuracy requirements |

## Authentication

### HuggingFace Token

Get your token from: https://huggingface.co/settings/tokens

Three ways to provide the token:

1. **Environment Variable** (Recommended):
   ```bash
   export HF_TOKEN=hf_your_token_here
   ```

2. **Command Line**:
   ```bash
   python download_models.py --token hf_your_token_here
   ```

3. **HuggingFace CLI**:
   ```bash
   huggingface-cli login
   # or
   hf auth login
   ```

## Usage Examples

### Check Download Status

```bash
# Check which models are already downloaded
python download_models.py --check
```

Output:
```
Model download status:

  0.6b (1.2 GB): ✓ Downloaded
  4b   (8 GB  ): ✗ Not downloaded
  8b   (16 GB ): ✗ Not downloaded
```

### Download to Custom Directory

```bash
python download_models.py --output /path/to/models --models 4b
```

### Download with Explicit Token

```bash
python download_models.py --token hf_your_token_here --models 4b
```

## Script Options

```
usage: download_models.py [-h] [--models {0.6b,4b,8b} [{0.6b,4b,8b} ...]]
                          [--output CACHE_DIR] [--token TOKEN] [--check]

Options:
  --models {0.6b,4b,8b}  Model(s) to download. If not specified, downloads all.
  --output CACHE_DIR     Directory to cache models (default: ./models)
  --token TOKEN          HuggingFace token (overrides HF_TOKEN env var)
  --check                Only check status, don't download
```

## Troubleshooting

### No Token Provided

If you see:
```
⚠️  No HuggingFace token found!
```

**Solution**: Set the `HF_TOKEN` environment variable or use `--token`:
```bash
export HF_TOKEN=hf_...
# or
python download_models.py --token hf_...
```

### Download Failed

If download fails:
1. Check your internet connection
2. Verify your HF token is valid
3. Check available disk space
4. Try downloading one model at a time

### Model Already Downloaded

The script automatically detects downloaded models and skips them:
```
✓ Model 4b (Qwen/Qwen3-Reranker-4B) already downloaded
```

### API Server Can't Find Models

If API server reports "No models found":

1. **Check download location**:
   ```bash
   python download_models.py --check
   ```

2. **Download models manually**:
   ```bash
   python download_models.py --models 4b
   ```

3. **Or set HF_TOKEN and restart** (auto-downloads on startup):
   ```bash
   export HF_TOKEN=hf_...
   python api_server.py
   ```

## Storage Requirements

### Minimum (One Model)
- **0.6B**: 1.2 GB
- **4B**: 8 GB (recommended minimum)
- **8B**: 16 GB

### Recommended (Multiple Models)
- **All three**: ~25 GB
- **4B + 8B**: ~24 GB
- **0.6B + 4B**: ~9 GB

During download, allow extra space for temporary files (~2x model size).

## Download Locations

Models are downloaded to `./models/` by default with the following structure:

```
models/
├── models--Qwen--Qwen3-Reranker-0.6B/
│   └── snapshots/
│       └── [hash]/
│           ├── config.json
│           ├── model.safetensors
│           └── ...
├── models--Qwen--Qwen3-Reranker-4B/
│   └── snapshots/
│       └── [hash]/
│           ├── config.json
│           ├── model-00001-of-00002.safetensors
│           ├── model-00002-of-00002.safetensors
│           └── ...
└── models--Qwen--Qwen3-Reranker-8B/
    └── snapshots/
        └── [hash]/
            ├── config.json
            ├── model-00001-of-00005.safetensors
            ├── ...
            └── model-00005-of-00005.safetensors
```

## Performance Tips

1. **Start with 4B**: Best balance of speed and quality
2. **Use 0.6B for testing**: Fast downloads and inference
3. **Use 8B for production**: When you need maximum accuracy
4. **Download in advance**: Avoid startup delays
5. **Use SSD storage**: Faster model loading

## Integration with API Server

The API server automatically:
1. Checks for downloaded models on startup
2. Reports which models are available
3. Auto-downloads default model (4B) if:
   - No models are present
   - `HF_TOKEN` environment variable is set

This means you can deploy with just the token:
```bash
export HF_TOKEN=hf_...
python api_server.py
# Server auto-downloads models as needed
```

## Questions?

- **Where do I get a token?** https://huggingface.co/settings/tokens
- **Which model should I download?** Start with 4B (best balance)
- **Can I delete models?** Yes, delete the `models--Qwen--*` directories
- **Can I move models?** Yes, use `--output` to specify location

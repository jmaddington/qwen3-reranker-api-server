#!/usr/bin/env python3
"""
Download Qwen3 Reranker models from HuggingFace

Usage:
    # Download all models
    python download_models.py

    # Download specific model(s)
    python download_models.py --models 4b
    python download_models.py --models 0.6b 8b

    # Use specific token
    python download_models.py --token YOUR_HF_TOKEN

    # Specify output directory
    python download_models.py --output ./my_models
"""

import os
import sys
import argparse
from pathlib import Path
from huggingface_hub import snapshot_download, login
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Model configurations
MODELS = {
    "0.6b": {
        "repo_id": "Qwen/Qwen3-Reranker-0.6B",
        "size": "1.2 GB",
        "description": "Fastest model, good for development"
    },
    "4b": {
        "repo_id": "Qwen/Qwen3-Reranker-4B",
        "size": "8 GB",
        "description": "Balanced performance, recommended default"
    },
    "8b": {
        "repo_id": "Qwen/Qwen3-Reranker-8B",
        "size": "16 GB",
        "description": "Best quality, slower inference"
    }
}


def get_hf_token():
    """Get HuggingFace token from environment or config"""
    # Check environment variable
    token = os.environ.get("HF_TOKEN")
    if token:
        return token

    # Check HF CLI config
    try:
        from huggingface_hub import HfFolder
        token = HfFolder.get_token()
        if token:
            return token
    except Exception:
        pass

    return None


def is_model_downloaded(model_name: str, cache_dir: str = "./models") -> bool:
    """Check if a model is already downloaded"""
    repo_id = MODELS[model_name]["repo_id"]
    cache_path = Path(cache_dir)

    # Check for model directory
    model_dir_name = f"models--{repo_id.replace('/', '--')}"
    model_path = cache_path / model_dir_name

    if not model_path.exists():
        return False

    # Check for snapshot directory with model files
    snapshots_dir = model_path / "snapshots"
    if not snapshots_dir.exists():
        return False

    # Check if any snapshot directory exists with files
    for snapshot in snapshots_dir.iterdir():
        if snapshot.is_dir() and any(snapshot.iterdir()):
            return True

    return False


def download_model(model_name: str, cache_dir: str = "./models", token: str = None) -> bool:
    """
    Download a specific model

    Args:
        model_name: Model size (0.6b, 4b, or 8b)
        cache_dir: Directory to cache models
        token: HuggingFace token (optional)

    Returns:
        True if successful, False otherwise
    """
    if model_name not in MODELS:
        logger.error(f"Unknown model: {model_name}. Available: {list(MODELS.keys())}")
        return False

    model_info = MODELS[model_name]
    repo_id = model_info["repo_id"]

    # Check if already downloaded
    if is_model_downloaded(model_name, cache_dir):
        logger.info(f"✓ Model {model_name} ({repo_id}) already downloaded")
        return True

    logger.info(f"Downloading {model_name} model: {repo_id}")
    logger.info(f"  Size: {model_info['size']}")
    logger.info(f"  Description: {model_info['description']}")
    logger.info(f"  Cache directory: {cache_dir}")

    try:
        # Login if token provided
        if token:
            login(token=token)
            logger.info("✓ Authenticated with HuggingFace")

        # Download model
        snapshot_download(
            repo_id=repo_id,
            cache_dir=cache_dir,
            resume_download=True
        )

        logger.info(f"✓ Successfully downloaded {model_name} model")
        return True

    except Exception as e:
        logger.error(f"✗ Failed to download {model_name} model: {str(e)}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Download Qwen3 Reranker models from HuggingFace",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Download all models
  python download_models.py

  # Download specific model
  python download_models.py --models 4b

  # Download multiple models
  python download_models.py --models 0.6b 8b

  # Use specific HF token
  python download_models.py --token hf_...

Environment Variables:
  HF_TOKEN    HuggingFace token for authentication
        """
    )

    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODELS.keys()),
        help="Model(s) to download (0.6b, 4b, 8b). If not specified, downloads all."
    )

    parser.add_argument(
        "--output",
        "--cache-dir",
        dest="cache_dir",
        default="./models",
        help="Directory to cache downloaded models (default: ./models)"
    )

    parser.add_argument(
        "--token",
        help="HuggingFace token (overrides HF_TOKEN env var)"
    )

    parser.add_argument(
        "--check",
        action="store_true",
        help="Only check which models are downloaded, don't download"
    )

    args = parser.parse_args()

    # Get token
    token = args.token or get_hf_token()

    if not token and not args.check:
        logger.warning("⚠️  No HuggingFace token found!")
        logger.warning("   Set HF_TOKEN environment variable or use --token")
        logger.warning("   You may encounter rate limits or access issues")
        logger.warning("")

    # Create cache directory
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Determine which models to process
    models_to_process = args.models if args.models else list(MODELS.keys())

    if args.check:
        # Check mode - just report status
        logger.info("Model download status:")
        logger.info("")

        for model_name in MODELS.keys():
            status = "✓ Downloaded" if is_model_downloaded(model_name, args.cache_dir) else "✗ Not downloaded"
            model_info = MODELS[model_name]
            logger.info(f"  {model_name:4s} ({model_info['size']:6s}): {status}")

        return 0

    # Download models
    logger.info("="*80)
    logger.info("Qwen3 Reranker Model Downloader")
    logger.info("="*80)
    logger.info(f"Models to download: {', '.join(models_to_process)}")
    logger.info(f"Cache directory: {cache_dir}")
    logger.info("")

    results = {}
    for model_name in models_to_process:
        logger.info("-"*80)
        success = download_model(model_name, args.cache_dir, token)
        results[model_name] = success
        logger.info("")

    # Summary
    logger.info("="*80)
    logger.info("Download Summary")
    logger.info("="*80)

    for model_name, success in results.items():
        status = "✓ Success" if success else "✗ Failed"
        model_info = MODELS[model_name]
        logger.info(f"  {model_name:4s} ({model_info['repo_id']}): {status}")

    logger.info("="*80)

    # Return exit code
    if all(results.values()):
        logger.info("✓ All downloads completed successfully!")
        return 0
    else:
        logger.error("✗ Some downloads failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())

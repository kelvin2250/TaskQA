#!/usr/bin/env bash
# One-command setup for Kaggle Notebooks (2xT4 / P100) and Linux GPU Servers
set -euo pipefail

echo "[1/3] Installing Python dependencies from requirements-cloud.txt..."
pip install -q --upgrade pip
pip install -q -r requirements-cloud.txt

echo "[2/3] Installing csebuetnlp/normalizer for official BanglaBERT scoring..."
pip install -q git+https://github.com/csebuetnlp/normalizer

echo "[3/3] Downloading NLTK WordNet data for METEOR..."
python3 -c "import nltk; nltk.download('wordnet', quiet=True); nltk.download('omw-1.4', quiet=True)"

python3 -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())"
echo "Cloud GPU environment setup complete!"

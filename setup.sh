#!/usr/bin/env bash
# CampusSound — One-shot environment setup
# Usage: bash setup.sh

set -e

echo "╔══════════════════════════════════════╗"
echo "║   CampusSound — Environment Setup   ║"
echo "╚══════════════════════════════════════╝"

# 1. Create virtual environment
if [ ! -d ".venv" ]; then
    echo "[1/5] Creating virtual environment..."
    python3 -m venv .venv
else
    echo "[1/5] Virtual environment already exists, skipping."
fi

# 2. Activate
echo "[2/5] Activating virtual environment..."
# shellcheck disable=SC1091
source .venv/bin/activate 2>/dev/null || source .venv/Scripts/activate

# 3. Upgrade pip
echo "[3/5] Upgrading pip..."
pip install --upgrade pip --quiet

# 4. Install dependencies
echo "[4/5] Installing dependencies..."
pip install -r requirements.txt --quiet

# 5. Copy .env.example if .env missing
if [ ! -f ".env" ]; then
    echo "[5/5] Copying .env.example → .env (fill in your Kaggle credentials)"
    cp .env.example .env
else
    echo "[5/5] .env already exists, skipping."
fi

echo ""
echo "✅ Setup complete!"
echo ""
echo "Next steps:"
echo "  source .venv/bin/activate                    # Activate environment"
echo "  python scripts/download_datasets.py --all    # Download datasets"
echo "  jupyter notebook notebooks/                  # Open notebooks"
echo "  python scripts/train.py --method yamnet      # Run training"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
"${PYTHON:-python3}" -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url "https://download.pytorch.org/whl/${CUDA_WHEEL:-cu126}"
python -m pip install -r requirements.txt
python -m pip check
python checks.py

#!/usr/bin/env bash
set -euo pipefail
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
python training/train_iris.py
python training/train_diabetes.py
python training/evaluate.py
uvicorn app.main:app --host 0.0.0.0 --port 8000

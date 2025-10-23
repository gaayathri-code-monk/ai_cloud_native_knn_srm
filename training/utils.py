from __future__ import annotations
import json
from pathlib import Path

def save_metrics(path, metrics: dict):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(metrics, indent=2))

"""Project-wide paths and constants.

Data lives OUTSIDE the OneDrive project folder (too many images to sync).
Override with the environment variable KAN_DATA_ROOT if needed.
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("KAN_DATA_ROOT", Path.home() / "KanYaymasi_veri"))

RAW = DATA_ROOT / "raw"          # downloaded datasets, never modified
PROCESSED = DATA_ROOT / "processed"  # converted / split data (e.g. YOLO format)

OUTPUTS = PROJECT_ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
TABLES = OUTPUTS / "tables"

SEED = 42  # fixed seed -> every split / sample is reproducible

for p in (FIGURES, TABLES):
    p.mkdir(parents=True, exist_ok=True)

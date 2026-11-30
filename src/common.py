"""Paths and settings shared across the project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_CMAPSS = ROOT / "data" / "cmapss"
RESULTS = ROOT / "maintenance_results"

SEED = 42
HORIZON = 30    # "fails within 30 cycles" counts as a positive (classification and lead time)
RUL_CAP = 125   # remaining-life predictions are capped at 125 cycles (standard for C-MAPSS)
WINDOW = 10     # causal rolling window length (cycles) for smoothed mean and trend features

"""Shared paths and DuckDB connection helpers."""
from pathlib import Path

import duckdb

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "dataset"
DB_PATH = DATA_DIR / "chargecast.duckdb"
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
FIG_DIR = PROJECT_DIR / "figures"
SITE_TZ = "America/Los_Angeles"

for _d in (MODEL_DIR, RESULTS_DIR, FIG_DIR):
    _d.mkdir(exist_ok=True)


def connect(read_only=False):
    return duckdb.connect(str(DB_PATH), read_only=read_only)

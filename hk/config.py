"""Paths and constants shared by the pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"          # competition data (not distributed): see data/README.md
ART_DIR = ROOT / "artifacts"      # caches and generated files (not tracked)

TRAIN_FILE = "parquet/x_train_final.parquet"   # text stored apart in parquet/x_train_final_text.parquet
TEST_FILE = "parquet/x_test_final.parquet"     # text stored apart in parquet/x_test_final_text.parquet
SEED = 42

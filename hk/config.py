"""Central configuration. Filled in by /kickoff as soon as the topic and data are released."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ART_DIR = ROOT / "artifacts"

# --- Files (csv, tsv or parquet), relative to DATA_DIR ---
TRAIN_FILE = "parquet/x_train_final.parquet"   # text in parquet/x_train_final_text.parquet (eda/to_parquet.py)
TARGET_FILE = "y_train.csv"      # ⚠ TODO: fichier de cibles train ABSENT de data/ (à obtenir) ; None si dans TRAIN_FILE
TEST_FILE = "parquet/x_test_final.parquet"     # assessment: point to the raw csv (text included), same code path
SAMPLE_SUB_FILE = "y_test_zero.csv"   # id + 2 colonnes cibles

# --- Problem ---
ID_COL = "id"                       # None -> row index is used as id
TARGET = "valence_chunks_weighted_mean"   # 2e cible : arousal_chunks_weighted_mean (pipeline mono-cible -> 2 runs)
TASK = "regression"              # "regression" | "binary" | "multiclass"
METRIC = "ccc"                    # see hk/metrics.py
SUB_FORMAT = "value"             # "value" (regression) | "label" | "proba"
SUB_TARGET_NAME = None           # column name expected in the submission (default: TARGET)

# --- Validation ---
CV = "group"                     # "kfold" | "stratified" | "group"
GROUP_COL = "text_group"         # hash of normalized text: train/test were split by identical text
N_FOLDS = 5
SEED = 42

# --- Misc ---
USE_GPU = False                  # xgboost / catboost only
DROP_COLS: list = ["clean_text", "date", "text_group", "dup_count"]  # dup_count: acts as a text ID -> hurts under group CV (proxy R2 0.397 -> 0.359)
MAX_SUBMISSIONS = 10

# --- Images (leave IMAGE_DIR = None for purely tabular data) ---
IMAGE_DIR = None                 # folder with the images, relative to DATA_DIR (e.g. "images")
IMAGE_COL = None                 # column holding the file name/path; None -> files named "<id>.<ext>"
IMAGE_BACKBONE = "convnext_tiny.fb_in1k"   # timm model; GPU: try "vit_small_patch14_dinov2.lvd142m"
IMAGE_PCA = 64                   # reduce embeddings to N dims (None = keep all)
IMAGE_FEATURES: list = []        # embedding files produced by `hk.run embed`, merged automatically

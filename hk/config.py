"""Central configuration. Filled in by /kickoff as soon as the topic and data are released."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ART_DIR = ROOT / "artifacts"

# --- Files (csv, tsv or parquet), relative to DATA_DIR ---
TRAIN_FILE = "X_train.csv"
TARGET_FILE = "y_train.csv"      # None if the target column is inside TRAIN_FILE
TEST_FILE = "X_test.csv"
SAMPLE_SUB_FILE = None           # e.g. "sample_submission.csv"

# --- Problem ---
ID_COL = None                    # None -> row index is used as id
TARGET = "target"
TASK = "regression"              # "regression" | "binary" | "multiclass"
METRIC = "rmse"                  # see hk/metrics.py
SUB_FORMAT = "value"             # "value" (regression) | "label" | "proba"
SUB_TARGET_NAME = None           # column name expected in the submission (default: TARGET)

# --- Validation ---
CV = "kfold"                     # "kfold" | "stratified" | "group"
GROUP_COL = None
N_FOLDS = 5
SEED = 42

# --- Misc ---
USE_GPU = False                  # xgboost / catboost only
DROP_COLS: list = []             # leaks, raw ids, columns forbidden by the rules
MAX_SUBMISSIONS = 10

# --- Images (leave IMAGE_DIR = None for purely tabular data) ---
IMAGE_DIR = None                 # folder with the images, relative to DATA_DIR (e.g. "images")
IMAGE_COL = None                 # column holding the file name/path; None -> files named "<id>.<ext>"
IMAGE_BACKBONE = "convnext_tiny.fb_in1k"   # timm model; GPU: try "vit_small_patch14_dinov2.lvd142m"
IMAGE_PCA = 64                   # reduce embeddings to N dims (None = keep all)
IMAGE_FEATURES: list = []        # embedding files produced by `hk.run embed`, merged automatically

# ==============================================================================
# HI!CKATHON 7: 100% LEAK-FREE ENSEMBLE & x_test_final INFERENCE PIPELINE
# Local VS Code Execution Script (macOS MPS/CPU Safe)
# ==============================================================================

from pathlib import Path
import gc
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer, StandardScaler
import torch
import torch.nn as nn

from preprocess import (
    build_preprocessing_pipeline,
    clean_raw_data,
    fix_infinite_values,
    load_dataset,
)

# ------------------------------------------------------------------------------
# CONFIGURATION — CHECK YOUR EXACT TEST FILENAME HERE
# ------------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
TRAIN_FILE = BASE_DIR / "x_train_final.csv"
TEST_FILE = BASE_DIR / "x_test_final.csv"      # Change to .parquet if needed
SUBMISSION_FILE = BASE_DIR / "y_test_pred.csv"

VAL_SIZE = 0.2
MLP_MAX_FEATURES = 8000
BATCH_SIZE = 512
EPOCHS = 9
LR = 1e-3
RANDOM_STATE = 42

torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


# ------------------------------------------------------------------------------
# 1. STRICT LEAK-FREE TARGETS (FITS QUANTILE TRANSFORMER ON TRAIN SPLIT ONLY)
# ------------------------------------------------------------------------------
def compute_raw_proxy_scores(df: pd.DataFrame):
    """Computes unscaled Valence and Arousal composite scores from lexicon columns."""
    val_pos = ["nrc_V_mean", "nrc_V_median", "en_positive_frame_density", "ctx_positive_high_arousal_fraction"]
    val_neg = ["nrc_V_fraction_below_040", "en_negative_frame_density", "en_confrontation_density", "ctx_negation_scope_positive_fraction"]

    aro_pos = ["nrc_A_mean", "ctx_high_arousal_fraction", "exclamation_density", "uppercase_word_fraction", "en_intensifier_density", "ctx_lexical_emotional_magnitude_mean"]
    aro_neg = ["nrc_A_fraction_below_040", "en_downtoner_density"]

    constituent_cols = [c for c in set(val_pos + val_neg + aro_pos + aro_neg) if c in df.columns]

    sub = df[constituent_cols].replace([np.inf, -np.inf], np.nan)
    scaled = pd.DataFrame(
        StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(sub)),
        columns=constituent_cols,
        index=df.index,
    )

    raw_val = scaled[[c for c in val_pos if c in scaled]].sum(axis=1) - scaled[[c for c in val_neg if c in scaled]].sum(axis=1)
    raw_aro = scaled[[c for c in aro_pos if c in scaled]].sum(axis=1) - scaled[[c for c in aro_neg if c in scaled]].sum(axis=1)
    return raw_val.values, raw_aro.values


def strip_all_lexicon_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Removes 100% of nrc_* and ctx_* columns so X contains zero dictionary leakage."""
    drop_cols = [c for c in df.columns if c.startswith("nrc_") or c.startswith("ctx_")]
    return df.drop(columns=drop_cols, errors="ignore")


# ------------------------------------------------------------------------------
# 2. PYTORCH MLP ARCHITECTURE & FAST SPARSE BATCHING
# ------------------------------------------------------------------------------
class EmotionMLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def predict_mlp_sparse(model: nn.Module, X_sub: csr_matrix, device: torch.device, batch_size: int = 2048) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, X_sub.shape[0], batch_size):
            bx = torch.from_numpy(X_sub[start : start + batch_size].toarray().astype(np.float32)).to(device)
            preds.append(model(bx).cpu().numpy())
    return np.concatenate(preds)


def train_and_predict_mlp(X_tr_sub: csr_matrix, y_tr: np.ndarray, X_va_sub: csr_matrix, device: torch.device, label: str):
    n_samples, input_dim = X_tr_sub.shape
    model = EmotionMLP(input_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.MSELoss()

    print(f"\nTraining PyTorch MLP for {label} on {device} (input_dim={input_dim})...")
    rng = np.random.RandomState(RANDOM_STATE)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = rng.permutation(n_samples)
        total_loss, n_seen = 0.0, 0

        for start in range(0, n_samples - BATCH_SIZE, BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            bx = torch.from_numpy(X_tr_sub[idx].toarray().astype(np.float32)).to(device)
            by = torch.from_numpy(y_tr[idx]).to(device)

            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(by)
            n_seen += len(by)

        scheduler.step()
        print(f"  Epoch {epoch}/{EPOCHS} - Train MSE Loss: {total_loss / n_seen:.5f}")

    return model, predict_mlp_sparse(model, X_va_sub, device, batch_size=BATCH_SIZE * 4)


# ==============================================================================
# MAIN EXECUTION: TRAIN -> VALIDATE -> INFER ON x_test_final
# ==============================================================================
if __name__ == "__main__":
    device = (
        torch.device("mps")
        if torch.backends.mps.is_available()
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    # 1. Load & clean training data
    raw_df = load_dataset(TRAIN_FILE)
    clean_df = fix_infinite_values(clean_raw_data(raw_df, is_train=True))
    del raw_df
    gc.collect()

    raw_val_all, raw_aro_all = compute_raw_proxy_scores(clean_df)
    X_strict_all = strip_all_lexicon_columns(clean_df)
    del clean_df
    gc.collect()

    # Split BEFORE fitting target QuantileTransformer (zero fold leakage)
    X_tr_df, X_va_df, r_val_tr, r_val_va, r_aro_tr, r_aro_va = train_test_split(
        X_strict_all, raw_val_all, raw_aro_all, test_size=VAL_SIZE, random_state=RANDOM_STATE
    )

    qt_val = QuantileTransformer(n_quantiles=2000, output_distribution="uniform", random_state=RANDOM_STATE)
    qt_aro = QuantileTransformer(n_quantiles=2000, output_distribution="uniform", random_state=RANDOM_STATE)

    y_val_tr = qt_val.fit_transform(r_val_tr.reshape(-1, 1)).ravel().astype(np.float32)
    y_val_va = qt_val.transform(r_val_va.reshape(-1, 1)).ravel().astype(np.float32)
    y_aro_tr = qt_aro.fit_transform(r_aro_tr.reshape(-1, 1)).ravel().astype(np.float32)
    y_aro_va = qt_aro.transform(r_aro_va.reshape(-1, 1)).ravel().astype(np.float32)

    # 2. Build multimodal matrix (no nrc_* or ctx_* features)
    print("\n--- Step 1: Preprocessing Leak-Free Multimodal Matrix ---")
    preprocessor = build_preprocessing_pipeline(X_tr_df)
    X_tr_full = csr_matrix(preprocessor.fit_transform(X_tr_df), dtype=np.float32)
    X_va_full = csr_matrix(preprocessor.transform(X_va_df), dtype=np.float32)

    # 3. Fit Ridge (alpha=30.0 from our tuning run)
    print("\n--- Step 2: Training Sparse Ridge Models (alpha=30.0) ---")
    ridge_val = Ridge(alpha=30.0, solver="lsqr", tol=1e-3, max_iter=500).fit(X_tr_full, y_val_tr)
    ridge_aro = Ridge(alpha=30.0, solver="lsqr", tol=1e-3, max_iter=500).fit(X_tr_full, y_aro_tr)

    pred_ridge_val = ridge_val.predict(X_va_full)
    pred_ridge_aro = ridge_aro.predict(X_va_full)

    # 4. Train PyTorch MLPs
    print("\n--- Step 3: Training PyTorch MLPs ---")
    input_dim = min(X_tr_full.shape[1], MLP_MAX_FEATURES)
    mlp_val, pred_mlp_val = train_and_predict_mlp(X_tr_full[:, :input_dim].tocsr(), y_val_tr, X_va_full[:, :input_dim].tocsr(), device, "Valence")
    mlp_aro, pred_mlp_aro = train_and_predict_mlp(X_tr_full[:, :input_dim].tocsr(), y_aro_tr, X_va_full[:, :input_dim].tocsr(), device, "Arousal")

    # 5. Optimize Blend Weights on Validation Set
    print("\n--- Step 4: Optimizing Ensemble Blend on Validation Set ---")
    weights = np.linspace(0.0, 1.0, 21)
    best_w_val = min(weights, key=lambda w: mean_squared_error(y_val_va, np.clip(w * pred_ridge_val + (1 - w) * pred_mlp_val, 0, 1)))
    best_w_aro = min(weights, key=lambda w: mean_squared_error(y_aro_va, np.clip(w * pred_ridge_aro + (1 - w) * pred_mlp_aro, 0, 1)))

    val_blend_v = np.clip(best_w_val * pred_ridge_val + (1 - best_w_val) * pred_mlp_val, 0, 1)
    val_blend_a = np.clip(best_w_aro * pred_ridge_aro + (1 - best_w_aro) * pred_mlp_aro, 0, 1)

    print(f"✓ Leak-Free Valence ({best_w_val:.2f} Ridge + {1-best_w_val:.2f} MLP) -> Val R²: {r2_score(y_val_va, val_blend_v):.4f} | Spearman ρ: {spearmanr(y_val_va, val_blend_v).statistic:.4f}")
    print(f"✓ Leak-Free Arousal ({best_w_aro:.2f} Ridge + {1-best_w_aro:.2f} MLP) -> Val R²: {r2_score(y_aro_va, val_blend_a):.4f} | Spearman ρ: {spearmanr(y_aro_va, val_blend_a).statistic:.4f}")

    # 6. Predict & Audit on x_test_final (No y_test_final needed!)
    if not TEST_FILE.exists():
        # Auto-detect file if extension differs (.parquet / .xlsx)
        matches = list(BASE_DIR.glob("x_test_final*"))
        if matches:
            TEST_FILE = matches[0]
        else:
            raise FileNotFoundError(f"Could not find x_test_final in {BASE_DIR}")

    print(f"\n--- Step 5: Running Inference & Sanity Checks on {TEST_FILE.name} ---")
    X_test_raw = load_dataset(TEST_FILE)
    X_test_clean = fix_infinite_values(clean_raw_data(X_test_raw, is_train=False))
    X_test_strict = strip_all_lexicon_columns(X_test_clean)

    X_test_full = csr_matrix(preprocessor.transform(X_test_strict), dtype=np.float32)
    X_test_mlp = X_test_full[:, :input_dim].tocsr()

    test_ridge_v = ridge_val.predict(X_test_full)
    test_mlp_v = predict_mlp_sparse(mlp_val, X_test_mlp, device)
    test_final_v = np.clip(best_w_val * test_ridge_v + (1 - best_w_val) * test_mlp_v, 0.0, 1.0)

    test_ridge_a = ridge_aro.predict(X_test_full)
    test_mlp_a = predict_mlp_sparse(mlp_aro, X_test_mlp, device)
    test_final_a = np.clip(best_w_aro * test_ridge_a + (1 - best_w_aro) * test_mlp_a, 0.0, 1.0)

    # Diagnostic 1: Distribution comparison (Val vs Test)
    print("\n[Audit 1] Distribution Alignment (Val vs. x_test_final):")
    print(f"  Valence -> Val Mean: {val_blend_v.mean():.3f} (Std: {val_blend_v.std():.3f}) | Test Mean: {test_final_v.mean():.3f} (Std: {test_final_v.std():.3f})")
    print(f"  Arousal -> Val Mean: {val_blend_a.mean():.3f} (Std: {val_blend_a.std():.3f}) | Test Mean: {test_final_a.mean():.3f} (Std: {test_final_a.std():.3f})")

    # Diagnostic 2: Cross-model agreement on unseen test set
    print("\n[Audit 2] Ridge vs. MLP Agreement on x_test_final:")
    print(f"  Valence Spearman ρ: {spearmanr(test_ridge_v, test_mlp_v).statistic:.4f}")
    print(f"  Arousal Spearman ρ: {spearmanr(test_ridge_a, test_mlp_a).statistic:.4f}")

    # Export submission CSV
    submission = pd.DataFrame({
        "id": X_test_clean["id"] if "id" in X_test_clean.columns else np.arange(len(X_test_clean)),
        "valence": test_final_v,
        "arousal": test_final_a,
    })
    submission.to_csv(SUBMISSION_FILE, index=False)
    print(f"\n✓ Saved test predictions to: {SUBMISSION_FILE} ({len(submission):,} rows, NaNs: {submission.isna().sum().sum()})")

    # Diagnostic 3: Qualitative Human Spot-Check on x_test_final
    if "clean_text" in X_test_clean.columns:
        audit_df = pd.DataFrame({
            "valence": test_final_v,
            "arousal": test_final_a,
            "speech_snippet": X_test_clean["clean_text"].str.replace("\n", " ").str[:160],
        })
        print("\n[Audit 3] Top 3 Highest-Valence Test Speeches:")
        print(audit_df.sort_values("valence", ascending=False).head(3).to_string(index=False))
        print("\n[Audit 3] Top 3 Lowest-Valence Test Speeches:")
        print(audit_df.sort_values("valence", ascending=True).head(3).to_string(index=False))
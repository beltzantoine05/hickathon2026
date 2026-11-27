"""Image support: turn each image into a vector with a frozen pretrained backbone.

The embeddings are saved as a parquet table (one row per sample, columns img_0..img_k) keyed
like the tabular data, then merged by `hk.data` so that cv / tune / blend / submit work unchanged.
This is the frugal baseline; fine-tuning a backbone is the next step if a GPU is available.
Requires: pip install -r requirements-images.txt
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def image_paths(df: pd.DataFrame) -> list[Path | None]:
    """Resolve one image path per row (None when the file is missing)."""
    root = C.DATA_DIR / C.IMAGE_DIR
    if C.IMAGE_COL:
        return [(root / str(v)) if pd.notna(v) and (root / str(v)).exists() else None for v in df[C.IMAGE_COL]]
    index = {p.stem: p for p in root.rglob("*") if p.suffix.lower() in EXTS}
    ids = df[C.ID_COL] if C.ID_COL else pd.Series(range(len(df)))
    return [index.get(str(i)) for i in ids]


def load_backbone(name: str | None = None, device: str | None = None):
    """Frozen timm backbone returning pooled features, plus its preprocessing transform."""
    import timm
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(name or C.IMAGE_BACKBONE, pretrained=True, num_classes=0).eval().to(device)
    cfg = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(**cfg, is_training=False)
    return model, transform, device


def embed_paths(paths: list[Path | None], embed_batch, batch_size: int = 64, dim: int | None = None) -> np.ndarray:
    """Apply `embed_batch(list_of_PIL_images) -> (n, d) array` to all paths; missing images -> NaN rows."""
    from PIL import Image
    out, d = [None] * len(paths), dim
    valid = [i for i, p in enumerate(paths) if p is not None]
    for start in range(0, len(valid), batch_size):
        idx = valid[start:start + batch_size]
        imgs = [Image.open(paths[i]).convert("RGB") for i in idx]
        vecs = np.asarray(embed_batch(imgs), dtype=np.float32)
        d = vecs.shape[1]
        for i, v in zip(idx, vecs):
            out[i] = v
        if start // batch_size % 20 == 0:
            print(f"  {min(start + batch_size, len(valid))}/{len(valid)} images", flush=True)
    d = d or 1
    return np.stack([v if v is not None else np.full(d, np.nan, np.float32) for v in out])


def torch_embedder(model, transform, device: str):
    import torch

    @torch.inference_mode()
    def embed_batch(imgs):
        x = torch.stack([transform(im) for im in imgs]).to(device)
        return model(x).float().cpu().numpy()
    return embed_batch


def embed_split(df: pd.DataFrame, split: str, embed_batch, batch_size: int = 64) -> pd.DataFrame:
    paths = image_paths(df)
    missing = sum(p is None for p in paths)
    print(f"{split}: {len(paths)} rows, {missing} without image")
    E = embed_paths(paths, embed_batch, batch_size)
    key = df[C.ID_COL].to_numpy() if C.ID_COL else np.arange(len(df))
    return pd.DataFrame(E, columns=[f"img_{j}" for j in range(E.shape[1])]).assign(_key=key)


def _pca_transform(pca, e: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in e.columns if c.startswith("img_")]
    Z = np.full((len(e), pca.n_components_), np.nan, np.float32)
    m = e[cols].notna().all(axis=1).to_numpy()
    if m.any():
        Z[m] = pca.transform(e.loc[m, cols].to_numpy())
    return pd.DataFrame(Z, columns=[f"img_pc{j}" for j in range(pca.n_components_)]).assign(_key=e["_key"].to_numpy())


def reduce_pca(train_emb: pd.DataFrame, test_emb: pd.DataFrame, n: int | None):
    """Unsupervised PCA fitted on train+test embeddings (no target involved). Returns (train, test, pca)."""
    if not n:
        return train_emb, test_emb, None
    from sklearn.decomposition import PCA
    cols = [c for c in train_emb.columns if c.startswith("img_")]
    both = pd.concat([train_emb[cols], test_emb[cols]])
    ok = both.notna().all(axis=1)
    pca = PCA(n_components=min(n, len(cols)), random_state=C.SEED).fit(both[ok].to_numpy())
    print(f"PCA: {len(cols)} -> {pca.n_components_} dims, {pca.explained_variance_ratio_.sum():.1%} variance kept")
    return _pca_transform(pca, train_emb), _pca_transform(pca, test_emb), pca


def feature_name(backbone: str | None = None) -> str:
    return "img_" + (backbone or C.IMAGE_BACKBONE).split(".")[0]


def build_embeddings(train: pd.DataFrame, test: pd.DataFrame, embed_batch=None, backbone: str | None = None,
                     batch_size: int = 64) -> str:
    """Embed train and test images, reduce with PCA, save parquet + metadata. Returns the feature name
    to add to config.IMAGE_FEATURES."""
    import joblib
    backbone = backbone or C.IMAGE_BACKBONE
    if embed_batch is None:
        embed_batch = torch_embedder(*load_backbone(backbone))
    tr = embed_split(train, "train", embed_batch, batch_size)
    te = embed_split(test, "test", embed_batch, batch_size)
    tr, te, pca = reduce_pca(tr, te, C.IMAGE_PCA)
    name = feature_name(backbone)
    d = C.ART_DIR / "features"
    d.mkdir(parents=True, exist_ok=True)
    tr.to_parquet(d / f"{name}_train.parquet")
    te.to_parquet(d / f"{name}_test.parquet")
    joblib.dump(dict(backbone=backbone, pca=pca), d / f"{name}_meta.joblib")
    print(f"==> saved {name}_train/test.parquet — add \"{name}\" to IMAGE_FEATURES in hk/config.py")
    return name


def live_features(df: pd.DataFrame, name: str, embed_batch=None, batch_size: int = 64) -> pd.DataFrame:
    """Recompute the embeddings of `df` from the raw images (used for the live code assessment)."""
    import joblib
    meta = joblib.load(C.ART_DIR / "features" / f"{name}_meta.joblib")
    if embed_batch is None:
        embed_batch = torch_embedder(*load_backbone(meta["backbone"]))
    e = embed_split(df, "live", embed_batch, batch_size)
    return _pca_transform(meta["pca"], e) if meta["pca"] is not None else e


def contact_sheet(paths: list[Path], out: Path, n: int = 16, size: int = 128, labels=None) -> Path:
    """Save a grid of n thumbnails (one image to look at instead of n: cheap in tokens)."""
    from PIL import Image, ImageDraw
    paths = [p for p in paths if p is not None][:n]
    cols = int(np.ceil(np.sqrt(len(paths)))) or 1
    rows = int(np.ceil(len(paths) / cols)) or 1
    sheet = Image.new("RGB", (cols * size, rows * size), "white")
    for k, p in enumerate(paths):
        im = Image.open(p).convert("RGB")
        im.thumbnail((size, size))
        x, y = (k % cols) * size, (k // cols) * size
        sheet.paste(im, (x, y))
        if labels is not None:
            ImageDraw.Draw(sheet).text((x + 3, y + 3), str(labels[k]), fill="red")
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def image_profile(df: pd.DataFrame, y: pd.Series | None = None, sample: int = 500) -> str:
    """Counts, sizes, formats and a contact sheet — the image counterpart of profile.md."""
    from PIL import Image
    paths = image_paths(df)
    present = [p for p in paths if p is not None]
    rng = np.random.default_rng(C.SEED)
    pick = [present[i] for i in rng.choice(len(present), min(sample, len(present)), replace=False)] if present else []
    sizes, modes = [], []
    for p in pick:
        with Image.open(p) as im:
            sizes.append(im.size)
            modes.append(im.mode)
    L = [f"## Images ({C.IMAGE_DIR})", f"- rows with image: {len(present)}/{len(paths)}"]
    if sizes:
        w, h = np.array(sizes).T
        L.append(f"- width  median {int(np.median(w))} (min {w.min()}, max {w.max()}) | "
                 f"height median {int(np.median(h))} (min {h.min()}, max {h.max()})")
        L.append(f"- modes: {pd.Series(modes).value_counts().to_dict()} | "
                 f"formats: {pd.Series([p.suffix.lower() for p in pick]).value_counts().to_dict()}")
    lab = None
    if y is not None:
        lab = [y.iloc[i] for i, p in enumerate(paths) if p is not None][:16]
    sheet = contact_sheet(present[:16], C.ART_DIR / "reports" / "images_sample.png", labels=lab)
    L.append(f"- contact sheet (16 thumbnails, labels in red): {sheet}")
    return "\n".join(L)

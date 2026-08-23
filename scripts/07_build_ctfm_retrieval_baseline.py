#!/usr/bin/env python3
"""
Step 8: CT-FM (soft+bone fused, 1024-dim) top-1 retrieval baseline.

CT-FM differs from the SwinUNETR features in one important way: it is
ctfm1024 = soft + bone recon concatenated, so it already carries
bone/fracture signal the soft-only SwinUNETR features lacked. On paper the
stronger single source - but the real metric decides, same as always.

The consolidated CSV (ctfm_features_full.csv, 2.3M for 16k rows) is
suspiciously small to hold 1024 floats/row, so it likely stores
paths+metadata pointing at per-case .pt files rather than embedded feature
values. This script AUTO-DETECTS which layout it is:
  - embedded: numeric feature columns present in the CSV -> load directly
  - pointer:  a *_feature_path column -> load each .pt tensor
and handles both. Run --inspect-only first to confirm before heavy loading.

Applies the SAME mean-centering fix proven necessary for SwinUNETR (raw
cosine sim was pinned at ~1.0 from anisotropy), and prints the raw-vs-
centered distribution as a sanity check.

Usage:
    # 1) inspect layout only (fast):
    python scripts/07_build_ctfm_retrieval_baseline.py ... --inspect-only
    # 2) full run once layout is confirmed
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def l2norm(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1
    return x / n


def detect_layout(df):
    id_like = {"split", "batch", "patient_id", "study_id", "status", "error",
               "fused_feature_dim", "swinunetr_feature_dim"}
    path_cols = [c for c in df.columns if "path" in c.lower()]
    numeric_cols = [c for c in df.columns
                    if c not in id_like and c not in path_cols
                    and pd.api.types.is_numeric_dtype(df[c])]
    if len(numeric_cols) >= 128:
        return "embedded", numeric_cols, None
    if path_cols:
        return "pointer", None, path_cols[0]
    return "unknown", numeric_cols, (path_cols[0] if path_cols else None)


def load_pt_vector(path):
    import torch
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if hasattr(obj, "numpy"):
        return obj.detach().float().numpy().ravel()
    if isinstance(obj, dict):
        for k in ["feature", "features", "embedding", "fused", "x"]:
            if k in obj and hasattr(obj[k], "numpy"):
                return obj[k].detach().float().numpy().ravel()
    return np.asarray(obj, dtype=np.float32).ravel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctfm-csv", required=True)
    ap.add_argument("--ctfm-root", required=True,
                    help="base dir the CSV's relative feature paths are relative to")
    ap.add_argument("--train-split", default="outputs/splits/internal_train_split.csv")
    ap.add_argument("--val-split", default="outputs/splits/internal_val_split.csv")
    ap.add_argument("--out-dir", default="outputs/retrieval")
    ap.add_argument("--inspect-only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Loading CT-FM consolidated CSV ===")
    df = pd.read_csv(args.ctfm_csv)
    print(f"  rows: {len(df)}  columns: {len(df.columns)}")
    print(f"  first columns: {list(df.columns[:12])}")
    if len(df.columns) > 12:
        print(f"  last columns:  {list(df.columns[-4:])}")

    layout, numeric_cols, path_col = detect_layout(df)
    print(f"\n  DETECTED LAYOUT: {layout}")
    if layout == "embedded":
        print(f"  -> {len(numeric_cols)} embedded feature columns; load directly from CSV (fast)")
    elif layout == "pointer":
        print(f"  -> feature vectors live in per-case .pt files via column '{path_col}'")
        print(f"  -> loading 16k tensors is heavier; run this as a Slurm job, not on login node")
        print(f"  sample path: {df[path_col].iloc[0]}")
    else:
        print("  -> could not confidently classify; inspect columns above")

    id_col = "study_id" if "study_id" in df.columns else None
    print(f"  ID column: {id_col}")

    if args.inspect_only:
        print("\n=== inspect-only: stopping here. Paste this back and we'll pick the run mode. ===")
        return

    train_split = pd.read_csv(args.train_split)
    val_split = pd.read_csv(args.val_split)
    df["_sid"] = df[id_col].astype(str)
    sid_to_pos = {s: i for i, s in enumerate(df["_sid"])}

    def rows_for(split_df):
        pos = split_df["StudyID"].astype(str).map(sid_to_pos)
        m = split_df[pos.notna()].copy()
        m["_pos"] = pos[pos.notna()].astype(int).values
        return m.reset_index(drop=True)

    train_m = rows_for(train_split)
    val_m = rows_for(val_split)
    print(f"\n  train matched: {len(train_m)} / {len(train_split)}")
    print(f"  val matched:   {len(val_m)} / {len(val_split)}")

    all_pos = pd.concat([train_m["_pos"], val_m["_pos"]]).unique()
    if layout == "embedded":
        feat_all = df[numeric_cols].values.astype(np.float32)
        pos_to_vec = {p: feat_all[p] for p in all_pos}
    else:
        print("\n  loading .pt vectors for matched studies only...")
        pos_to_vec = {}
        for p in all_pos:
            rel = df[path_col].iloc[p]
            full = rel if Path(rel).is_absolute() else str(Path(args.ctfm_root) / rel)
            pos_to_vec[p] = load_pt_vector(full)
        dims = {v.shape[0] for v in pos_to_vec.values()}
        print(f"  loaded {len(pos_to_vec)} vectors; dims present: {dims}")

    train_feats = np.stack([pos_to_vec[p] for p in train_m["_pos"].values])
    val_feats = np.stack([pos_to_vec[p] for p in val_m["_pos"].values])

    print("\n=== Raw (no centering) ===")
    sims_raw = l2norm(val_feats) @ l2norm(train_feats).T
    bsr = sims_raw[np.arange(len(val_feats)), sims_raw.argmax(1)]
    print(f"  mean={bsr.mean():.4f} min={bsr.min():.4f} max={bsr.max():.4f} std={bsr.std():.4f}")

    print("\n=== Mean-centered on training set ===")
    mean = train_feats.mean(0, keepdims=True)
    tc, vc = l2norm(train_feats - mean), l2norm(val_feats - mean)
    sims_c = vc @ tc.T
    idx_c = sims_c.argmax(1)
    bsc = sims_c[np.arange(len(idx_c)), idx_c]
    print(f"  mean={bsc.mean():.4f} min={bsc.min():.4f} max={bsc.max():.4f} std={bsc.std():.4f}")
    print(f"  percentiles(10/25/50/75/90): {np.percentile(bsc,[10,25,50,75,90]).round(4)}")

    pred = pd.DataFrame({
        "study_id": val_m["StudyID"].astype(str).values,
        "report": train_m.iloc[idx_c]["Report"].values,
    })
    ref = pd.DataFrame({
        "study_id": val_m["StudyID"].astype(str).values,
        "report": val_m["Report"].values,
    })
    pred_path = out_dir / "ctfm_top1_centered_predictions.csv"
    ref_path = out_dir / "internal_val_reference.csv"
    pred.to_csv(pred_path, index=False)
    ref.to_csv(ref_path, index=False)
    print(f"\nsaved:\n  {pred_path}\n  {ref_path}")
    print("\n=== Then compare CT-FM vs SwinUNETR on the true metric: ===")
    print("  python scripts/headline_metric.py --ref outputs/retrieval/internal_val_reference.csv \\")
    print("    --pred swinunetr=outputs/retrieval/swinunetr_top1_centered_predictions.csv \\")
    print(f"    --pred ctfm={pred_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Step 6 (mean-centering fix): confirmed the metadata/npz row order is NOT the
issue (100% match last run). But near-universal >0.999 similarity across all
400 validation queries against 16,068 candidates still isn't a real result -
a genuine std of ~0.000 across 400 scores means they're all clustered
together, not that most are exact and a few differ.

Likely cause: embedding anisotropy. Raw penultimate-layer features from an
encoder not trained with a contrastive objective (a generic SSL-pretrained
SwinUNETR used purely as a feature extractor, exactly this case) often share
one dominant direction across every input, which swamps cosine similarity
and makes almost everything look artificially close to 1.0 regardless of
actual content.

Fix: mean-center on the TRAINING set (fit only on train, avoid leaking val
into the transform), then L2-normalize, then compute cosine similarity. This
script reports raw vs. centered side by side so the effect is directly
visible rather than assumed. Worth noting: the old pipeline already had a
"_centered" variant of this matrix sitting on disk - circumstantial evidence
someone hit this same wall before - but we compute our own here (fit on our
fresh split) rather than trust a file centered against an unknown population.

Usage: same as before.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def l2norm(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1
    return x / n


def report_similarity_stats(best_sim, label):
    print(f"  [{label}] mean={best_sim.mean():.4f} min={best_sim.min():.4f} "
          f"max={best_sim.max():.4f} std={best_sim.std():.4f}")
    pct = np.percentile(best_sim, [10, 25, 50, 75, 90])
    print(f"  [{label}] percentiles (10/25/50/75/90): {pct.round(4)}")
    n_exact = int((best_sim > 0.9999).sum())
    print(f"  [{label}] near-exact (>0.9999) matches: {n_exact} / {len(best_sim)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature-matrix", required=True)
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--train-split", default="outputs/splits/internal_train_split.csv")
    ap.add_argument("--val-split", default="outputs/splits/internal_val_split.csv")
    ap.add_argument("--out-dir", default="outputs/retrieval")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Loading fresh splits ===")
    train_split = pd.read_csv(args.train_split)
    val_split = pd.read_csv(args.val_split)

    print("\n=== Loading npz (allow_pickle=True) ===")
    npz = np.load(args.feature_matrix, allow_pickle=True)
    X = npz["X"].astype(np.float32)
    npz_study_id = np.array([str(s) for s in npz["study_id"]])
    print(f"  X shape: {X.shape}")

    id_to_row = {sid: i for i, sid in enumerate(npz_study_id)}

    def attach(split_df):
        rows = split_df["StudyID"].astype(str).map(id_to_row)
        matched = split_df[rows.notna()].copy()
        matched["_feat_row"] = rows[rows.notna()].astype(int).values
        return matched.reset_index(drop=True)

    train_matched = attach(train_split)
    val_matched = attach(val_split)
    print(f"  train matched: {len(train_matched)} / {len(train_split)}")
    print(f"  val matched:   {len(val_matched)} / {len(val_split)}")

    train_feats_raw = X[train_matched["_feat_row"].values]
    val_feats_raw = X[val_matched["_feat_row"].values]

    print("\n=== Raw features, no centering (reproducing the previous result) ===")
    train_n = l2norm(train_feats_raw)
    val_n = l2norm(val_feats_raw)
    sims_raw = val_n @ train_n.T
    best_sim_raw = sims_raw[np.arange(len(val_n)), sims_raw.argmax(axis=1)]
    report_similarity_stats(best_sim_raw, "raw")

    print("\n=== Fixed: mean-centered on TRAINING set, then normalized ===")
    train_mean = train_feats_raw.mean(axis=0, keepdims=True)
    train_c = l2norm(train_feats_raw - train_mean)
    val_c = l2norm(val_feats_raw - train_mean)

    sims_c = val_c @ train_c.T
    best_idx_c = sims_c.argmax(axis=1)
    best_sim_c = sims_c[np.arange(len(best_idx_c)), best_idx_c]
    report_similarity_stats(best_sim_c, "centered")

    predicted_reports = train_matched.iloc[best_idx_c]["Report"].values
    pred_df = pd.DataFrame({
        "study_id": val_matched["StudyID"].astype(str).values,
        "report": predicted_reports,
    })
    ref_df = pd.DataFrame({
        "study_id": val_matched["StudyID"].astype(str).values,
        "report": val_matched["Report"].values,
    })
    pred_path = out_dir / "swinunetr_top1_centered_predictions.csv"
    ref_path = out_dir / "internal_val_reference.csv"
    pred_df.to_csv(pred_path, index=False)
    ref_df.to_csv(ref_path, index=False)

    print(f"\nsaved:\n  {pred_path}\n  {ref_path}")
    print("\n=== If 'centered' above looks healthy (spread out, not bunched near 1.0), run: ===")
    print(f"  python scripts/headline_metric.py --ref {ref_path} --pred swinunetr_centered={pred_path}")
    print("\n=== If 'centered' is STILL flat near 1.0, paste this output back before running the harness. ===")


if __name__ == "__main__":
    main()
    
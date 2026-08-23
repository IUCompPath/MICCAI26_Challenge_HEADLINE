#!/usr/bin/env python3
"""
Step 7: medoid / constant-baseline diagnostic.

We now have a real number for top-1 retrieval (0.1086 on the true metric).
Before investing further in retrieval refinements, this answers a genuinely
strategic question: how much of that score comes from case-specific
matching, versus what a single "most typical" report would get if used for
EVERY validation case?

If the medoid scores close to (or above) top-1 retrieval, per-case matching
isn't adding much value yet, and the next investment should go into
composition/classification. If the medoid scores much lower, per-case
retrieval is doing real work and refining it further is worth pursuing.

Medoid definition: the training study whose (raw) SwinUNETR feature vector
is closest to the training set's mean vector - the most "typical" case in
embedding space.

Usage:
    python scripts/06_medoid_baseline_test.py \
        --feature-matrix /path/to/swinunetr_feature_matrix.npz \
        --train-split outputs/splits/internal_train_split.csv \
        --val-split outputs/splits/internal_val_split.csv \
        --out-dir outputs/retrieval
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature-matrix", required=True)
    ap.add_argument("--train-split", default="outputs/splits/internal_train_split.csv")
    ap.add_argument("--val-split", default="outputs/splits/internal_val_split.csv")
    ap.add_argument("--out-dir", default="outputs/retrieval")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    train_split = pd.read_csv(args.train_split)
    val_split = pd.read_csv(args.val_split)

    npz = np.load(args.feature_matrix, allow_pickle=True)
    X = npz["X"].astype(np.float32)
    npz_study_id = np.array([str(s) for s in npz["study_id"]])
    id_to_row = {sid: i for i, sid in enumerate(npz_study_id)}

    def attach(split_df):
        rows = split_df["StudyID"].astype(str).map(id_to_row)
        matched = split_df[rows.notna()].copy()
        matched["_feat_row"] = rows[rows.notna()].astype(int).values
        return matched.reset_index(drop=True)

    train_matched = attach(train_split)
    val_matched = attach(val_split)
    print(f"train matched: {len(train_matched)} / {len(train_split)}")
    print(f"val matched:   {len(val_matched)} / {len(val_split)}")

    train_feats = X[train_matched["_feat_row"].values]
    train_mean = train_feats.mean(axis=0, keepdims=True)

    dists = np.linalg.norm(train_feats - train_mean, axis=1)
    medoid_pos = int(np.argmin(dists))
    medoid_report = train_matched.iloc[medoid_pos]["Report"]
    medoid_study_id = train_matched.iloc[medoid_pos]["StudyID"]

    print(f"\nMedoid study: {medoid_study_id}")
    print(f"  distance to train mean: {dists[medoid_pos]:.3f}  "
          f"(mean distance across all train: {dists.mean():.3f})")
    print(f"\nMedoid report text:\n{'-'*50}\n{medoid_report}\n{'-'*50}")

    pred_df = pd.DataFrame({
        "study_id": val_matched["StudyID"].astype(str).values,
        "report": [medoid_report] * len(val_matched),
    })
    pred_path = out_dir / "medoid_constant_predictions.csv"
    pred_df.to_csv(pred_path, index=False)
    print(f"\nsaved: {pred_path}")

    print("\n=== Now run: ===")
    print("  python scripts/headline_metric.py "
          "--ref outputs/retrieval/internal_val_reference.csv "
          "--pred swinunetr_top1_centered=outputs/retrieval/swinunetr_top1_centered_predictions.csv "
          f"--pred medoid_constant={pred_path}")


if __name__ == "__main__":
    main()

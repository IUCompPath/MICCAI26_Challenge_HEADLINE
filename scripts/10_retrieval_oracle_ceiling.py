#!/usr/bin/env python3
"""
Retrieval oracle ceiling: how good could retrieval get if selection were PERFECT?

Three different image encoders all landed within 0.006 of each other (~0.11),
and fusing them made things worse. That strongly suggests the vision model is
not the bottleneck - retrieval-of-whole-reports has an intrinsic ceiling,
because the retrieved report describes someone else's brain.

This measures that ceiling directly:
  - retrieve top-K candidates per validation study
  - score EVERY candidate against the true reference on the real metric
  - report realized top-1 vs. oracle best-of-K

Interpretation:
  - Large gap  -> a smarter reranker has real headroom; worth investing in.
  - Small gap  -> even PERFECT selection can't help much; retrieval is capped,
                  and composition (build the report from what's detected in
                  THIS scan) is the only remaining path.

Note the oracle is an upper bound no real system can reach (it peeks at the
reference to pick the best candidate). If even the cheating version can't get
far, the honest version certainly can't.

Usage (Slurm - scores K x 400 report pairs on GPU):
    python scripts/10_retrieval_oracle_ceiling.py \
        --registry outputs/features_registry/feature_registry.csv \
        --source ctfm_fused --top-k 20
"""
import torch  # first, so CUDA initializes cleanly

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

print(f"[startup] cuda available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("[startup] FATAL: no CUDA. Resubmit - likely an unhealthy node.")


def l2norm(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1
    return x / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default="outputs/features_registry/feature_registry.csv")
    ap.add_argument("--registry-root", default=".")
    ap.add_argument("--source", default="ctfm_fused")
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--train-split", default="outputs/splits/internal_train_split.csv")
    ap.add_argument("--val-split", default="outputs/splits/internal_val_split.csv")
    ap.add_argument("--out-dir", default="outputs/retrieval")
    ap.add_argument("--metric-script", default="scripts/headline_metric.py")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    registry = pd.read_csv(args.registry)
    row = registry[registry["name"] == args.source].iloc[0]
    rel = row["path"]
    full = rel if Path(rel).is_absolute() else str(Path(args.registry_root) / rel)
    npz = np.load(full, allow_pickle=True)
    X = npz["X"].astype(np.float32)
    sid_to_row = {str(s): i for i, s in enumerate(npz["study_id"])}
    print(f"source '{args.source}': {X.shape}")

    train_split = pd.read_csv(args.train_split).reset_index(drop=True)
    val_split = pd.read_csv(args.val_split).reset_index(drop=True)
    tr_rows = [sid_to_row[s] for s in train_split["StudyID"].astype(str)]
    va_rows = [sid_to_row[s] for s in val_split["StudyID"].astype(str)]

    tf, vf = X[tr_rows], X[va_rows]
    mean = tf.mean(0, keepdims=True)
    tc, vc = l2norm(tf - mean), l2norm(vf - mean)

    K = args.top_k
    print(f"\nretrieving top-{K} candidates per validation study...")
    sims = vc @ tc.T
    topk_idx = np.argpartition(-sims, K, axis=1)[:, :K]
    rows_ar = np.arange(len(vc))[:, None]
    order = np.argsort(-sims[rows_ar, topk_idx], axis=1)
    topk_idx = topk_idx[rows_ar, order]  # sorted best-first

    print("\nloading metric harness (GPU, one model load)...")
    spec = importlib.util.spec_from_file_location("hm", args.metric_script)
    hm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hm)
    hm._lazy_imports()
    scorer = hm.make_scorer()

    train_reports = train_split["Report"].astype(str).values
    val_reports = val_split["Report"].astype(str).values
    n_val = len(val_reports)

    # Score all K candidates for all val studies in ONE batched pass.
    flat_preds, flat_refs = [], []
    for i in range(n_val):
        for k in range(K):
            flat_preds.append(train_reports[topk_idx[i, k]])
            flat_refs.append(val_reports[i])
    print(f"scoring {len(flat_preds)} candidate/reference pairs...")

    b = hm.bertscore_f1(scorer, flat_preds, flat_refs)
    m = hm.meteor(flat_preds, flat_refs)
    r = hm.rouge_l(flat_preds, flat_refs)
    bl = hm.bleu4(flat_preds, flat_refs)
    per_pair = 0.70 * b + 0.30 * (m + r + bl) / 3.0
    grid = per_pair.reshape(n_val, K)

    realized = grid[:, 0].mean()
    print("\n" + "=" * 66)
    print(f"ORACLE CEILING - source '{args.source}', K={K}")
    print("=" * 66)
    print(f"realized (top-1, what we actually get):  {realized:.4f}")
    for kk in [1, 3, 5, 10, 20]:
        if kk <= K:
            oracle_k = grid[:, :kk].max(axis=1).mean()
            gap = oracle_k - realized
            print(f"oracle best-of-{kk:<3d} (perfect selection):  {oracle_k:.4f}   "
                  f"(headroom +{gap:.4f})")

    best_pos = grid.argmax(axis=1)
    print(f"\nwhere the best candidate actually sits:")
    print(f"  best is top-1 already: {(best_pos == 0).sum()}/{n_val} "
          f"({100*(best_pos==0).mean():.1f}%)")
    print(f"  median rank of best candidate: {int(np.median(best_pos))}")

    pd.DataFrame(grid).to_csv(out_dir / f"oracle_grid_{args.source}_k{K}.csv", index=False)
    print(f"\nsaved -> {out_dir / f'oracle_grid_{args.source}_k{K}.csv'}")
    print("\n=== Paste this back. It decides: rerank vs. composition. ===")


if __name__ == "__main__":
    main()

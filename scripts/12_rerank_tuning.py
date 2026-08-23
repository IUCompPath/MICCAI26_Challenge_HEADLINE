#!/usr/bin/env python3
"""
Reranker tuning - build on the consensus win.

Result so far:
    top1                0.1108
    consensus_hybrid    0.1566   <- big win, no training needed
    oracle best-of-20   0.2187   <- cheating limit

We captured ~42% of the available headroom. This script tries to capture more.

Two ideas being tested:

1. BIGGER POOL. The oracle ceiling rises with pool size
   (best-of-5=0.1762, best-of-10=0.1982, best-of-20=0.2187). A bigger pool may
   contain better reports for the consensus method to find. But a bigger pool
   also contains more junk, so this is not guaranteed to help - we measure it.

2. TRIMMED CONSENSUS. Right now every candidate votes equally when we measure
   agreement. But poor candidates may drag the consensus toward a bad answer.
   Trimmed consensus first finds the most-central candidates, then re-measures
   agreement using only the best-agreeing half, ignoring the outliers.

Efficiency note: the pairwise metric grid is computed ONCE per pool size and
reused across every strategy, instead of rescoring for each one.

Usage:
    python scripts/12_rerank_tuning.py \
        --registry outputs/features_registry/feature_registry.csv \
        --source ctfm_fused
"""
import torch

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

print(f"[startup] cuda available: {torch.cuda.is_available()}")


def l2norm(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1
    return x / n


def pairwise_grid(hm, scorer, pool_reports, K):
    """Return [n_val, K, K] matrix of full-metric similarity between candidates."""
    n_val = len(pool_reports)
    pa, pb, coords = [], [], []
    for i in range(n_val):
        for a in range(K):
            for b in range(K):
                if a == b:
                    continue
                pa.append(pool_reports[i][a])
                pb.append(pool_reports[i][b])
                coords.append((i, a, b))
    print(f"  scoring {len(pa)} pairs...")
    bf = hm.bertscore_f1(scorer, pa, pb)
    me = hm.meteor(pa, pb)
    ro = hm.rouge_l(pa, pb)
    bl = hm.bleu4(pa, pb)
    full = 0.70 * bf + 0.30 * (me + ro + bl) / 3.0

    G = np.zeros((n_val, K, K), dtype=np.float32)
    for idx, (i, a, b) in enumerate(coords):
        G[i, a, b] = full[idx]
    return G


def centrality(G):
    """Mean similarity of each candidate to all others. G: [n,K,K] -> [n,K]"""
    n, K, _ = G.shape
    return G.sum(axis=2) / (K - 1)


def trimmed_centrality(G, keep_frac=0.5):
    """Re-measure agreement using only the top-agreeing fraction of candidates."""
    n, K, _ = G.shape
    base = centrality(G)
    n_keep = max(2, int(K * keep_frac))
    out = np.zeros((n, K), dtype=np.float32)
    for i in range(n):
        keep = np.argsort(-base[i])[:n_keep]
        for a in range(K):
            vals = [G[i, a, b] for b in keep if b != a]
            out[i, a] = float(np.mean(vals)) if vals else 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default="outputs/features_registry/feature_registry.csv")
    ap.add_argument("--registry-root", default=".")
    ap.add_argument("--source", default="ctfm_fused")
    ap.add_argument("--pool-sizes", nargs="+", type=int, default=[20, 30, 50])
    ap.add_argument("--train-split", default="outputs/splits/internal_train_split.csv")
    ap.add_argument("--val-split", default="outputs/splits/internal_val_split.csv")
    ap.add_argument("--out-dir", default="outputs/retrieval")
    ap.add_argument("--metric-script", default="scripts/headline_metric.py")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    registry = pd.read_csv(args.registry)
    row = registry[registry["name"] == args.source].iloc[0]
    rel = row["path"]
    full_path = rel if Path(rel).is_absolute() else str(Path(args.registry_root) / rel)
    npz = np.load(full_path, allow_pickle=True)
    X = npz["X"].astype(np.float32)
    sid_to_row = {str(s): i for i, s in enumerate(npz["study_id"])}

    train_split = pd.read_csv(args.train_split).reset_index(drop=True)
    val_split = pd.read_csv(args.val_split).reset_index(drop=True)
    tr_rows = [sid_to_row[s] for s in train_split["StudyID"].astype(str)]
    va_rows = [sid_to_row[s] for s in val_split["StudyID"].astype(str)]

    tf, vf = X[tr_rows], X[va_rows]
    mean = tf.mean(0, keepdims=True)
    tc, vc = l2norm(tf - mean), l2norm(vf - mean)
    sims = vc @ tc.T

    spec = importlib.util.spec_from_file_location("hm", args.metric_script)
    hm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hm)
    hm._lazy_imports()
    scorer = hm.make_scorer()

    train_reports = train_split["Report"].astype(str).values
    val_reports = list(val_split["Report"].astype(str).values)
    n_val = len(val_reports)

    ref_path = out_dir / "internal_val_reference.csv"
    pd.DataFrame({"study_id": val_split["StudyID"].astype(str).values,
                  "report": val_reports}).to_csv(ref_path, index=False)

    all_results = []
    for K in args.pool_sizes:
        print(f"\n=== pool size K={K} ===")
        topk = np.argpartition(-sims, K, axis=1)[:, :K]
        rr = np.arange(n_val)[:, None]
        topk = topk[rr, np.argsort(-sims[rr, topk], axis=1)]

        pool_reports = [[train_reports[j] for j in topk[i]] for i in range(n_val)]
        G = pairwise_grid(hm, scorer, pool_reports, K)

        cen = centrality(G)
        strategies = {
            f"top1_K{K}": np.zeros(n_val, dtype=int),
            f"consensus_K{K}": cen.argmax(1),
            f"trimmed50_K{K}": trimmed_centrality(G, 0.5).argmax(1),
            f"trimmed30_K{K}": trimmed_centrality(G, 0.3).argmax(1),
        }

        for name, pick in strategies.items():
            chosen = [pool_reports[i][pick[i]] for i in range(n_val)]
            res = hm.evaluate(scorer, chosen, val_reports)
            res["system"] = name
            res["mean_rank"] = float(pick.mean())
            all_results.append(res)
            pd.DataFrame({"study_id": val_split["StudyID"].astype(str).values,
                          "report": chosen}).to_csv(out_dir / f"rerank_{name}.csv", index=False)
            print(f"  {name:22s} Score={res['Score']:.4f}  mean_rank={pick.mean():.1f}")

    df = pd.DataFrame(all_results).set_index("system").sort_values("Score", ascending=False)
    cols = ["Score", "BERTScore", "METEOR", "ROUGE-L", "BLEU-4", "mean_rank", "n"]
    print("\n" + "=" * 80)
    print("TUNING RESULTS   (previous best: consensus K=20 = 0.1566)")
    print("=" * 80)
    print(df[cols].round(4).to_string())
    df[cols].to_csv(out_dir / "rerank_tuning.csv")
    print(f"\nsaved -> {out_dir / 'rerank_tuning.csv'}")


if __name__ == "__main__":
    main()

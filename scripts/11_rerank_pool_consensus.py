#!/usr/bin/env python3
"""
Pool consensus reranker.

The oracle result reframed the problem:
  realized top-1        = 0.1108
  oracle best-of-20     = 0.2187   (+0.108 headroom, nearly 2x)
  top-1 is best only      5.2% of the time
  median rank of best     9

So the retrieved pool USUALLY CONTAINS a good report - we just pick the wrong
one. Retrieval isn't the bottleneck; SELECTION is. Improving the image encoder
is saturated (three encoders landed within 0.006). The leverage is entirely on
the text side now.

Idea: image-cosine rank-1 uses only visual similarity. But if several
independently-retrieved neighbours describe similar findings, the report
expressing that CONSENSUS is more likely close to the truth than any single
outlier. So instead of taking rank-1, take the candidate that is most textually
CENTRAL to the pool (highest mean text-similarity to the other candidates).

Strategies compared (all training-free):
  top1              - baseline; image-cosine rank-1
  consensus_bert    - pool medoid by BERTScore F1 (matches the 70% metric term)
  consensus_rougeL  - pool medoid by ROUGE-L (cheap lexical proxy)
  consensus_hybrid  - medoid by the full official metric (candidate vs candidate)
  weighted_consensus- consensus score weighted by image-similarity rank

Everything is scored against the true reference on the real metric at the end.

Usage:
    python scripts/11_rerank_pool_consensus.py \
        --registry outputs/features_registry/feature_registry.csv \
        --source ctfm_fused --top-k 20
"""
import torch  # first, for clean CUDA init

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

    train_split = pd.read_csv(args.train_split).reset_index(drop=True)
    val_split = pd.read_csv(args.val_split).reset_index(drop=True)
    tr_rows = [sid_to_row[s] for s in train_split["StudyID"].astype(str)]
    va_rows = [sid_to_row[s] for s in val_split["StudyID"].astype(str)]

    tf, vf = X[tr_rows], X[va_rows]
    mean = tf.mean(0, keepdims=True)
    tc, vc = l2norm(tf - mean), l2norm(vf - mean)

    K = args.top_k
    sims = vc @ tc.T
    topk_idx = np.argpartition(-sims, K, axis=1)[:, :K]
    rows_ar = np.arange(len(vc))[:, None]
    order = np.argsort(-sims[rows_ar, topk_idx], axis=1)
    topk_idx = topk_idx[rows_ar, order]
    topk_sim = sims[rows_ar, topk_idx]
    print(f"retrieved top-{K} pool for {len(vc)} val studies")

    spec = importlib.util.spec_from_file_location("hm", args.metric_script)
    hm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hm)
    hm._lazy_imports()
    scorer = hm.make_scorer()

    train_reports = train_split["Report"].astype(str).values
    val_reports = val_split["Report"].astype(str).values
    n_val = len(val_reports)

    # Build all candidate-vs-candidate pairs within each pool, in one batch.
    print(f"\nscoring within-pool candidate similarity "
          f"({n_val} pools x {K}x{K-1} pairs = {n_val*K*(K-1)} comparisons)...")
    pa, pb = [], []
    for i in range(n_val):
        cands = [train_reports[j] for j in topk_idx[i]]
        for a in range(K):
            for b in range(K):
                if a == b:
                    continue
                pa.append(cands[a])
                pb.append(cands[b])

    b_f1 = hm.bertscore_f1(scorer, pa, pb)
    r_l = hm.rouge_l(pa, pb)
    met = hm.meteor(pa, pb)
    bl4 = hm.bleu4(pa, pb)
    full_metric = 0.70 * b_f1 + 0.30 * (met + r_l + bl4) / 3.0

    per_pool = K * (K - 1)
    B = b_f1.reshape(n_val, per_pool)
    R = r_l.reshape(n_val, per_pool)
    F = full_metric.reshape(n_val, per_pool)

    def mean_to_others(flat):
        # flat: [n_val, K*(K-1)] -> mean similarity of each candidate to the other K-1
        out = np.zeros((n_val, K), dtype=np.float32)
        for i in range(n_val):
            pos = 0
            for a in range(K):
                acc = 0.0
                for b in range(K):
                    if a == b:
                        continue
                    acc += flat[i, pos]
                    pos += 1
                out[i, a] = acc / (K - 1)
        return out

    cen_bert = mean_to_others(B)
    cen_rouge = mean_to_others(R)
    cen_full = mean_to_others(F)

    rank_w = 1.0 / (1.0 + np.arange(K))[None, :]
    cen_weighted = cen_full * (0.5 + 0.5 * rank_w)

    strategies = {
        "top1": np.zeros(n_val, dtype=int),
        "consensus_bert": cen_bert.argmax(1),
        "consensus_rougeL": cen_rouge.argmax(1),
        "consensus_hybrid": cen_full.argmax(1),
        "weighted_consensus": cen_weighted.argmax(1),
    }

    ref_path = out_dir / "internal_val_reference.csv"
    pd.DataFrame({"study_id": val_split["StudyID"].astype(str).values,
                  "report": val_reports}).to_csv(ref_path, index=False)

    print("\n=== Scoring each strategy on the true metric ===")
    results = []
    for name, pick in strategies.items():
        chosen = [train_reports[topk_idx[i, pick[i]]] for i in range(n_val)]
        path = out_dir / f"rerank_{name}_predictions.csv"
        pd.DataFrame({"study_id": val_split["StudyID"].astype(str).values,
                      "report": chosen}).to_csv(path, index=False)
        res = hm.evaluate(scorer, chosen, list(val_reports))
        res["system"] = name
        res["mean_picked_rank"] = float(pick.mean())
        results.append(res)
        print(f"  scored {name:20s} mean picked rank={pick.mean():.1f}")

    df = pd.DataFrame(results).set_index("system").sort_values("Score", ascending=False)
    cols = ["Score", "BERTScore", "METEOR", "ROUGE-L", "BLEU-4", "mean_picked_rank", "n"]
    print("\n" + "=" * 78)
    print(f"RERANKER COMPARISON  (top-1 baseline = 0.1108, oracle best-of-{K} = 0.2187)")
    print("=" * 78)
    print(df[cols].round(4).to_string())
    df[cols].to_csv(out_dir / "rerank_comparison.csv")
    print(f"\nsaved -> {out_dir / 'rerank_comparison.csv'}")


if __name__ == "__main__":
    main()

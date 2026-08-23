#!/usr/bin/env python3
"""
Improve consensus copying - our best method (0.1631).

Composition is now closed (best 0.1333, loses clearly). Copying the
most-agreed report is what works, so we push on that.

Current method: retrieve 50 candidates, pick the one most similar to the
other 49 (judged by the full official metric), ignore image rank entirely.

THREE IDEAS TESTED (all cheap, no training):

1. BERT-WEIGHTED AGREEMENT.
   The official score is 70% BERTScore. But our agreement vote currently uses
   the full mixed metric. If BERTScore is what really counts, maybe agreement
   should be judged mostly (or purely) by BERTScore too.

2. BLEND TEXT AGREEMENT WITH IMAGE SIMILARITY.
   Right now we throw away the image ranking completely once we have the pool.
   But image similarity is weak, not useless. A candidate that is BOTH visually
   similar AND textually agreed is probably better than one that is only
   textually agreed. We blend the two and tune the weight alpha:
        final = alpha * text_agreement + (1 - alpha) * image_similarity
   alpha=1.0 is our current method; alpha=0.0 is plain top-1.

3. BIG POOL, RESTRICTED VOTING.
   Retrieve 100 candidates (more chances a good report is present), but let
   only the best-agreeing ones actually vote, to keep the junk out.

The expensive pairwise grid is computed ONCE and reused across every variant.

Usage:
    python scripts/16_improve_consensus.py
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


def minmax_rows(a):
    """Scale each row to 0..1 so two different score types can be blended."""
    lo = a.min(axis=1, keepdims=True)
    hi = a.max(axis=1, keepdims=True)
    rng = np.where(hi - lo < 1e-8, 1.0, hi - lo)
    return (a - lo) / rng


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default="outputs/features_registry/feature_registry.csv")
    ap.add_argument("--registry-root", default=".")
    ap.add_argument("--source", default="ctfm_fused")
    ap.add_argument("--pool", type=int, default=100)
    ap.add_argument("--train-split", default="outputs/splits/internal_train_split.csv")
    ap.add_argument("--val-split", default="outputs/splits/internal_val_split.csv")
    ap.add_argument("--out-dir", default="outputs/retrieval")
    ap.add_argument("--metric-script", default="scripts/headline_metric.py")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    registry = pd.read_csv(args.registry)
    rel = registry[registry["name"] == args.source].iloc[0]["path"]
    fp = rel if Path(rel).is_absolute() else str(Path(args.registry_root) / rel)
    npz = np.load(fp, allow_pickle=True)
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

    P = args.pool
    topk = np.argpartition(-sims, P, axis=1)[:, :P]
    rr = np.arange(len(vc))[:, None]
    topk = topk[rr, np.argsort(-sims[rr, topk], axis=1)]
    img_sim = sims[rr, topk]                    # [n_val, P] image similarity, best first

    train_reports = train_split["Report"].astype(str).values
    val_reports = list(val_split["Report"].astype(str).values)
    n_val = len(val_reports)
    pools = [[train_reports[j] for j in topk[i]] for i in range(n_val)]

    spec = importlib.util.spec_from_file_location("hm", args.metric_script)
    hm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hm)
    hm._lazy_imports()
    scorer = hm.make_scorer()

    # ---- ONE expensive pass: all candidate-vs-candidate pairs in the pool ----
    print(f"\nscoring within-pool pairs: {n_val} pools x {P}x{P-1} = "
          f"{n_val*P*(P-1)} comparisons (this is the slow part)...")
    pa, pb, coords = [], [], []
    for i in range(n_val):
        for a in range(P):
            for b in range(P):
                if a != b:
                    pa.append(pools[i][a]); pb.append(pools[i][b]); coords.append((i, a, b))

    bert = hm.bertscore_f1(scorer, pa, pb)
    met = hm.meteor(pa, pb)
    rou = hm.rouge_l(pa, pb)
    ble = hm.bleu4(pa, pb)
    full = 0.70 * bert + 0.30 * (met + rou + ble) / 3.0

    GB = np.zeros((n_val, P, P), dtype=np.float32)   # BERTScore only
    GF = np.zeros((n_val, P, P), dtype=np.float32)   # full official metric
    for idx, (i, a, b) in enumerate(coords):
        GB[i, a, b] = bert[idx]
        GF[i, a, b] = full[idx]

    def centrality(G, K):
        sub = G[:, :K, :K]
        return sub.sum(axis=2) / (K - 1)          # [n_val, K]

    pd.DataFrame({"study_id": val_split["StudyID"].astype(str).values,
                  "report": val_reports}).to_csv(out_dir / "internal_val_reference.csv", index=False)

    results = []

    def run(name, pick_idx):
        chosen = [pools[i][pick_idx[i]] for i in range(n_val)]
        res = hm.evaluate(scorer, chosen, val_reports)
        res["system"] = name
        res["mean_rank"] = float(np.mean(pick_idx))
        results.append(res)
        pd.DataFrame({"study_id": val_split["StudyID"].astype(str).values,
                      "report": chosen}).to_csv(out_dir / f"cons2_{name}.csv", index=False)
        print(f"  {name:28s} Score={res['Score']:.4f}  mean_rank={np.mean(pick_idx):.1f}")

    print("\n=== baseline (reproduce current best) ===")
    run("baseline_full_K50", centrality(GF, 50).argmax(1))

    print("\n=== idea 1: judge agreement by BERTScore only ===")
    for K in [50, 100]:
        run(f"bertonly_K{K}", centrality(GB, K).argmax(1))

    print("\n=== idea 2: blend text agreement with image similarity ===")
    cen50 = minmax_rows(centrality(GF, 50))
    img50 = minmax_rows(img_sim[:, :50])
    for alpha in [0.6, 0.7, 0.8, 0.9, 1.0]:
        blend = alpha * cen50 + (1 - alpha) * img50
        run(f"blend_a{alpha:.1f}_K50", blend.argmax(1))

    print("\n=== idea 3: bigger pool, larger vote ===")
    for K in [70, 100]:
        run(f"full_K{K}", centrality(GF, K).argmax(1))

    print("\n=== idea 3b: pool 100, but only top-50 agreers vote ===")
    cen100 = centrality(GF, 100)
    top_voters = np.argsort(-cen100, axis=1)[:, :50]
    restricted = np.zeros((n_val, 100), dtype=np.float32)
    for i in range(n_val):
        keep = top_voters[i]
        for a in range(100):
            vals = GF[i, a, keep]
            restricted[i, a] = vals.sum() / max(1, len(keep) - 1)
    run("restricted_vote_100to50", restricted.argmax(1))

    df = pd.DataFrame(results).set_index("system").sort_values("Score", ascending=False)
    cols = ["Score", "BERTScore", "METEOR", "ROUGE-L", "BLEU-4", "mean_rank", "n"]
    print("\n" + "=" * 84)
    print("IMPROVED CONSENSUS   (previous best = 0.1631, oracle limit = 0.2187)")
    print("=" * 84)
    print(df[cols].round(4).to_string())
    df[cols].to_csv(out_dir / "improved_consensus.csv")
    print(f"\nsaved -> {out_dir / 'improved_consensus.csv'}")
    print(f"\nbest now: {df['Score'].max():.4f}  (was 0.1631)")


if __name__ == "__main__":
    main()

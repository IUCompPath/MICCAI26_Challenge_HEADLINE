#!/usr/bin/env python3
"""
Length-aware consensus - fix the short-report bias.

THE DISCOVERY
-------------
Comparing our output against the old 0.2114 submission revealed a real bug:

                      25th   median   75th
  old system (0.2114)  110     132     160
  OUR system (0.1631)   82      97     116
  true training reports  -     123       -

Our reports are far too SHORT. The old system's length matched the real
reports; ours does not.

WHY THIS HAPPENS
----------------
Consensus picks the candidate that agrees most with the other candidates.
Short, generic reports agree with everything - they contain only the common
boilerplate and no specific findings to disagree about. So consensus has a
STRUCTURAL BIAS toward short reports. That is a flaw in the method, not bad luck.

WHY IT COSTS POINTS
-------------------
  - BLEU-4 applies a brevity penalty to short output. Ours is 0.038 (awful).
  - ROUGE-L rewards recall; a short report simply cannot cover the reference.
Both are in the 30% bucket, and a short report also misses semantic content
that BERTScore (the 70% term) would reward.

THE FIX
-------
Add a length prior: penalize candidates whose length is far from the true
median (123 words). Prefer candidates near it. Tested three ways:

  1. soft penalty  - consensus_score - lambda * |log(len / median)|
  2. hard band     - only candidates within a length window may be chosen
  3. combined      - band filter, then soft penalty inside it

The median target is estimated from the TRAINING reports only (no peeking at
validation).

Usage:
    python scripts/19_length_aware_consensus.py --top-k 50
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default="outputs/features_registry/feature_registry.csv")
    ap.add_argument("--registry-root", default=".")
    ap.add_argument("--source", default="ctfm_fused")
    ap.add_argument("--top-k", type=int, default=50)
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

    K = args.top_k
    topk = np.argpartition(-sims, K, axis=1)[:, :K]
    rr = np.arange(len(vc))[:, None]
    topk = topk[rr, np.argsort(-sims[rr, topk], axis=1)]

    train_reports = train_split["Report"].astype(str).values
    val_reports = list(val_split["Report"].astype(str).values)
    n_val = len(val_reports)

    train_len = np.array([len(r.split()) for r in train_reports], dtype=np.float32)
    median_len = float(np.median(train_len))
    print(f"\ntarget median report length (from TRAINING reports): {median_len:.0f} words")

    cand_len = train_len[topk]                       # [n_val, K]
    pools = [[train_reports[j] for j in topk[i]] for i in range(n_val)]

    spec = importlib.util.spec_from_file_location("hm", args.metric_script)
    hm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hm)
    hm._lazy_imports()
    scorer = hm.make_scorer()

    print(f"\nscoring within-pool agreement ({n_val} x {K}x{K-1} pairs)...")
    pa, pb = [], []
    for i in range(n_val):
        for a in range(K):
            for b in range(K):
                if a != b:
                    pa.append(pools[i][a]); pb.append(pools[i][b])
    cb = hm.bertscore_f1(scorer, pa, pb)
    cm = hm.meteor(pa, pb); cr = hm.rouge_l(pa, pb); cbl = hm.bleu4(pa, pb)
    cfull = 0.70 * cb + 0.30 * (cm + cr + cbl) / 3.0
    CONS = cfull.reshape(n_val, K, K - 1).mean(axis=2).astype(np.float32)

    # length deviation of each candidate from the target median, in log space
    log_dev = np.abs(np.log(np.clip(cand_len / median_len, 0.2, 5.0))).astype(np.float32)

    pd.DataFrame({"study_id": val_split["StudyID"].astype(str).values,
                  "report": val_reports}).to_csv(out_dir / "internal_val_reference.csv",
                                                 index=False)

    results = []

    def run(name, pick):
        chosen = [pools[i][pick[i]] for i in range(n_val)]
        lens = np.array([len(c.split()) for c in chosen])
        res = hm.evaluate(scorer, chosen, val_reports)
        res["system"] = name
        res["med_len"] = float(np.median(lens))
        results.append(res)
        pd.DataFrame({"study_id": val_split["StudyID"].astype(str).values,
                      "report": chosen}).to_csv(out_dir / f"len_{name}.csv", index=False)
        print(f"  {name:22s} Score={res['Score']:.4f}  median_len={np.median(lens):.0f}  "
              f"BLEU4={res['BLEU-4']:.4f}")

    print("\n=== baseline (current best, no length awareness) ===")
    run("consensus_plain", CONS.argmax(1))

    print("\n=== fix 1: soft length penalty ===")
    for lam in [0.02, 0.05, 0.10, 0.20]:
        run(f"soft_lam{lam:.2f}", (CONS - lam * log_dev).argmax(1))

    print("\n=== fix 2: hard length band (only candidates in the band can win) ===")
    for lo, hi in [(0.7, 1.5), (0.8, 1.4), (0.9, 1.3)]:
        ratio = cand_len / median_len
        ok = (ratio >= lo) & (ratio <= hi)
        masked = np.where(ok, CONS, -np.inf)
        # if a pool has no candidate in the band, fall back to plain consensus
        empty = ~ok.any(axis=1)
        masked[empty] = CONS[empty]
        run(f"band_{lo}_{hi}", masked.argmax(1))

    print("\n=== fix 3: band + soft penalty combined ===")
    ratio = cand_len / median_len
    ok = (ratio >= 0.8) & (ratio <= 1.4)
    for lam in [0.05, 0.10]:
        sc = CONS - lam * log_dev
        masked = np.where(ok, sc, -np.inf)
        empty = ~ok.any(axis=1)
        masked[empty] = sc[empty]
        run(f"band+soft_lam{lam:.2f}", masked.argmax(1))

    df = pd.DataFrame(results).set_index("system").sort_values("Score", ascending=False)
    cols = ["Score", "BERTScore", "METEOR", "ROUGE-L", "BLEU-4", "med_len", "n"]
    print("\n" + "=" * 84)
    print("LENGTH-AWARE CONSENSUS")
    print(f"  plain consensus = 0.1631 (median 97 words) | true reports = {median_len:.0f} words")
    print(f"  old 0.2114 system produced median 132 words")
    print("=" * 84)
    print(df[cols].round(4).to_string())
    df[cols].to_csv(out_dir / "length_aware_results.csv")
    print(f"\nsaved -> {out_dir / 'length_aware_results.csv'}")

    best = df["Score"].max()
    print(f"\nbest = {best:.4f}  (was 0.1631)")
    if best > 0.1631:
        print(f"IMPROVED by +{best - 0.1631:.4f} -> use '{df['Score'].idxmax()}'")
    else:
        print("no improvement - length was not the issue")


if __name__ == "__main__":
    main()

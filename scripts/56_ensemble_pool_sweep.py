#!/usr/bin/env python3
"""
Which TOP_K should the ENSEMBLE container use?

We confirmed the ensemble gain at pool 80 (0.1935 -> 0.2025, +0.0091 on 400
studies). But the container is set to TOP_K=30, because pool 30 beat pool 80 on
the OFFICIAL sanity-check A/B (0.2404 vs 0.2357). We have never checked whether
the ensemble gain survives at pool 30.

This computes the generation-vs-candidate pairs ONCE for the full pool, caches
them, then sweeps every pool size instantly by slicing - because the cached
candidate-vs-candidate grid and the new generation row/column are all we need.

Note on why smaller pools might behave differently in an ensemble: with fewer
real reports, the single generated report is a larger fraction of the pool, so
consensus weighs it more heavily. That could help or hurt - measure it.

Usage:
    python scripts/56_ensemble_pool_sweep.py \
        --cache outputs/cache/best_p80_full.npz \
        --gen   outputs/vlm/generated_ep1.csv
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="outputs/cache/best_p80_full.npz")
    ap.add_argument("--gen", default="outputs/vlm/generated_ep1.csv")
    ap.add_argument("--metric-script", default="scripts/headline_metric.py")
    ap.add_argument("--pair-cache", default="outputs/cache/gen_vs_cand.npz")
    ap.add_argument("--out-dir", default="outputs/vlm")
    args = ap.parse_args()

    c = np.load(args.cache, allow_pickle=True)
    P = int(c["pool"])
    GB, GF, truth = c["GB"], c["GF"], c["truth"]
    val_sids = [str(s) for s in c["val_sids"]]
    val_reports = [str(r) for r in c["val_reports"]]
    pools = [json.loads(s) for s in c["pool_reports"]]
    n = len(val_sids)
    print(f"cache: {n} studies, pool {P}")

    gen_df = pd.read_csv(args.gen)
    gen_df["study_id"] = gen_df["study_id"].astype(str)
    gmap = dict(zip(gen_df["study_id"], gen_df["report"].astype(str)))
    gens = [gmap[s] for s in val_sids]

    spec = importlib.util.spec_from_file_location("hm", args.metric_script)
    hm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hm)
    hm._lazy_imports()
    scorer = hm.make_scorer()

    def full_metric(h, r):
        bf = hm.bertscore_f1(scorer, h, r)
        me = hm.meteor(h, r); ro = hm.rouge_l(h, r); bl = hm.bleu4(h, r)
        return bf, 0.70 * bf + 0.30 * (me + ro + bl) / 3.0

    pc = Path(args.pair_cache)
    if pc.exists():
        print(f"reusing cached generation pairs from {pc}")
        z = np.load(pc)
        bf_cg, full_cg = z["bf_cg"], z["full_cg"]
        bf_gc, full_gc = z["bf_gc"], z["full_gc"]
        full_gr = z["full_gr"]
    else:
        print(f"\nscoring generation-vs-candidate pairs "
              f"({n} x {P} x 2 = {n*P*2}) - once, then cached...")
        pa, pb, qa, qb = [], [], [], []
        for i in range(n):
            for a in range(P):
                pa.append(pools[i][a]); pb.append(gens[i])
                qa.append(gens[i]);     qb.append(pools[i][a])
        bf_cg, full_cg = full_metric(pa, pb)
        bf_gc, full_gc = full_metric(qa, qb)
        bf_cg = bf_cg.reshape(n, P); full_cg = full_cg.reshape(n, P)
        bf_gc = bf_gc.reshape(n, P); full_gc = full_gc.reshape(n, P)
        print(f"scoring generation vs reference ({n} pairs)...")
        _, full_gr = full_metric(gens, val_reports)
        pc.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(pc, bf_cg=bf_cg, full_cg=full_cg,
                            bf_gc=bf_gc, full_gc=full_gc, full_gr=full_gr)
        print(f"cached -> {pc}")

    # ---- sweep pool sizes ----
    sizes = [k for k in [10, 20, 30, 40, 50, 60, 80] if k <= P]
    print("\n" + "=" * 78)
    print("ENSEMBLE vs POOL SIZE   (retrieval-only shown for comparison)")
    print("=" * 78)
    print(f"{'K':>4} | {'retr only':>10} | {'ens full':>9} {'gen%':>5} | "
          f"{'ens bert':>9} {'gen%':>5}")
    print("-" * 60)

    rows = []
    for K in sizes:
        Ke = K + 1
        # retrieval-only baseline at this K
        cr = GF[:, :K, :K].sum(2) / max(1, K - 1)
        s_ret = truth[np.arange(n), cr.argmax(1)].mean()

        # extended grids with the generation as candidate index K
        GFe = np.zeros((n, Ke, Ke), dtype=np.float32)
        GBe = np.zeros((n, Ke, Ke), dtype=np.float32)
        GFe[:, :K, :K] = GF[:, :K, :K]
        GBe[:, :K, :K] = GB[:, :K, :K]
        GFe[:, :K, K] = full_cg[:, :K]
        GBe[:, :K, K] = bf_cg[:, :K]
        GFe[:, K, :K] = full_gc[:, :K]
        GBe[:, K, :K] = bf_gc[:, :K]
        truth_e = np.concatenate([truth[:, :K], full_gr[:, None]], axis=1)

        pf = (GFe.sum(2) / (Ke - 1)).argmax(1)
        pb_ = (GBe.sum(2) / (Ke - 1)).argmax(1)
        s_full = truth_e[np.arange(n), pf].mean()
        s_bert = truth_e[np.arange(n), pb_].mean()
        g_full = 100 * (pf == K).mean()
        g_bert = 100 * (pb_ == K).mean()
        rows.append((K, s_ret, s_full, g_full, s_bert, g_bert))
        print(f"{K:4d} | {s_ret:10.4f} | {s_full:9.4f} {g_full:4.0f}% | "
              f"{s_bert:9.4f} {g_bert:4.0f}%")

    arr = np.array(rows)
    bi_f = arr[:, 2].argmax(); bi_b = arr[:, 4].argmax()
    print()
    print(f"best ens_full : K={int(arr[bi_f,0]):2d}  {arr[bi_f,2]:.4f}")
    print(f"best ens_bert : K={int(arr[bi_b,0]):2d}  {arr[bi_b,4]:.4f}")
    print(f"retrieval-only best: K={int(arr[arr[:,1].argmax(),0]):2d}  {arr[:,1].max():.4f}")

    df = pd.DataFrame(rows, columns=["K", "retrieval_only", "ens_full",
                                     "gen_pct_full", "ens_bert", "gen_pct_bert"])
    df.to_csv(Path(args.out_dir) / "ensemble_pool_sweep.csv", index=False)
    print(f"\nsaved -> {Path(args.out_dir) / 'ensemble_pool_sweep.csv'}")
    print("\nUse the winning K as TOP_K in the container's inference.py.")


if __name__ == "__main__":
    main()

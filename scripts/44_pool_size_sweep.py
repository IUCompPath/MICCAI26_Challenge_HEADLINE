#!/usr/bin/env python3
"""
Does a SMALLER pool score better? (cache-based, runs in seconds)

THE OFFICIAL EVIDENCE
---------------------
Two sanity-check submissions, same Method ID = same evaluation data:
    pool 30  ->  0.2404   (BERTScore 0.2665)
    pool 80  ->  0.2357   (BERTScore 0.2608)
Pool 30 WINS. Bigger pool = lower BERTScore = lower score.

THE HYPOTHESIS
--------------
A bigger pool makes the most-central candidate more GENERIC (it must agree with
more reports). This metric rewards SPECIFIC clinical language - the same reason
composition (0.133), sentence-stripping (0.155) and finding-correction (0.176)
all failed. Anything that makes the output more average hurts.

If true, pool sizes BELOW 30 - which we have never tested - may score higher.

THE CONFOUND WE MUST CHECK
--------------------------
Locally, bigger pools always won (K30 0.1809 -> K80 0.1898). But every local
pool-size test used FULL-METRIC consensus, while the container uses
BERTSCORE-ONLY consensus. We never tested BERT-only across pool sizes.

The cache stores both grids (GB = BERTScore, GF = full metric) at pool 80, and
candidates are ordered by similarity - so slicing [:K, :K] gives the exact
pool-K result. Both utilities, every pool size, in seconds.

Usage:
    python scripts/44_pool_size_sweep.py --cache outputs/cache/best_p80_sub100.npz
"""
import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="outputs/cache/best_p80_sub100.npz")
    args = ap.parse_args()

    c = np.load(args.cache, allow_pickle=True)
    GB, GF, truth = c["GB"], c["GF"], c["truth"]
    cand_len = c["cand_len"]
    P = int(c["pool"]); n = truth.shape[0]
    print(f"cache: {n} studies, pool {P}")
    print(f"  top-1  {truth[:, 0].mean():.4f}")
    print(f"  oracle {truth.max(1).mean():.4f}\n")

    median_len = float(np.median(cand_len))
    log_dev = np.abs(np.log(np.clip(cand_len / median_len, 0.2, 5.0)))

    sizes = [5, 10, 15, 20, 25, 30, 40, 50, 60, 80]
    sizes = [k for k in sizes if k <= P]

    print("Slicing the cached grid to each pool size. Candidates are ordered by")
    print("similarity, so [:K,:K] is exactly what a pool-K run would see.\n")
    print(f"{'pool':>5} | {'BERT-only':>10} {'+len':>8} | {'full-metric':>11} {'+len':>8}")
    print("-" * 52)

    rows = []
    for K in sizes:
        # BERTScore-only consensus (what the CONTAINER does)
        cb = GB[:, :K, :K].sum(2) / max(1, K - 1)
        pb = truth[np.arange(n), cb.argmax(1)].mean()
        pb_len = truth[np.arange(n), (cb - 0.01 * log_dev[:, :K]).argmax(1)].mean()

        # full-metric consensus (what our LOCAL experiments did)
        cf = GF[:, :K, :K].sum(2) / max(1, K - 1)
        pf = truth[np.arange(n), cf.argmax(1)].mean()
        pf_len = truth[np.arange(n), (cf - 0.01 * log_dev[:, :K]).argmax(1)].mean()

        rows.append((K, pb, pb_len, pf, pf_len))
        print(f"{K:5d} | {pb:10.4f} {pb_len:8.4f} | {pf:11.4f} {pf_len:8.4f}")

    arr = np.array(rows)
    print()
    for col, name in [(1, "BERT-only"), (3, "full-metric")]:
        best_i = arr[:, col].argmax()
        print(f"best {name:12s}: pool {int(arr[best_i,0]):2d} = {arr[best_i,col]:.4f}")

    # is the trend increasing or decreasing with pool size?
    print("\n=== trend ===")
    for col, name in [(1, "BERT-only"), (3, "full-metric")]:
        small = arr[arr[:, 0] <= 20][:, col].mean()
        large = arr[arr[:, 0] >= 50][:, col].mean()
        direction = "SMALLER is better" if small > large else "BIGGER is better"
        print(f"  {name:12s}: pools<=20 avg {small:.4f} vs pools>=50 avg {large:.4f}"
              f"  -> {direction}")

    print("\nIf BERT-only shows SMALLER-is-better, that matches the official A/B")
    print("(pool 30 0.2404 > pool 80 0.2357) and we should try an even smaller pool.")


if __name__ == "__main__":
    main()

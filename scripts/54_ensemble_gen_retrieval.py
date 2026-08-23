#!/usr/bin/env python3
"""
ENSEMBLE: put the VLM's generation into the retrieval pool and let consensus choose.

WHY THIS IS WORTH TRYING
------------------------
    retrieval (consensus over 80 real reports)  0.1935
    VLM       (greedy generation)               0.1934
Dead tie - but they are completely different systems, so their errors are
probably uncorrelated. Retrieval fails when no similar patient exists; the VLM
fails when it hedges toward its language prior. Per study, one may be much
better than the other.

So: add the generated report as an 81st candidate and run the same consensus.
If the generation is more central than any real report, it wins; otherwise a
real report does. Consensus decides per study, with no extra supervision.

CHEAP BECAUSE OF THE CACHE
--------------------------
The cached grid already holds all 80x80 candidate-vs-candidate scores. We only
need the new generation-vs-candidate row/column: ~80 pairs per study, both
directions (METEOR/ROUGE/BLEU are not symmetric), so ~16k pairs total. Minutes,
not hours.

Variants reported:
    retrieval_only   - cached consensus over the 80 real reports (baseline)
    generation_only  - always take the VLM output
    ensemble81       - consensus over 80 real + 1 generated
    ensemble_bert    - same but BERTScore-only utility
    oracle81         - best-of-81 ceiling (does generation raise the ceiling?)

Usage:
    python scripts/54_ensemble_gen_retrieval.py \
        --cache outputs/cache/best_p80_sub100.npz \
        --gen   outputs/vlm/gen_greedy.csv
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="outputs/cache/best_p80_sub100.npz")
    ap.add_argument("--gen", default="outputs/vlm/gen_greedy.csv")
    ap.add_argument("--metric-script", default="scripts/headline_metric.py")
    ap.add_argument("--out-dir", default="outputs/vlm")
    args = ap.parse_args()

    c = np.load(args.cache, allow_pickle=True)
    P = int(c["pool"])
    GB, GF, truth = c["GB"], c["GF"], c["truth"]
    val_sids = [str(s) for s in c["val_sids"]]
    val_reports = [str(r) for r in c["val_reports"]]
    pools = [json.loads(s) for s in c["pool_reports"]]
    cand_len = c["cand_len"]
    n = len(val_sids)
    print(f"cache: {n} studies, pool {P}")

    gen_df = pd.read_csv(args.gen)
    gen_df["study_id"] = gen_df["study_id"].astype(str)
    gmap = dict(zip(gen_df["study_id"], gen_df["report"].astype(str)))
    missing = [s for s in val_sids if s not in gmap]
    if missing:
        raise SystemExit(f"ERROR: {len(missing)} cached studies have no generation "
                         f"in {args.gen} (first: {missing[0]}). Generate for the "
                         f"same studies first.")
    gens = [gmap[s] for s in val_sids]
    print(f"generations loaded from {args.gen}")

    spec = importlib.util.spec_from_file_location("hm", args.metric_script)
    hm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hm)
    hm._lazy_imports()
    scorer = hm.make_scorer()

    # ---- new pairs: generation vs each candidate, BOTH directions ----
    print(f"\nscoring generation-vs-candidate pairs "
          f"({n} x {P} x 2 = {n*P*2})...")
    pa, pb = [], []          # candidate as hypothesis, generation as reference
    qa, qb = [], []          # generation as hypothesis, candidate as reference
    for i in range(n):
        for a in range(P):
            pa.append(pools[i][a]); pb.append(gens[i])
            qa.append(gens[i]);     qb.append(pools[i][a])

    def full_metric(h, r):
        bf = hm.bertscore_f1(scorer, h, r)
        me = hm.meteor(h, r); ro = hm.rouge_l(h, r); bl = hm.bleu4(h, r)
        return bf, 0.70 * bf + 0.30 * (me + ro + bl) / 3.0

    bf_cg, full_cg = full_metric(pa, pb)     # cand -> gen
    bf_gc, full_gc = full_metric(qa, qb)     # gen -> cand
    bf_cg = bf_cg.reshape(n, P); full_cg = full_cg.reshape(n, P)
    bf_gc = bf_gc.reshape(n, P); full_gc = full_gc.reshape(n, P)

    # ---- extended 81x81 grids ----
    K = P + 1
    GBe = np.zeros((n, K, K), dtype=np.float32)
    GFe = np.zeros((n, K, K), dtype=np.float32)
    GBe[:, :P, :P] = GB
    GFe[:, :P, :P] = GF
    GBe[:, :P, P] = bf_cg
    GFe[:, :P, P] = full_cg
    GBe[:, P, :P] = bf_gc
    GFe[:, P, :P] = full_gc

    # ---- truth for the generation itself ----
    print(f"scoring generation vs reference ({n} pairs)...")
    _, full_gr = full_metric(gens, val_reports)
    truth_e = np.concatenate([truth, full_gr[:, None]], axis=1)   # [n, 81]

    gen_len = np.array([len(g.split()) for g in gens], dtype=np.float32)
    cand_len_e = np.concatenate([cand_len, gen_len[:, None]], axis=1)
    median_len = float(np.median(cand_len))
    log_dev = np.abs(np.log(np.clip(cand_len_e / median_len, 0.2, 5.0)))

    all_texts = [pools[i] + [gens[i]] for i in range(n)]

    results = []

    def report(name, pick, texts=None):
        s = truth_e[np.arange(n), pick].mean()
        chosen = [ (texts or all_texts)[i][pick[i]] for i in range(n) ]
        n_gen = int((pick == P).sum())
        res = hm.evaluate(scorer, chosen, val_reports)
        res["system"] = name
        res["picked_generation"] = n_gen
        results.append(res)
        print(f"  {name:18s} Score={res['Score']:.4f}   "
              f"chose generation {n_gen}/{n} times")
        return res["Score"]

    print("\n=== results ===")
    cons_ret = (GF[:, :P, :P].sum(2) / (P - 1)).argmax(1)
    report("retrieval_only", cons_ret, texts=pools)

    report("generation_only", np.full(n, P, dtype=int))

    cons_e = GFe.sum(2) / (K - 1)
    report("ensemble81", cons_e.argmax(1))

    cons_eb = GBe.sum(2) / (K - 1)
    report("ensemble_bert", cons_eb.argmax(1))

    report("ensemble81_len", (cons_e - 0.01 * log_dev).argmax(1))

    print("\n=== ceilings ===")
    print(f"  oracle over 80 retrieved : {truth.max(1).mean():.4f}")
    print(f"  oracle over 81 (with gen): {truth_e.max(1).mean():.4f}")
    better = int((full_gr > truth.max(1)).sum())
    print(f"  generation beat ALL 80 retrieved candidates in {better}/{n} studies "
          f"({100*better/n:.0f}%)")

    df = pd.DataFrame(results).set_index("system").sort_values("Score", ascending=False)
    cols = ["Score", "BERTScore", "METEOR", "ROUGE-L", "BLEU-4", "picked_generation", "n"]
    print("\n" + "=" * 84)
    print("ENSEMBLE: generation + retrieval")
    print("=" * 84)
    print(df[cols].round(4).to_string())
    df[cols].to_csv(Path(args.out_dir) / "ensemble_results.csv")

    base = df.loc["retrieval_only", "Score"]
    best = df["Score"].max()
    print(f"\nretrieval alone = {base:.4f}   best = {best:.4f}")
    if best > base + 0.002:
        print(f"*** ENSEMBLE WINS +{best-base:.4f} with '{df['Score'].idxmax()}' ***")
    else:
        print("ensemble does not beat retrieval alone")


if __name__ == "__main__":
    main()

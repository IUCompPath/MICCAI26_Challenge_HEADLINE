#!/usr/bin/env python3
"""
Why does the CONTAINER pick the generation 0% of the time when the harness says 45%?

THE CONTRADICTION
    harness (script 54, finding-only cache): generation wins 45/100, +0.0117
    container (local docker, 3 studies):     generation wins 0/3, ranks 16-53/81
    container (sanity check):                identical metrics to retrieval-only
                                             across all 5 metrics to 4 decimals
                                             -> generation won 0 studies

RULED OUT ALREADY
  - BERTScore layer: both resolve to num_layers=17 (verified)
  - rescale_with_baseline: monotonic transform (F1-b)/(1-b), cannot change argmax
  - length penalty alone: setting it to 0 in the container still gave 0/3

REMAINING SUSPECT: the CANDIDATES differ.
  cache      retrieves from the 16,068-study TRAIN split, centered on that split
  container  retrieves from the full 16,468-study pool, centered on all of it
Different pool -> different neighbours -> different centrality landscape.

This runs the CONTAINER'S EXACT logic on our 400 validation studies and counts
generation picks, isolating each difference so we can attribute the gap instead
of guessing.

Usage:
    python scripts/57_diagnose_container_selection.py --limit 100
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


def l2norm(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    n[n == 0] = 1
    return x / n


def centrality_from(texts, scorer, hm):
    """BERTScore centrality over a candidate list, upper triangle."""
    K = len(texts)
    pa, pb, ia, ib = [], [], [], []
    for a in range(K):
        for b in range(a + 1, K):
            pa.append(texts[a]); pb.append(texts[b]); ia.append(a); ib.append(b)
    f1 = hm.bertscore_f1(scorer, pa, pb)
    tot = np.zeros(K, dtype=np.float64)
    np.add.at(tot, np.array(ia), f1)
    np.add.at(tot, np.array(ib), f1)
    return tot / max(1, K - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="vlm_bundle")
    ap.add_argument("--gen", default="outputs/vlm/generated_ep1.csv")
    ap.add_argument("--val-split", default="outputs/splits/internal_val_split.csv")
    ap.add_argument("--index", default="outputs/reports_mining/master_index_clean.csv")
    ap.add_argument("--metric-script", default="scripts/headline_metric.py")
    ap.add_argument("--find-emb", default="outputs/classifier/findings_embeddings.npz")
    ap.add_argument("--top-k", type=int, default=80)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--length-lambda", type=float, default=0.01)
    args = ap.parse_args()

    bundle = Path(args.bundle)

    # ---- the CONTAINER's pool, exactly as it loads it ----
    z = np.load(bundle / "train_pool.npz", allow_pickle=True)
    center = z["center"].astype(np.float32)
    pool_emb = l2norm(z["emb"].astype(np.float32) - center)
    pool_sids = [str(s) for s in z["study_id"]]
    with open(bundle / "train_reports.json", "r", encoding="utf-8") as f:
        pool_reports = json.load(f)["report"]
    pool_len = np.array([len(r.split()) for r in pool_reports], dtype=np.float32)
    median_len = float(np.median(pool_len))
    print(f"container pool: {len(pool_reports)} reports, median length {median_len:.0f}")

    # ---- query embeddings for our validation studies ----
    ze = np.load(args.find_emb, allow_pickle=True)
    emb_all = ze["X"].astype(np.float32)
    emb_map = {str(s): i for i, s in enumerate(ze["study_id"])}

    master = pd.read_csv(args.index)
    rep_map = dict(zip(master["StudyID"].astype(str), master["Report"].astype(str)))
    val_ids = [s for s in pd.read_csv(args.val_split)["StudyID"].astype(str)
               if s in rep_map][:args.limit]
    refs = [rep_map[s] for s in val_ids]

    gen_df = pd.read_csv(args.gen)
    gen_df["study_id"] = gen_df["study_id"].astype(str)
    gmap = dict(zip(gen_df["study_id"], gen_df["report"].astype(str)))
    gens = [gmap[s] for s in val_ids]
    n = len(val_ids)
    print(f"{n} validation studies\n")

    # IMPORTANT: the container's pool CONTAINS the validation studies themselves.
    # We must exclude a study's own report, or it would trivially retrieve itself.
    sid_to_pool = {s: i for i, s in enumerate(pool_sids)}

    spec = importlib.util.spec_from_file_location("hm", args.metric_script)
    hm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hm)
    hm._lazy_imports()

    from bert_score import BERTScorer
    print("loading CONTAINER-config scorer (num_layers=17, rescale=False)...")
    scorer_c = BERTScorer(model_type="roberta-large", num_layers=17,
                          rescale_with_baseline=False, lang="en", device="cuda")
    print("loading HARNESS-config scorer (rescale=True)...")
    scorer_h = hm.make_scorer()

    K = args.top_k
    stats = {"container_exact": 0, "no_length": 0, "harness_rescale": 0}
    truth_pick = {k: [] for k in stats}
    gen_ranks = []

    for i, sid in enumerate(val_ids):
        q = l2norm(emb_all[emb_map[sid]][None, :] - center)
        sims = (q @ pool_emb.T)[0]
        if sid in sid_to_pool:
            sims[sid_to_pool[sid]] = -np.inf     # never retrieve itself
        top = np.argpartition(-sims, K)[:K]
        top = top[np.argsort(-sims[top])]
        cands = [pool_reports[j] for j in top]
        clen = pool_len[top]

        texts = cands + [gens[i]]
        clen_e = np.concatenate([clen, [len(gens[i].split())]])
        log_dev = np.abs(np.log(np.clip(clen_e / median_len, 0.2, 5.0)))

        cen_c = centrality_from(texts, scorer_c, hm)
        cen_h = centrality_from(texts, scorer_h, hm)

        gi = len(texts) - 1
        gen_ranks.append(int((cen_c[:gi] > cen_c[gi]).sum()) + 1)

        picks = {
            "container_exact": int((cen_c - args.length_lambda * log_dev).argmax()),
            "no_length": int(cen_c.argmax()),
            "harness_rescale": int((cen_h - args.length_lambda * log_dev).argmax()),
        }
        for k, p in picks.items():
            if p == gi:
                stats[k] += 1
            truth_pick[k].append(texts[p])

        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{n}", flush=True)

    print("\n" + "=" * 72)
    print("HOW OFTEN IS THE GENERATION PICKED?")
    print("=" * 72)
    for k, v in stats.items():
        print(f"  {k:18s} {v:3d}/{n} ({100*v/n:4.0f}%)")
    print(f"\n  generation centrality rank (container scorer): "
          f"median {int(np.median(gen_ranks))}/{K+1}, "
          f"best {min(gen_ranks)}, worst {max(gen_ranks)}")

    print("\n=== resulting scores ===")
    for k in stats:
        res = hm.evaluate(scorer_h, truth_pick[k], refs)
        print(f"  {k:18s} Score={res['Score']:.4f}")
    res_ret = hm.evaluate(scorer_h, [t for t in truth_pick["container_exact"]], refs)

    print("\nInterpretation:")
    print("  If container_exact ~= 0% but harness_rescale ~= 45%, the scorer")
    print("  config is responsible despite the monotonicity argument.")
    print("  If BOTH are low, the container's POOL (16,468 + its own centering)")
    print("  is the cause - the cache's 16,068-study pool gives a different")
    print("  centrality landscape.")


if __name__ == "__main__":
    main()

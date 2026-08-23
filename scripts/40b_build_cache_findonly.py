#!/usr/bin/env python3
"""
Build the experiment CACHE - compute the expensive stuff ONCE, reuse forever.

WHY
---
Every experiment recomputes the same 2.5M-pair BERTScore grid from scratch -
that is the entire 6-8 hour cost. But the grid only depends on WHICH reports are
in each pool. Once retrieved, the pairwise scores never change, no matter what
selection rule / length prior / fusion weight we test on top.

So we compute the heavy pieces once, cache them, and every future experiment
loads the cache in seconds and runs on cheap numpy.

WHAT GETS CACHED (for the best config: emb3 + CT-FM fused, pool P)
-----------------------------------------------------------------
  topk            [n_val, P]        candidate row indices into the train pool
  pool_reports    list[list[str]]   the retrieved reports per study
  GB, GF          [n_val, P, P]     pairwise BERTScore-F1 and full-metric grids
  truth           [n_val, P]        each candidate's TRUE score vs its reference
                                    (this is what a trained selector learns)
  pool_sim        [n_val, P]        retrieval cosine similarity
  cand_len        [n_val, P]        candidate report word counts
  q_find          [n_val, 3]        finding probs DETECTED in each query scan
  cand_find       [n_val, P, 3]     finding labels of each candidate's report
  val_reports     list[str]         the references
  val_sids        list[str]

Then experiments just do: load cache -> cheap numpy -> score picks.

Usage (build full cache - the last slow run):
    python scripts/40_build_cache.py --pool 80 --out outputs/cache/best_p80.npz

Fast subset for iteration:
    python scripts/40_build_cache.py --pool 80 --subset 100 --out outputs/cache/best_p80_sub100.npz
"""
import torch

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

print(f"[startup] cuda available: {torch.cuda.is_available()}")

FINDINGS = ["hemorrhage", "infarct", "midline_shift"]


def l2norm(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True); n[n == 0] = 1
    return x / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default="outputs/features_registry/feature_registry.csv")
    ap.add_argument("--registry-root", default=".")
    ap.add_argument("--ctfm-source", default="ctfm_fused")
    ap.add_argument("--find-emb", default="outputs/classifier/findings_embeddings.npz")
    ap.add_argument("--find-prob", default="outputs/classifier/findings_probabilities.csv")
    ap.add_argument("--labels", default="outputs/labels/findings_labels.csv")
    ap.add_argument("--pool", type=int, default=80)
    ap.add_argument("--subset", type=int, default=0, help="0=all val studies; else first N")
    ap.add_argument("--train-split", default="outputs/splits/internal_train_split.csv")
    ap.add_argument("--val-split", default="outputs/splits/internal_val_split.csv")
    ap.add_argument("--metric-script", default="scripts/headline_metric.py")
    ap.add_argument("--out", default="outputs/cache/best_p80.npz")
    args = ap.parse_args()

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    P = args.pool

    train_split = pd.read_csv(args.train_split).reset_index(drop=True)
    val_split = pd.read_csv(args.val_split).reset_index(drop=True)
    if args.subset:
        val_split = val_split.head(args.subset).reset_index(drop=True)
    train_sids = train_split["StudyID"].astype(str).values
    val_sids = val_split["StudyID"].astype(str).values
    train_reports = train_split["Report"].astype(str).values
    val_reports = list(val_split["Report"].astype(str).values)
    n_val = len(val_reports)
    print(f"val studies: {n_val}  pool: {P}")

    # ---- fused space (emb3 + CT-FM) ----
    reg = pd.read_csv(args.registry)
    rel = reg[reg["name"] == args.ctfm_source].iloc[0]["path"]
    fp = rel if Path(rel).is_absolute() else str(Path(args.registry_root) / rel)
    z = np.load(fp, allow_pickle=True)
    XC = z["X"].astype(np.float32); cmap = {str(s): i for i, s in enumerate(z["study_id"])}
    z2 = np.load(args.find_emb, allow_pickle=True)
    XF = z2["X"].astype(np.float32); fmap = {str(s): i for i, s in enumerate(z2["study_id"])}

    def space(X, m):
        tr = X[[m[s] for s in train_sids]]; va = X[[m[s] for s in val_sids]]
        mu = tr.mean(0, keepdims=True)
        return l2norm(tr - mu), l2norm(va - mu)

    tcC, vcC = space(XC, cmap)
    tcF, vcF = space(XF, fmap)
    # FINDING-ONLY retrieval - matches the container exactly (no CT-FM,
    # because CT-FM features cannot be computed inside the container).
    tcX = tcF
    vcX = vcF
    # also cache the raw fused vectors for the query + candidates (a selector
    # may want image features as input)
    q_feat = vcX.astype(np.float32)                       # [n_val, D]

    sims = vcX @ tcX.T
    topk = np.argpartition(-sims, P, axis=1)[:, :P]
    rr = np.arange(n_val)[:, None]
    topk = topk[rr, np.argsort(-sims[rr, topk], axis=1)]
    pool_sim = sims[rr, topk].astype(np.float32)
    cand_feat = tcX[topk].astype(np.float32)             # [n_val, P, D]
    pools = [[train_reports[j] for j in topk[i]] for i in range(n_val)]

    # ---- findings: query (detected) + candidate (reported) ----
    prob = pd.read_csv(args.find_prob); prob["StudyID"] = prob["StudyID"].astype(str)
    pmap = prob.set_index("StudyID")[[f"p_{f}" for f in FINDINGS]]
    q_find = pmap.loc[val_sids].values.astype(np.float32)
    lab = pd.read_csv(args.labels); lab["StudyID"] = lab["StudyID"].astype(str)
    lmap = lab.set_index("StudyID")[FINDINGS]
    C = lmap.loc[train_sids].values.astype(np.float32)
    C = np.where(C < 0, 0.5, C)
    cand_find = C[topk].astype(np.float32)

    train_len = np.array([len(r.split()) for r in train_reports], dtype=np.float32)
    cand_len = train_len[topk].astype(np.float32)

    # ---- metric harness ----
    spec = importlib.util.spec_from_file_location("hm", args.metric_script)
    hm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hm)
    hm._lazy_imports()
    scorer = hm.make_scorer()

    # ---- the expensive grid (compute ONCE) ----
    print(f"\ncomputing pairwise grid: {n_val} x {P}x{P-1} = "
          f"{n_val*P*(P-1)} pairs (the slow part - happens ONCE)...")
    pa, pb, ca, cb = [], [], [], []
    for i in range(n_val):
        for a in range(P):
            for b in range(P):
                if a != b:
                    pa.append(pools[i][a]); pb.append(pools[i][b]); ca.append(a); cb.append(b)
    ca = np.array(ca); cb = np.array(cb)
    bf = hm.bertscore_f1(scorer, pa, pb)
    me = hm.meteor(pa, pb); ro = hm.rouge_l(pa, pb); bl = hm.bleu4(pa, pb)
    full = 0.70 * bf + 0.30 * (me + ro + bl) / 3.0
    GB = np.zeros((n_val, P, P), dtype=np.float32)
    GF = np.zeros((n_val, P, P), dtype=np.float32)
    for k in range(len(pa)):
        i = k // (P * (P - 1))
        GB[i, ca[k], cb[k]] = bf[k]
        GF[i, ca[k], cb[k]] = full[k]

    # ---- truth: each candidate vs its reference (selector training target) ----
    print(f"computing candidate-vs-reference truth: {n_val*P} pairs...")
    pa2, pb2 = [], []
    for i in range(n_val):
        for a in range(P):
            pa2.append(pools[i][a]); pb2.append(val_reports[i])
    bf2 = hm.bertscore_f1(scorer, pa2, pb2)
    me2 = hm.meteor(pa2, pb2); ro2 = hm.rouge_l(pa2, pb2); bl2 = hm.bleu4(pa2, pb2)
    truth = (0.70 * bf2 + 0.30 * (me2 + ro2 + bl2) / 3.0).reshape(n_val, P).astype(np.float32)

    consensus_pick = (GF.sum(2) / (P - 1)).argmax(1)
    print(f"\n  consensus score: {truth[np.arange(n_val), consensus_pick].mean():.4f}")
    print(f"  oracle best-of-{P}: {truth.max(1).mean():.4f}")
    print(f"  top-1 retrieval: {truth[:, 0].mean():.4f}")

    # ---- save everything ----
    np.savez_compressed(
        out,
        topk=topk, pool_sim=pool_sim, cand_len=cand_len,
        GB=GB, GF=GF, truth=truth,
        q_find=q_find, cand_find=cand_find,
        q_feat=q_feat, cand_feat=cand_feat,
        val_sids=np.array(val_sids, dtype=object),
        pool_reports=np.array([json.dumps(p) for p in pools], dtype=object),
        val_reports=np.array(val_reports, dtype=object),
        pool=P,
    )
    mb = out.stat().st_size / 1e6
    print(f"\ncache saved -> {out}  ({mb:.0f} MB)")
    print("Every future experiment loads this in seconds. No more 6-hour runs.")
    print("=== Done. ===")


if __name__ == "__main__":
    main()

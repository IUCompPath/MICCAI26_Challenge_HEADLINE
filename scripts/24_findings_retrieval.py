#!/usr/bin/env python3
"""
Findings-aware retrieval - use what we now KNOW about each scan.

WHERE WE WERE STUCK
-------------------
    top-1 retrieval          0.1108
    consensus (K=50)         0.1631   <- plateau; 5 different methods all landed here
    oracle (cheating)        0.2187

Everything plateaued because our features could not see FINDINGS. Two scans could
sit close in CT-FM feature space while one had a large bleed and the other did not.
So retrieval was matching texture, not medicine.

WHAT WE NOW HAVE
----------------
A trained classifier (AUC 0.897 hemorrhage / 0.860 midline shift / 0.843 infarct)
that reads the scan and tells us what is in it:
    P(hemorrhage), P(infarct), P(midline_shift)   for every study
plus 256-dim finding-aware embeddings from its penultimate layer.

THREE IDEAS TESTED
------------------
1. FINDING-AWARE EMBEDDINGS as the retrieval space, replacing CT-FM. These were
   explicitly trained to notice bleeds and shifts, so nearby scans should share
   findings, not just texture.

2. FINDINGS RERANK. Keep CT-FM retrieval, but rescore the candidates: prefer
   reports whose findings (from their report labels) MATCH the findings we
   detected in this patient's scan. If we see a bleed, prefer a candidate whose
   report describes a bleed.
   This is the first time we use knowledge of the QUERY scan's content.

3. COMBINATIONS with consensus, which is our current best signal.

Usage:
    python scripts/24_findings_retrieval.py --top-k 50
"""
import torch

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

print(f"[startup] cuda available: {torch.cuda.is_available()}")

FINDINGS = ["hemorrhage", "infarct", "midline_shift"]


def l2norm(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1
    return x / n


def zrows(a):
    mu = a.mean(1, keepdims=True)
    sd = a.std(1, keepdims=True) + 1e-6
    return (a - mu) / sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default="outputs/features_registry/feature_registry.csv")
    ap.add_argument("--registry-root", default=".")
    ap.add_argument("--ctfm-source", default="ctfm_fused")
    ap.add_argument("--find-emb", default="outputs/classifier/findings_embeddings.npz")
    ap.add_argument("--find-prob", default="outputs/classifier/findings_probabilities.csv")
    ap.add_argument("--labels", default="outputs/labels/findings_labels.csv")
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--train-split", default="outputs/splits/internal_train_split.csv")
    ap.add_argument("--val-split", default="outputs/splits/internal_val_split.csv")
    ap.add_argument("--out-dir", default="outputs/retrieval")
    ap.add_argument("--metric-script", default="scripts/headline_metric.py")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    train_split = pd.read_csv(args.train_split).reset_index(drop=True)
    val_split = pd.read_csv(args.val_split).reset_index(drop=True)
    train_sids = train_split["StudyID"].astype(str).values
    val_sids = val_split["StudyID"].astype(str).values
    train_reports = train_split["Report"].astype(str).values
    val_reports = list(val_split["Report"].astype(str).values)
    n_val = len(val_reports)

    # ---------- CT-FM features (the old space) ----------
    reg = pd.read_csv(args.registry)
    rel = reg[reg["name"] == args.ctfm_source].iloc[0]["path"]
    fp = rel if Path(rel).is_absolute() else str(Path(args.registry_root) / rel)
    z = np.load(fp, allow_pickle=True)
    XC = z["X"].astype(np.float32)
    cmap = {str(s): i for i, s in enumerate(z["study_id"])}

    # ---------- finding-aware embeddings (the new space) ----------
    z2 = np.load(args.find_emb, allow_pickle=True)
    XF = z2["X"].astype(np.float32)
    fmap = {str(s): i for i, s in enumerate(z2["study_id"])}
    print(f"CT-FM: {XC.shape}   finding-aware: {XF.shape}")

    # ---------- predicted findings for every study ----------
    prob = pd.read_csv(args.find_prob)
    prob["StudyID"] = prob["StudyID"].astype(str)
    pmap = prob.set_index("StudyID")[[f"p_{f}" for f in FINDINGS]]

    # ---------- report-derived findings for the TRAIN candidates ----------
    lab = pd.read_csv(args.labels)
    lab["StudyID"] = lab["StudyID"].astype(str)
    lmap = lab.set_index("StudyID")[FINDINGS]

    def emb(X, m, sids):
        return X[[m[s] for s in sids]]

    def centered(Xtr, Xva):
        mu = Xtr.mean(0, keepdims=True)
        return l2norm(Xtr - mu), l2norm(Xva - mu)

    tc_c, vc_c = centered(emb(XC, cmap, train_sids), emb(XC, cmap, val_sids))
    tc_f, vc_f = centered(emb(XF, fmap, train_sids), emb(XF, fmap, val_sids))

    sims_ctfm = vc_c @ tc_c.T
    sims_find = vc_f @ tc_f.T

    # query findings (what we DETECTED in each validation scan)
    Q = pmap.loc[val_sids].values.astype(np.float32)              # [n_val, 3]
    # candidate findings (what each training REPORT says). -1 -> 0.5 (unknown)
    C = lmap.loc[train_sids].values.astype(np.float32)
    C = np.where(C < 0, 0.5, C)                                    # [n_train, 3]
    print(f"query findings {Q.shape}, candidate findings {C.shape}")

    K = args.top_k
    spec = importlib.util.spec_from_file_location("hm", args.metric_script)
    hm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hm)
    hm._lazy_imports()
    scorer = hm.make_scorer()

    pd.DataFrame({"study_id": val_sids, "report": val_reports}).to_csv(
        out_dir / "internal_val_reference.csv", index=False)

    results = []

    def score_and_log(name, pools, pick):
        chosen = [pools[i][pick[i]] for i in range(n_val)]
        res = hm.evaluate(scorer, chosen, val_reports)
        res["system"] = name
        results.append(res)
        pd.DataFrame({"study_id": val_sids, "report": chosen}).to_csv(
            out_dir / f"find_{name}.csv", index=False)
        print(f"  {name:28s} Score={res['Score']:.4f}")
        return res["Score"]

    def build_pool(sims):
        topk = np.argpartition(-sims, K, axis=1)[:, :K]
        rr = np.arange(n_val)[:, None]
        topk = topk[rr, np.argsort(-sims[rr, topk], axis=1)]
        pools = [[train_reports[j] for j in topk[i]] for i in range(n_val)]
        return topk, pools

    def consensus_of(pools):
        pa, pb = [], []
        for i in range(n_val):
            for a in range(K):
                for b in range(K):
                    if a != b:
                        pa.append(pools[i][a]); pb.append(pools[i][b])
        bf = hm.bertscore_f1(scorer, pa, pb)
        me = hm.meteor(pa, pb); ro = hm.rouge_l(pa, pb); bl = hm.bleu4(pa, pb)
        full = 0.70 * bf + 0.30 * (me + ro + bl) / 3.0
        return full.reshape(n_val, K, K - 1).mean(axis=2).astype(np.float32)

    # ---------------- baseline: CT-FM + consensus (our current best) ----------
    print("\n=== baseline: CT-FM retrieval + consensus (current best 0.1631) ===")
    topk_c, pools_c = build_pool(sims_ctfm)
    CONS_c = consensus_of(pools_c)
    score_and_log("baseline_ctfm_consensus", pools_c, CONS_c.argmax(1))

    # ---------------- idea 1: retrieve in the finding-aware space -------------
    print("\n=== idea 1: retrieve using FINDING-AWARE embeddings ===")
    topk_f, pools_f = build_pool(sims_find)
    score_and_log("findemb_top1", pools_f, np.zeros(n_val, dtype=int))
    CONS_f = consensus_of(pools_f)
    score_and_log("findemb_consensus", pools_f, CONS_f.argmax(1))

    # ---------------- idea 2: findings-agreement rerank of the CT-FM pool -----
    print("\n=== idea 2: rerank CT-FM pool by FINDINGS AGREEMENT ===")
    # how well does each candidate's reported findings match what we detected?
    cand_find = C[topk_c]                                   # [n_val, K, 3]
    q = Q[:, None, :]                                       # [n_val, 1, 3]
    # agreement = 1 - mean absolute difference (1.0 = perfect match)
    AGREE = 1.0 - np.abs(cand_find - q).mean(axis=2)        # [n_val, K]
    print(f"  findings agreement: mean={AGREE.mean():.3f} "
          f"min={AGREE.min():.3f} max={AGREE.max():.3f}")
    score_and_log("findings_agree_only", pools_c, AGREE.argmax(1))

    print("\n=== idea 3: consensus + findings agreement (blended) ===")
    cz = zrows(CONS_c)
    az = zrows(AGREE)
    best_local, best_w = -1, None
    for w in [0.1, 0.2, 0.3, 0.5, 0.7]:
        s = score_and_log(f"cons+agree_w{w:.1f}", pools_c, (cz + w * az).argmax(1))
        if s > best_local:
            best_local, best_w = s, w

    print("\n=== idea 4: finding-aware pool + consensus + agreement ===")
    cand_find_f = C[topk_f]
    AGREE_f = 1.0 - np.abs(cand_find_f - q).mean(axis=2)
    czf, azf = zrows(CONS_f), zrows(AGREE_f)
    for w in [0.2, 0.3, 0.5]:
        score_and_log(f"findemb_cons+agree_w{w:.1f}", pools_f, (czf + w * azf).argmax(1))

    df = pd.DataFrame(results).set_index("system").sort_values("Score", ascending=False)
    cols = ["Score", "BERTScore", "METEOR", "ROUGE-L", "BLEU-4", "n"]
    print("\n" + "=" * 80)
    print("FINDINGS-AWARE RETRIEVAL")
    print("  previous best = 0.1631 (CT-FM + consensus) | oracle = 0.2187")
    print("=" * 80)
    print(df[cols].round(4).to_string())
    df[cols].to_csv(out_dir / "findings_retrieval_results.csv")

    best = df["Score"].max()
    print(f"\nbest = {best:.4f}   (was 0.1631)")
    if best > 0.1631:
        print(f"*** IMPROVED by +{best - 0.1631:.4f} -> '{df['Score'].idxmax()}' ***")
    else:
        print("no improvement over consensus")


if __name__ == "__main__":
    main()

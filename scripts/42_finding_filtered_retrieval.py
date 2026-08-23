#!/usr/bin/env python3
"""
GAP 7: hard finding-FILTERED retrieval.

Selection is proven dead (no rule/model beats consensus). But every selection
experiment kept the SAME pool - the 80 most visually similar scans - and just
changed how we pick. GAP 7 changes the POOL itself.

Idea: before retrieving, filter the whole training set to candidates whose
reports share the finding profile we DETECTED in the query scan (hemorrhage,
infarct, midline_shift each present/absent). Then retrieve + consensus within
that finding-matched subset. For an abnormal scan, this pulls in reports that
actually describe the abnormality instead of generic look-alikes.

This is a small NEW run (filtering happens over the full 16,468 pool, which the
cache does not store), but we keep it fast by scoring consensus only on the
filtered candidates.

Filter levels:
  none        - baseline: visual top-K, no filter (reproduces ~0.1935)
  strong      - candidate must match the query's STRONG detected findings
                (those with prob>0.6 or <0.4; ambiguous findings ignored)
  exact3      - candidate must match all 3 findings' binarized detection
  soft        - no hard filter; boost similarity by finding agreement

Usage:
    python scripts/42_finding_filtered_retrieval.py --pool 80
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
    ap.add_argument("--subset", type=int, default=100, help="val studies to test (fast)")
    ap.add_argument("--train-split", default="outputs/splits/internal_train_split.csv")
    ap.add_argument("--val-split", default="outputs/splits/internal_val_split.csv")
    ap.add_argument("--metric-script", default="scripts/headline_metric.py")
    ap.add_argument("--out-dir", default="outputs/retrieval")
    args = ap.parse_args()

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

    # fused space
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

    tcC, vcC = space(XC, cmap); tcF, vcF = space(XF, fmap)
    tcX = l2norm(np.concatenate([tcF, tcC], axis=1))
    vcX = l2norm(np.concatenate([vcF, vcC], axis=1))
    sims_all = vcX @ tcX.T                        # [n_val, n_train]

    # findings
    prob = pd.read_csv(args.find_prob); prob["StudyID"] = prob["StudyID"].astype(str)
    pmap = prob.set_index("StudyID")[[f"p_{f}" for f in FINDINGS]]
    Q = pmap.loc[val_sids].values.astype(np.float32)          # detected probs
    lab = pd.read_csv(args.labels); lab["StudyID"] = lab["StudyID"].astype(str)
    lmap = lab.set_index("StudyID")[FINDINGS]
    Craw = lmap.loc[train_sids].values.astype(np.float32)     # -1/0/1
    Cbin = np.where(Craw >= 0.5, 1, 0)                         # candidate present?
    Cknown = Craw >= 0                                         # candidate mentions it?

    spec = importlib.util.spec_from_file_location("hm", args.metric_script)
    hm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hm)
    hm._lazy_imports()
    scorer = hm.make_scorer()

    pd.DataFrame({"study_id": val_sids, "report": val_reports}).to_csv(
        Path(args.out_dir) / "internal_val_reference.csv", index=False)

    def consensus_pick(pool_idx_row):
        """given candidate indices for ONE study, return the chosen report."""
        cands = [train_reports[j] for j in pool_idx_row]
        K = len(cands)
        if K == 1:
            return cands[0]
        pa, pb = [], []
        for a in range(K):
            for b in range(K):
                if a != b:
                    pa.append(cands[a]); pb.append(cands[b])
        bf = hm.bertscore_f1(scorer, pa, pb)
        me = hm.meteor(pa, pb); ro = hm.rouge_l(pa, pb); bl = hm.bleu4(pa, pb)
        full = 0.70 * bf + 0.30 * (me + ro + bl) / 3.0
        G = full.reshape(K, K - 1)
        return cands[G.mean(1).argmax()]

    def run(name, pool_builder):
        chosen = []
        for i in range(n_val):
            pool_idx = pool_builder(i)
            chosen.append(consensus_pick(pool_idx))
        res = hm.evaluate(scorer, chosen, val_reports)
        res["system"] = name
        print(f"  {name:16s} Score={res['Score']:.4f}")
        return res

    def topk_row(i):
        order = np.argsort(-sims_all[i])[:P]
        return order

    def strong_filter_row(i):
        # findings the query is confident about
        q = Q[i]
        strong = (q > 0.6) | (q < 0.4)
        want = (q > 0.5).astype(int)
        # candidate must, for each STRONG finding it mentions, match want
        ok = np.ones(len(train_sids), dtype=bool)
        for f in range(len(FINDINGS)):
            if not strong[f]:
                continue
            # candidate matches if it mentions f and its binary equals want[f]
            match = (Cknown[:, f] & (Cbin[:, f] == want[f]))
            ok &= match
        cand = np.where(ok)[0]
        if len(cand) < 10:                      # too few - fall back to top-K
            return topk_row(i)
        order = cand[np.argsort(-sims_all[i, cand])][:P]
        return order

    def exact3_row(i):
        want = (Q[i] > 0.5).astype(int)
        ok = np.all((Cbin == want) & Cknown, axis=1)
        cand = np.where(ok)[0]
        if len(cand) < 10:
            return topk_row(i)
        order = cand[np.argsort(-sims_all[i, cand])][:P]
        return order

    def soft_row(i):
        # boost similarity by finding agreement, then top-K
        q = Q[i][None, :]
        cand_p = np.where(Craw < 0, 0.5, Craw)
        agree = 1.0 - np.abs(cand_p - q).mean(1)
        boosted = sims_all[i] + 0.1 * agree
        return np.argsort(-boosted)[:P]

    print(f"testing on {n_val} val studies, pool {P}\n")
    results = []
    results.append(run("none", topk_row))
    results.append(run("strong", strong_filter_row))
    results.append(run("exact3", exact3_row))
    results.append(run("soft", soft_row))

    df = pd.DataFrame(results).set_index("system").sort_values("Score", ascending=False)
    cols = ["Score", "BERTScore", "METEOR", "ROUGE-L", "BLEU-4", "n"]
    print("\n" + "=" * 70)
    print("FINDING-FILTERED RETRIEVAL")
    print("=" * 70)
    print(df[cols].round(4).to_string())
    base = df.loc["none", "Score"]; best = df["Score"].max()
    print(f"\nbaseline(none) = {base:.4f}   best = {best:.4f}")
    if best > base + 0.002:
        print(f"*** filtering helps: +{best-base:.4f} with '{df['Score'].idxmax()}' - confirm on full ***")
    else:
        print("filtering does not help - finding info already in the embeddings")


if __name__ == "__main__":
    main()

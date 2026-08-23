#!/usr/bin/env python3
"""
GAP 7: finding-FILTERED retrieval - BATCHED (fast version).

Same experiment as before, but instead of scoring consensus one study at a time
(slow: many small BERTScore calls), we collect ALL candidate pairs across ALL
studies into ONE batched scoring pass. ~4x faster.

Filter levels (each changes the POOL, then plain consensus picks within it):
  none    - visual top-K, no filter (baseline ~0.1935)
  strong  - candidate must match the query's confidently-detected findings
  exact3  - candidate must match all 3 binarized detected findings
  soft    - similarity boosted by finding agreement, then top-K

Usage:
    python scripts/42b_finding_filtered_fast.py --pool 80 --subset 100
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
    ap.add_argument("--subset", type=int, default=100)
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
    sims_all = vcX @ tcX.T

    prob = pd.read_csv(args.find_prob); prob["StudyID"] = prob["StudyID"].astype(str)
    pmap = prob.set_index("StudyID")[[f"p_{f}" for f in FINDINGS]]
    Q = pmap.loc[val_sids].values.astype(np.float32)
    lab = pd.read_csv(args.labels); lab["StudyID"] = lab["StudyID"].astype(str)
    lmap = lab.set_index("StudyID")[FINDINGS]
    Craw = lmap.loc[train_sids].values.astype(np.float32)
    Cbin = np.where(Craw >= 0.5, 1, 0)
    Cknown = Craw >= 0

    spec = importlib.util.spec_from_file_location("hm", args.metric_script)
    hm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hm)
    hm._lazy_imports()
    scorer = hm.make_scorer()

    pd.DataFrame({"study_id": val_sids, "report": val_reports}).to_csv(
        Path(args.out_dir) / "internal_val_reference.csv", index=False)

    # ---- pool builders return candidate indices for a study ----
    def topk_row(i):
        return np.argsort(-sims_all[i])[:P]

    def strong_row(i):
        q = Q[i]; strong = (q > 0.6) | (q < 0.4); want = (q > 0.5).astype(int)
        ok = np.ones(len(train_sids), dtype=bool)
        for f in range(len(FINDINGS)):
            if not strong[f]:
                continue
            ok &= (Cknown[:, f] & (Cbin[:, f] == want[f]))
        cand = np.where(ok)[0]
        if len(cand) < 10:
            return topk_row(i)
        return cand[np.argsort(-sims_all[i, cand])][:P]

    def exact3_row(i):
        want = (Q[i] > 0.5).astype(int)
        ok = np.all((Cbin == want) & Cknown, axis=1)
        cand = np.where(ok)[0]
        if len(cand) < 10:
            return topk_row(i)
        return cand[np.argsort(-sims_all[i, cand])][:P]

    def soft_row(i):
        q = Q[i][None, :]
        cand_p = np.where(Craw < 0, 0.5, Craw)
        agree = 1.0 - np.abs(cand_p - q).mean(1)
        return np.argsort(-(sims_all[i] + 0.1 * agree))[:P]

    builders = {"none": topk_row, "strong": strong_row,
                "exact3": exact3_row, "soft": soft_row}

    # ---- build all pools, collect all within-pool pairs into ONE batch ----
    print(f"building pools + collecting pairs for {n_val} studies x {len(builders)} levels...")
    pools = {}        # (level, i) -> list of candidate indices
    pa, pb = [], []
    key = []          # (level, i, a) for each pair's 'a'
    for level, fn in builders.items():
        for i in range(n_val):
            idx = fn(i)
            pools[(level, i)] = idx
            cands = [train_reports[j] for j in idx]
            K = len(cands)
            for a in range(K):
                for b in range(K):
                    if a != b:
                        pa.append(cands[a]); pb.append(cands[b]); key.append((level, i, a))
    print(f"  total pairs to score in one batch: {len(pa)}")

    print("scoring all pairs (single batched pass)...")
    bf = hm.bertscore_f1(scorer, pa, pb)
    me = hm.meteor(pa, pb); ro = hm.rouge_l(pa, pb); bl = hm.bleu4(pa, pb)
    full = 0.70 * bf + 0.30 * (me + ro + bl) / 3.0

    # ---- accumulate centrality per (level,i,a) ----
    from collections import defaultdict
    sums = defaultdict(float); counts = defaultdict(int)
    for k in range(len(pa)):
        lvl, i, a = key[k]
        sums[(lvl, i, a)] += full[k]; counts[(lvl, i, a)] += 1

    results = []
    for level in builders:
        chosen = []
        for i in range(n_val):
            idx = pools[(level, i)]
            K = len(idx)
            cen = np.array([sums[(level, i, a)] / max(1, counts[(level, i, a)])
                            for a in range(K)])
            chosen.append(train_reports[idx[cen.argmax()]])
        res = hm.evaluate(scorer, chosen, val_reports)
        res["system"] = level
        results.append(res)
        print(f"  {level:10s} Score={res['Score']:.4f}")

    df = pd.DataFrame(results).set_index("system").sort_values("Score", ascending=False)
    cols = ["Score", "BERTScore", "METEOR", "ROUGE-L", "BLEU-4", "n"]
    print("\n" + "=" * 70)
    print("FINDING-FILTERED RETRIEVAL (batched)")
    print("=" * 70)
    print(df[cols].round(4).to_string())
    base = df.loc["none", "Score"]; best = df["Score"].max()
    print(f"\nbaseline(none) = {base:.4f}   best = {best:.4f}")
    if best > base + 0.002:
        print(f"*** filtering helps +{best-base:.4f} ('{df['Score'].idxmax()}') - confirm on full ***")
    else:
        print("filtering does not help - finding info already lives in the embeddings")


if __name__ == "__main__":
    main()

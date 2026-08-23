#!/usr/bin/env python3
"""
Tune the finding-aware retrieval breakthrough.

THE BREAKTHROUGH
----------------
    CT-FM + consensus         0.1631   (5 methods all plateaued here)
    finding-aware + consensus 0.1852   <- +0.0221, every sub-metric improved

Retrieving in the classifier's 256-dim finding-aware space beat a 1024-dim
generic CT foundation model - because it was TRAINED to see hemorrhage, infarct
and midline shift, so nearby scans share findings, not just texture.

WHAT THIS SCRIPT DOES
---------------------
1. MEASURE THE NEW CEILING. The old oracle (0.2187) was computed on the CT-FM
   pool. The finding-aware pool is a DIFFERENT, better pool - its ceiling is
   probably higher. We need to know what we are actually chasing.

2. POOL SIZE. Bigger pools helped before (20->50 gave +0.0065). Retest here.

3. FUSE THE TWO SPACES. CT-FM (generic texture) and finding-aware (pathology)
   may be complementary - they failed to fuse before, but that was two GENERIC
   encoders. This is generic + pathology-specific, a genuinely different pairing.

4. LENGTH PRIOR. Gave +0.0019 on the old pool. Recheck on the new one.

Usage:
    python scripts/25_findings_tuning.py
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
    ap.add_argument("--ctfm-source", default="ctfm_fused")
    ap.add_argument("--find-emb", default="outputs/classifier/findings_embeddings.npz")
    ap.add_argument("--pool", type=int, default=80)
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

    reg = pd.read_csv(args.registry)
    rel = reg[reg["name"] == args.ctfm_source].iloc[0]["path"]
    fp = rel if Path(rel).is_absolute() else str(Path(args.registry_root) / rel)
    z = np.load(fp, allow_pickle=True)
    XC = z["X"].astype(np.float32); cmap = {str(s): i for i, s in enumerate(z["study_id"])}

    z2 = np.load(args.find_emb, allow_pickle=True)
    XF = z2["X"].astype(np.float32); fmap = {str(s): i for i, s in enumerate(z2["study_id"])}

    def space(X, m):
        tr = X[[m[s] for s in train_sids]]
        va = X[[m[s] for s in val_sids]]
        mu = tr.mean(0, keepdims=True)
        return l2norm(tr - mu), l2norm(va - mu)

    tcC, vcC = space(XC, cmap)
    tcF, vcF = space(XF, fmap)

    # fused space: each contributes a unit-norm view, then renormalize
    tcX = l2norm(np.concatenate([tcF, tcC], axis=1))
    vcX = l2norm(np.concatenate([vcF, vcC], axis=1))

    train_len = np.array([len(r.split()) for r in train_reports], dtype=np.float32)
    median_len = float(np.median(train_len))

    spec = importlib.util.spec_from_file_location("hm", args.metric_script)
    hm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hm)
    hm._lazy_imports()
    scorer = hm.make_scorer()

    pd.DataFrame({"study_id": val_sids, "report": val_reports}).to_csv(
        out_dir / "internal_val_reference.csv", index=False)

    P = args.pool
    results = []

    def pool_of(sims):
        tk = np.argpartition(-sims, P, axis=1)[:, :P]
        rr = np.arange(n_val)[:, None]
        return tk[rr, np.argsort(-sims[rr, tk], axis=1)]

    def consensus_grid(topk):
        pools = [[train_reports[j] for j in topk[i]] for i in range(n_val)]
        pa, pb = [], []
        for i in range(n_val):
            for a in range(P):
                for b in range(P):
                    if a != b:
                        pa.append(pools[i][a]); pb.append(pools[i][b])
        bf = hm.bertscore_f1(scorer, pa, pb)
        me = hm.meteor(pa, pb); ro = hm.rouge_l(pa, pb); bl = hm.bleu4(pa, pb)
        full = 0.70 * bf + 0.30 * (me + ro + bl) / 3.0
        return pools, full.reshape(n_val, P, P - 1)

    def cen(G, K):
        return G[:, :K, :K - 1].mean(axis=2) if K == P else \
               G[:, :K, :][:, :, :K - 1].mean(axis=2)

    def run(name, pools, pick):
        chosen = [pools[i][pick[i]] for i in range(n_val)]
        res = hm.evaluate(scorer, chosen, val_reports)
        res["system"] = name
        results.append(res)
        pd.DataFrame({"study_id": val_sids, "report": chosen}).to_csv(
            out_dir / f"tune_{name}.csv", index=False)
        print(f"  {name:26s} Score={res['Score']:.4f}")
        return res["Score"]

    # ---------------- finding-aware space ----------------
    print(f"\n=== finding-aware space, pool {P} ===")
    tkF = pool_of(vcF @ tcF.T)
    poolsF, GF = consensus_grid(tkF)
    CF = GF.mean(axis=2)

    print("\n--- NEW ORACLE CEILING for the finding-aware pool ---")
    pa, pb = [], []
    for i in range(n_val):
        for k in range(P):
            pa.append(poolsF[i][k]); pb.append(val_reports[i])
    bf = hm.bertscore_f1(scorer, pa, pb)
    me = hm.meteor(pa, pb); ro = hm.rouge_l(pa, pb); bl = hm.bleu4(pa, pb)
    truth = (0.70 * bf + 0.30 * (me + ro + bl) / 3.0).reshape(n_val, P)
    for kk in [10, 20, 50, P]:
        print(f"    oracle best-of-{kk:<3d}: {truth[:, :kk].max(1).mean():.4f}")
    print(f"    (old CT-FM oracle best-of-20 was 0.2187)")
    print(f"    realized now: {truth[np.arange(n_val), CF.argmax(1)].mean():.4f}")

    print("\n--- pool size sweep (finding-aware) ---")
    for K in [30, 50, 80]:
        if K > P:
            continue
        c = GF[:, :K, :K - 1].mean(axis=2)
        run(f"findemb_K{K}", poolsF, c.argmax(1))

    print("\n--- length prior on the finding-aware pool ---")
    cand_len = train_len[tkF]
    log_dev = np.abs(np.log(np.clip(cand_len / median_len, 0.2, 5.0))).astype(np.float32)
    for lam in [0.01, 0.02, 0.05]:
        run(f"findemb_len{lam:.2f}", poolsF, (CF - lam * log_dev).argmax(1))

    # ---------------- fused space ----------------
    print(f"\n=== fused space (finding-aware + CT-FM), pool {P} ===")
    tkX = pool_of(vcX @ tcX.T)
    poolsX, GX = consensus_grid(tkX)
    CX = GX.mean(axis=2)
    run("fused_consensus", poolsX, CX.argmax(1))
    cand_len_x = train_len[tkX]
    ld_x = np.abs(np.log(np.clip(cand_len_x / median_len, 0.2, 5.0))).astype(np.float32)
    run("fused_len0.02", poolsX, (CX - 0.02 * ld_x).argmax(1))

    df = pd.DataFrame(results).set_index("system").sort_values("Score", ascending=False)
    cols = ["Score", "BERTScore", "METEOR", "ROUGE-L", "BLEU-4", "n"]
    print("\n" + "=" * 78)
    print("FINDINGS-AWARE TUNING   (previous best = 0.1852)")
    print("=" * 78)
    print(df[cols].round(4).to_string())
    df[cols].to_csv(out_dir / "findings_tuning_results.csv")
    b = df["Score"].max()
    print(f"\nbest = {b:.4f}  (was 0.1852)")
    if b > 0.1852:
        print(f"*** IMPROVED +{b - 0.1852:.4f} -> '{df['Score'].idxmax()}' ***")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Attack the selection gap - the single biggest lever.

    fused (finding-aware + CT-FM) + consensus   0.1935   <- realized
    oracle best-of-80                           0.2590   <- ceiling
    -------------------------------------------------
    0.065 of pure SELECTION headroom: the right report is usually IN the pool,
    consensus just does not pick it.

We compute the expensive pairwise metric grid ONCE on the pool-80 fused setup,
then test many selection rules cheaply on top of it:

  baseline_full     - mean full-metric centrality (reproduces 0.1935)
  bert_only         - MBR with BERTScore-F1 utility only (70% of the target;
                      the research says this is the proven MBR choice)
  rank_weighted     - voters weighted by retrieval rank: trust closer
                      retrievals more, discount junk deep in the pool
  sim_weighted      - voters weighted by image similarity to the query
  trimmed           - drop the least-central candidates (likely junk), then
                      re-vote among the survivors
  shortlist_bert    - shortlist top-M by full consensus, then pick the best
                      BERTScore-central one among them (two-stage)

Everything after the grid is cheap numpy, so we sweep many settings in one run.

Usage:
    python scripts/32_selection_experiments.py --pool 80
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
    ap.add_argument("--pool", type=int, default=80)
    ap.add_argument("--train-split", default="outputs/splits/internal_train_split.csv")
    ap.add_argument("--val-split", default="outputs/splits/internal_val_split.csv")
    ap.add_argument("--out-dir", default="outputs/retrieval")
    ap.add_argument("--metric-script", default="scripts/headline_metric.py")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    P = args.pool

    train_split = pd.read_csv(args.train_split).reset_index(drop=True)
    val_split = pd.read_csv(args.val_split).reset_index(drop=True)
    train_sids = train_split["StudyID"].astype(str).values
    val_sids = val_split["StudyID"].astype(str).values
    train_reports = train_split["Report"].astype(str).values
    val_reports = list(val_split["Report"].astype(str).values)
    n_val = len(val_reports)

    # ---- fused space (finding-aware + CT-FM) : the 0.1935 config ----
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
    tcX = l2norm(np.concatenate([tcF, tcC], axis=1))
    vcX = l2norm(np.concatenate([vcF, vcC], axis=1))

    sims = vcX @ tcX.T
    topk = np.argpartition(-sims, P, axis=1)[:, :P]
    rr = np.arange(n_val)[:, None]
    topk = topk[rr, np.argsort(-sims[rr, topk], axis=1)]
    pool_sim = sims[rr, topk].astype(np.float32)      # [n_val, P] similarity, best first
    pools = [[train_reports[j] for j in topk[i]] for i in range(n_val)]

    # ---- metric harness ----
    spec = importlib.util.spec_from_file_location("hm", args.metric_script)
    hm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hm)
    hm._lazy_imports()
    scorer = hm.make_scorer()

    # ---- ONE expensive pass: all within-pool pairs, keep BERT and full ----
    print(f"\ncomputing pairwise grid: {n_val} x {P}x{P-1} pairs (the slow part)...")
    pa, pb, ca, cb = [], [], [], []
    for i in range(n_val):
        for a in range(P):
            for b in range(P):
                if a != b:
                    pa.append(pools[i][a]); pb.append(pools[i][b]); ca.append(a); cb.append(b)
    bf = hm.bertscore_f1(scorer, pa, pb)
    me = hm.meteor(pa, pb); ro = hm.rouge_l(pa, pb); bl = hm.bleu4(pa, pb)
    full = 0.70 * bf + 0.30 * (me + ro + bl) / 3.0

    GB = np.zeros((n_val, P, P), dtype=np.float32)   # BERTScore-F1 grid
    GF = np.zeros((n_val, P, P), dtype=np.float32)   # full-metric grid
    idx = 0
    ca = np.array(ca); cb = np.array(cb)
    for k in range(len(pa)):
        i = k // (P * (P - 1))
        GB[i, ca[k], cb[k]] = bf[k]
        GF[i, ca[k], cb[k]] = full[k]

    # ---- oracle ceiling for reference ----
    print("computing oracle ceiling...")
    pa2, pb2 = [], []
    for i in range(n_val):
        for a in range(P):
            pa2.append(pools[i][a]); pb2.append(val_reports[i])
    bf2 = hm.bertscore_f1(scorer, pa2, pb2)
    me2 = hm.meteor(pa2, pb2); ro2 = hm.rouge_l(pa2, pb2); bl2 = hm.bleu4(pa2, pb2)
    truth = (0.70 * bf2 + 0.30 * (me2 + ro2 + bl2) / 3.0).reshape(n_val, P)
    oracle = truth.max(1).mean()
    print(f"  oracle best-of-{P}: {oracle:.4f}")

    train_len = np.array([len(r.split()) for r in train_reports], dtype=np.float32)
    median_len = float(np.median(train_len))
    cand_len = train_len[topk]

    pd.DataFrame({"study_id": val_sids, "report": val_reports}).to_csv(
        out_dir / "internal_val_reference.csv", index=False)

    results = []

    def evaluate(name, pick):
        chosen = [pools[i][pick[i]] for i in range(n_val)]
        res = hm.evaluate(scorer, chosen, val_reports)
        res["system"] = name
        res["realized_vs_oracle"] = truth[np.arange(n_val), pick].mean()
        results.append(res)
        pd.DataFrame({"study_id": val_sids, "report": chosen}).to_csv(
            out_dir / f"sel_{name}.csv", index=False)
        print(f"  {name:26s} Score={res['Score']:.4f}  "
              f"(picks realize {res['realized_vs_oracle']:.4f} of the pool)")
        return res["Score"]

    def weighted_centrality(G, w):
        """centrality[a] = sum_b w[b]*G[a,b] / sum_b w[b]  (b != a).
        w: [n_val, P] voter weights."""
        # zero the diagonal contribution by construction (G diag is 0, and we
        # subtract w[a]*G[a,a]=0; denominator excludes self)
        num = np.einsum("iab,ib->ia", G, w)                      # [n_val,P]
        denom = w.sum(1, keepdims=True) - w                      # exclude self
        denom = np.where(denom < 1e-8, 1e-8, denom)
        return num / denom

    print(f"\n=== baseline: full-metric consensus (target 0.1935) ===")
    CF = GF.mean(axis=2) * P / (P - 1)      # mean over b!=a  (diag is 0)
    # exact mean over non-self:
    CF = GF.sum(axis=2) / (P - 1)
    evaluate("baseline_full", CF.argmax(1))

    print(f"\n=== B1: pure BERTScore MBR utility ===")
    CB = GB.sum(axis=2) / (P - 1)
    evaluate("bert_only", CB.argmax(1))

    print(f"\n=== B2: rank-weighted voters (trust closer retrievals) ===")
    ranks = np.tile(np.arange(P, dtype=np.float32), (n_val, 1))
    for tau in [10.0, 20.0, 40.0]:
        w = np.exp(-ranks / tau)
        evaluate(f"rankw_full_tau{int(tau)}", weighted_centrality(GF, w).argmax(1))
        evaluate(f"rankw_bert_tau{int(tau)}", weighted_centrality(GB, w).argmax(1))

    print(f"\n=== B2b: similarity-weighted voters ===")
    for temp in [0.02, 0.05, 0.10]:
        sw = pool_sim / temp
        sw = np.exp(sw - sw.max(1, keepdims=True))
        evaluate(f"simw_full_t{temp:.2f}", weighted_centrality(GF, sw).argmax(1))

    print(f"\n=== B3: trimmed consensus (drop junk, re-vote) ===")
    for keep in [40, 50, 60]:
        if keep >= P:
            continue
        base = GF.sum(axis=2) / (P - 1)
        order = np.argsort(-base, axis=1)                # most central first
        mask = np.zeros((n_val, P), dtype=np.float32)
        for i in range(n_val):
            mask[i, order[i, :keep]] = 1.0
        Gk = GF * mask[:, None, :]                        # keep only survivor voters
        cen = Gk.sum(axis=2) / np.maximum(1, mask.sum(1, keepdims=True) - 1)
        cen = np.where(mask > 0, cen, -np.inf)           # only survivors eligible
        evaluate(f"trimmed_keep{keep}", cen.argmax(1))

    print(f"\n=== B4: shortlist by consensus, then pick best BERT-central ===")
    for M in [5, 10, 20]:
        base = GF.sum(axis=2) / (P - 1)
        order = np.argsort(-base, axis=1)
        bcen = GB.sum(axis=2) / (P - 1)
        pick = np.zeros(n_val, dtype=int)
        for i in range(n_val):
            short = order[i, :M]
            pick[i] = short[bcen[i, short].argmax()]
        evaluate(f"shortlist{M}_bert", pick)

    print(f"\n=== length prior on the best so far ===")
    ld = np.abs(np.log(np.clip(cand_len / median_len, 0.2, 5.0))).astype(np.float32)
    evaluate("baseline_full_len", (CF - 0.01 * ld).argmax(1))
    evaluate("bert_only_len", (CB - 0.01 * ld).argmax(1))

    df = pd.DataFrame(results).set_index("system").sort_values("Score", ascending=False)
    cols = ["Score", "BERTScore", "METEOR", "ROUGE-L", "BLEU-4", "realized_vs_oracle", "n"]
    print("\n" + "=" * 90)
    print(f"SELECTION EXPERIMENTS   baseline=0.1935  oracle={oracle:.4f}")
    print("=" * 90)
    print(df[cols].round(4).to_string())
    df[cols].to_csv(out_dir / "selection_experiments.csv")
    b = df["Score"].max()
    print(f"\nbest = {b:.4f}  (was 0.1935)")
    if b > 0.1935:
        print(f"*** IMPROVED +{b - 0.1935:.4f} -> '{df['Score'].idxmax()}' ***")
    else:
        print("no selection rule beat plain consensus")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Does the richer 6-finding embedding retrieve better than the 3-finding one?

Current best:
    fused (3-finding + CT-FM) + consensus   0.1935
    6-finding pool oracle best-of-80        ? (we measure it)

The 6-finding classifier keeps the 3 strong findings (hemorrhage 0.90,
infarct 0.86, midline 0.86) and adds mass_lesion, hydrocephalus, edema. The
AUCs barely moved, but the EMBEDDING may be richer - trained to attend to more
tissue types. This tests whether that richness helps retrieval.

Tests:
    findemb6 alone + consensus
    findemb6 + CT-FM fused + consensus
    findemb6 + findemb3 fused + consensus   (both finding views)
    all three fused + consensus

Usage:
    python scripts/26_compare_embeddings.py --pool 80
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
    ap.add_argument("--emb3", default="outputs/classifier/findings_embeddings.npz")
    ap.add_argument("--emb6", default="outputs/classifier6/findings_embeddings.npz")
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

    def load_npz(path):
        z = np.load(path, allow_pickle=True)
        return z["X"].astype(np.float32), {str(s): i for i, s in enumerate(z["study_id"])}

    reg = pd.read_csv(args.registry)
    rel = reg[reg["name"] == args.ctfm_source].iloc[0]["path"]
    fp = rel if Path(rel).is_absolute() else str(Path(args.registry_root) / rel)
    XC, cmap = load_npz(fp)
    X3, m3 = load_npz(args.emb3)
    X6, m6 = load_npz(args.emb6)
    print(f"CT-FM {XC.shape}  emb3 {X3.shape}  emb6 {X6.shape}")

    def space(X, m):
        tr = X[[m[s] for s in train_sids]]; va = X[[m[s] for s in val_sids]]
        mu = tr.mean(0, keepdims=True)
        return l2norm(tr - mu), l2norm(va - mu)

    tcC, vcC = space(XC, cmap)
    tc3, vc3 = space(X3, m3)
    tc6, vc6 = space(X6, m6)

    def fuse(*views):
        tr = l2norm(np.concatenate([v[0] for v in views], axis=1))
        va = l2norm(np.concatenate([v[1] for v in views], axis=1))
        return tr, va

    spaces = {
        "emb6_only":         (tc6, vc6),
        "emb6+ctfm":         fuse((tc6, vc6), (tcC, vcC)),
        "emb6+emb3":         fuse((tc6, vc6), (tc3, vc3)),
        "emb6+emb3+ctfm":    fuse((tc6, vc6), (tc3, vc3), (tcC, vcC)),
    }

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

    def evaluate_space(name, tc, vc, measure_oracle=False):
        sims = vc @ tc.T
        tk = np.argpartition(-sims, P, axis=1)[:, :P]
        rr = np.arange(n_val)[:, None]
        tk = tk[rr, np.argsort(-sims[rr, tk], axis=1)]
        pools = [[train_reports[j] for j in tk[i]] for i in range(n_val)]

        pa, pb = [], []
        for i in range(n_val):
            for a in range(P):
                for b in range(P):
                    if a != b:
                        pa.append(pools[i][a]); pb.append(pools[i][b])
        bf = hm.bertscore_f1(scorer, pa, pb)
        me = hm.meteor(pa, pb); ro = hm.rouge_l(pa, pb); bl = hm.bleu4(pa, pb)
        full = 0.70 * bf + 0.30 * (me + ro + bl) / 3.0
        CONS = full.reshape(n_val, P, P - 1).mean(axis=2)

        cand_len = train_len[tk]
        ld = np.abs(np.log(np.clip(cand_len / median_len, 0.2, 5.0))).astype(np.float32)

        for tag, pick in [("cons", CONS.argmax(1)),
                          ("cons+len", (CONS - 0.02 * ld).argmax(1))]:
            chosen = [pools[i][pick[i]] for i in range(n_val)]
            res = hm.evaluate(scorer, chosen, val_reports)
            res["system"] = f"{name}_{tag}"
            results.append(res)
            pd.DataFrame({"study_id": val_sids, "report": chosen}).to_csv(
                out_dir / f"cmp_{name}_{tag}.csv", index=False)
            print(f"  {name}_{tag:10s} Score={res['Score']:.4f}")

        if measure_oracle:
            pa2, pb2 = [], []
            for i in range(n_val):
                for k in range(P):
                    pa2.append(pools[i][k]); pb2.append(val_reports[i])
            bf2 = hm.bertscore_f1(scorer, pa2, pb2)
            me2 = hm.meteor(pa2, pb2); ro2 = hm.rouge_l(pa2, pb2); bl2 = hm.bleu4(pa2, pb2)
            truth = (0.70 * bf2 + 0.30 * (me2 + ro2 + bl2) / 3.0).reshape(n_val, P)
            print(f"    [oracle] best-of-50={truth[:, :50].max(1).mean():.4f} "
                  f"best-of-{P}={truth.max(1).mean():.4f}")

    for name, (tc, vc) in spaces.items():
        print(f"\n=== {name} ===")
        evaluate_space(name, tc, vc, measure_oracle=(name == "emb6+emb3+ctfm"))

    df = pd.DataFrame(results).set_index("system").sort_values("Score", ascending=False)
    cols = ["Score", "BERTScore", "METEOR", "ROUGE-L", "BLEU-4", "n"]
    print("\n" + "=" * 78)
    print("EMBEDDING COMPARISON   (previous best = 0.1935)")
    print("=" * 78)
    print(df[cols].round(4).to_string())
    df[cols].to_csv(out_dir / "embedding_comparison.csv")
    b = df["Score"].max()
    print(f"\nbest = {b:.4f}  (was 0.1935)")
    if b > 0.1935:
        print(f"*** IMPROVED +{b - 0.1935:.4f} -> '{df['Score'].idxmax()}' ***")
    else:
        print("6-finding embeddings did not beat the 3-finding fused system")


if __name__ == "__main__":
    main()

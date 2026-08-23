#!/usr/bin/env python3
"""
GAP 1: trained SELECTOR - the supervised shot at the selection wall.

Consensus picks the most REPRESENTATIVE candidate. The oracle picks the one that
actually scores best. The gap between them (~0.07) is pure selection, and no
unsupervised rule closed it. A trained selector can, IF the features carry the
signal - it learns "which candidate will score well" from the cached TRUTH.

Runs on the cache -> seconds, not hours.

HONEST EVALUATION (what the earlier attempt got wrong)
------------------------------------------------------
K-fold over STUDIES: train the selector on some studies, predict on held-out
studies, rotate. Every validation study gets a prediction from a model that
never saw it. This measures real generalization, not memorization.

FEATURES per candidate (all cached, all cheap):
  - retrieval similarity + its within-pool rank & z-score
  - consensus centrality (full + BERT) + z-scores   <- the current best signal
  - finding agreement (query detected vs candidate reported)
  - candidate length deviation from median
  - (optional) the fused image embedding of query & candidate

TARGET: the candidate's true metric score vs the reference (cached `truth`).

SELECTORS TESTED:
  ridge         - linear model on hand features (fast, strong baseline)
  mlp_point     - small MLP, pointwise regression to truth
  mlp_listwise  - small MLP, listwise (ListNet) ranking within each pool
  +feat variants that also see the image embeddings

Usage:
    python scripts/41_trained_selector.py --cache outputs/cache/best_p80_sub100.npz
"""
import argparse
from pathlib import Path

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAVE_TORCH = True
except Exception:
    HAVE_TORCH = False


def zrows(a):
    mu = a.mean(1, keepdims=True); sd = a.std(1, keepdims=True) + 1e-6
    return (a - mu) / sd


def build_features(c, use_emb=False):
    """Assemble per-candidate features from the cache dict c."""
    P = int(c["pool"])
    n = c["GF"].shape[0]
    GF, GB = c["GF"], c["GB"]
    cons_full = GF.sum(2) / (P - 1)              # [n,P] consensus centrality
    cons_bert = GB.sum(2) / (P - 1)
    sim = c["pool_sim"]
    rank = np.tile(np.arange(P, dtype=np.float32) / P, (n, 1))
    med = np.median(c["cand_len"])
    len_dev = np.abs(np.log(np.clip(c["cand_len"] / max(1.0, med), 0.2, 5.0)))
    # finding agreement: 1 - mean|detected - reported|
    q = c["q_find"][:, None, :]; cand = c["cand_find"]
    agree = 1.0 - np.abs(cand - q).mean(2)

    feats = [
        sim, zrows(sim),
        cons_full, zrows(cons_full),
        cons_bert, zrows(cons_bert),
        rank, len_dev, agree, zrows(agree),
    ]
    F_hand = np.stack(feats, axis=-1).astype(np.float32)   # [n,P,10]

    if use_emb:
        # concat query emb (broadcast) + candidate emb + their elementwise product
        qf = c["q_feat"][:, None, :].repeat(P, axis=1)
        cf = c["cand_feat"]
        emb = np.concatenate([qf, cf, qf * cf], axis=-1).astype(np.float32)
        return F_hand, emb
    return F_hand, None


def kfold_indices(n, k, seed=0):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)
    folds = np.array_split(idx, k)
    for i in range(k):
        test = folds[i]
        train = np.concatenate([folds[j] for j in range(k) if j != i])
        yield train, test


def ridge_selector(Fh, truth, k=5):
    """Linear ridge regression to truth, per-candidate. Pure numpy."""
    n, P, D = Fh.shape
    X = Fh.reshape(n * P, D)
    picks = np.zeros(n, dtype=int)
    for train, test in kfold_indices(n, k):
        tr_mask = np.zeros(n, dtype=bool); tr_mask[train] = True
        Xtr = Fh[train].reshape(-1, D); ytr = truth[train].reshape(-1)
        mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-6
        Xn = (Xtr - mu) / sd
        A = Xn.T @ Xn + 1.0 * np.eye(D)
        w = np.linalg.solve(A, Xn.T @ ytr)
        for i in test:
            Xi = (Fh[i] - mu) / sd
            picks[i] = (Xi @ w).argmax()
    return picks


def mlp_selector(Fh, emb, truth, listwise=False, k=5, epochs=60, seed=0):
    if not HAVE_TORCH:
        return None
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n, P, D = Fh.shape
    use_emb = emb is not None
    De = emb.shape[-1] if use_emb else 0

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            hid = 128
            self.hand = nn.Sequential(nn.Linear(D, hid), nn.GELU(), nn.Dropout(0.1))
            if use_emb:
                self.emb = nn.Sequential(nn.Linear(De, hid), nn.GELU(), nn.Dropout(0.2))
                self.out = nn.Sequential(nn.Linear(2 * hid, hid), nn.GELU(), nn.Linear(hid, 1))
            else:
                self.out = nn.Sequential(nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, 1))

        def forward(self, fh, fe=None):
            h = self.hand(fh)
            if use_emb:
                h = torch.cat([h, self.emb(fe)], dim=-1)
            return self.out(h).squeeze(-1)

    picks = np.zeros(n, dtype=int)
    for train, test in kfold_indices(n, k, seed):
        # normalize hand features on train
        Xtr = Fh[train].reshape(-1, D)
        mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-6
        def norm(x): return (x - mu) / sd
        model = Net().to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        Fht = torch.tensor(norm(Fh[train]), dtype=torch.float32, device=dev)
        Yt = torch.tensor(truth[train], dtype=torch.float32, device=dev)
        Et = torch.tensor(emb[train], dtype=torch.float32, device=dev) if use_emb else None
        for ep in range(epochs):
            model.train(); opt.zero_grad()
            pred = model(Fht, Et)
            if listwise:
                tgt = F.softmax(Yt / 0.02, dim=1)
                loss = -(tgt * F.log_softmax(pred, dim=1)).sum(1).mean()
            else:
                loss = F.mse_loss(pred, Yt)
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            Fhe = torch.tensor(norm(Fh[test]), dtype=torch.float32, device=dev)
            Ee = torch.tensor(emb[test], dtype=torch.float32, device=dev) if use_emb else None
            pr = model(Fhe, Ee).cpu().numpy()
        for j, i in enumerate(test):
            picks[i] = pr[j].argmax()
    return picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="outputs/cache/best_p80_sub100.npz")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    c = dict(np.load(args.cache, allow_pickle=True))
    P = int(c["pool"]); truth = c["truth"]; n = truth.shape[0]
    print(f"cache: {n} studies, pool {P}")

    cons = (c["GF"].sum(2) / (P - 1)).argmax(1)
    base_cons = truth[np.arange(n), cons].mean()
    base_top1 = truth[:, 0].mean()
    oracle = truth.max(1).mean()
    print(f"\nbaselines on this cache:")
    print(f"  top-1        {base_top1:.4f}")
    print(f"  consensus    {base_cons:.4f}   <- the number to beat")
    print(f"  oracle       {oracle:.4f}   <- the ceiling")
    print(f"  selection gap: {oracle - base_cons:.4f}\n")

    Fh, emb = build_features(c, use_emb=True)

    def report(name, picks):
        s = truth[np.arange(n), picks].mean()
        delta = s - base_cons
        flag = "  <-- BEATS consensus" if delta > 0.001 else ""
        print(f"  {name:24s} {s:.4f}  ({delta:+.4f} vs consensus){flag}")
        return s

    print("=== trained selectors (5-fold CV over studies) ===")
    results = {}
    results["ridge_hand"] = report("ridge (hand feats)", ridge_selector(Fh, truth, args.folds))
    if HAVE_TORCH:
        results["mlp_point_hand"] = report("mlp pointwise (hand)",
                                           mlp_selector(Fh, None, truth, listwise=False, k=args.folds))
        results["mlp_list_hand"] = report("mlp listwise (hand)",
                                          mlp_selector(Fh, None, truth, listwise=True, k=args.folds))
        results["mlp_point_emb"] = report("mlp pointwise (hand+emb)",
                                          mlp_selector(Fh, emb, truth, listwise=False, k=args.folds))
        results["mlp_list_emb"] = report("mlp listwise (hand+emb)",
                                         mlp_selector(Fh, emb, truth, listwise=True, k=args.folds))
    else:
        print("  (torch unavailable - ran ridge only)")

    best_name = max(results, key=results.get)
    best = results[best_name]
    print(f"\nbest selector: {best_name} = {best:.4f}")
    print(f"consensus     = {base_cons:.4f}")
    if best > base_cons + 0.001:
        print(f"*** SELECTOR WINS by {best - base_cons:+.4f} - confirm on full cache ***")
    else:
        print("no selector beat consensus - the features do not carry the selection signal")


if __name__ == "__main__":
    main()

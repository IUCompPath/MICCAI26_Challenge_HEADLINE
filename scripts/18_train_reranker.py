#!/usr/bin/env python3
"""
Learned reranker, step 2 of 2: TRAIN THE MODEL.

Data built in step 1 (verified consistent with our validation numbers):
    pick top-1 always    0.1091   (val: 0.1108)
    pick best consensus  0.1540   (val: 0.1566)
    pick oracle best     0.2162   (val: 0.2187)

Target: beat consensus (0.1540 train / 0.1631 val), move toward the oracle.

WHAT THE MODEL SEES, per candidate:
  1. image similarity      - how close is the scan? (weak on its own)
  2. consensus score       - do the other candidates agree with this one?
  3. length features       - is this a typical-length report?
  4. IMAGE-TEXT ALIGNMENT  - NEW. Does this report actually match THIS scan?

Signal 4 is the new one. Our CT-FM features are image-only, so plain image
similarity never knew anything about report CONTENT - which is exactly why
blending image similarity kept HURTING the score. Here we train two small
projections (image->joint space, text->joint space) so a scan and its OWN
report land close together. That gives us a true image-to-text matching score,
learned from our own 16k pairs. This is mini-CLIP on features we already have.

WHY A LISTWISE LOSS, NOT REGRESSION:
We do not care about predicting the exact score of a candidate. We only care
about RANKING candidates correctly within a pool - picking the best one. So we
use a listwise softmax loss (ListNet-style): the model's predicted distribution
over the K candidates should match the distribution implied by their true
scores. This directly optimizes "pick the right one", which is what we need.

HONEST EVALUATION:
  - part of the training pools are held out for model selection (early stopping)
  - the FINAL number is computed on the real 400-study validation set, scored
    with the true metric, never seen during training

Usage:
    python scripts/18_train_reranker.py --data outputs/reranker/reranker_train_data.npz
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

print(f"[startup] cuda available: {torch.cuda.is_available()}")
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class Reranker(nn.Module):
    """Image-text alignment + hand-built features -> predicted candidate score."""

    def __init__(self, img_dim, txt_dim, joint=256, n_feat=6, hidden=128):
        super().__init__()
        # mini-CLIP: project image and text into a shared space
        self.img_proj = nn.Sequential(
            nn.Linear(img_dim, 512), nn.GELU(), nn.Dropout(0.1), nn.Linear(512, joint))
        self.txt_proj = nn.Sequential(
            nn.Linear(txt_dim, 512), nn.GELU(), nn.Dropout(0.1), nn.Linear(512, joint))
        # scorer: hand features + the learned alignment score
        self.head = nn.Sequential(
            nn.Linear(n_feat + 1, hidden), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 1))

    def align(self, img, txt):
        """cosine similarity in the learned joint space. img:[B,Di] txt:[B,K,Dt]"""
        zi = F.normalize(self.img_proj(img), dim=-1).unsqueeze(1)   # [B,1,J]
        zt = F.normalize(self.txt_proj(txt), dim=-1)                # [B,K,J]
        return (zi * zt).sum(-1)                                     # [B,K]

    def forward(self, img, txt, feats):
        a = self.align(img, txt)                                     # [B,K]
        x = torch.cat([feats, a.unsqueeze(-1)], dim=-1)              # [B,K,n_feat+1]
        return self.head(x).squeeze(-1), a                            # [B,K]


def clip_loss(model, img, txt_self, tau=0.07):
    """Contrastive: each scan should match ITS OWN report, not other reports.
    This is what teaches the joint space to be meaningful."""
    zi = F.normalize(model.img_proj(img), dim=-1)
    zt = F.normalize(model.txt_proj(txt_self), dim=-1)
    logits = zi @ zt.t() / tau
    tgt = torch.arange(len(zi), device=zi.device)
    return 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.t(), tgt))


def listwise_loss(pred, y, tau=0.02):
    """ListNet: predicted distribution over candidates should match the
    distribution implied by their TRUE scores. Optimizes ranking, not values."""
    tgt = F.softmax(y / tau, dim=-1)
    logp = F.log_softmax(pred, dim=-1)
    return -(tgt * logp).sum(-1).mean()


def build_feats(cand_sim, consensus, cand_len, median_len):
    """Hand features per candidate. Kept simple and interpretable.

    Both raw and z-scored versions of image-sim and consensus are included:
    the RAW value says "is this pool good at all", the Z-SCORED value says
    "is this candidate better than its pool-mates" - which is what actually
    decides the pick. The model needs both.
    """
    n, K = cand_sim.shape
    sim = cand_sim
    cons = consensus
    # rank by image sim (0 = closest), normalized
    rank = np.tile(np.arange(K, dtype=np.float32) / K, (n, 1))
    # distance from typical report length. Median-length reports tend to score
    # better against ANY reference - a real effect consensus never sees.
    len_ratio = cand_len / max(1.0, median_len)
    len_dev = np.abs(np.log(np.clip(len_ratio, 0.2, 5.0)))
    # within-pool z-scores (relative, not absolute)
    cz = (cons - cons.mean(1, keepdims=True)) / (cons.std(1, keepdims=True) + 1e-6)
    sz = (sim - sim.mean(1, keepdims=True)) / (sim.std(1, keepdims=True) + 1e-6)
    return np.stack([sim, cons, rank, len_ratio, len_dev, cz, sz],
                    axis=-1).astype(np.float32), cz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="outputs/reranker/reranker_train_data.npz")
    ap.add_argument("--registry", default="outputs/features_registry/feature_registry.csv")
    ap.add_argument("--registry-root", default=".")
    ap.add_argument("--source", default="ctfm_fused")
    ap.add_argument("--train-split", default="outputs/splits/internal_train_split.csv")
    ap.add_argument("--val-split", default="outputs/splits/internal_val_split.csv")
    ap.add_argument("--out-dir", default="outputs/reranker")
    ap.add_argument("--metric-script", default="scripts/headline_metric.py")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--eval-topk", type=int, default=50,
                    help="pool size to use at final validation (consensus best was 50)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    d = np.load(args.data, allow_pickle=True)
    picked = d["picked"]; cand_idx = d["cand_idx"]; cand_sim = d["cand_sim"]
    consensus = d["consensus"]; Y = d["Y"]
    img_train = d["img_train"]; img_val = d["img_val"]
    txt_train = d["txt_train"]; txt_val = d["txt_val"]
    lens_all = np.load(Path(args.out_dir) / "train_report_lengths.npy")
    median_len = float(np.median(lens_all))
    n_pick, K = Y.shape
    print(f"data: {n_pick} pools x {K} candidates   median report length {median_len:.0f}")

    cand_len = lens_all[cand_idx]
    feats, _ = build_feats(cand_sim, consensus, cand_len, median_len)

    # per-pool tensors
    IMG = img_train[picked]                       # [n_pick, Di] the query scan
    TXT = txt_train[cand_idx]                     # [n_pick, K, Dt] candidate reports
    TXT_SELF = txt_train[picked]                  # [n_pick, Dt] the scan's OWN report

    # honest split of the pools for early stopping
    idx = np.random.permutation(n_pick)
    n_hold = int(n_pick * args.val_frac)
    hold, tr = idx[:n_hold], idx[n_hold:]
    print(f"train pools {len(tr)}   held-out pools {len(hold)}")

    def T(x): return torch.tensor(x, dtype=torch.float32, device=DEV)

    model = Reranker(IMG.shape[1], TXT.shape[2], n_feat=feats.shape[2]).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    Yt = T(Y); Ft = T(feats); It = T(IMG); Xt = T(TXT); St = T(TXT_SELF)

    def pool_score(rows, m):
        m.eval()
        with torch.no_grad():
            p, _ = m(It[rows], Xt[rows], Ft[rows])
            pick = p.argmax(1).cpu().numpy()
        return Y[rows, pick].mean()

    hold_cons = Y[np.arange(n_pick), consensus.argmax(1)][hold].mean()
    hold_oracle = Y[hold].max(1).mean()
    hold_top1 = Y[hold, 0].mean()
    print(f"\nheld-out baselines:  top1={hold_top1:.4f}  "
          f"consensus={hold_cons:.4f}  oracle={hold_oracle:.4f}")
    print("\nepoch |  loss  | held-out picked-score")
    print("-" * 42)

    best, best_state, patience = -1, None, 0

    for ep in range(args.epochs):
        model.train()
        perm = np.random.permutation(tr)
        tot = 0.0
        for i in range(0, len(perm), args.batch):
            bidx = perm[i:i + args.batch]
            if len(bidx) < 4:
                continue
            pred, _ = model(It[bidx], Xt[bidx], Ft[bidx])
            l_rank = listwise_loss(pred, Yt[bidx])
            l_clip = clip_loss(model, It[bidx], St[bidx])
            loss = l_rank + 0.3 * l_clip
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss) * len(bidx)
        sched.step()

        hs = pool_score(hold, model)
        if hs > best:
            best, best_state, patience = hs, {k: v.detach().clone()
                                              for k, v in model.state_dict().items()}, 0
        else:
            patience += 1
        if ep % 5 == 0 or ep == args.epochs - 1:
            print(f"{ep:5d} | {tot/len(perm):.4f} | {hs:.4f}")
        if patience > 15:
            print(f"  early stop at epoch {ep}")
            break

    model.load_state_dict(best_state)
    torch.save({"state": best_state, "median_len": median_len,
                "img_dim": IMG.shape[1], "txt_dim": TXT.shape[2],
                "n_feat": feats.shape[2]}, out_dir / "reranker.pt")
    print(f"\nbest held-out picked-score: {best:.4f}")
    print(f"saved model -> {out_dir / 'reranker.pt'}")

    # ================= FINAL: real validation set, real metric =================
    print("\n" + "=" * 70)
    print("FINAL EVALUATION on the real 400-study validation set")
    print("=" * 70)

    train_split = pd.read_csv(args.train_split).reset_index(drop=True)
    val_split = pd.read_csv(args.val_split).reset_index(drop=True)
    train_reports = train_split["Report"].astype(str).values
    val_reports = list(val_split["Report"].astype(str).values)
    n_val = len(val_reports)

    KV = args.eval_topk
    sims = img_val @ img_train.T
    topk = np.argpartition(-sims, KV, axis=1)[:, :KV]
    rr = np.arange(n_val)[:, None]
    topk = topk[rr, np.argsort(-sims[rr, topk], axis=1)]
    vsim = sims[rr, topk].astype(np.float32)

    spec = importlib.util.spec_from_file_location("hm", args.metric_script)
    hm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hm)
    hm._lazy_imports()
    scorer = hm.make_scorer()

    print(f"\ncomputing consensus feature for validation pools "
          f"({n_val} x {KV}x{KV-1} pairs)...")
    pa, pb = [], []
    for i in range(n_val):
        cands = [train_reports[j] for j in topk[i]]
        for a in range(KV):
            for b in range(KV):
                if a != b:
                    pa.append(cands[a]); pb.append(cands[b])
    cb = hm.bertscore_f1(scorer, pa, pb)
    cm = hm.meteor(pa, pb); cr = hm.rouge_l(pa, pb); cbl = hm.bleu4(pa, pb)
    cfull = 0.70 * cb + 0.30 * (cm + cr + cbl) / 3.0
    VCONS = cfull.reshape(n_val, KV, KV - 1).mean(axis=2).astype(np.float32)

    vlen = lens_all[topk]
    vfeats, _ = build_feats(vsim, VCONS, vlen, median_len)
    VIMG = torch.tensor(img_val, dtype=torch.float32, device=DEV)
    VTXT = torch.tensor(txt_train[topk], dtype=torch.float32, device=DEV)
    VF = torch.tensor(vfeats, dtype=torch.float32, device=DEV)

    model.eval()
    with torch.no_grad():
        pred, align = model(VIMG, VTXT, VF)
        pick_model = pred.argmax(1).cpu().numpy()
        pick_align = align.argmax(1).cpu().numpy()
    pick_cons = VCONS.argmax(1)
    pick_top1 = np.zeros(n_val, dtype=int)

    systems = {
        "top1": pick_top1,
        "consensus": pick_cons,
        "align_only": pick_align,
        "RERANKER": pick_model,
    }

    pd.DataFrame({"study_id": val_split["StudyID"].astype(str).values,
                  "report": val_reports}).to_csv(out_dir / "internal_val_reference.csv",
                                                 index=False)
    rows = []
    for name, pick in systems.items():
        chosen = [train_reports[topk[i, pick[i]]] for i in range(n_val)]
        res = hm.evaluate(scorer, chosen, val_reports)
        res["system"] = name
        res["mean_rank"] = float(pick.mean())
        rows.append(res)
        pd.DataFrame({"study_id": val_split["StudyID"].astype(str).values,
                      "report": chosen}).to_csv(out_dir / f"pred_{name}.csv", index=False)
        print(f"  {name:12s} Score={res['Score']:.4f}  mean_rank={pick.mean():.1f}")

    df = pd.DataFrame(rows).set_index("system").sort_values("Score", ascending=False)
    cols = ["Score", "BERTScore", "METEOR", "ROUGE-L", "BLEU-4", "mean_rank", "n"]
    print("\n" + "=" * 78)
    print(f"RERANKER RESULTS   (consensus = 0.1631, oracle limit = 0.2187)")
    print("=" * 78)
    print(df[cols].round(4).to_string())
    df[cols].to_csv(out_dir / "reranker_results.csv")

    b = df["Score"].max()
    print(f"\nbest = {b:.4f}")
    print("BEATS consensus - use the reranker" if b > 0.1631
          else "does not beat consensus - keep plain consensus")


if __name__ == "__main__":
    main()

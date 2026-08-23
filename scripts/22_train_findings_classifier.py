#!/usr/bin/env python3
"""
Train a 3D CNN to detect findings in the actual scan.

THE POINT
---------
Everything plateaued at ~0.165 because our features could not see findings in
THIS patient's scan. This model fixes that: it reads the windowed 3D volume and
predicts, for this scan, the probability of:
    hemorrhage, infarct, midline_shift
(the three findings we verified have clean, balanced, plentiful labels).

Once trained, we run it on every study to get a "finding fingerprint" per scan.
That fingerprint is the missing signal - retrieval can then match scans with the
SAME findings, and composition can state "no hemorrhage" because we CHECKED.

KEY TRAINING DETAILS
--------------------
- Masked loss: labels are 1 (present) / 0 (absent) / -1 (unmentioned). The -1
  cases are MASKED OUT of the loss - we never pretend "unmentioned" means
  "absent", which would teach the model wrong things.
- Class imbalance: pos_weight per finding so rare positives still matter.
- Patient-level split: the same 400-study validation patients we use everywhere,
  so results line up with the rest of the pipeline and there is no patient leak.
- Light 3D augmentation (flips, small intensity jitter) to reduce overfitting.
- Reports per-finding AUC - the honest measure of whether it learned anything.

Usage:
    python scripts/22_train_findings_classifier.py \
        --vol-dir headline_preprocessed/volumes \
        --labels outputs/labels/findings_labels.csv \
        --train-split outputs/splits/internal_train_split.csv \
        --val-split outputs/splits/internal_val_split.csv \
        --out-dir outputs/classifier
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

print(f"[startup] cuda available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("[startup] FATAL: need CUDA.")
DEV = "cuda"

FINDINGS = ["hemorrhage", "infarct", "midline_shift"]


class VolDataset(Dataset):
    def __init__(self, study_ids, labels_df, vol_dir, augment=False):
        self.ids = study_ids
        self.vol_dir = Path(vol_dir)
        lab = labels_df.set_index("StudyID")
        self.y = {sid: lab.loc[sid, FINDINGS].values.astype(np.float32)
                  for sid in study_ids if sid in lab.index}
        self.ids = [s for s in study_ids if s in self.y]
        self.augment = augment

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        sid = self.ids[i]
        arr = np.load(self.vol_dir / f"{sid}.npz")["x"].astype(np.float32) / 255.0
        if self.augment:
            if np.random.rand() < 0.5:                 # left-right flip
                arr = arr[:, :, :, ::-1].copy()
            if np.random.rand() < 0.3:                 # intensity jitter
                arr = np.clip(arr * np.random.uniform(0.9, 1.1), 0, 1)
        return torch.from_numpy(arr), torch.from_numpy(self.y[sid]), sid


class Small3DCNN(nn.Module):
    """Compact 3D CNN. 3 input channels (brain/blood/stroke windows)."""

    def __init__(self, n_out=3, width=32):
        super().__init__()
        def block(ci, co):
            return nn.Sequential(
                nn.Conv3d(ci, co, 3, padding=1), nn.BatchNorm3d(co), nn.GELU(),
                nn.Conv3d(co, co, 3, padding=1), nn.BatchNorm3d(co), nn.GELU(),
                nn.MaxPool3d(2))
        self.stem = block(3, width)
        self.b2 = block(width, width * 2)
        self.b3 = block(width * 2, width * 4)
        self.b4 = block(width * 4, width * 8)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool3d(1), nn.Flatten(),
            nn.Linear(width * 8, 256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, n_out))

    def forward(self, x):
        x = self.stem(x); x = self.b2(x); x = self.b3(x); x = self.b4(x)
        return self.head(x)


def masked_bce(logits, targets, pos_weight):
    """BCE that ignores -1 (unmentioned) targets."""
    mask = (targets >= 0).float()
    t = torch.clamp(targets, 0, 1)
    loss = F.binary_cross_entropy_with_logits(
        logits, t, pos_weight=pos_weight, reduction="none")
    return (loss * mask).sum() / mask.sum().clamp(min=1)


def auc(y_true, y_prob):
    """AUC ignoring -1 labels. Pure-numpy, no sklearn dependency."""
    m = y_true >= 0
    yt, yp = y_true[m], y_prob[m]
    n_pos, n_neg = (yt == 1).sum(), (yt == 0).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(yp)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(yp) + 1)
    return (ranks[yt == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vol-dir", default="headline_preprocessed/volumes")
    ap.add_argument("--labels", default="outputs/labels/findings_labels.csv")
    ap.add_argument("--train-split", default="outputs/splits/internal_train_split.csv")
    ap.add_argument("--val-split", default="outputs/splits/internal_val_split.csv")
    ap.add_argument("--out-dir", default="outputs/classifier")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    labels_df = pd.read_csv(args.labels)
    labels_df["StudyID"] = labels_df["StudyID"].astype(str)
    train_ids = pd.read_csv(args.train_split)["StudyID"].astype(str).tolist()
    val_ids = pd.read_csv(args.val_split)["StudyID"].astype(str).tolist()

    tr = VolDataset(train_ids, labels_df, args.vol_dir, augment=True)
    va = VolDataset(val_ids, labels_df, args.vol_dir, augment=False)
    print(f"train {len(tr)}  val {len(va)}  findings {FINDINGS}")

    tl = DataLoader(tr, batch_size=args.batch, shuffle=True,
                    num_workers=args.workers, pin_memory=True, drop_last=True)
    vl = DataLoader(va, batch_size=args.batch, shuffle=False,
                    num_workers=args.workers, pin_memory=True)

    # pos_weight from TRAIN labels (present vs absent, ignoring -1)
    ytr = labels_df.set_index("StudyID").loc[
        [s for s in train_ids if s in set(labels_df["StudyID"])], FINDINGS].values
    pw = []
    for j in range(len(FINDINGS)):
        col = ytr[:, j]
        p = (col == 1).sum(); n = (col == 0).sum()
        pw.append(max(0.3, min(5.0, n / max(1, p))))
    pos_weight = torch.tensor(pw, dtype=torch.float32, device=DEV)
    print(f"pos_weight: {dict(zip(FINDINGS, [round(x,2) for x in pw]))}")

    model = Small3DCNN(n_out=len(FINDINGS)).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler()

    best_mean_auc, best_state = -1, None
    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for x, y, _ in tl:
            x, y = x.to(DEV, non_blocking=True), y.to(DEV, non_blocking=True)
            opt.zero_grad()
            with torch.cuda.amp.autocast():
                logits = model(x)
                loss = masked_bce(logits, y, pos_weight)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            tot += float(loss) * len(x)
        sched.step()

        # validation AUC
        model.eval()
        P, Y = [], []
        with torch.no_grad():
            for x, y, _ in vl:
                with torch.cuda.amp.autocast():
                    p = torch.sigmoid(model(x.to(DEV))).float().cpu().numpy()
                P.append(p); Y.append(y.numpy())
        P, Y = np.concatenate(P), np.concatenate(Y)
        aucs = [auc(Y[:, j], P[:, j]) for j in range(len(FINDINGS))]
        maroc = float(np.nanmean(aucs))
        if maroc > best_mean_auc:
            best_mean_auc = maroc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        tag = "  *" if maroc == best_mean_auc else ""
        print(f"ep {ep:2d} | loss {tot/len(tr):.4f} | "
              + " ".join(f"{f[:4]}={a:.3f}" for f, a in zip(FINDINGS, aucs))
              + f" | mean {maroc:.3f}{tag}")

    model.load_state_dict(best_state)
    torch.save({"state": best_state, "findings": FINDINGS}, out_dir / "findings_cnn.pt")
    print(f"\nbest mean AUC: {best_mean_auc:.3f}")
    print(f"saved -> {out_dir / 'findings_cnn.pt'}")

    print("\n=== AUC guide: 0.5 = useless, 0.7 = usable, 0.8+ = strong ===")
    print("If hemorrhage/infarct AUC > 0.75, we have a real finding signal to use.")
    print("\n=== Done. Paste this back. Next: run inference on ALL studies. ===")


if __name__ == "__main__":
    main()

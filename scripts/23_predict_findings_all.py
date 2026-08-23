#!/usr/bin/env python3
"""
Run the trained findings classifier on ALL studies.

The classifier reached AUC 0.897 (hemorrhage), 0.860 (midline shift),
0.843 (infarct) - all strong. Now we apply it to every one of the 16,468 scans
to get a "finding fingerprint" per study:

    study -> P(hemorrhage), P(infarct), P(midline_shift)

WHY THIS MATTERS
----------------
Every method we tried plateaued at ~0.165 because our image features were a
generic texture summary - blind to what is actually IN the scan. Two scans could
look similar in feature space while one had a big bleed and the other did not.

With this fingerprint, retrieval can finally ask the right question:
    "find me training scans with the SAME findings as this patient"
instead of
    "find me training scans that look vaguely similar"

That is the difference between matching noise and matching medicine.

Usage:
    python scripts/23_predict_findings_all.py \
        --vol-dir headline_preprocessed/volumes \
        --model outputs/classifier/findings_cnn.pt \
        --index outputs/reports_mining/master_index_clean.csv \
        --out-dir outputs/classifier
"""
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

print(f"[startup] cuda available: {torch.cuda.is_available()}")
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class Small3DCNN(nn.Module):
    """Must match the architecture used in training exactly."""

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

    def features(self, x):
        """Penultimate embedding - a finding-aware feature vector (256-dim).
        Worth saving: unlike CT-FM, these features were TRAINED to notice
        hemorrhage/infarct/midline shift, so they may retrieve better."""
        x = self.stem(x); x = self.b2(x); x = self.b3(x); x = self.b4(x)
        for layer in list(self.head)[:-1]:
            x = layer(x)
        return x


class InferDataset(Dataset):
    def __init__(self, study_ids, vol_dir):
        self.ids = study_ids
        self.vol_dir = Path(vol_dir)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        sid = self.ids[i]
        arr = np.load(self.vol_dir / f"{sid}.npz")["x"].astype(np.float32) / 255.0
        return torch.from_numpy(arr), sid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vol-dir", default="headline_preprocessed/volumes")
    ap.add_argument("--model", default="outputs/classifier/findings_cnn.pt")
    ap.add_argument("--index", default="outputs/reports_mining/master_index_clean.csv")
    ap.add_argument("--out-dir", default="outputs/classifier")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.model, map_location=DEV, weights_only=False)
    findings = ck["findings"]
    model = Small3DCNN(n_out=len(findings)).to(DEV)
    model.load_state_dict(ck["state"])
    model.eval()
    print(f"loaded model, findings: {findings}")

    df = pd.read_csv(args.index)
    ids = df["StudyID"].astype(str).tolist()
    ds = InferDataset(ids, args.vol_dir)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=False,
                    num_workers=args.workers, pin_memory=True)
    print(f"running inference on {len(ds)} studies...")

    P, EMB, SID = [], [], []
    with torch.no_grad():
        for bi, (x, sid) in enumerate(dl):
            x = x.to(DEV, non_blocking=True)
            with torch.autocast("cuda", enabled=(DEV == "cuda")):
                logits = model(x)
                emb = model.features(x)
            P.append(torch.sigmoid(logits).float().cpu().numpy())
            EMB.append(emb.float().cpu().numpy())
            SID.extend(sid)
            if (bi + 1) % 50 == 0:
                print(f"  {len(SID)}/{len(ds)}", flush=True)

    P = np.concatenate(P).astype(np.float32)
    EMB = np.concatenate(EMB).astype(np.float32)
    print(f"\npredictions: {P.shape}   finding-aware embeddings: {EMB.shape}")

    prob = pd.DataFrame(P, columns=[f"p_{f}" for f in findings])
    prob.insert(0, "StudyID", SID)
    prob.to_csv(out_dir / "findings_probabilities.csv", index=False)

    np.savez_compressed(out_dir / "findings_embeddings.npz",
                        X=EMB, study_id=np.array(SID, dtype=object))

    print("\n=== predicted finding rates (probability > 0.5) ===")
    for j, f in enumerate(findings):
        rate = (P[:, j] > 0.5).mean()
        print(f"  {f:15s} predicted positive in {100*rate:5.1f}% of scans   "
              f"(mean prob {P[:, j].mean():.3f})")

    print("\n=== sanity check: compare against the REPORT-derived labels ===")
    lab = pd.read_csv("outputs/labels/findings_labels.csv")
    lab["StudyID"] = lab["StudyID"].astype(str)
    m = prob.merge(lab, on="StudyID", how="inner")
    for f in findings:
        sub = m[m[f] >= 0]
        if len(sub) == 0:
            continue
        pos_mean = sub[sub[f] == 1][f"p_{f}"].mean()
        neg_mean = sub[sub[f] == 0][f"p_{f}"].mean()
        print(f"  {f:15s} mean predicted prob when report says "
              f"PRESENT={pos_mean:.3f}  ABSENT={neg_mean:.3f}   "
              f"(gap {pos_mean - neg_mean:+.3f})")
    print("\n  A large positive gap means the model genuinely sees the finding.")

    print(f"\nsaved:")
    print(f"  {out_dir / 'findings_probabilities.csv'}")
    print(f"  {out_dir / 'findings_embeddings.npz'}  (256-dim, finding-aware)")
    print("\n=== Done. Paste this back. ===")


if __name__ == "__main__":
    main()

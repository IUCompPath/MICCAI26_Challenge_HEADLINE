#!/usr/bin/env python3
"""
Local dry-run of the container inference logic (no Docker).

Loads the model bundle exactly as the container will, then runs ONE real
preprocessed validation volume through the whole pipeline:
    CNN -> finding embedding -> retrieve top-K -> BERTScore consensus -> report

Purpose: catch load/logic/offline-BERTScore bugs here, on the fast local GPU,
instead of during the slow Docker build->compress->upload->run cycle.

Run from the ORIGINAL starter-kit folder (where model_bundle/ and
headline_val_preprocessed/ live).

Usage:
    python scripts/31_test_inference_local.py
"""
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

BUNDLE = Path("model_bundle")
TOP_K = 30
LENGTH_LAMBDA = 0.01


class Small3DCNN(nn.Module):
    def __init__(self, n_out=3, width=32):
        super().__init__()
        def block(ci, co):
            return nn.Sequential(
                nn.Conv3d(ci, co, 3, padding=1), nn.BatchNorm3d(co), nn.GELU(),
                nn.Conv3d(co, co, 3, padding=1), nn.BatchNorm3d(co), nn.GELU(),
                nn.MaxPool3d(2))
        self.stem = block(3, width); self.b2 = block(width, width*2)
        self.b3 = block(width*2, width*4); self.b4 = block(width*4, width*8)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool3d(1), nn.Flatten(),
            nn.Linear(width*8, 256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, n_out))
    def features(self, x):
        x = self.stem(x); x = self.b2(x); x = self.b3(x); x = self.b4(x)
        for layer in list(self.head)[:-1]:
            x = layer(x)
        return x


def l2norm(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True); n[n==0] = 1
    return x / n


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    # ---- load bundle exactly like the container ----
    print("\n[1] loading CNN...")
    ck = torch.load(BUNDLE/"findings_cnn.pt", map_location="cpu", weights_only=False)
    cnn = Small3DCNN(n_out=len(ck["findings"]))
    cnn.load_state_dict(ck["state"]); cnn.to(device).eval()
    print(f"    findings: {ck['findings']}")

    print("[2] loading embedding pool + reports...")
    z = np.load(BUNDLE/"train_pool.npz", allow_pickle=True)
    center = z["center"].astype(np.float32)
    pool_emb = l2norm(z["emb"].astype(np.float32) - center)
    with open(BUNDLE/"train_reports.json", "r", encoding="utf-8") as f:
        rep = json.load(f)
    pool_reports = rep["report"]
    pool_len = np.array([len(r.split()) for r in pool_reports], dtype=np.float32)
    median_len = float(np.median(pool_len))
    print(f"    pool: {pool_emb.shape}, {len(pool_reports)} reports, median len {median_len:.0f}")

    print("[3] loading OFFLINE BERTScorer from bundled roberta-large...")
    from bert_score import BERTScorer
    scorer = BERTScorer(model_type=str(BUNDLE/"roberta-large"), num_layers=17,
                        rescale_with_baseline=False, lang="en", device=str(device))
    print("    BERTScorer ready (offline)")

    # ---- run ONE real validation volume through the pipeline ----
    vol_dir = Path("headline_val_preprocessed/volumes")
    sample = sorted(vol_dir.glob("*.npz"))[0]
    print(f"\n[4] test scan: {sample.name}")
    arr = np.load(sample)["x"].astype(np.float32) / 255.0
    images = torch.from_numpy(arr).unsqueeze(0).to(device)
    print(f"    tensor: {images.shape}")

    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type=="cuda")):
        emb = cnn.features(images).float().cpu().numpy()
    q = l2norm(emb - center)

    sims = (q @ pool_emb.T)[0]
    K = min(TOP_K, len(sims))
    top = np.argpartition(-sims, K-1)[:K]
    top = top[np.argsort(-sims[top])]
    cand = [pool_reports[i] for i in top]
    cand_len = pool_len[top]
    print(f"[5] retrieved top-{K}, running BERTScore consensus...")

    pa, pb, ia = [], [], []
    for a in range(K):
        for b in range(K):
            if a != b:
                pa.append(cand[a]); pb.append(cand[b]); ia.append(a)
    _, _, F1 = scorer.score(pa, pb)
    F1 = F1.numpy(); ia = np.array(ia)
    cen = np.array([F1[ia==a].mean() for a in range(K)])
    log_dev = np.abs(np.log(np.clip(cand_len/median_len, 0.2, 5.0)))
    best = int((cen - LENGTH_LAMBDA*log_dev).argmax())

    print(f"\n[6] SELECTED report (candidate rank {best} of {K}):")
    print("-"*60)
    print(cand[best][:500])
    print("-"*60)
    print(f"\nlength: {len(cand[best].split())} words")
    print("\n=== SUCCESS - the container pipeline works end to end offline. ===")
    print("If this looks like a real report, the Docker build should work too.")


if __name__ == "__main__":
    main()

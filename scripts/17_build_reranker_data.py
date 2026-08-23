#!/usr/bin/env python3
"""
Learned reranker, step 1 of 2: BUILD THE TRAINING DATA.

Why we need this
----------------
Consensus voting is unsupervised - it guesses using agreement, and it has
plateaued at 0.1631. Every tuning idea failed (BERTScore-only, image blending,
bigger pools all landed within 0.002).

A LEARNED reranker instead sees thousands of examples of
    "this candidate scored 0.31, that one scored 0.12"
and learns to predict which candidate will score well. That lets it use signals
consensus can never see - for example, that some reports are GENERICALLY good
(common phrasing, median length, house style) regardless of the pool.

This script creates that supervision:
  for N training studies:
      retrieve top-K candidates from the OTHER training studies
      score every candidate against this study's TRUE report  <- the label

It also encodes every report with a text encoder and saves the embeddings, so
step 2 can train image->text alignment. That is the genuinely new signal: our
CT-FM features are image-only, so "image similarity" never knew anything about
report content. That is exactly why blending image similarity kept HURTING the
score. Image-to-TEXT matching is the signal we have been missing.

Leakage guard: candidates for a study are drawn only from other PATIENTS, never
from the same patient (a patient's own prior report would be an unfair match
that does not exist at test time).

Usage:
    python scripts/17_build_reranker_data.py --n-train 3000 --top-k 20
"""
import torch

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

print(f"[startup] cuda available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("[startup] FATAL: need CUDA for this (scoring is heavy).")


def l2norm(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1
    return x / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default="outputs/features_registry/feature_registry.csv")
    ap.add_argument("--registry-root", default=".")
    ap.add_argument("--source", default="ctfm_fused")
    ap.add_argument("--n-train", type=int, default=3000,
                    help="how many training studies to build examples from")
    ap.add_argument("--top-k", type=int, default=20, help="candidates per study")
    ap.add_argument("--train-split", default="outputs/splits/internal_train_split.csv")
    ap.add_argument("--val-split", default="outputs/splits/internal_val_split.csv")
    ap.add_argument("--out-dir", default="outputs/reranker")
    ap.add_argument("--metric-script", default="scripts/headline_metric.py")
    ap.add_argument("--text-model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    # ---------- load image features ----------
    registry = pd.read_csv(args.registry)
    rel = registry[registry["name"] == args.source].iloc[0]["path"]
    fp = rel if Path(rel).is_absolute() else str(Path(args.registry_root) / rel)
    npz = np.load(fp, allow_pickle=True)
    X = npz["X"].astype(np.float32)
    sid_to_row = {str(s): i for i, s in enumerate(npz["study_id"])}
    print(f"image features: {X.shape}")

    train_split = pd.read_csv(args.train_split).reset_index(drop=True)
    val_split = pd.read_csv(args.val_split).reset_index(drop=True)

    tr_rows = np.array([sid_to_row[s] for s in train_split["StudyID"].astype(str)])
    va_rows = np.array([sid_to_row[s] for s in val_split["StudyID"].astype(str)])

    # centering fitted on TRAIN only (never peek at val)
    mean = X[tr_rows].mean(0, keepdims=True)
    np.save(out_dir / "center_mean.npy", mean)

    tc = l2norm(X[tr_rows] - mean)
    vc = l2norm(X[va_rows] - mean)

    train_reports = train_split["Report"].astype(str).values
    train_patients = train_split["PatientID"].astype(str).values
    n_train_all = len(train_reports)

    # ---------- pick which training studies become reranker examples ----------
    rng = np.random.RandomState(args.seed)
    n_pick = min(args.n_train, n_train_all)
    picked = rng.choice(n_train_all, size=n_pick, replace=False)
    print(f"building examples from {n_pick} training studies x {args.top_k} candidates "
          f"= {n_pick * args.top_k} labelled pairs")

    # ---------- retrieve candidates for each picked study ----------
    K = args.top_k
    print("\nretrieving candidate pools (excluding same-patient studies)...")
    sims_tt = tc[picked] @ tc.T                      # [n_pick, n_train_all]

    # never let a study retrieve itself, or any study from the SAME PATIENT
    for r, gi in enumerate(picked):
        same_patient = (train_patients == train_patients[gi])
        sims_tt[r, same_patient] = -np.inf

    cand_idx = np.argpartition(-sims_tt, K, axis=1)[:, :K]
    rr = np.arange(n_pick)[:, None]
    order = np.argsort(-sims_tt[rr, cand_idx], axis=1)
    cand_idx = cand_idx[rr, order]
    cand_sim = sims_tt[rr, cand_idx]
    print(f"  candidate image-sim: mean={cand_sim.mean():.3f} "
          f"min={cand_sim.min():.3f} max={cand_sim.max():.3f}")

    # ---------- load the metric harness ----------
    spec = importlib.util.spec_from_file_location("hm", args.metric_script)
    hm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hm)
    hm._lazy_imports()
    scorer = hm.make_scorer()

    # ---------- LABELS: score each candidate against the study's TRUE report ----------
    print(f"\nscoring {n_pick * K} candidate-vs-gold pairs (this is the slow part)...")
    preds, refs = [], []
    for r, gi in enumerate(picked):
        gold = train_reports[gi]
        for k in range(K):
            preds.append(train_reports[cand_idx[r, k]])
            refs.append(gold)

    b = hm.bertscore_f1(scorer, preds, refs)
    m = hm.meteor(preds, refs)
    ro = hm.rouge_l(preds, refs)
    bl = hm.bleu4(preds, refs)
    y = 0.70 * b + 0.30 * (m + ro + bl) / 3.0          # the official metric = our label
    Y = y.reshape(n_pick, K).astype(np.float32)

    print(f"  label stats: mean={Y.mean():.4f} best-in-pool mean={Y.max(1).mean():.4f} "
          f"top1 mean={Y[:, 0].mean():.4f}")
    print(f"  -> a perfect reranker on THIS data would score {Y.max(1).mean():.4f}, "
          f"picking top-1 scores {Y[:, 0].mean():.4f}")

    # ---------- CONSENSUS feature: agreement of each candidate with its pool ----------
    print(f"\nscoring within-pool agreement ({n_pick} pools x {K}x{K-1} pairs)...")
    pa, pb = [], []
    for r in range(n_pick):
        cands = [train_reports[j] for j in cand_idx[r]]
        for a in range(K):
            for bb in range(K):
                if a != bb:
                    pa.append(cands[a]); pb.append(cands[bb])
    cb = hm.bertscore_f1(scorer, pa, pb)
    cm = hm.meteor(pa, pb)
    cr = hm.rouge_l(pa, pb)
    cbl = hm.bleu4(pa, pb)
    cfull = 0.70 * cb + 0.30 * (cm + cr + cbl) / 3.0
    CG = cfull.reshape(n_pick, K, K - 1)
    CONS = CG.mean(axis=2).astype(np.float32)          # [n_pick, K] consensus score
    print(f"  consensus feature: mean={CONS.mean():.4f}")

    # ---------- TEXT embeddings for every training report (for image-text alignment) ----------
    print(f"\nencoding all {n_train_all} training reports with {args.text_model} ...")
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(args.text_model, device="cuda")
    T = st.encode(list(train_reports), batch_size=128, convert_to_numpy=True,
                  show_progress_bar=True, normalize_embeddings=True).astype(np.float32)
    print(f"  text embeddings: {T.shape}")

    # also encode val reports (needed only for evaluation later, never for training)
    val_reports = val_split["Report"].astype(str).values
    TV = st.encode(list(val_reports), batch_size=128, convert_to_numpy=True,
                   show_progress_bar=False, normalize_embeddings=True).astype(np.float32)

    # ---------- save everything ----------
    np.savez_compressed(
        out_dir / "reranker_train_data.npz",
        picked=picked,                    # which training rows became examples
        cand_idx=cand_idx,                # [n_pick, K] candidate row ids into train_split
        cand_sim=cand_sim.astype(np.float32),   # image similarity feature
        consensus=CONS,                   # consensus agreement feature
        Y=Y,                              # THE LABEL: true metric score of each candidate
        img_train=tc.astype(np.float32),  # centered+normed image feats, train
        img_val=vc.astype(np.float32),    # centered+normed image feats, val
        txt_train=T,                      # text embeddings, train reports
        txt_val=TV,                       # text embeddings, val reports
    )
    print(f"\nsaved -> {out_dir / 'reranker_train_data.npz'}")

    # candidate lengths (cheap feature, computed in step 2 from these)
    lens = np.array([len(r.split()) for r in train_reports], dtype=np.float32)
    np.save(out_dir / "train_report_lengths.npy", lens)
    print(f"saved -> {out_dir / 'train_report_lengths.npy'}")

    print("\n=== headroom check on the reranker's own training data ===")
    print(f"  pick top-1 always      : {Y[:, 0].mean():.4f}")
    print(f"  pick best consensus    : {Y[np.arange(n_pick), CONS.argmax(1)].mean():.4f}")
    print(f"  pick oracle best       : {Y.max(1).mean():.4f}")
    print("\n=== Done. Paste this back, then run step 2 (training). ===")


if __name__ == "__main__":
    main()

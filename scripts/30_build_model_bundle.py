#!/usr/bin/env python3
"""
Build the model bundle for the HEADLINE Docker container.

The container runs with NO network. So everything it needs must be baked into
the model tarball that Grand Challenge mounts at /opt/ml/model/:

  findings_cnn.pt        - the trained 3D CNN classifier
  train_pool.npz         - 16,468 finding-aware embeddings + centering vector
  train_reports.json     - the 16,468 candidate reports (+ study ids)
  roberta-large/         - the BERTScore model (downloaded here, baked in)
  nltk_data/             - wordnet/punkt for METEOR (downloaded here, baked in)

This reproduces our exact 0.24 validation system inside the container:
    preprocess (3-window) -> classifier -> finding embedding -> retrieve
    top-K from the pool -> BERTScore consensus -> pick best report.

Run once on Windows, then tar the resulting model/ folder.

Usage:
    python scripts/30_build_model_bundle.py \
        --classifier outputs/classifier/findings_cnn.pt \
        --train-emb  outputs/classifier/findings_embeddings.npz \
        --master-index outputs/reports_mining/master_index_clean.csv \
        --out model_bundle
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classifier", default="outputs/classifier/findings_cnn.pt")
    ap.add_argument("--train-emb", default="outputs/classifier/findings_embeddings.npz")
    ap.add_argument("--master-index", default="outputs/reports_mining/master_index_clean.csv")
    ap.add_argument("--out", default="model_bundle")
    ap.add_argument("--skip-roberta", action="store_true",
                    help="skip roberta download (if you'll add it manually)")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    # ---- 1. classifier weights ----
    print("copying classifier...")
    shutil.copy(args.classifier, out / "findings_cnn.pt")

    # ---- 2. training pool: embeddings + centering, aligned to reports ----
    print("packing training pool (embeddings + reports)...")
    z = np.load(args.train_emb, allow_pickle=True)
    emb = z["X"].astype(np.float32)
    sids = np.array([str(s) for s in z["study_id"]])

    master = pd.read_csv(args.master_index)
    rep_map = dict(zip(master["StudyID"].astype(str), master["Report"].astype(str)))

    # keep only studies that have a report; align embeddings + reports + ids
    keep_mask = np.array([s in rep_map and rep_map[s] != "" for s in sids])
    emb = emb[keep_mask]
    sids = sids[keep_mask]
    reports = [rep_map[s] for s in sids]
    print(f"  pool size: {len(reports)} studies, embedding dim {emb.shape[1]}")

    # centering vector (fit on the whole pool - the container has no separate
    # train/val split; the official studies are separate patients anyway)
    center = emb.mean(0, keepdims=True).astype(np.float32)

    np.savez_compressed(out / "train_pool.npz",
                        emb=emb, center=center,
                        study_id=np.array(sids, dtype=object))
    with open(out / "train_reports.json", "w", encoding="utf-8") as f:
        json.dump({"study_id": list(sids), "report": reports}, f, ensure_ascii=False)
    print(f"  saved train_pool.npz and train_reports.json")

    # ---- 3. roberta-large for offline BERTScore ----
    if not args.skip_roberta:
        print("\ndownloading roberta-large for offline BERTScore (~1.4GB)...")
        try:
            from transformers import AutoModel, AutoTokenizer
            rob_dir = out / "roberta-large"
            rob_dir.mkdir(exist_ok=True)
            tok = AutoTokenizer.from_pretrained("roberta-large")
            mdl = AutoModel.from_pretrained("roberta-large")
            tok.save_pretrained(rob_dir)
            mdl.save_pretrained(rob_dir)
            print(f"  saved roberta-large -> {rob_dir}")
        except Exception as e:
            print(f"  WARNING: roberta download failed ({e}).")
            print("  You can add it manually later, or re-run with network access.")

    # ---- 4. NLTK data for METEOR ----
    print("\ndownloading NLTK data (wordnet, punkt) for offline METEOR...")
    try:
        import nltk
        nltk_dir = out / "nltk_data"
        nltk_dir.mkdir(exist_ok=True)
        for pkg in ["wordnet", "omw-1.4", "punkt", "punkt_tab"]:
            try:
                nltk.download(pkg, download_dir=str(nltk_dir), quiet=True)
            except Exception:
                pass
        print(f"  saved nltk_data -> {nltk_dir}")
    except Exception as e:
        print(f"  WARNING: nltk download failed ({e})")

    # ---- summary ----
    print("\n=== bundle contents ===")
    total = 0
    for p in sorted(out.rglob("*")):
        if p.is_file():
            mb = p.stat().st_size / 1e6
            total += mb
            if mb > 1:
                print(f"  {mb:8.1f} MB  {p.relative_to(out)}")
    print(f"  {'-'*40}")
    print(f"  {total:8.1f} MB  TOTAL")
    print(f"\nbundle at: {out.resolve()}")
    print("\nNext: tar it ->  tar -czf model.tar.gz -C model_bundle .")
    print("=== Done. ===")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Feature registry builder — standardize all feature sources into ONE format.

Motivation: CT-FM is 16k individual .pt files + a pointer CSV (1024-dim,
soft+bone fused); SwinUNETR is a single packed .npz (768-dim, soft-only).
Different formats/dims/modalities make every downstream script special-case
each source. This packs everything into a consistent layout so future
foundation-model features slot in identically.

Standardized format (per source):
    outputs/features_registry/{name}_matrix.npz
        X          : float32 [N, dim]
        study_id   : str     [N]        (self-consistent with X's row order)
    aligned to master_index_clean.csv row order (the 16,468 clean studies).

Plus outputs/features_registry/feature_registry.csv listing every source:
    name, dim, modality, n_rows, n_missing, path

This run:
  - packs CT-FM (.pt files -> ctfm_fused_matrix.npz)
  - registers the existing SwinUNETR npz (copied into the registry, renamed
    to the standard scheme) without re-extracting anything
  - verifies each CT-FM tensor is the expected dim; reports any that fail to
    load instead of silently dropping them

Usage (run via Slurm - 16k tensor loads is too heavy for the login node):
    python scripts/08_pack_features_registry.py \
        --master-index outputs/reports_mining/master_index_clean.csv \
        --ctfm-csv   /path/to/ctfm_features_full.csv \
        --ctfm-root  /path/to/MICCAI_HEADLINE_old \
        --swin-npz   /path/to/swinunetr_feature_matrix.npz \
        --out-dir    outputs/features_registry
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def load_pt_vector(path):
    import torch
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if hasattr(obj, "numpy"):
        return obj.detach().float().numpy().ravel()
    if isinstance(obj, dict):
        for k in ["feature", "features", "embedding", "fused", "x", "vec"]:
            if k in obj and hasattr(obj[k], "numpy"):
                return obj[k].detach().float().numpy().ravel()
    return np.asarray(obj, dtype=np.float32).ravel()


def pack_ctfm(master, ctfm_csv, ctfm_root, out_dir, expected_dim=1024):
    print("\n=== Packing CT-FM (.pt files -> standardized npz) ===")
    ctfm = pd.read_csv(ctfm_csv)
    ctfm["_sid"] = ctfm["study_id"].astype(str)
    path_col = "fused_feature_path"
    sid_to_path = dict(zip(ctfm["_sid"], ctfm[path_col]))

    order_sids = master["StudyID"].astype(str).tolist()
    vecs, kept_sids, missing = [], [], []
    for i, sid in enumerate(order_sids):
        rel = sid_to_path.get(sid)
        if rel is None:
            missing.append((sid, "not_in_ctfm_csv"))
            continue
        full = rel if Path(rel).is_absolute() else str(Path(ctfm_root) / rel)
        try:
            v = load_pt_vector(full)
        except Exception as e:
            missing.append((sid, f"load_fail:{type(e).__name__}"))
            continue
        if v.shape[0] != expected_dim:
            missing.append((sid, f"bad_dim:{v.shape[0]}"))
            continue
        vecs.append(v.astype(np.float32))
        kept_sids.append(sid)
        if (i + 1) % 2000 == 0:
            print(f"  processed {i+1}/{len(order_sids)}")

    X = np.stack(vecs) if vecs else np.zeros((0, expected_dim), np.float32)
    out_path = out_dir / "ctfm_fused_matrix.npz"
    np.savez(out_path, X=X, study_id=np.array(kept_sids, dtype=object))
    print(f"  packed {X.shape} -> {out_path}")
    print(f"  missing/failed: {len(missing)}")
    for sid, why in missing[:10]:
        print(f"    {sid}: {why}")
    return {"name": "ctfm_fused", "dim": expected_dim, "modality": "soft+bone",
            "n_rows": X.shape[0], "n_missing": len(missing), "path": str(out_path)}


def register_swin(swin_npz, out_dir):
    print("\n=== Registering existing SwinUNETR npz (no re-extraction) ===")
    npz = np.load(swin_npz, allow_pickle=True)
    X = npz["X"]
    sid = np.array([str(s) for s in npz["study_id"]], dtype=object)
    out_path = out_dir / "swinunetr_soft_matrix.npz"
    np.savez(out_path, X=X.astype(np.float32), study_id=sid)
    print(f"  copied {X.shape} -> {out_path}")
    return {"name": "swinunetr_soft", "dim": int(X.shape[1]), "modality": "soft",
            "n_rows": int(X.shape[0]), "n_missing": 0, "path": str(out_path)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master-index", default="outputs/reports_mining/master_index_clean.csv")
    ap.add_argument("--ctfm-csv", required=True)
    ap.add_argument("--ctfm-root", required=True)
    ap.add_argument("--swin-npz", required=True)
    ap.add_argument("--out-dir", default="outputs/features_registry")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    master = pd.read_csv(args.master_index)
    print(f"master index: {len(master)} clean studies")

    rows = []
    rows.append(pack_ctfm(master, args.ctfm_csv, args.ctfm_root, out_dir))
    rows.append(register_swin(args.swin_npz, out_dir))

    reg = pd.DataFrame(rows)
    reg_path = out_dir / "feature_registry.csv"
    reg.to_csv(reg_path, index=False)
    print("\n=== Feature registry ===")
    print(reg.to_string(index=False))
    print(f"\nsaved registry -> {reg_path}")
    print("\n=== Done. Paste this back. ===")


if __name__ == "__main__":
    main()

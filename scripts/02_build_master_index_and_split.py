#!/usr/bin/env python3
"""
Step 3 (corrected): master training index + pairing verification + patient-
overlap check + internal validation split.

FIX from previous run: batch1 uses PatientID/StudyID/Report; batch2 and batch3
use patient_id/pseudo_study_id/report. Columns are now normalized to a
canonical schema before concatenation. Previously every batch2/3 row looked
up str(NaN)="nan" against the file index, which never matches - that's why
they all showed "missing_dir" even though the images were almost certainly
there the whole time.

Also adds (so an unverified assumption doesn't bite twice):
  - sample (PatientID, StudyID) values printed per batch right after loading
  - sample file-index keys printed per batch right after walking
  - a batch x study_longitudinal_id crosstab (resolves the mixed numeric/word
    encoding seen last run)
  - a batch x pairing_status crosstab (catches a batch-specific issue
    immediately instead of it hiding in an aggregate total)

Usage:
    python scripts/02_build_master_index_and_split.py \
        --data-root /N/project/Sanket_Slate_Project/1_datasets/MICCAI_HEADLINE_Challenge/dataset \
        --batches batch1 batch2 batch3 \
        --val-dir validation
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

BONE_HINTS = ["kf", "1mm", "1 mm", "1_mm"]
SOFT_HINTS = ["wt", "4mm", "4 mm", "4_mm"]

COLUMN_ALIASES = {
    "PatientID": ["PatientID", "patient_id", "PatientId"],
    "StudyID": ["StudyID", "pseudo_study_id", "study_id", "StudyId"],
    "Report": ["Report", "report"],
    "study_longitudinal_id": ["study_longitudinal_id"],
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in df.columns and alias != canonical:
                rename_map[alias] = canonical
                break
    return df.rename(columns=rename_map)


def classify_recon(path: Path) -> str:
    name = (path.parent.name + " " + path.name).lower()
    is_bone = any(h in name for h in BONE_HINTS)
    is_soft = any(h in name for h in SOFT_HINTS)
    if is_bone and not is_soft:
        return "bone"
    if is_soft and not is_bone:
        return "soft"
    return "other"


def build_file_index(ct_data_dir: Path):
    index = {}
    n_files = 0
    for dirpath, dirnames, filenames in os.walk(ct_data_dir):
        for fn in filenames:
            if not fn.lower().endswith(".nii.gz"):
                continue
            n_files += 1
            full = Path(dirpath) / fn
            parts = full.relative_to(ct_data_dir).parts
            if len(parts) < 3:
                continue
            patient_id, study_id = parts[0], parts[1]
            key = (patient_id, study_id)
            kind = classify_recon(full)
            index.setdefault(key, {"bone": [], "soft": [], "other": []})
            index[key][kind].append(str(full))
    print(f"  indexed {n_files} .nii.gz files under {ct_data_dir}")
    return index


def load_batch_reports(data_root: Path, batch: str):
    batch_dir = data_root / batch
    csvs = list(batch_dir.glob("reports_train_*.csv"))
    if not csvs:
        print(f"  WARNING: no reports CSV found in {batch_dir}")
        return pd.DataFrame()
    if len(csvs) > 1:
        print(f"  WARNING: multiple report CSVs in {batch_dir}, using {csvs[0].name}: {csvs}")
    df = pd.read_csv(csvs[0])
    df = normalize_columns(df)
    df["batch"] = batch
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--batches", nargs="+", default=["batch1", "batch2", "batch3"])
    ap.add_argument("--val-dir", default="validation")
    ap.add_argument("--index-out-dir", default="outputs/reports_mining")
    ap.add_argument("--split-out-dir", default="outputs/splits")
    ap.add_argument("--internal-val-studies", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = Path(args.data_root)
    index_out = Path(args.index_out_dir); index_out.mkdir(parents=True, exist_ok=True)
    split_out = Path(args.split_out_dir); split_out.mkdir(parents=True, exist_ok=True)

    print("=== Loading + normalizing report CSVs per batch ===")
    frames = []
    for b in args.batches:
        df = load_batch_reports(root, b)
        print(f"  {b}: {len(df)} rows, columns={list(df.columns)}")
        if len(df):
            sample = list(zip(df["PatientID"].head(2).tolist(), df["StudyID"].head(2).tolist()))
            print(f"    sample (PatientID, StudyID): {sample}")
        frames.append(df)

    master = pd.concat(frames, ignore_index=True, sort=False)
    print(f"\ncombined: {len(master)} rows, {master['PatientID'].nunique()} unique patients")

    if "study_longitudinal_id" in master.columns:
        print("\nstudy_longitudinal_id x batch crosstab (resolving the mixed encoding from last run):")
        print(pd.crosstab(master["batch"], master["study_longitudinal_id"]))

    print("\n=== Indexing image files per batch (single directory walk each) ===")
    file_indexes = {}
    for b in args.batches:
        ct_dir = root / b / "CT_data"
        if ct_dir.exists():
            print(f"  walking {ct_dir} ...")
            file_indexes[b] = build_file_index(ct_dir)
            sample_keys = list(file_indexes[b].keys())[:2]
            print(f"    sample file-index keys: {sample_keys}")
        else:
            file_indexes[b] = {}
            print(f"  WARNING: {ct_dir} does not exist")

    bone_col, soft_col, status_col = [], [], []
    for _, row in master.iterrows():
        idx = file_indexes.get(row["batch"], {})
        entry = idx.get((str(row["PatientID"]), str(row["StudyID"])))
        if entry is None:
            bone_col.append(None); soft_col.append(None); status_col.append("missing_dir")
            continue
        bone, soft = entry["bone"], entry["soft"]
        bone_col.append(bone[0] if len(bone) == 1 else None)
        soft_col.append(soft[0] if len(soft) == 1 else None)
        if len(bone) == 1 and len(soft) == 1:
            status_col.append("ok")
        elif len(bone) != 1 and len(soft) != 1:
            status_col.append("both_bad")
        elif len(bone) != 1:
            status_col.append("bone_bad")
        else:
            status_col.append("soft_bad")

    master["bone_path"] = bone_col
    master["soft_path"] = soft_col
    master["pairing_status"] = status_col
    print("\npairing status counts (overall):")
    print(master["pairing_status"].value_counts())
    print("\npairing status by batch (catches a batch-specific issue immediately):")
    print(pd.crosstab(master["batch"], master["pairing_status"]))

    clean = master[master["pairing_status"] == "ok"].copy()
    print(f"\nclean, fully-paired studies: {len(clean)} / {len(master)}")

    print("\n=== Checking patient overlap with validation set ===")
    val_ct_dir = root / args.val_dir / "CT_data"
    val_patient_ids = sorted(p.name for p in val_ct_dir.iterdir() if p.is_dir()) if val_ct_dir.exists() else []
    print(f"validation top-level folders (assumed PatientIDs): {len(val_patient_ids)}")

    train_patients = set(clean["PatientID"].astype(str))
    val_patients = set(val_patient_ids)
    overlap = train_patients & val_patients
    pct = 100 * len(overlap) / max(1, len(val_patients))
    print(f"training patients also appearing in validation: {len(overlap)} ({pct:.1f}% of validation patients)")

    if overlap:
        overlap_df = clean[clean["PatientID"].astype(str).isin(overlap)]
        n_priors = overlap_df.groupby(overlap_df["PatientID"].astype(str))["StudyID"].nunique()
        print("prior-study-count per overlapping patient:")
        print(n_priors.describe())

    print(f"\n=== Building internal validation split (target ~{args.internal_val_studies} studies) ===")
    rng = np.random.RandomState(args.seed)
    patients = clean["PatientID"].astype(str).unique()
    rng.shuffle(patients)
    study_counts = clean.groupby(clean["PatientID"].astype(str))["StudyID"].nunique()

    cum, chosen = 0, []
    for p in patients:
        if cum >= args.internal_val_studies:
            break
        chosen.append(p)
        cum += study_counts.get(p, 0)

    val_mask = clean["PatientID"].astype(str).isin(chosen)
    internal_val = clean[val_mask].copy()
    internal_train = clean[~val_mask].copy()
    print(f"internal val:   {len(internal_val)} studies / {internal_val['PatientID'].nunique()} patients")
    print(f"internal train: {len(internal_train)} studies / {internal_train['PatientID'].nunique()} patients")
    print("\ninternal val batch composition (should span all batches, not just one):")
    print(internal_val["batch"].value_counts())

    internal_val.to_csv(split_out / "internal_val_split.csv", index=False)
    internal_train.to_csv(split_out / "internal_train_split.csv", index=False)
    clean.to_csv(index_out / "master_index_clean.csv", index=False)
    master.to_csv(index_out / "master_index_all.csv", index=False)

    print("\nsaved:")
    print(f"  {index_out / 'master_index_all.csv'}")
    print(f"  {index_out / 'master_index_clean.csv'}")
    print(f"  {split_out / 'internal_train_split.csv'}")
    print(f"  {split_out / 'internal_val_split.csv'}")
    print("\n=== Done. Paste this whole output back. ===")


if __name__ == "__main__":
    main()
    
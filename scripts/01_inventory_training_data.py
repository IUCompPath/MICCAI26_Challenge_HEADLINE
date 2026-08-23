#!/usr/bin/env python3
"""
HEADLINE26 fresh-start Step 2: training data inventory / reconnaissance.

Run ONCE on a login node (no GPU needed - this only stats/reads a handful of
files, no training, no heavy compute). Answers, from the REAL data:

  - Where do the reports live? What columns? How many rows?
  - Where do the images live? What extension? How are bone/soft paired?
  - What do the images actually look like (shape, spacing, direction, HU range)?
  - What do the reports actually look like (length, a few raw examples)?

Makes no modeling decisions - pure reconnaissance so every later step
(internal splits, template mining, preprocessing/windowing) is grounded in
the real data rather than assumptions carried over from a different pipeline.

Usage:
    python scripts/01_inventory_training_data.py --data-root /path/to/training/data

If you're not sure where the downloaded HEADLINE dataset lives, try:
    find /N/project/Sanket_Slate_Project -maxdepth 4 \\( -iname "*headline*" -o -iname "*report*" \\) 2>/dev/null
    du -h --max-depth=3 /N/project/Sanket_Slate_Project 2>/dev/null | sort -rh | head -20
"""
import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

TABLE_EXTS = {".csv", ".tsv", ".json", ".jsonl", ".xlsx", ".parquet"}
IMAGE_EXTS = {".mha", ".nii", ".nii.gz", ".dcm"}


def get_ext(name: str) -> str:
    low = name.lower()
    if low.endswith(".nii.gz"):
        return ".nii.gz"
    return Path(low).suffix


def human(n):
    n = float(n)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}PB"


def walk_and_classify(root: Path, max_depth_print=3):
    print(f"\n=== Directory structure under {root} (showing depth<={max_depth_print}) ===")
    table_files, image_files = [], []
    ext_counts = Counter()
    n_files_total = 0

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        rel = Path(dirpath).relative_to(root)
        depth = 0 if str(rel) == "." else len(rel.parts)
        if depth <= max_depth_print:
            indent = "  " * depth
            label = root.name if depth == 0 else rel.parts[-1]
            print(f"{indent}{label}/  [{len(dirnames)} subdirs, {len(filenames)} files]")

        for fn in filenames:
            n_files_total += 1
            ext = get_ext(fn)
            ext_counts[ext] += 1
            full = Path(dirpath) / fn
            if ext in TABLE_EXTS:
                table_files.append(full)
            elif ext in IMAGE_EXTS:
                if len(image_files) < 500:  # cap sample list only; ext_counts still has true totals
                    image_files.append(full)

    print(f"\ntotal files seen: {n_files_total}")
    print("extension counts:", dict(ext_counts.most_common(15)))
    return table_files, image_files


def guess_report_column(columns):
    hits = [c for c in columns if any(k in c.lower() for k in
            ["report", "text", "finding", "impression", "narrative"])]
    return hits[0] if hits else None


def guess_id_columns(columns):
    return [c for c in columns if any(k in c.lower() for k in
            ["study_id", "patient_id", "subject_id", "accession", "case_id", "id"])]


def inspect_table(p: Path, n_examples=3):
    print(f"\n--- Inspecting table: {p} ({human(p.stat().st_size)}) ---")
    try:
        ext = get_ext(p.name)
        if ext in (".csv", ".tsv"):
            df = pd.read_csv(p, sep="\t" if ext == ".tsv" else ",")
        elif ext == ".jsonl":
            df = pd.read_json(p, lines=True)
        elif ext == ".json":
            with open(p) as f:
                data = json.load(f)
            df = pd.DataFrame(data) if isinstance(data, list) else pd.json_normalize(data)
        else:
            print("  (skipping deep inspection for this extension in this pass)")
            return
    except Exception as e:
        print(f"  could not load: {e}")
        return

    print("shape:", df.shape)
    print("columns:", list(df.columns))
    id_cols = guess_id_columns(df.columns)
    if id_cols:
        print("likely ID column(s):", id_cols, "| unique counts:",
              {c: df[c].nunique() for c in id_cols})

    report_col = guess_report_column(df.columns)
    if report_col:
        print(f"\nguessed report column: '{report_col}'")
        texts = df[report_col].dropna().astype(str)
        lens = texts.str.split().str.len()
        print("token-length stats:", lens.describe().round(1).to_dict())
        print(f"\n{n_examples} example reports:")
        for i, txt in enumerate(texts.sample(min(n_examples, len(texts)), random_state=0)):
            print(f"\n[example {i}] {'-'*50}\n{txt[:1500]}")
    else:
        print("  no obvious report/text column found - inspect columns above manually")


def inspect_volume(p: Path):
    print(f"\n--- Inspecting volume: {p} ({human(p.stat().st_size)}) ---")
    try:
        import SimpleITK as sitk
    except ImportError:
        print("  SimpleITK not installed in this env - pip install SimpleITK")
        return
    try:
        img = sitk.ReadImage(str(p))
        arr = sitk.GetArrayFromImage(img)
        print("size (x,y,z):", img.GetSize())
        print("spacing (x,y,z):", img.GetSpacing())
        print("origin:", img.GetOrigin())
        print("direction:", img.GetDirection())
        print("array shape (z,y,x):", arr.shape, "| dtype:", arr.dtype)
        print("intensity min / max / mean:", float(arr.min()), float(arr.max()), float(arr.mean()))
    except Exception as e:
        print(f"  could not read volume: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--max-depth", type=int, default=3)
    ap.add_argument("--n-report-examples", type=int, default=3)
    ap.add_argument("--n-image-samples", type=int, default=2)
    ap.add_argument("--max-tables-to-inspect", type=int, default=5)
    args = ap.parse_args()

    root = Path(args.data_root).resolve()
    if not root.exists():
        print(f"ERROR: {root} does not exist. Point --data-root at the real location.")
        sys.exit(1)

    tables, images = walk_and_classify(root, max_depth_print=args.max_depth)

    print(f"\n=== Candidate report/metadata tables: {len(tables)} found ===")
    for t in tables[:20]:
        print(f"  {t.relative_to(root)}")
    for t in tables[:args.max_tables_to_inspect]:
        inspect_table(t, n_examples=args.n_report_examples)

    print(f"\n=== Sampled image files (showing up to 10) ===")
    for im in images[:10]:
        print(f"  {im.relative_to(root)}")
    for im in images[:args.n_image_samples]:
        inspect_volume(im)

    print("\n=== Done. Paste this whole output back. ===")


if __name__ == "__main__":
    main()

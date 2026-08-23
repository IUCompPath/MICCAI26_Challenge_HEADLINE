#!/usr/bin/env python3
"""
Step 4: report template / structure mining.

Uses outputs/reports_mining/master_index_clean.csv (built in Step 3). Still no
modeling - this extracts the house-style facts that composition work later
depends on:

  - cross-batch patient overlap (is study_longitudinal_id reliable within a
    batch only, or do some patients' studies span batches in a way that would
    make a single batch's label misleading?)
  - precise self-contained vs comparison-referencing split, using the
    now-understood unified encoding: single/first/"1" -> no prior yet;
    second/third/numeric>=2 -> a real prior exists
  - section header / formatting convention frequencies (bold vs plain,
    ALL-CAPS vs mixed case)
  - report length distribution, split by that prior_status
  - candidate normal-template examples (shortest reports with no prior expected)

Usage:
    python scripts/03_mine_report_templates.py \
        --index-csv outputs/reports_mining/master_index_clean.csv \
        --out-dir outputs/reports_mining
"""
import argparse
import re
from collections import Counter
from pathlib import Path

import pandas as pd

NO_PRIOR_VALUES = {"single", "first", "1"}  # unified across batch1 words / batch2-3 numbers


def classify_prior_status(v) -> str:
    s = str(v).strip().lower()
    return "no_prior_expected" if s in NO_PRIOR_VALUES else "prior_expected"


HEADER_PATTERNS = [
    r"\*\*Findings:?\*\*", r"(?<!\*)Findings:(?!\*)", r"FINDINGS:",
    r"\*\*Impression:?\*\*", r"(?<!\*)Impression:(?!\*)", r"IMPRESSION:",
    r"\*\*Assessment:?\*\*", r"(?<!\*)Assessment:(?!\*)", r"ASSESSMENT:",
    r"\*\*Conclusion:?\*\*", r"(?<!\*)Conclusion:(?!\*)", r"CONCLUSION:",
    r"\*\*Technique:?\*\*", r"(?<!\*)Technique:(?!\*)", r"TECHNIQUE:",
]


def header_counts(texts):
    counts = Counter()
    for t in texts:
        for pat in HEADER_PATTERNS:
            if re.search(pat, t):
                counts[pat] += 1
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-csv", default="outputs/reports_mining/master_index_clean.csv")
    ap.add_argument("--out-dir", default="outputs/reports_mining")
    ap.add_argument("--n-examples", type=int, default=5)
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.index_csv)
    print(f"loaded {len(df)} studies from {args.index_csv}")

    print("\n=== Cross-batch patient overlap (within combined training data) ===")
    per_patient_batches = df.groupby("PatientID")["batch"].apply(set)
    multi_batch = per_patient_batches[per_patient_batches.apply(len) > 1]
    print(f"patients whose studies span more than one batch: {len(multi_batch)} / {df['PatientID'].nunique()}")
    if len(multi_batch):
        print("example patient -> batches:", dict(list(multi_batch.head(3).items())))
        print("-> if this count is non-trivial, treat study_longitudinal_id as reliable only")
        print("   WITHIN a batch; use PatientID + all their studies (any batch) for true visit order.")
    else:
        print("-> zero overlap: each patient's studies live in exactly one batch, so")
        print("   study_longitudinal_id's per-batch computation is not a concern.")

    print("\n=== Self-contained vs comparison-referencing report split ===")
    df["prior_status"] = df["study_longitudinal_id"].apply(classify_prior_status)
    print(df["prior_status"].value_counts())
    print(df["prior_status"].value_counts(normalize=True).round(3))
    print("\nby batch:")
    print(pd.crosstab(df["batch"], df["prior_status"]))

    print("\n=== Section header formatting frequencies (out of", len(df), "reports) ===")
    counts = header_counts(df["Report"].astype(str))
    for pat, c in counts.most_common():
        print(f"  {pat:30s} {c:6d}  ({100*c/len(df):.1f}%)")

    print("\n=== Report token-length distribution by prior_status ===")
    df["_toklen"] = df["Report"].astype(str).str.split().str.len()
    print(df.groupby("prior_status")["_toklen"].describe().round(1))

    print(f"\n=== {args.n_examples} example no_prior_expected reports (shortest first, candidate normal-template seeds) ===")
    no_prior = df[df["prior_status"] == "no_prior_expected"].copy()
    shortest = no_prior.nsmallest(args.n_examples, "_toklen")
    for i, txt in enumerate(shortest["Report"]):
        print(f"\n[example {i}] {'-'*50}\n{txt}")

    df.drop(columns=["_toklen"]).to_csv(out_dir / "master_index_with_prior_status.csv", index=False)
    print(f"\nsaved: {out_dir / 'master_index_with_prior_status.csv'}")
    print("\n=== Done. Paste this whole output back. ===")


if __name__ == "__main__":
    main()

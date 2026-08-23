#!/usr/bin/env python3
"""
Step 5: extract normal-template candidates from the training corpus.

Uses a simple NegEx-style negation heuristic: a report "reads normal" if every
mention of a pathology term is immediately preceded (within a short window) by
a negation cue (no, without, absence of, no evidence/signs/indication of,
excludes, rules out). This is a heuristic, not a clinical NLP system - it will
misfire sometimes - so the script also prints a random sample of "reads_normal"
reports at the end for a quick manual sanity check.

Usage:
    python scripts/04_extract_normal_template.py \
        --index-csv outputs/reports_mining/master_index_with_prior_status.csv \
        --out-dir outputs/reports_mining
"""
import argparse
import re
from pathlib import Path

import pandas as pd

PATHOLOGY_TERMS = [
    "hemorrhage", "haemorrhage", "hematoma", "haematoma", "infarct", "ischemi", "ischaemi",
    "fracture", "mass lesion", "tumor", "tumour", "hydrocephalus", "edema", "oedema",
    "midline shift", "herniation", "hygroma", "contusion", "aneurysm", "thrombosis",
    "mass effect",
]

NEGATION_CUES = [
    "no evidence of", "no signs of", "no indication of", "no delineation of",
    "no acute", "without evidence of", "absence of", "excludes", "rules out",
    "no fresh", "no new", "no ",
]

NEGATION_WINDOW_CHARS = 60  # how far back from the term to look for a negation cue


def is_negated(text_lower: str, term_start: int) -> bool:
    window = text_lower[max(0, term_start - NEGATION_WINDOW_CHARS):term_start]
    return any(cue in window for cue in NEGATION_CUES)


def classify_normal(report: str):
    t = report.lower()
    hits = []
    for term in PATHOLOGY_TERMS:
        for m in re.finditer(re.escape(term), t):
            hits.append((term, m.start(), is_negated(t, m.start())))
    if not hits:
        return "no_pathology_terms_at_all"
    if all(neg for _, _, neg in hits):
        return "reads_normal"
    return "has_positive_finding"


def normalize_for_dedup(report: str) -> str:
    t = report.lower()
    t = re.sub(r"\*\*", "", t)
    t = re.sub(r"\[date\]", "", t)
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"[^\w\s]", "", t)
    return t.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-csv", default="outputs/reports_mining/master_index_with_prior_status.csv")
    ap.add_argument("--out-dir", default="outputs/reports_mining")
    ap.add_argument("--n-examples", type=int, default=8)
    ap.add_argument("--n-top-duplicates", type=int, default=10)
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.index_csv)
    print(f"loaded {len(df)} studies")

    df["normal_class"] = df["Report"].astype(str).apply(classify_normal)

    print("\n=== Normal-classification counts (heuristic NegEx-style) ===")
    print(df["normal_class"].value_counts())
    print(df["normal_class"].value_counts(normalize=True).round(3))

    print("\nby prior_status (sanity check - 'reads normal' should skew toward no_prior_expected):")
    print(pd.crosstab(df["prior_status"], df["normal_class"]))

    normal_df = df[df["normal_class"].isin(["reads_normal", "no_pathology_terms_at_all"])].copy()
    normal_df["_dedup_key"] = normal_df["Report"].astype(str).apply(normalize_for_dedup)

    print(f"\n=== Top {args.n_top_duplicates} most-repeated normal-report phrasings (near-exact, after normalization) ===")
    dup_counts = normal_df["_dedup_key"].value_counts()
    shown = 0
    for key, count in dup_counts.items():
        if count < 2 or shown >= args.n_top_duplicates:
            break
        example_full_text = normal_df.loc[normal_df["_dedup_key"] == key, "Report"].iloc[0]
        print(f"\n[{shown}] repeated {count}x {'-'*40}\n{example_full_text}")
        shown += 1
    if shown == 0:
        print("  (no near-exact duplicates found - normal phrasing may be more varied than expected)")

    print(f"\n=== {args.n_examples} example 'reads_normal' reports (random sample, for manual review) ===")
    sample = normal_df.sample(min(args.n_examples, len(normal_df)), random_state=0)
    for i, txt in enumerate(sample["Report"]):
        print(f"\n[sample {i}] {'-'*40}\n{txt}")

    df.to_csv(out_dir / "master_index_with_normal_class.csv", index=False)
    normal_df.drop(columns=["_dedup_key"]).to_csv(out_dir / "normal_candidates.csv", index=False)
    print(f"\nsaved:")
    print(f"  {out_dir / 'master_index_with_normal_class.csv'}")
    print(f"  {out_dir / 'normal_candidates.csv'}  ({len(normal_df)} candidate normal reports)")
    print("\n=== Done. Paste this whole output back. ===")


if __name__ == "__main__":
    main()

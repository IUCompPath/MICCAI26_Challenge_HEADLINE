#!/usr/bin/env python3
"""
D2: strip prior-study-comparison sentences and re-score.

Our retrieved reports frequently open with lines like
    "For comparison, a prior study from [DATE]."
    "Comparison with prior studies last dated [DATE]."
    "No prior studies available for comparison."
The query scan has no prior, so these sentences can NEVER match the reference -
they only add noise and drag down BLEU / ROUGE / BERTScore.

BUT: some reference reports themselves reference priors (~36% of reports are
comparison-referencing). Stripping our candidate's prior sentence hurts when the
reference also has one. So this is a genuine tradeoff - we MEASURE it, we do not
assume.

This is the FAST version: it post-processes the already-saved best output
(0.1935 fused consensus) and re-scores. No expensive grid recompute - only 400
chosen-vs-reference pairs get scored.

Tested strip levels:
  none        - baseline (should reproduce 0.1935)
  leading     - strip prior sentences only if they appear at the very start
  all_prior   - strip prior-referencing sentences anywhere
  aggressive  - also strip interval/change language ("unchanged", "in the interim")

Usage:
    python scripts/33_strip_prior_sentences.py \
        --pred outputs/BEST_0.1935_fused_consensus.csv \
        --ref  outputs/retrieval/internal_val_reference.csv
"""
import argparse
import importlib.util
import re
from pathlib import Path

import numpy as np
import pandas as pd


# sentences that clearly reference a PRIOR study / comparison
PRIOR_STRICT = re.compile(
    r"\b(for comparison|comparison with|compared (?:to|with)|"
    r"prior (?:study|studies|exam|examination|imaging|ct|scan)|"
    r"previous (?:study|studies|exam|examination|imaging|scan)|"
    r"serves as reference|no prior (?:study|studies|imaging|exam)|"
    r"no comparable (?:previous|prior)|no previous (?:study|studies|imaging|exam)|"
    r"earlier (?:study|examination))\b",
    re.IGNORECASE)

# additional interval/change language (more aggressive - may remove real findings)
PRIOR_AGGRESSIVE = re.compile(
    r"\b(in the interim|since the (?:prior|previous|last)|interval (?:change|"
    r"development)|unchanged|no (?:relevant |significant )?change|"
    r"regressed|progressed|decreased in size|increased in size|"
    r"stable (?:compared|since))\b",
    re.IGNORECASE)

HEADER_RE = re.compile(r"(\*\*[A-Za-z ]+:\*\*)")


def split_keep_headers(text):
    """Split a report into (header_or_none, sentence) pieces, preserving the
    **Findings:** / **Assessment:** markers so we can rebuild cleanly."""
    # normalize whitespace but keep sentence boundaries
    t = str(text).replace("\r", "\n")
    # protect headers by splitting on them first
    parts = re.split(r"(\*\*[A-Za-z /]+:\*\*)", t)
    out = []
    for part in parts:
        if not part.strip():
            continue
        if re.match(r"\*\*[A-Za-z /]+:\*\*", part):
            out.append(("header", part.strip()))
        else:
            # split body into sentences
            for s in re.split(r"(?<=[.;])\s+|\n+", part):
                s = s.strip(" -\u2022\t")
                if s:
                    out.append(("sent", s))
    return out


def strip_report(text, level):
    """level: none | leading | all_prior | aggressive"""
    if level == "none":
        return text
    pieces = split_keep_headers(text)
    kept = []
    body_count = 0
    for kind, s in pieces:
        if kind == "header":
            kept.append(s)
            continue
        body_count += 1
        is_prior = bool(PRIOR_STRICT.search(s))
        is_interval = bool(PRIOR_AGGRESSIVE.search(s))
        drop = False
        if level == "leading":
            # strip a prior sentence only if it is among the first 2 body lines
            drop = is_prior and body_count <= 2
        elif level == "all_prior":
            drop = is_prior
        elif level == "aggressive":
            drop = is_prior or is_interval
        if not drop:
            kept.append(s)
    out = []
    for k in kept:
        if k.startswith("**"):
            out.append("\n" + k + " ")
        else:
            out.append(k + " ")
    result = "".join(out).strip()
    return result if result else text   # never return empty


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="outputs/BEST_0.1935_fused_consensus.csv")
    ap.add_argument("--ref", default="outputs/retrieval/internal_val_reference.csv")
    ap.add_argument("--metric-script", default="scripts/headline_metric.py")
    ap.add_argument("--out-dir", default="outputs/retrieval")
    args = ap.parse_args()

    pred = pd.read_csv(args.pred)
    ref = pd.read_csv(args.ref)
    # normalize column names
    pcol = "report" if "report" in pred.columns else pred.columns[-1]
    rcol = "report" if "report" in ref.columns else ref.columns[-1]
    idcol_p = "study_id" if "study_id" in pred.columns else pred.columns[0]
    idcol_r = "study_id" if "study_id" in ref.columns else ref.columns[0]

    m = pred[[idcol_p, pcol]].merge(ref[[idcol_r, rcol]],
                                    left_on=idcol_p, right_on=idcol_r,
                                    suffixes=("_pred", "_ref"))
    preds = m[pcol + "_pred"] if pcol + "_pred" in m.columns else m[pcol]
    refs = m[rcol + "_ref"] if rcol + "_ref" in m.columns else m[rcol]
    preds = list(preds.astype(str)); refs = list(refs.astype(str))
    print(f"aligned {len(preds)} prediction/reference pairs")

    # how many REFERENCE reports mention a prior? (the ceiling context)
    ref_prior = sum(bool(PRIOR_STRICT.search(r)) for r in refs)
    pred_prior = sum(bool(PRIOR_STRICT.search(p)) for p in preds)
    print(f"reference reports mentioning a prior: {ref_prior}/{len(refs)} "
          f"({100*ref_prior/len(refs):.0f}%)")
    print(f"our chosen reports mentioning a prior: {pred_prior}/{len(preds)} "
          f"({100*pred_prior/len(preds):.0f}%)")
    print("  -> if OURS >> REFERENCE, stripping should help on net\n")

    spec = importlib.util.spec_from_file_location("hm", args.metric_script)
    hm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hm)
    hm._lazy_imports()
    scorer = hm.make_scorer()

    results = []
    for level in ["none", "leading", "all_prior", "aggressive"]:
        stripped = [strip_report(p, level) for p in preds]
        res = hm.evaluate(scorer, stripped, refs)
        res["level"] = level
        med = int(np.median([len(s.split()) for s in stripped]))
        res["med_len"] = med
        results.append(res)
        print(f"  {level:12s} Score={res['Score']:.4f}  BLEU4={res['BLEU-4']:.4f}  "
              f"ROUGE={res['ROUGE-L']:.4f}  med_len={med}")

    df = pd.DataFrame(results).set_index("level").sort_values("Score", ascending=False)
    cols = ["Score", "BERTScore", "METEOR", "ROUGE-L", "BLEU-4", "med_len", "n"]
    print("\n" + "=" * 78)
    print("STRIP PRIOR-COMPARISON SENTENCES  (baseline 'none' should = 0.1935)")
    print("=" * 78)
    print(df[cols].round(4).to_string())
    df[cols].to_csv(Path(args.out_dir) / "strip_prior_results.csv")
    b = df["Score"].max(); base = df.loc["none", "Score"]
    print(f"\nbaseline(none) = {base:.4f}   best = {b:.4f}")
    if b > base + 0.0003:
        print(f"*** stripping helps: +{b - base:.4f} with '{df['Score'].idxmax()}' ***")
    else:
        print("stripping does not help on net (reference reports also cite priors)")


if __name__ == "__main__":
    main()

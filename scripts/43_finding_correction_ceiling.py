#!/usr/bin/env python3
"""
UPPER-BOUND TEST: how much could perfect finding-correction gain?

Retrieval is exhausted (7 attacks, all stuck at ~0.1935 local / 0.2400 official).
The only path left is generation. But there are two very different generation
strategies, and this cheap test tells us which to invest days in:

  GAP 5 - retrieve, then LLM-EDIT the finding statements to match the scan
  GAP 4 - full fine-tuned vision-language generation from scratch

This measures GAP 5's CEILING by cheating: we use the TRUE findings (read from
the reference report) to correct our retrieved report's finding sentences. That
is the best any editor could ever do on finding accuracy.

  - If the score JUMPS  -> finding-correction has real headroom, build the editor
  - If it BARELY MOVES  -> retrieved reports are already finding-consistent;
                            skip editing, go straight to full generation

We also report how often retrieved vs reference findings actually DISAGREE -
if they rarely disagree, there is nothing for an editor to fix.

Correction is deliberately CONSERVATIVE and surgical: we only flip the polarity
of existing finding sentences (negated <-> asserted) using house-style phrasing
lifted from the training corpus. We never invent new sentence structures - that
is what killed the composition experiment (0.1333).

Usage:
    python scripts/43_finding_correction_ceiling.py \
        --pred outputs/BEST_0.1935_fused_consensus.csv \
        --ref  outputs/retrieval/internal_val_reference.csv
"""
import argparse
import importlib.util
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

FINDINGS = {
    "hemorrhage": r"h[ae]?emorrhag|bleed|h[ae]?ematoma|icb\b",
    "infarct": r"infarct|ischemi|ischaemi|demarcat",
    "midline_shift": r"midline shift|mid[- ]line shift|mass effect|herniat",
}

NEG_RE = re.compile(
    r"\b(no|without|absence|free of|not|denies|excludes?|rules? out|negative for)\b",
    re.IGNORECASE)

HEADER_RE = re.compile(r"\*\*[A-Za-z /]+:\*\*")


def split_sentences(text):
    t = str(text).replace("\r", "\n")
    parts = re.split(r"(\*\*[A-Za-z /]+:\*\*)", t)
    out = []
    for part in parts:
        if not part.strip():
            continue
        if HEADER_RE.fullmatch(part.strip()):
            out.append(("header", part.strip()))
        else:
            for s in re.split(r"(?<=[.;])\s+|\n+", part):
                s = s.strip(" -\u2022\t")
                if s:
                    out.append(("sent", s))
    return out


def finding_polarity(text):
    """-> dict finding -> 1 present / 0 absent / -1 unmentioned"""
    out = {f: -1 for f in FINDINGS}
    for kind, s in split_sentences(text):
        if kind != "sent":
            continue
        low = s.lower()
        neg = bool(NEG_RE.search(low))
        for f, pat in FINDINGS.items():
            if re.search(pat, low):
                if out[f] == 1:
                    continue
                out[f] = 0 if neg else 1
    return out


def build_phrase_bank(train_reports, max_per=400):
    """Collect real house-style sentences for each finding x polarity, so our
    corrections use the corpus's own phrasing instead of invented text."""
    bank = {(f, p): Counter() for f in FINDINGS for p in (0, 1)}
    for rep in train_reports:
        for kind, s in split_sentences(rep):
            if kind != "sent" or len(s.split()) > 18:
                continue
            low = s.lower()
            neg = bool(NEG_RE.search(low))
            for f, pat in FINDINGS.items():
                if re.search(pat, low):
                    bank[(f, 1 if not neg else 0)][s.strip()] += 1
    # keep the most common phrasings
    return {k: [s for s, _ in c.most_common(max_per)] for k, c in bank.items()}


def correct_report(text, target, bank):
    """Surgically align the report's finding statements with `target`.
    target: dict finding -> 1/0/-1 (from the reference = the cheat).
    Only touches sentences that mention a finding; everything else untouched."""
    pieces = split_sentences(text)
    have = finding_polarity(text)
    out = []
    handled = set()

    for kind, s in pieces:
        if kind == "header":
            out.append(("header", s))
            continue
        low = s.lower()
        neg = bool(NEG_RE.search(low))
        touched = None
        for f, pat in FINDINGS.items():
            if re.search(pat, low):
                touched = f
                break
        if touched is None:
            out.append(("sent", s))
            continue

        want = target.get(touched, -1)
        cur = 0 if neg else 1
        if want == -1:
            # reference never mentions it -> drop our sentence about it
            handled.add(touched)
            continue
        if want == cur:
            out.append(("sent", s))
            handled.add(touched)
            continue
        # polarity disagrees -> swap in a real house-style sentence
        cands = bank.get((touched, want), [])
        if cands:
            out.append(("sent", cands[0]))
        else:
            out.append(("sent", s))
        handled.add(touched)

    # findings the reference asserts that our report never mentioned -> add one
    for f, want in target.items():
        if f in handled or want == -1:
            continue
        cands = bank.get((f, want), [])
        if cands:
            out.append(("sent", cands[0]))

    parts = []
    for kind, s in out:
        parts.append(("\n" + s + " ") if kind == "header" else (s + " "))
    res = "".join(parts).strip()
    return res if res else text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="outputs/BEST_0.1935_fused_consensus.csv")
    ap.add_argument("--ref", default="outputs/retrieval/internal_val_reference.csv")
    ap.add_argument("--train-split", default="outputs/splits/internal_train_split.csv")
    ap.add_argument("--metric-script", default="scripts/headline_metric.py")
    ap.add_argument("--out-dir", default="outputs/retrieval")
    args = ap.parse_args()

    pred = pd.read_csv(args.pred); ref = pd.read_csv(args.ref)
    pcol = "report" if "report" in pred.columns else pred.columns[-1]
    rcol = "report" if "report" in ref.columns else ref.columns[-1]
    m = pred[[pred.columns[0], pcol]].merge(
        ref[[ref.columns[0], rcol]], left_on=pred.columns[0], right_on=ref.columns[0],
        suffixes=("_p", "_r"))
    preds = list(m[pcol + "_p"].astype(str)) if pcol + "_p" in m else list(m[pcol].astype(str))
    refs = list(m[rcol + "_r"].astype(str)) if rcol + "_r" in m else list(m[rcol].astype(str))
    print(f"aligned {len(preds)} pairs")

    train_reports = pd.read_csv(args.train_split)["Report"].astype(str).values
    print("building house-style phrase bank from the training corpus...")
    bank = build_phrase_bank(train_reports)
    for (f, p), lst in bank.items():
        tag = "PRESENT" if p == 1 else "ABSENT"
        print(f"  {f:14s} {tag:8s}: {len(lst)} phrasings, e.g. \"{lst[0][:70]}\"" if lst
              else f"  {f:14s} {tag:8s}: none found")

    # ---- how often do retrieved and reference findings disagree? ----
    print("\n=== finding agreement between our report and the reference ===")
    dis = {f: 0 for f in FINDINGS}
    both_known = {f: 0 for f in FINDINGS}
    for p, r in zip(preds, refs):
        pp, rr = finding_polarity(p), finding_polarity(r)
        for f in FINDINGS:
            if pp[f] >= 0 and rr[f] >= 0:
                both_known[f] += 1
                if pp[f] != rr[f]:
                    dis[f] += 1
    for f in FINDINGS:
        n = both_known[f]
        print(f"  {f:14s} disagree {dis[f]:4d}/{n:4d} "
              f"({100*dis[f]/max(1,n):.0f}%) of cases where both state it")
    print("  -> the more disagreement, the more an editor could fix")

    # ---- score: baseline vs finding-corrected (cheating with the reference) ----
    spec = importlib.util.spec_from_file_location("hm", args.metric_script)
    hm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hm)
    hm._lazy_imports()
    scorer = hm.make_scorer()

    print("\n=== scoring ===")
    base = hm.evaluate(scorer, preds, refs)
    print(f"  baseline (retrieved as-is)   Score={base['Score']:.4f}")

    corrected = [correct_report(p, finding_polarity(r), bank) for p, r in zip(preds, refs)]
    corr = hm.evaluate(scorer, corrected, refs)
    print(f"  ORACLE finding-corrected     Score={corr['Score']:.4f}")

    rows = pd.DataFrame([dict(base, system="baseline"), dict(corr, system="oracle_corrected")])
    rows = rows.set_index("system")
    cols = ["Score", "BERTScore", "METEOR", "ROUGE-L", "BLEU-4", "n"]
    print("\n" + "=" * 74)
    print("FINDING-CORRECTION CEILING  (what a PERFECT editor could achieve)")
    print("=" * 74)
    print(rows[cols].round(4).to_string())
    rows[cols].to_csv(Path(args.out_dir) / "finding_correction_ceiling.csv")

    gain = corr["Score"] - base["Score"]
    print(f"\nceiling gain from perfect finding-correction: {gain:+.4f}")
    if gain > 0.015:
        print("=> WORTH BUILDING an editor (GAP 5). Real headroom in finding accuracy.")
    elif gain > 0.005:
        print("=> modest headroom. An editor might give a small gain.")
    else:
        print("=> NOT worth editing. Reports are already finding-consistent enough;")
        print("   invest in full generation (GAP 4) instead.")

    print("\n--- example correction ---")
    for i in range(len(preds)):
        if corrected[i] != preds[i]:
            print(f"BEFORE: {preds[i][:260]}")
            print(f"AFTER : {corrected[i][:260]}")
            print(f"TRUTH : {refs[i][:260]}")
            break


if __name__ == "__main__":
    main()

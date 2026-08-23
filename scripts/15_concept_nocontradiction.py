#!/usr/bin/env python3
"""
Concept consensus, contradiction-free.

The previous run built reports that contradicted themselves:

    "No evidence of hemorrhage. Small galeal hematoma left frontal supra-orbital."

because BOTH polarities passed the vote threshold:

    37/50  NEG hemorrhage     <- 37 reports say no bleeding
    31/50  POS hemorrhage     <- 31 reports say there IS bleeding

Both got included. Same for infarct (24 NEG, 14 POS). This is very likely what
destroyed BERTScore (0.1293 vs 0.1702 for plain copying), and BERTScore is 70%
of the metric.

TWO FIXES TESTED HERE:

1. WINNER-TAKES-ALL: for each concept, keep only the polarity with more votes.
   One statement per concept. No contradictions.

2. MARGIN RULE: only state a finding when one side CLEARLY wins. If it is
   37 vs 31, the neighbours basically disagree - we have no real evidence
   either way, so it may be safer to say nothing than to guess. We test
   several margin thresholds.

Honest note on the ceiling: the 50 neighbours are 50 DIFFERENT patients. Their
majority vote tells us what is common in this region of image space, not what is
true of OUR patient. Properly fixing that needs an image classifier trained to
detect findings in THIS scan. These fixes remove the self-contradiction, but
they cannot remove that deeper limitation.

Usage:
    python scripts/15_concept_nocontradiction.py --top-k 50
"""
import torch

import argparse
import importlib.util
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

print(f"[startup] cuda available: {torch.cuda.is_available()}")

HEADER_RE = re.compile(
    r"\*\*(Findings|Assessment|Impression|Conclusion|Technique|Recommendation)s?:?\*\*|"
    r"\b(Findings|Assessment|Impression|Conclusion|Technique|Recommendation)s?:",
    re.IGNORECASE)

CONCEPTS = [
    ("hemorrhage",        r"h[ae]?emorrhag|bleed|h[ae]?ematoma|blood[- ]?typical|bleeding[- ]?typ|hyperdens|icb\b"),
    ("infarct",           r"infarct|ischemi|ischaemi|stroke|demarcat|aspects"),
    ("midline_shift",     r"midline shift|mid[- ]line shift|herniat|mass effect|falxine|uncal"),
    ("fracture",          r"fractur|osteodestruct|bony traum|bone traum"),
    ("mass_lesion",       r"mass lesion|tumor|tumour|neoplas|metasta|space[- ]occupying|osteoma"),
    ("hydrocephalus",     r"hydrocephal|csf circulat|cerebrospinal fluid circulat|shunt|diapedesis"),
    ("edema",             r"[oe]edema|swelling"),
    ("ventricles",        r"ventric"),
    ("csf_spaces",        r"csf space|cerebrospinal fluid space|inner and outer|internal and external|"
                          r"outer and inner|subarachnoid space"),
    ("interhem_fissure",  r"interhemispheric (?:fissure|cleft)"),
    ("gray_white_diff",   r"gr[ae]y[\s\u2011\u2010-]*white|cortico[\s\u2011\u2010-]*medullary|corticomedullary|"
                          r"rim differentiation"),
    ("microangiopathy",   r"microangiopath|leukoencephalopath|white[\s\u2011-]*matter|fazekas|periventricular"),
    ("atrophy",           r"atroph|volume reduction|brain[\s\u2011-]*volume"),
    ("calcification",     r"calcif|calcium"),
    ("atherosclerosis",   r"atheroscleros|vasculos|arterioscleros|carotid|vertebral arter"),
    ("sinuses_mastoid",   r"paranasal|mastoid|sinus|pneumatiz|ventilat|nnh\b"),
    ("orbits",            r"orbit"),
    ("prior_comparison",  r"(?:prior|previous|comparison|comparable|correlation)\b|for comparison"),
    ("postop",            r"post[\s\u2011-]*operativ|resection|craniectom|craniotom|drain|electrode|"
                          r"evd\b|clip|suture|osteosynth|trephin"),
    ("basal_cisterns",    r"basal cistern|cistern"),
    ("bony_status",       r"bony|osseous|calvari|skull"),
]

NEG_RE = re.compile(
    r"\b(no|without|absence|free of|not|denies|excludes?|rules? out|unremarkable|"
    r"negative for)\b", re.IGNORECASE)

ORDER = ["prior_comparison", "interhem_fissure", "csf_spaces", "ventricles",
         "gray_white_diff", "infarct", "hemorrhage", "midline_shift", "edema",
         "mass_lesion", "hydrocephalus", "microangiopathy", "atrophy",
         "calcification", "atherosclerosis", "basal_cisterns", "postop",
         "sinuses_mastoid", "orbits", "bony_status", "fracture"]

# concepts that belong in the Assessment section when negated
KEY_NEG = ("hemorrhage", "infarct", "fracture", "midline_shift", "mass_lesion")


def strip_headers(t):
    return HEADER_RE.sub(" ", str(t))


def split_sentences(text):
    t = strip_headers(text)
    t = re.sub(r"\s+", " ", t).strip()
    parts = re.split(r"(?<=[.;])\s+|\n+|(?:^|\s)[-\u2022]\s*", t)
    return [p.strip(" -\u2022\t") for p in parts if len(p.split()) >= 3]


def sentence_concept(sent):
    low = sent.lower()
    for name, pat in CONCEPTS:
        if re.search(pat, low):
            return name, bool(NEG_RE.search(low))
    return None


def clean(s):
    s = re.sub(r"\s+", " ", s.strip())
    if not s.endswith((".", ";")):
        s += "."
    return s


def tally(pool_reports):
    """votes[concept][True/False] = how many reports state it that way."""
    votes = defaultdict(lambda: {True: 0, False: 0})
    phrasings = defaultdict(list)
    for rep in pool_reports:
        seen = set()
        for sent in split_sentences(rep):
            hit = sentence_concept(sent)
            if hit is None:
                continue
            concept, neg = hit
            phrasings[(concept, neg)].append(sent)
            if hit not in seen:
                votes[concept][neg] += 1
                seen.add(hit)
    return votes, phrasings


def build_report(pool_reports, min_support_frac, max_concepts, margin_frac):
    n = len(pool_reports)
    votes, phrasings = tally(pool_reports)
    min_docs = max(2, int(round(min_support_frac * n)))
    min_margin = margin_frac * n

    picked = []
    for concept, vv in votes.items():
        n_neg, n_pos = vv[True], vv[False]
        total = n_neg + n_pos
        if total < min_docs:
            continue
        # FIX 1: winner takes all - one polarity per concept, never both
        neg_wins = n_neg >= n_pos
        winner_votes = max(n_neg, n_pos)
        loser_votes = min(n_neg, n_pos)
        # FIX 2: margin rule - if the two sides are close, the neighbours
        # disagree, so we have no real evidence. Stay silent.
        if (winner_votes - loser_votes) < min_margin:
            continue
        picked.append((concept, neg_wins, winner_votes))

    picked.sort(key=lambda x: -x[2])
    picked = picked[:max_concepts]
    pos_of = {c: i for i, c in enumerate(ORDER)}
    picked.sort(key=lambda x: pos_of.get(x[0], 999))

    findings, assessment = [], []
    for concept, neg, _v in picked:
        cands = phrasings[(concept, neg)]
        if not cands:
            continue
        best = Counter(cands).most_common(1)[0][0]
        findings.append(clean(best))
        if neg and concept in KEY_NEG:
            assessment.append(clean(best))

    out = "**Findings:**\n" + " ".join(findings)
    if assessment:
        out += "\n\n**Assessment:**\n" + " ".join(assessment[:3])
    return out


def l2norm(x):
    nn = np.linalg.norm(x, axis=1, keepdims=True)
    nn[nn == 0] = 1
    return x / nn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default="outputs/features_registry/feature_registry.csv")
    ap.add_argument("--registry-root", default=".")
    ap.add_argument("--source", default="ctfm_fused")
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--train-split", default="outputs/splits/internal_train_split.csv")
    ap.add_argument("--val-split", default="outputs/splits/internal_val_split.csv")
    ap.add_argument("--out-dir", default="outputs/composed")
    ap.add_argument("--metric-script", default="scripts/headline_metric.py")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    registry = pd.read_csv(args.registry)
    rel = registry[registry["name"] == args.source].iloc[0]["path"]
    fp = rel if Path(rel).is_absolute() else str(Path(args.registry_root) / rel)
    npz = np.load(fp, allow_pickle=True)
    X = npz["X"].astype(np.float32)
    sid_to_row = {str(s): i for i, s in enumerate(npz["study_id"])}

    train_split = pd.read_csv(args.train_split).reset_index(drop=True)
    val_split = pd.read_csv(args.val_split).reset_index(drop=True)
    tr_rows = [sid_to_row[s] for s in train_split["StudyID"].astype(str)]
    va_rows = [sid_to_row[s] for s in val_split["StudyID"].astype(str)]

    tf, vf = X[tr_rows], X[va_rows]
    mean = tf.mean(0, keepdims=True)
    tc, vc = l2norm(tf - mean), l2norm(vf - mean)
    sims = vc @ tc.T

    K = args.top_k
    topk = np.argpartition(-sims, K, axis=1)[:, :K]
    rr = np.arange(len(vc))[:, None]
    topk = topk[rr, np.argsort(-sims[rr, topk], axis=1)]

    train_reports = train_split["Report"].astype(str).values
    val_reports = list(val_split["Report"].astype(str).values)
    n_val = len(val_reports)
    pools = [[train_reports[j] for j in topk[i]] for i in range(n_val)]

    print("\n=== pool #0: how each concept resolves now ===")
    votes, _ = tally(pools[0])
    for c, vv in sorted(votes.items(), key=lambda kv: -(kv[1][True] + kv[1][False]))[:10]:
        n_neg, n_pos = vv[True], vv[False]
        win = "NEG" if n_neg >= n_pos else "POS"
        print(f"  {c:18s} neg={n_neg:3d} pos={n_pos:3d}  -> keep {win} only "
              f"(margin {abs(n_neg-n_pos)})")

    spec = importlib.util.spec_from_file_location("hm", args.metric_script)
    hm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hm)
    hm._lazy_imports()
    scorer = hm.make_scorer()

    pd.DataFrame({"study_id": val_split["StudyID"].astype(str).values,
                  "report": val_reports}).to_csv(out_dir / "internal_val_reference.csv", index=False)

    # (name, min_support, max_concepts, margin)
    configs = [
        ("winner_m00", 0.20, 10, 0.00),   # winner-takes-all, no margin rule
        ("winner_m05", 0.20, 10, 0.05),
        ("winner_m10", 0.20, 10, 0.10),
        ("winner_m20", 0.20, 10, 0.20),
        ("winner_m10_c12", 0.20, 12, 0.10),
        ("winner_m10_c8", 0.20, 8, 0.10),
    ]

    print("\n=== Building and scoring ===")
    results = []
    for name, frac, maxc, margin in configs:
        built = [build_report(pools[i], frac, maxc, margin) for i in range(n_val)]
        avg_len = float(np.mean([len(b.split()) for b in built]))
        res = hm.evaluate(scorer, built, val_reports)
        res["system"] = name
        res["avg_words"] = round(avg_len, 1)
        results.append(res)
        pd.DataFrame({"study_id": val_split["StudyID"].astype(str).values,
                      "report": built}).to_csv(out_dir / f"nocontra_{name}.csv", index=False)
        print(f"  {name:16s} Score={res['Score']:.4f}  avg_words={avg_len:.0f}")

    print("\n--- example built report (winner_m10) ---")
    print(build_report(pools[0], 0.20, 10, 0.10))

    df = pd.DataFrame(results).set_index("system").sort_values("Score", ascending=False)
    cols = ["Score", "BERTScore", "METEOR", "ROUGE-L", "BLEU-4", "avg_words", "n"]
    print("\n" + "=" * 80)
    print("NO-CONTRADICTION CONCEPT CONSENSUS")
    print("  benchmark: consensus COPY K=50 = 0.1631   (previous compose = 0.1348)")
    print("=" * 80)
    print(df[cols].round(4).to_string())
    df[cols].to_csv(out_dir / "nocontradiction_results.csv")
    print(f"\nsaved -> {out_dir / 'nocontradiction_results.csv'}")

    best = df["Score"].max()
    print(f"\nbest compose = {best:.4f}   vs   consensus copy = 0.1631")
    print("beats copying -> keep composing" if best > 0.1631
          else "still loses -> go back to improving consensus copying")


if __name__ == "__main__":
    main()

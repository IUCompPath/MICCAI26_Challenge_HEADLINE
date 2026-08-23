#!/usr/bin/env python3
"""
Concept-level consensus - fix the vote splitting.

The debug run showed exactly why sentence consensus produced empty reports:
    594 sentences  ->  561 distinct keys  ->  best agreement only 3/50

Word-based keys split the votes across different phrasings of the SAME fact:
    "Middle interhemispheric fissure."       -> POS_fissure interhemispheric middle   (3)
    "Moderate interhemispheric fissure."     -> POS_fissure interhemispheric moderate (2)
    "Midline interhemispheric fissure."      -> POS_fissure interhemispheric midline  (2)
    "Medium-sized interhemispheric fissure." -> POS_fissure interhemispheric medium   (2)
Four keys, 9 votes total, but each looks rare. So nothing passed the threshold.

FIX: group by MEDICAL CONCEPT, not by words. Each sentence is mapped to a
concept from a fixed vocabulary (hemorrhage, infarct, fracture, midline shift,
CSF spaces, mastoid/sinuses, ...) plus whether it is negated. All four fissure
sentences above collapse to one concept, so their votes add up.

Then for each concept that enough reports agree on, we emit the MOST COMMON
PHRASING of that concept across the pool - which is exactly the "use the words
most doctors use" idea, and it should help the word-overlap metrics.

Usage:
    python scripts/14_concept_consensus.py --top-k 50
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

# Medical concepts. Order matters: first match wins, so put specific before generic.
# Each concept = (name, regex of trigger words).
CONCEPTS = [
    # NOTE: h[ae]?emorrhag - the [ae] must be OPTIONAL. Writing h[ae]emorrhag
    # requires TWO letters after the h, so it matches "haemorrhage" but NOT the
    # American "hemorrhage" - which silently made the single most important
    # concept in the whole report invisible. Same trap applies to h[ae]?ematoma.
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
    ("microangiopathy",   r"microangiopath|leukoencephalopath|white[\s\u2011-]*matter|fazekas|"
                          r"periventricular"),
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


def strip_headers(text):
    return HEADER_RE.sub(" ", str(text))


def split_sentences(text):
    t = strip_headers(text)
    t = re.sub(r"\s+", " ", t).strip()
    parts = re.split(r"(?<=[.;])\s+|\n+|(?:^|\s)[-\u2022]\s*", t)
    return [p.strip(" -\u2022\t") for p in parts if len(p.split()) >= 3]


def sentence_concept(sent):
    """Map a sentence to (concept, negated) or None."""
    low = sent.lower()
    for name, pat in CONCEPTS:
        if re.search(pat, low):
            return name, bool(NEG_RE.search(low))
    return None


def clean_for_output(s):
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    if not s.endswith((".", ";")):
        s += "."
    return s


def build_report(pool_reports, min_support_frac, max_concepts, order_hint):
    n = len(pool_reports)
    doc_count = Counter()
    phrasings = defaultdict(list)

    for rep in pool_reports:
        seen = set()
        for sent in split_sentences(rep):
            hit = sentence_concept(sent)
            if hit is None:
                continue
            key = (hit[0], hit[1])
            phrasings[key].append(sent)
            if key not in seen:
                doc_count[key] += 1
                seen.add(key)

    min_docs = max(2, int(round(min_support_frac * n)))
    kept = [(k, c) for k, c in doc_count.items() if c >= min_docs]
    kept.sort(key=lambda kv: -kv[1])
    kept = kept[:max_concepts]

    # order concepts the way the house style does it
    pos_of = {name: i for i, name in enumerate(order_hint)}
    kept.sort(key=lambda kv: pos_of.get(kv[0][0], 999))

    findings, assessment = [], []
    for (concept, neg), _c in kept:
        best = Counter(phrasings[(concept, neg)]).most_common(1)[0][0]
        findings.append(clean_for_output(best))
        if concept in ("hemorrhage", "infarct", "fracture", "midline_shift") and neg:
            assessment.append(clean_for_output(best))

    out = "**Findings:**\n" + " ".join(findings)
    if assessment:
        out += "\n\n**Assessment:**\n" + " ".join(assessment[:3])
    return out


ORDER = ["prior_comparison", "interhem_fissure", "csf_spaces", "ventricles",
         "gray_white_diff", "infarct", "hemorrhage", "midline_shift", "edema",
         "mass_lesion", "hydrocephalus", "microangiopathy", "atrophy",
         "calcification", "atherosclerosis", "basal_cisterns", "postop",
         "sinuses_mastoid", "orbits", "bony_status", "fracture"]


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

    # ---- diagnostics: confirm the grouping actually works now ----
    print("\n=== Vote counts for pool #0 (was: 561 keys, best 3/50) ===")
    doc_count = Counter()
    for rep in pools[0]:
        seen = set()
        for sent in split_sentences(rep):
            hit = sentence_concept(sent)
            if hit and hit not in seen:
                doc_count[hit] += 1
                seen.add(hit)
    print(f"  distinct concepts now: {len(doc_count)}   (want ~20, not 561)")
    for (c, neg), cnt in doc_count.most_common(12):
        tag = "NEG" if neg else "POS"
        print(f"    {cnt:3d}/{K}  {tag}  {c}")

    spec = importlib.util.spec_from_file_location("hm", args.metric_script)
    hm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hm)
    hm._lazy_imports()
    scorer = hm.make_scorer()

    ref_path = out_dir / "internal_val_reference.csv"
    pd.DataFrame({"study_id": val_split["StudyID"].astype(str).values,
                  "report": val_reports}).to_csv(ref_path, index=False)

    configs = [
        ("s15_c12", 0.15, 12),
        ("s20_c10", 0.20, 10),
        ("s25_c10", 0.25, 10),
        ("s30_c8", 0.30, 8),
        ("s20_c14", 0.20, 14),
    ]

    print("\n=== Building and scoring ===")
    results = []
    for name, frac, maxc in configs:
        built = [build_report(pools[i], frac, maxc, ORDER) for i in range(n_val)]
        avg_len = float(np.mean([len(b.split()) for b in built]))
        res = hm.evaluate(scorer, built, val_reports)
        res["system"] = f"concept_{name}"
        res["avg_words"] = round(avg_len, 1)
        results.append(res)
        pd.DataFrame({"study_id": val_split["StudyID"].astype(str).values,
                      "report": built}).to_csv(out_dir / f"concept_{name}.csv", index=False)
        print(f"  concept_{name:10s} Score={res['Score']:.4f}  avg_words={avg_len:.0f}")

    print("\n--- example BUILT report (s20_c10) ---")
    print(build_report(pools[0], 0.20, 10, ORDER))
    print("\n--- the TRUE report for that patient ---")
    print(val_reports[0][:800])

    df = pd.DataFrame(results).set_index("system").sort_values("Score", ascending=False)
    cols = ["Score", "BERTScore", "METEOR", "ROUGE-L", "BLEU-4", "avg_words", "n"]
    print("\n" + "=" * 80)
    print("CONCEPT CONSENSUS   (best copy-a-report method = 0.1631)")
    print("=" * 80)
    print(df[cols].round(4).to_string())
    df[cols].to_csv(out_dir / "concept_consensus_results.csv")
    print(f"\nsaved -> {out_dir / 'concept_consensus_results.csv'}")


if __name__ == "__main__":
    main()

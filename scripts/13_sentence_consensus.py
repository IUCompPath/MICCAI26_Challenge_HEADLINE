#!/usr/bin/env python3
"""
Sentence-level consensus - build a report instead of copying one.

Where we are:
    top1 (copy nearest report)       0.1108
    consensus K=50 (copy best report) 0.1631   <- current best
    oracle (cheating limit)           0.2187

Whole-report consensus has nearly run out. Every candidate is still ANOTHER
patient's report, so it always contains findings that do not belong to our
patient. That is the ceiling of copying.

New idea (sentence level):
  - take the 50 retrieved reports
  - split them all into sentences
  - group sentences that mean the same thing
  - keep only the sentences that MANY reports agree on
  - drop rare sentences (they likely belong to a different patient)
  - assemble the kept sentences into a new report, in house-style order

Why this can beat copying:
  If 30 of 50 reports say "No intracranial hemorrhage", that is very likely
  true for our patient too. If 2 reports mention a specific tumour, that is
  probably that other patient's finding, not ours. Sentence voting keeps the
  agreed facts and drops the personal ones.

We test several agreement thresholds, because too strict = empty report,
too loose = we copy other patients' findings again.

Usage:
    python scripts/13_sentence_consensus.py --top-k 50
"""
import torch

import argparse
import importlib.util
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

print(f"[startup] cuda available: {torch.cuda.is_available()}")

HEADER_RE = re.compile(r"\*\*(Findings|Assessment|Impression|Conclusion|Technique)s?:?\*\*|"
                       r"\b(Findings|Assessment|Impression|Conclusion|Technique)s?:",
                       re.IGNORECASE)


def strip_headers(text):
    return HEADER_RE.sub(" ", str(text))


def split_sentences(text):
    t = strip_headers(text)
    t = re.sub(r"\s+", " ", t).strip()
    parts = re.split(r"(?<=[.;])\s+|\n+|(?:^|\s)[-\u2022]\s*", t)
    out = []
    for p in parts:
        p = p.strip(" -•\t")
        if len(p.split()) >= 3:
            out.append(p)
    return out


def normalize_sentence(s):
    s = s.lower()
    s = re.sub(r"\[date\]", "", s)
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def content_key(s):
    """Coarse meaning key: negation flag + the medical content words.

    IMPORTANT: this must group DIFFERENT PHRASINGS OF THE SAME FACT together,
    otherwise their votes get split and a fact that every report states can
    still fail to reach the threshold. E.g. all of these must share one key:
        "No intracranial hemorrhage."
        "No evidence of intracranial hemorrhage."
        "No hemorrhage intracranially."
        "No intracranial hemorrhage identified."
    So we strip filler/hedge words ("evidence", "identified", "noted", ...)
    and keep only the medical content words.
    """
    filler = {
        "the", "a", "an", "is", "are", "of", "in", "on", "with", "and", "or",
        "to", "for", "as", "at", "by", "was", "were", "there", "no", "not",
        "evidence", "identified", "noted", "seen", "signs", "sign", "indication",
        "definite", "definitive", "reliable", "appears", "appear", "present",
        "study", "examination", "exam", "imaging", "comparison", "prior",
        "which", "that", "this", "these", "those", "any", "further",
        "within", "without", "normal", "unremarkable",
    }
    neg = "NEG_" if re.search(r"\b(no|without|absence|free of|not|denies)\b",
                              s.lower()) else "POS_"
    words = [w for w in normalize_sentence(s).split()
             if w not in filler and len(w) > 3]
    if not words:
        return ""
    return neg + " ".join(sorted(set(words))[:4])


def l2norm(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1
    return x / n


def build_report(pool_reports, min_support_frac, max_sentences, median_len):
    """Vote on sentences across the pool; assemble the winners."""
    n = len(pool_reports)
    groups = {}
    doc_count = Counter()
    for rep in pool_reports:
        seen_here = set()
        for sent in split_sentences(rep):
            k = content_key(sent)
            if not k:
                continue
            groups.setdefault(k, []).append(sent)
            if k not in seen_here:
                doc_count[k] += 1
                seen_here.add(k)

    min_docs = max(2, int(round(min_support_frac * n)))
    kept = [(k, c) for k, c in doc_count.items() if c >= min_docs]
    kept.sort(key=lambda kv: -kv[1])
    kept = kept[:max_sentences]

    chosen = []
    for k, c in kept:
        variants = groups[k]
        # use the most common exact phrasing for this meaning
        best = Counter(variants).most_common(1)[0][0]
        chosen.append((c, best))

    chosen.sort(key=lambda cb: -cb[0])
    sentences = [s for _, s in chosen]

    body = " ".join(sentences)
    words = body.split()
    if len(words) > median_len * 1.4:
        body = " ".join(words[:int(median_len * 1.4)])
    return f"**Findings:**\n{body}"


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

    median_len = int(np.median([len(r.split()) for r in train_reports]))
    print(f"median training report length: {median_len} words")

    pools = [[train_reports[j] for j in topk[i]] for i in range(n_val)]

    spec = importlib.util.spec_from_file_location("hm", args.metric_script)
    hm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hm)
    hm._lazy_imports()
    scorer = hm.make_scorer()

    ref_path = out_dir / "internal_val_reference.csv"
    pd.DataFrame({"study_id": val_split["StudyID"].astype(str).values,
                  "report": val_reports}).to_csv(ref_path, index=False)

    configs = [
        ("support20_max12", 0.20, 12),
        ("support30_max10", 0.30, 10),
        ("support40_max8", 0.40, 8),
        ("support50_max8", 0.50, 8),
        ("support30_max14", 0.30, 14),
    ]

    print("\n=== Building and scoring sentence-consensus reports ===")
    results = []
    for name, frac, maxs in configs:
        built = [build_report(pools[i], frac, maxs, median_len) for i in range(n_val)]
        avg_len = np.mean([len(b.split()) for b in built])
        res = hm.evaluate(scorer, built, val_reports)
        res["system"] = f"sent_{name}"
        res["avg_words"] = round(float(avg_len), 1)
        results.append(res)
        pd.DataFrame({"study_id": val_split["StudyID"].astype(str).values,
                      "report": built}).to_csv(out_dir / f"sent_{name}.csv", index=False)
        print(f"  sent_{name:18s} Score={res['Score']:.4f}  avg_words={avg_len:.0f}")

    print("\n--- example built report (support30_max10) ---")
    print(build_report(pools[0], 0.30, 10, median_len)[:900])
    print("\n--- the TRUE report for that same patient ---")
    print(val_reports[0][:900])

    df = pd.DataFrame(results).set_index("system").sort_values("Score", ascending=False)
    cols = ["Score", "BERTScore", "METEOR", "ROUGE-L", "BLEU-4", "avg_words", "n"]
    print("\n" + "=" * 80)
    print("SENTENCE CONSENSUS   (best copy-a-report method = 0.1631)")
    print("=" * 80)
    print(df[cols].round(4).to_string())
    df[cols].to_csv(out_dir / "sentence_consensus_results.csv")
    print(f"\nsaved -> {out_dir / 'sentence_consensus_results.csv'}")


if __name__ == "__main__":
    main()

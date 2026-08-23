#!/usr/bin/env python3
"""
Debug why sentence consensus produced EMPTY reports (avg_words = 1).

The build produced only "**Findings:**" and no sentences, so nothing passed
the vote. My unit test on 4 fake reports worked, so the real report format
must break one of these steps:

    raw text  ->  split_sentences()  ->  content_key()  ->  vote counting

This prints each step on REAL data so we can see exactly where it fails,
instead of guessing again.

Suspicion: the real reports use markdown line breaks (two spaces + newline)
and \r\n, which my splitter may be mangling.
"""
import argparse
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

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
        p = p.strip(" -\u2022\t")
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default="outputs/features_registry/feature_registry.csv")
    ap.add_argument("--registry-root", default=".")
    ap.add_argument("--source", default="ctfm_fused")
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--train-split", default="outputs/splits/internal_train_split.csv")
    ap.add_argument("--val-split", default="outputs/splits/internal_val_split.csv")
    args = ap.parse_args()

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
    pool = [train_reports[j] for j in topk[0]]

    print("=" * 72)
    print("STEP 1: RAW TEXT of pool report #0 (escapes made visible)")
    print("=" * 72)
    print(repr(pool[0][:600]))

    print("\n" + "=" * 72)
    print("STEP 2: sentences extracted from pool report #0")
    print("=" * 72)
    sents = split_sentences(pool[0])
    print(f"  count = {len(sents)}")
    for s in sents[:10]:
        print(f"   [{len(s.split()):2d} words] {s[:90]}")

    print("\n" + "=" * 72)
    print("STEP 3: content keys for those sentences")
    print("=" * 72)
    for s in sents[:10]:
        print(f"   key={content_key(s)!r:55s} <- {s[:55]}")

    print("\n" + "=" * 72)
    print(f"STEP 4: vote counts across all {K} pool reports")
    print("=" * 72)
    doc_count = Counter()
    groups = {}
    total_sents = 0
    empty_keys = 0
    for rep in pool:
        seen = set()
        for sent in split_sentences(rep):
            total_sents += 1
            k = content_key(sent)
            if not k:
                empty_keys += 1
                continue
            groups.setdefault(k, []).append(sent)
            if k not in seen:
                doc_count[k] += 1
                seen.add(k)

    print(f"  total sentences across pool: {total_sents}")
    print(f"  sentences with EMPTY key (dropped): {empty_keys}")
    print(f"  distinct keys: {len(doc_count)}")
    print(f"\n  top 15 most-agreed keys (count = how many of the {K} reports contain it):")
    for k, c in doc_count.most_common(15):
        example = Counter(groups[k]).most_common(1)[0][0]
        print(f"    {c:3d}/{K}  {k[:40]:42s} e.g. {example[:50]}")

    for frac in [0.20, 0.30, 0.40]:
        min_docs = max(2, int(round(frac * K)))
        n_pass = sum(1 for c in doc_count.values() if c >= min_docs)
        print(f"\n  threshold {frac:.0%} (needs >= {min_docs} of {K} reports): "
              f"{n_pass} keys pass")

    print("\n=== Paste this back. This shows exactly which step is broken. ===")


if __name__ == "__main__":
    main()

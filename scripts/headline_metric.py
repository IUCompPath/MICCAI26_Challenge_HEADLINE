#!/usr/bin/env python3
"""
HEADLINE26 official Stage-1 metric — local harness.

    Score = 0.70 * BERTScore_F1 + 0.30 * mean(METEOR, ROUGE-L, BLEU-4)

This formula is VERIFIED: it reproduces both known official submissions from
their published component values (0.2114 and 0.2087). Run --selftest to confirm.

The top-line Score is linear in the per-sample metrics, so "average each metric
then combine" and "combine per-sample then average" are identical — no ambiguity
in aggregation for the headline number.

Two knobs you MUST sanity-check because they change absolute values (not usually
system *rankings*, which is what you care about):
  1. BERTScore model_type + rescale. Your official BERTScore of ~0.227 (not ~0.85)
     means rescale_with_baseline=True. roberta-large is the default English model
     with a precomputed baseline — almost certainly what they use. If rankings look
     wrong, try model_type="microsoft/deberta-xlarge-mnli".
  2. BLEU-4 aggregation. This uses sentence-BLEU with smoothing, mean over reports.
     If you suspect corpus-BLEU, swap in sacrebleu. BLEU is 10% of the score, and
     the choice is consistent across systems, so rankings are robust to it.

CALIBRATION (critical, since official 500 has no local ground truth):
  Score your v1-equivalent (retrieval baseline) and v2-equivalent (metric-reranker)
  systems on your internal 176 with THIS harness. The real metric MUST rank
  retrieval > metric-reranker (v1 0.2114 > v2 0.2087 officially). If it does, the
  harness explains the official flip and you can trust it for decisions. If it
  doesn't, stop and debug the harness before trusting any ranking.

Install:
    pip install bert-score rouge-score nltk sacrebleu pandas numpy

Usage:
    # Rank many candidate systems at once against one reference file:
    python headline_metric.py \
        --ref refs.csv --ref-col report --id-col study_id \
        --pred baseline=val_learned_reranked_reports.csv \
        --pred three_way=cv_selected_reports.csv \
        --pred swin=swin_reranked.csv \
        --pred composed=findings_composed.csv \
        --pred-col report

    # Prove the formula:
    python headline_metric.py --selftest
"""
import argparse
import sys
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- self-test
def selftest():
    cases = [
        ("v1 retrieval",       0.2272, 0.1650, 0.2630, 0.0956, 0.2114),
        ("v2 metric-reranker", 0.2243, 0.1620, 0.2613, 0.0932, 0.2087),
    ]
    print("Self-test: Score = 0.70*BERT + 0.30*mean(METEOR,ROUGE-L,BLEU-4)\n")
    ok = True
    for name, bert, met, rou, bleu, official in cases:
        pred = 0.70 * bert + 0.30 * (met + rou + bleu) / 3.0
        flag = "OK" if abs(pred - official) < 1e-3 else "MISMATCH"
        ok &= flag == "OK"
        print(f"  {name:20s} computed={pred:.4f}  official={official:.4f}  [{flag}]")
    print("\nFormula verified.\n" if ok else "\nFORMULA MISMATCH — check inputs.\n")
    return ok

# ---------------------------------------------------------------- metrics
def _lazy_imports():
    global rouge_scorer, meteor_score, sentence_bleu, SmoothingFunction, BERTScorer, nltk, torch
    from rouge_score import rouge_scorer
    import nltk
    from nltk.translate.meteor_score import meteor_score
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    from bert_score import BERTScorer
    import torch
    for pkg, path in [("wordnet", "corpora/wordnet"),
                      ("omw-1.4", "corpora/omw-1.4"),
                      ("punkt",   "tokenizers/punkt")]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


def make_scorer(model_type="roberta-large"):
    # Load the model ONCE, on GPU if available. The previous version called the
    # top-level bert_score.score() convenience function per system, which reloads
    # the entire model from scratch every time - wasteful with 2+ --pred systems,
    # and it never confirmed which device it actually ran on.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"BERTScorer device: {device}  (cuda available: {torch.cuda.is_available()})")
    return BERTScorer(lang="en", model_type=model_type, rescale_with_baseline=True, device=device)

def rouge_l(preds, refs):
    sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return np.array([sc.score(r, p)["rougeL"].fmeasure for p, r in zip(preds, refs)])

def meteor(preds, refs):
    return np.array([meteor_score([r.split()], p.split()) for p, r in zip(preds, refs)])

def bleu4(preds, refs):
    sm = SmoothingFunction().method1  # try method4 if you suspect a different config
    w = (0.25, 0.25, 0.25, 0.25)
    return np.array([sentence_bleu([r.split()], p.split(), weights=w, smoothing_function=sm)
                     for p, r in zip(preds, refs)])

def bertscore_f1(scorer, preds, refs):
    _, _, F1 = scorer.score(preds, refs)
    return F1.numpy()

def evaluate(scorer, preds, refs):
    preds = [("" if x is None else str(x)) for x in preds]
    refs  = [("" if x is None else str(x)) for x in refs]
    b, m, r, bl = (bertscore_f1(scorer, preds, refs),
                   meteor(preds, refs), rouge_l(preds, refs), bleu4(preds, refs))
    score = 0.70 * b + 0.30 * (m + r + bl) / 3.0
    return {"Score": score.mean(), "BERTScore": b.mean(), "METEOR": m.mean(),
            "ROUGE-L": r.mean(), "BLEU-4": bl.mean(), "n": len(preds)}

# ---------------------------------------------------------------- driver
def load_aligned(pred_path, ref_path, id_col, pred_col, ref_col):
    p = pd.read_csv(pred_path)
    r = pd.read_csv(ref_path)
    # Rename to distinct temp names BEFORE merging. If pred_col == ref_col (very
    # common - both files often just use "report"), pandas would otherwise silently
    # suffix them to report_x/report_y during the merge, and merged[pred_col] would
    # raise KeyError since no column is literally named "report" anymore.
    p2 = p[[id_col, pred_col]].rename(columns={pred_col: "_pred_text"})
    r2 = r[[id_col, ref_col]].rename(columns={ref_col: "_ref_text"})
    merged = p2.merge(r2, on=id_col, how="inner")
    if len(merged) == 0:
        raise ValueError(f"No overlapping {id_col} between {pred_path} and {ref_path}")
    return merged["_pred_text"].tolist(), merged["_ref_text"].tolist(), len(merged)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--ref")
    ap.add_argument("--ref-col", default="report")
    ap.add_argument("--id-col", default="study_id")
    ap.add_argument("--pred-col", default="report")
    ap.add_argument("--pred", action="append", default=[],
                    help="label=path.csv (repeatable)")
    ap.add_argument("--model-type", default="roberta-large")
    args = ap.parse_args()

    if args.selftest or not args.pred:
        selftest()
        if not args.pred:
            return

    _lazy_imports()
    scorer = make_scorer(args.model_type)
    rows = []
    for spec in args.pred:
        label, path = spec.split("=", 1)
        preds, refs, n = load_aligned(path, args.ref, args.id_col, args.pred_col, args.ref_col)
        res = evaluate(scorer, preds, refs)
        res["system"] = label
        rows.append(res)
        print(f"scored {label:16s} n={n}")

    df = pd.DataFrame(rows).set_index("system").sort_values("Score", ascending=False)
    cols = ["Score", "BERTScore", "METEOR", "ROUGE-L", "BLEU-4", "n"]
    print("\n" + "=" * 62)
    print("TRUE-METRIC LEADERBOARD (higher Score = better)")
    print("=" * 62)
    print(df[cols].round(4).to_string())
    df[cols].to_csv("headline_true_metric_ranking.csv")
    print("\nsaved -> headline_true_metric_ranking.csv")

if __name__ == "__main__":
    main()
    
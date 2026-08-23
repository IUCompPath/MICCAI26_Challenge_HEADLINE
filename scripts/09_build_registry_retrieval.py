#!/usr/bin/env python3
"""
Registry-driven retrieval + real-metric scoring (fixed).

FIX 1 - CUDA: previous run reported "cuda available: False" and fell back to a
CPU BERTScore run (~1hr, hit the walltime). torch was being imported LATE, from
inside headline_metric's lazy imports, after numpy/pandas had already done heavy
work. Now torch is imported FIRST, at module top, and CUDA is hard-asserted up
front so a bad job dies in seconds instead of wasting the full walltime.

FIX 2 - fusion scale: concatenating two unit-norm vectors yields cosine
similarity up to 2.0, not 1.0 (previous run: fused sim mean=1.47, and the
">0.9999 exact match" check fired 396/400 - both artifacts of the wrong scale,
not real results). The concatenated view is now renormalized to unit norm, so
fused similarities are directly comparable to single-source ones.

Fusion method: per-source mean-center (anisotropy fix) -> per-source L2-norm
-> concatenate -> renormalize. Each source contributes an equal-weight unit
view; neither dominates by dim or scale.
"""
import torch  # FIRST - see FIX 1

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

print(f"[startup] torch {torch.__version__}  cuda available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"[startup] gpu: {torch.cuda.get_device_name(0)}")
else:
    raise SystemExit(
        "[startup] FATAL: CUDA not visible to torch. Refusing to run BERTScore on CPU "
        "(it will exceed the walltime). Check the Slurm --gres=gpu:1 allocation."
    )


def l2norm(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1
    return x / n


def load_source(registry, registry_root, name):
    row = registry[registry["name"] == name]
    if len(row) == 0:
        raise ValueError(f"source '{name}' not in registry; have {list(registry['name'])}")
    rel = row.iloc[0]["path"]
    full = rel if Path(rel).is_absolute() else str(Path(registry_root) / rel)
    npz = np.load(full, allow_pickle=True)
    X = npz["X"].astype(np.float32)
    sid = np.array([str(s) for s in npz["study_id"]])
    return X, {s: i for i, s in enumerate(sid)}


def centered_norm_view(train_feats, val_feats):
    mean = train_feats.mean(0, keepdims=True)
    return l2norm(train_feats - mean), l2norm(val_feats - mean)


def retrieve_and_save(train_m, val_m, tc, vc, label, out_dir):
    sims = vc @ tc.T
    idx = sims.argmax(1)
    best = sims[np.arange(len(idx)), idx]
    print(f"  [{label}] sim mean={best.mean():.4f} std={best.std():.4f} "
          f"min={best.min():.4f} max={best.max():.4f} "
          f"near-exact(>0.9999)={int((best > 0.9999).sum())}/{len(best)}")
    pred = pd.DataFrame({
        "study_id": val_m["StudyID"].astype(str).values,
        "report": train_m.iloc[idx]["Report"].values,
    })
    path = out_dir / f"{label}_top1_predictions.csv"
    pred.to_csv(path, index=False)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default="outputs/features_registry/feature_registry.csv")
    ap.add_argument("--registry-root", default=".")
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--train-split", default="outputs/splits/internal_train_split.csv")
    ap.add_argument("--val-split", default="outputs/splits/internal_val_split.csv")
    ap.add_argument("--out-dir", default="outputs/retrieval")
    ap.add_argument("--metric-script", default="scripts/headline_metric.py")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    registry = pd.read_csv(args.registry)
    train_split = pd.read_csv(args.train_split)
    val_split = pd.read_csv(args.val_split)

    train_sids = train_split["StudyID"].astype(str).values
    val_sids = val_split["StudyID"].astype(str).values

    per_source_views = {}
    for name in args.sources:
        X, sid_to_row = load_source(registry, args.registry_root, name)
        tr_rows = [sid_to_row[s] for s in train_sids if s in sid_to_row]
        va_rows = [sid_to_row[s] for s in val_sids if s in sid_to_row]
        if len(tr_rows) != len(train_sids) or len(va_rows) != len(val_sids):
            print(f"  WARNING [{name}]: coverage train {len(tr_rows)}/{len(train_sids)}, "
                  f"val {len(va_rows)}/{len(val_sids)}")
        tc, vc = centered_norm_view(X[tr_rows], X[va_rows])
        per_source_views[name] = (tc, vc)
        print(f"loaded source '{name}': dim={X.shape[1]}")

    train_m = train_split.reset_index(drop=True)
    val_m = val_split.reset_index(drop=True)

    print("\n=== Retrieval per source + fusion ===")
    pred_paths = {}
    for name, (tc, vc) in per_source_views.items():
        pred_paths[name] = retrieve_and_save(train_m, val_m, tc, vc, name, out_dir)

    if len(args.sources) > 1:
        # FIX 2: concatenating unit-norm views gives norm sqrt(k) for k sources.
        # Renormalize so fused cosine sims are on the same 0-1 scale as singles.
        tc_cat = l2norm(np.concatenate([per_source_views[n][0] for n in args.sources], axis=1))
        vc_cat = l2norm(np.concatenate([per_source_views[n][1] for n in args.sources], axis=1))
        fuse_label = "fuse_" + "_".join(args.sources)
        pred_paths[fuse_label] = retrieve_and_save(train_m, val_m, tc_cat, vc_cat, fuse_label, out_dir)

    ref = pd.DataFrame({"study_id": val_sids, "report": val_m["Report"].values})
    ref_path = out_dir / "internal_val_reference.csv"
    ref.to_csv(ref_path, index=False)

    print("\n=== Scoring all on the real metric (shared model, one load, GPU) ===")
    spec = importlib.util.spec_from_file_location("hm", args.metric_script)
    hm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hm)
    hm._lazy_imports()
    scorer = hm.make_scorer()

    rows = []
    for label, path in pred_paths.items():
        preds, refs, n = hm.load_aligned(str(path), str(ref_path), "study_id", "report", "report")
        res = hm.evaluate(scorer, preds, refs)
        res["system"] = label
        rows.append(res)
        print(f"  scored {label:36s} n={n}")

    df = pd.DataFrame(rows).set_index("system").sort_values("Score", ascending=False)
    cols = ["Score", "BERTScore", "METEOR", "ROUGE-L", "BLEU-4", "n"]
    print("\n" + "=" * 74)
    print("TRUE-METRIC LEADERBOARD")
    print("=" * 74)
    print(df[cols].round(4).to_string())
    df[cols].to_csv(out_dir / "registry_retrieval_ranking.csv")
    print(f"\nsaved -> {out_dir / 'registry_retrieval_ranking.csv'}")


if __name__ == "__main__":
    main()
    
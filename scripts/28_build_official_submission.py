#!/usr/bin/env python3
"""
Build the OFFICIAL submission CSV for the 500 validation studies.

System: finding-aware embeddings + consensus + light length prior.
(The 0.1852 system - we skip CT-FM fusion because official CT-FM features do
not exist. 0.1852 vs 0.1935 does not matter here: validation is feedback-only.)

Retrieval pool = the FULL 16,468 training studies (the 400 we held out for
internal validation are put BACK IN - more candidates, better matches, and there
is no leakage because the official 500 are entirely separate patients).

Steps:
  1. classifier -> finding-aware embeddings for the 500 official scans
  2. finding-aware embeddings already exist for all 16,468 training studies
  3. retrieve each official study against all 16,468, take top-K pool
  4. consensus select (+ light length prior)
  5. write submission CSV (study_id, report)

Usage:
    python scripts/28_build_official_submission.py \
        --val-vol-dir headline_val_preprocessed/volumes \
        --val-index   headline_val_preprocessed/val_index.csv \
        --model       outputs/classifier/findings_cnn.pt \
        --train-emb   outputs/classifier/findings_embeddings.npz \
        --master-index outputs/reports_mining/master_index_clean.csv \
        --pool 80 --out outputs/submissions_new
"""
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

print(f"[startup] cuda available: {torch.cuda.is_available()}")
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class Small3DCNN(nn.Module):
    def __init__(self, n_out=3, width=32):
        super().__init__()
        def block(ci, co):
            return nn.Sequential(
                nn.Conv3d(ci, co, 3, padding=1), nn.BatchNorm3d(co), nn.GELU(),
                nn.Conv3d(co, co, 3, padding=1), nn.BatchNorm3d(co), nn.GELU(),
                nn.MaxPool3d(2))
        self.stem = block(3, width); self.b2 = block(width, width*2)
        self.b3 = block(width*2, width*4); self.b4 = block(width*4, width*8)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool3d(1), nn.Flatten(),
            nn.Linear(width*8, 256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, n_out))

    def features(self, x):
        x = self.stem(x); x = self.b2(x); x = self.b3(x); x = self.b4(x)
        for layer in list(self.head)[:-1]:
            x = layer(x)
        return x


class ValDS(Dataset):
    def __init__(self, ids, vol_dir):
        self.ids = ids; self.vol_dir = Path(vol_dir)
    def __len__(self): return len(self.ids)
    def __getitem__(self, i):
        sid = self.ids[i]
        arr = np.load(self.vol_dir / f"{sid}.npz")["x"].astype(np.float32) / 255.0
        return torch.from_numpy(arr), sid


def l2norm(x):
    n = np.linalg.norm(x, axis=1, keepdims=True); n[n == 0] = 1
    return x / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-vol-dir", default="headline_val_preprocessed/volumes")
    ap.add_argument("--val-index", default="headline_val_preprocessed/val_index.csv")
    ap.add_argument("--model", default="outputs/classifier/findings_cnn.pt")
    ap.add_argument("--train-emb", default="outputs/classifier/findings_embeddings.npz")
    ap.add_argument("--master-index", default="outputs/reports_mining/master_index_clean.csv")
    ap.add_argument("--pool", type=int, default=80)
    ap.add_argument("--length-lambda", type=float, default=0.01)
    ap.add_argument("--out", default="outputs/submissions_new")
    ap.add_argument("--metric-script", default="scripts/headline_metric.py")
    args = ap.parse_args()

    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1. embeddings for the 500 official studies ----
    ck = torch.load(args.model, map_location=DEV, weights_only=False)
    model = Small3DCNN(n_out=len(ck["findings"])).to(DEV)
    model.load_state_dict(ck["state"]); model.eval()

    val_idx = pd.read_csv(args.val_index)
    val_ids = val_idx["StudyID"].astype(str).tolist()
    print(f"official studies to report: {len(val_ids)}")

    dl = DataLoader(ValDS(val_ids, args.val_vol_dir), batch_size=32,
                    shuffle=False, num_workers=4, pin_memory=True)
    EMB, SID = [], []
    with torch.no_grad():
        for x, sid in dl:
            with torch.autocast("cuda", enabled=(DEV == "cuda")):
                e = model.features(x.to(DEV))
            EMB.append(e.float().cpu().numpy()); SID.extend(sid)
    val_emb = np.concatenate(EMB).astype(np.float32)
    print(f"val embeddings: {val_emb.shape}")

    # ---- 2. training pool: ALL 16,468 studies ----
    z = np.load(args.train_emb, allow_pickle=True)
    train_emb_all = z["X"].astype(np.float32)
    train_sids_all = np.array([str(s) for s in z["study_id"]])
    master = pd.read_csv(args.master_index)
    rep_map = dict(zip(master["StudyID"].astype(str), master["Report"].astype(str)))
    train_reports = np.array([rep_map.get(s, "") for s in train_sids_all])
    keep = train_reports != ""
    train_emb_all = train_emb_all[keep]
    train_sids_all = train_sids_all[keep]
    train_reports = train_reports[keep]
    print(f"retrieval pool: {len(train_reports)} training studies (full set)")

    # centering fit on the training pool
    mu = train_emb_all.mean(0, keepdims=True)
    tc = l2norm(train_emb_all - mu)
    vc = l2norm(val_emb - mu)

    P = args.pool
    sims = vc @ tc.T
    topk = np.argpartition(-sims, P, axis=1)[:, :P]
    rr = np.arange(len(vc))[:, None]
    topk = topk[rr, np.argsort(-sims[rr, topk], axis=1)]
    pools = [[train_reports[j] for j in topk[i]] for i in range(len(vc))]
    print(f"retrieved top-{P} per study")

    # ---- 3. consensus selection (+ length prior), WITH PROGRESS ----
    import importlib.util, time
    spec = importlib.util.spec_from_file_location("hm", args.metric_script)
    hm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hm)
    hm._lazy_imports()
    scorer = hm.make_scorer()

    n = len(vc)
    print(f"scoring within-pool consensus for {n} studies, pool {P} "
          f"({P*(P-1)} pairs each)", flush=True)
    print(f"progress prints every 25 studies with a running ETA...\n", flush=True)

    CONS = np.zeros((n, P), dtype=np.float32)
    t0 = time.time()
    CHUNK = 25   # process this many studies, then print progress

    for start in range(0, n, CHUNK):
        end = min(start + CHUNK, n)
        pa, pb = [], []
        for i in range(start, end):
            for a in range(P):
                for b in range(P):
                    if a != b:
                        pa.append(pools[i][a]); pb.append(pools[i][b])
        bf = hm.bertscore_f1(scorer, pa, pb)
        me = hm.meteor(pa, pb); ro = hm.rouge_l(pa, pb); bl = hm.bleu4(pa, pb)
        full = 0.70*bf + 0.30*(me+ro+bl)/3.0
        block = full.reshape(end - start, P, P - 1).mean(axis=2)
        CONS[start:end] = block

        done = end
        elapsed = time.time() - t0
        rate = done / elapsed                      # studies per second
        remaining = (n - done) / rate if rate > 0 else 0
        print(f"  {done:3d}/{n} studies  |  elapsed {elapsed/60:5.1f} min  |  "
              f"ETA {remaining/60:5.1f} min left", flush=True)

    print(f"\nconsensus done in {(time.time()-t0)/60:.1f} min", flush=True)

    train_len = np.array([len(r.split()) for r in train_reports], dtype=np.float32)
    median_len = float(np.median(train_len))
    cand_len = train_len[topk]
    ld = np.abs(np.log(np.clip(cand_len/median_len, 0.2, 5.0))).astype(np.float32)
    pick = (CONS - args.length_lambda * ld).argmax(1)

    chosen = [pools[i][pick[i]] for i in range(n)]

    # ---- 4. submission CSV ----
    sub = pd.DataFrame({"study_id": SID, "report": chosen})
    # safety: exactly 500 rows, no empties
    assert len(sub) == 500, f"expected 500 rows, got {len(sub)}"
    assert (sub["report"].str.len() > 0).all(), "some reports are empty!"

    with_h = out_dir / "submission_with_header.csv"
    no_h = out_dir / "submission_no_header.csv"
    sub.to_csv(with_h, index=False)
    sub.to_csv(no_h, index=False, header=False)
    print(f"\nwrote:")
    print(f"  {with_h}")
    print(f"  {no_h}")
    print(f"\nreport length: median {int(np.median(sub['report'].str.split().str.len()))} words")
    print(f"picked candidate mean rank: {pick.mean():.1f} (of {P})")
    print("\nfirst report preview:")
    print(sub['report'].iloc[0][:400])
    print("\n=== Done. Upload submission_with_header.csv to Grand Challenge. ===")


if __name__ == "__main__":
    main()
    
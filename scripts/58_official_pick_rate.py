#!/usr/bin/env python3
"""
Does the VLM generalize to OFFICIAL data, or only to studies like its training set?

THE PATTERN WE ARE CHASING
    diagnostic 57 (our internal 400)      generation picked 51%
    local container (3 official val)      generation picked  0/3
    sanity check   (official test)        generation picked  0  (identical metrics)

The VLM trained on 16,068 studies; our internal 400 are held out from the SAME
batches. The official validation/test sets are genuinely separate data.
Retrieval degrades gracefully under distribution shift - a 1.5B generative model
trained on 16k examples may not.

If that is what is happening, the local ensemble gain (+0.0117) is an artifact of
evaluating on same-distribution data, and the VLM should not go in the container.

THE TEST (no ground truth needed)
Run the container's exact logic on both groups and count how often consensus
picks the generation. Both groups go through identical code in one session, so
the only variable is the data.

    internal ~50%, official ~50%  -> VLM generalizes; the sanity result is
                                     something else and worth more digging
    internal ~50%, official  ~5%  -> VLM does not generalize; ship retrieval-only

Usage:
    python scripts/58_official_pick_rate.py --n 100
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

PROMPT = ("You are a neuroradiologist. Write the radiology report for this "
          "non-contrast head CT.")


class CNN(nn.Module):
    def __init__(self, n=3, w=32):
        super().__init__()
        def blk(a, b):
            return nn.Sequential(
                nn.Conv3d(a, b, 3, padding=1), nn.BatchNorm3d(b), nn.GELU(),
                nn.Conv3d(b, b, 3, padding=1), nn.BatchNorm3d(b), nn.GELU(),
                nn.MaxPool3d(2))
        self.stem = blk(3, w); self.b2 = blk(w, w*2)
        self.b3 = blk(w*2, w*4); self.b4 = blk(w*4, w*8)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool3d(1), nn.Flatten(),
            nn.Linear(w*8, 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, n))

    def sf(self, x):
        x = self.stem(x); x = self.b2(x); x = self.b3(x); return self.b4(x)

    def feat(self, x):
        x = self.sf(x)
        for l in list(self.head)[:-1]:
            x = l(x)
        return x


class Proj(nn.Module):
    def __init__(self, i, o, h=2048):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))
        self.norm = nn.LayerNorm(o)

    def forward(self, x):
        return self.norm(self.net(x))


def l2norm(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True); n[n == 0] = 1
    return x / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="vlm_bundle")
    ap.add_argument("--internal-vol", default="headline_preprocessed/volumes")
    ap.add_argument("--official-vol", default="headline_val_preprocessed/volumes")
    ap.add_argument("--val-split", default="outputs/splits/internal_val_split.csv")
    ap.add_argument("--top-k", type=int, default=80)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--length-lambda", type=float, default=0.01)
    ap.add_argument("--out-dir", default="outputs/vlm")
    args = ap.parse_args()

    dev = "cuda"
    B = Path(args.bundle)

    ck = torch.load(B/"findings_cnn.pt", map_location="cpu", weights_only=False)
    cnn = CNN(n=len(ck["findings"])); cnn.load_state_dict(ck["state"])
    cnn.to(dev).eval()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(B/"vlm"))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    llm = AutoModelForCausalLM.from_pretrained(
        str(B/"vlm"), torch_dtype=torch.float16).to(dev).eval()
    pck = torch.load(B/"projector.pt", map_location="cpu", weights_only=False)
    proj = Proj(256, llm.config.hidden_size); proj.load_state_dict(pck["projector"])
    proj = proj.half().to(dev).eval()
    pool_to = tuple(pck["pool_to"])

    z = np.load(B/"train_pool.npz", allow_pickle=True)
    center = z["center"].astype(np.float32)
    pool_emb = l2norm(z["emb"].astype(np.float32) - center)
    pool_sids = [str(s) for s in z["study_id"]]
    sid_idx = {s: i for i, s in enumerate(pool_sids)}
    with open(B/"train_reports.json", "r", encoding="utf-8") as f:
        pool_reports = json.load(f)["report"]
    pool_len = np.array([len(r.split()) for r in pool_reports], dtype=np.float32)
    median_len = float(np.median(pool_len))
    print(f"pool {len(pool_reports)} reports, median {median_len:.0f} words")

    from bert_score import BERTScorer
    scorer = BERTScorer(model_type=str(B/"roberta-large"), num_layers=17,
                        rescale_with_baseline=False, lang="en", device=dev)

    e = llm.get_input_embeddings()
    pre = e(tok(f"<|im_start|>user\n{PROMPT}\n", add_special_tokens=False,
                return_tensors="pt").input_ids.to(dev))
    post = e(tok("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False,
                 return_tensors="pt").input_ids.to(dev))

    K = args.top_k

    def run_group(name, vol_dir, sids, exclude_self):
        picked, ranks, gen_lens = 0, [], []
        vd = Path(vol_dir)
        for i, sid in enumerate(sids):
            a = np.load(vd/f"{sid}.npz")["x"].astype(np.float32)/255.
            v = torch.from_numpy(a).unsqueeze(0).to(dev)
            with torch.no_grad():
                sf = cnn.sf(v)
                emb = cnn.feat(v).float().cpu().numpy()
                f = torch.nn.functional.adaptive_avg_pool3d(sf, pool_to)
                b, c, d, h, w = f.shape
                f = f.permute(0, 2, 3, 4, 1).reshape(b, d*h*w, c)
                it = proj(f.half())
                inp = torch.cat([pre, it, post], dim=1)
                at = torch.ones(inp.shape[:2], dtype=torch.long, device=dev)
                o = llm.generate(inputs_embeds=inp, attention_mask=at,
                                 max_new_tokens=300, num_beams=1, do_sample=False,
                                 pad_token_id=tok.pad_token_id,
                                 eos_token_id=tok.eos_token_id)
            gen = tok.decode(o[0], skip_special_tokens=True).strip()
            gen_lens.append(len(gen.split()))

            q = l2norm(emb - center)
            sims = (q @ pool_emb.T)[0]
            if exclude_self and sid in sid_idx:
                sims[sid_idx[sid]] = -np.inf
            top = np.argpartition(-sims, K)[:K]
            top = top[np.argsort(-sims[top])]
            texts = [pool_reports[j] for j in top] + [gen]
            clen = np.concatenate([pool_len[top], [len(gen.split())]])

            N = len(texts)
            pa, pb, ia, ib = [], [], [], []
            for x in range(N):
                for y in range(x+1, N):
                    pa.append(texts[x]); pb.append(texts[y]); ia.append(x); ib.append(y)
            _, _, F1 = scorer.score(pa, pb)
            F1 = F1.numpy()
            tot = np.zeros(N)
            np.add.at(tot, np.array(ia), F1)
            np.add.at(tot, np.array(ib), F1)
            cen = tot/(N-1)
            gi = N-1
            ranks.append(int((cen[:gi] > cen[gi]).sum())+1)
            ld = np.abs(np.log(np.clip(clen/median_len, 0.2, 5.0)))
            if int((cen - args.length_lambda*ld).argmax()) == gi:
                picked += 1
            if (i+1) % 25 == 0:
                print(f"    {i+1}/{len(sids)}  picked so far {picked}", flush=True)
        return picked, ranks, gen_lens

    results = {}

    print(f"\n=== INTERNAL studies (same distribution as VLM training) ===")
    internal = [str(s) for s in pd.read_csv(args.val_split)["StudyID"]][:args.n]
    p, r, gl = run_group("internal", args.internal_vol, internal, exclude_self=True)
    results["internal"] = (p, len(internal), r, gl)

    print(f"\n=== OFFICIAL validation studies (genuinely held out) ===")
    off = sorted([q.stem for q in Path(args.official_vol).glob("*.npz")])[:args.n]
    p, r, gl = run_group("official", args.official_vol, off, exclude_self=False)
    results["official"] = (p, len(off), r, gl)

    print("\n" + "="*66)
    print("GENERATION PICK RATE")
    print("="*66)
    for k, (p, n, r, gl) in results.items():
        print(f"  {k:9s} picked {p:3d}/{n} ({100*p/n:4.0f}%)   "
              f"median rank {int(np.median(r))}/{K+1}   "
              f"median gen length {int(np.median(gl))}")

    pi = 100*results["internal"][0]/results["internal"][1]
    po = 100*results["official"][0]/results["official"][1]
    print(f"\n  internal {pi:.0f}%  vs  official {po:.0f}%")
    if pi - po > 20:
        print("  => The VLM does NOT generalize to official data. The local")
        print("     ensemble gain is an artifact of same-distribution evaluation.")
        print("     Ship retrieval-only.")
    elif po > 30:
        print("  => The VLM DOES compete on official data. The sanity-check")
        print("     result needs another explanation.")
    else:
        print("  => Both low - re-examine the selection rule itself.")

    pd.DataFrame([{"group": k, "picked": v[0], "n": v[1],
                   "median_rank": int(np.median(v[2])),
                   "median_len": int(np.median(v[3]))}
                  for k, v in results.items()]).to_csv(
        Path(args.out_dir)/"official_pick_rate.csv", index=False)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
LEVER A: put MULTIPLE generations in the candidate pool.

WHY THIS SHOULD HELP
The generation already ranks #1 of 81 in the median official study and is picked
62% of the time. It is a strong candidate. Giving consensus several shots at it -
greedy plus sampled variants - should raise both the hit rate and the quality of
the winning generation. No retraining required.

THE FAILURE MODE WE MUST CHECK
If the variants are similar to EACH OTHER, they form a self-similar clique that
mutually inflates their centrality, and one of them can beat a genuinely better
retrieved report just by having friends in the pool. That is a real risk here:
our earlier MBR test failed because sampled text is worse than greedy
(0.1694 vs 0.2051), so extra sampled candidates are not automatically good.

So we report inter-generation similarity alongside the scores, and compare
against the 1-generation ensemble with ground truth.

Consensus is BERTScore-only (matching the container). BERTScore-F1 is symmetric,
so each pair is computed once.

Usage:
    python scripts/59_multigen_ensemble.py --cache outputs/cache/findonly_p80_sub100.npz
"""
import argparse
import importlib.util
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


class Proj(nn.Module):
    def __init__(self, i, o, h=2048):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))
        self.norm = nn.LayerNorm(o)

    def forward(self, x):
        return self.norm(self.net(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="outputs/cache/findonly_p80_sub100.npz")
    ap.add_argument("--bundle", default="vlm_bundle")
    ap.add_argument("--vol-dir", default="headline_preprocessed/volumes")
    ap.add_argument("--metric-script", default="scripts/headline_metric.py")
    ap.add_argument("--length-lambda", type=float, default=0.01)
    ap.add_argument("--out-dir", default="outputs/vlm")
    args = ap.parse_args()

    dev = "cuda"
    B = Path(args.bundle)

    c = np.load(args.cache, allow_pickle=True)
    P = int(c["pool"]); GB = c["GB"]; truth = c["truth"]
    val_sids = [str(s) for s in c["val_sids"]]
    val_reports = [str(r) for r in c["val_reports"]]
    pools = [json.loads(s) for s in c["pool_reports"]]
    cand_len = c["cand_len"]
    n = len(val_sids)
    print(f"cache: {n} studies, pool {P}")

    ck = torch.load(B/"findings_cnn.pt", map_location="cpu", weights_only=False)
    cnn = CNN(n=len(ck["findings"])); cnn.load_state_dict(ck["state"]); cnn.to(dev).eval()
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

    e = llm.get_input_embeddings()
    pre = e(tok(f"<|im_start|>user\n{PROMPT}\n", add_special_tokens=False,
                return_tensors="pt").input_ids.to(dev))
    post = e(tok("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False,
                 return_tensors="pt").input_ids.to(dev))

    # ---- generate 3 variants per study ----
    print("\ngenerating 3 variants per study (greedy, T=0.7, T=1.0)...")
    VARIANTS = [dict(do_sample=False, num_beams=1),
                dict(do_sample=True, temperature=0.7, top_p=0.95, num_beams=1),
                dict(do_sample=True, temperature=1.0, top_p=0.95, num_beams=1)]
    torch.manual_seed(0)
    all_gens = []
    for i, sid in enumerate(val_sids):
        a = np.load(Path(args.vol_dir)/f"{sid}.npz")["x"].astype(np.float32)/255.
        v = torch.from_numpy(a).unsqueeze(0).to(dev)
        with torch.no_grad():
            f = cnn.sf(v)
            f = torch.nn.functional.adaptive_avg_pool3d(f, pool_to)
            b, ch, d, h, w = f.shape
            f = f.permute(0, 2, 3, 4, 1).reshape(b, d*h*w, ch)
            it = proj(f.half())
            inp = torch.cat([pre, it, post], dim=1)
            at = torch.ones(inp.shape[:2], dtype=torch.long, device=dev)
            outs = []
            for kw in VARIANTS:
                o = llm.generate(inputs_embeds=inp, attention_mask=at,
                                 max_new_tokens=300,
                                 pad_token_id=tok.pad_token_id,
                                 eos_token_id=tok.eos_token_id, **kw)
                outs.append(tok.decode(o[0], skip_special_tokens=True).strip())
        all_gens.append(outs)
        if (i+1) % 25 == 0:
            print(f"  {i+1}/{n}", flush=True)

    spec = importlib.util.spec_from_file_location("hm", args.metric_script)
    hm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hm)
    hm._lazy_imports()
    scorer_h = hm.make_scorer()

    from bert_score import BERTScorer
    scorer_c = BERTScorer(model_type=str(B/"roberta-large"), num_layers=17,
                          rescale_with_baseline=False, lang="en", device=dev)

    # ---- clique check: how similar are the variants to each other? ----
    pa, pb = [], []
    for g in all_gens:
        for x in range(3):
            for y in range(x+1, 3):
                pa.append(g[x]); pb.append(g[y])
    _, _, f1 = scorer_c.score(pa, pb)
    inter = f1.numpy().mean()

    pa2, pb2 = [], []
    rng = np.random.RandomState(0)
    for _ in range(200):
        i, j = rng.randint(0, n), rng.randint(0, P)
        k, l = rng.randint(0, n), rng.randint(0, P)
        pa2.append(pools[i][j]); pb2.append(pools[k][l])
    _, _, f2 = scorer_c.score(pa2, pb2)
    inter_ret = f2.numpy().mean()

    print("\n" + "="*66)
    print("CLIQUE CHECK")
    print("="*66)
    print(f"  similarity BETWEEN the 3 generations : {inter:.4f}")
    print(f"  similarity between retrieved reports : {inter_ret:.4f}")
    if inter > inter_ret + 0.05:
        print("  *** variants are much more alike than real reports - they will")
        print("      inflate each other's centrality. Treat gains with suspicion. ***")
    else:
        print("  -> variants are no more alike than real reports. Clean.")

    # ---- score each configuration ----
    def evaluate_with(n_gen):
        picks_text, n_gen_picked = [], 0
        for i in range(n):
            gens = all_gens[i][:n_gen]
            texts = pools[i] + gens
            N = len(texts)
            # 80x80 block comes from the cache; only new pairs need scoring
            pa3, pb3, ia, ib = [], [], [], []
            for x in range(N):
                for y in range(max(x+1, P), N):      # gen-vs-anything
                    pa3.append(texts[x]); pb3.append(texts[y]); ia.append(x); ib.append(y)
            # MUST use the harness scorer: the cached GB block was built
            # with rescale_with_baseline=True. Mixing scales inflates the
            # generation's centrality and it wins every time.
            f3 = hm.bertscore_f1(scorer_h, pa3, pb3)
            G = np.zeros((N, N), dtype=np.float64)
            G[:P, :P] = GB[i]
            for t, (x, y) in enumerate(zip(ia, ib)):
                G[x, y] = f3[t]; G[y, x] = f3[t]
            cen = G.sum(1)/(N-1)
            clen = np.concatenate([cand_len[i], [len(g.split()) for g in gens]])
            ld = np.abs(np.log(np.clip(clen/np.median(cand_len), 0.2, 5.0)))
            pick = int((cen - args.length_lambda*ld).argmax())
            if pick >= P:
                n_gen_picked += 1
            picks_text.append(texts[pick])
        res = hm.evaluate(scorer_h, picks_text, val_reports)
        return res, n_gen_picked

    print("\n=== scoring ===")
    rows = []
    ret_only = hm.evaluate(scorer_h, [pools[i][int((GB[i].sum(1)/(P-1)).argmax())]
                                      for i in range(n)], val_reports)
    print(f"  retrieval_only     Score={ret_only['Score']:.4f}")
    rows.append(dict(ret_only, system="retrieval_only", gen_picked=0))

    for k in [1, 2, 3]:
        res, gp = evaluate_with(k)
        print(f"  ensemble_{k}gen      Score={res['Score']:.4f}   "
              f"generation picked {gp}/{n}")
        rows.append(dict(res, system=f"ensemble_{k}gen", gen_picked=gp))

    df = pd.DataFrame(rows).set_index("system").sort_values("Score", ascending=False)
    cols = ["Score", "BERTScore", "METEOR", "ROUGE-L", "BLEU-4", "gen_picked", "n"]
    print("\n" + "="*78)
    print("MULTI-GENERATION ENSEMBLE")
    print("="*78)
    print(df[cols].round(4).to_string())
    df[cols].to_csv(Path(args.out_dir)/"multigen_results.csv")
    b1 = df.loc["ensemble_1gen", "Score"]; best = df["Score"].max()
    print(f"\n1-gen ensemble = {b1:.4f}   best = {best:.4f}  ({df['Score'].idxmax()})")
    if best > b1 + 0.003:
        print("*** more generations help - update the container ***")
    else:
        print("more generations do not help - keep a single greedy generation")


if __name__ == "__main__":
    main()

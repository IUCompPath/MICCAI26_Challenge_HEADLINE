#!/usr/bin/env python3
"""
Decode-strategy sweep - fix the length deficit without retraining.

WHERE WE ARE (400 studies, same references)
    retrieval  0.1935   BERTScore 0.2056  METEOR 0.2139  ROUGE 0.2345  BLEU 0.0471
    VLM ep1    0.1934   BERTScore 0.2007  METEOR 0.2283  ROUGE 0.2436  BLEU 0.0575

The VLM BEATS retrieval on METEOR, ROUGE-L and BLEU-4 - and loses only on
BERTScore, which is 70% of the score. And we measured the likely cause:

    generated length  median 102 words
    reference length  median 124 words

We are 18% too short. BERTScore-F1 contains a RECALL term, so a short report
cannot cover the reference's content: recall falls, F1 falls. Exactly the length
effect we found in retrieval - and fixable at DECODE TIME, no retraining.

STRATEGIES TESTED
  greedy            - current baseline
  minlen            - force a minimum number of new tokens
  beam / beam_len   - beam search, optionally with length_penalty>1 (favours
                      longer sequences)
  mbr               - sample N reports for the SAME scan, then pick the one most
                      central by pairwise BERTScore. This is precisely the
                      consensus mechanism that carried our retrieval system,
                      applied now to candidate GENERATIONS instead of other
                      patients' reports.

Usage:
    python scripts/53_decode_sweep.py --epoch 1 --limit 100
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

print(f"[startup] cuda: {torch.cuda.is_available()}")

PROMPT = ("You are a neuroradiologist. Write the radiology report for this "
          "non-contrast head CT.")


class Small3DCNN(nn.Module):
    def __init__(self, n_out=3, width=32):
        super().__init__()
        def block(ci, co):
            return nn.Sequential(
                nn.Conv3d(ci, co, 3, padding=1), nn.BatchNorm3d(co), nn.GELU(),
                nn.Conv3d(co, co, 3, padding=1), nn.BatchNorm3d(co), nn.GELU(),
                nn.MaxPool3d(2))
        self.stem = block(3, width); self.b2 = block(width, width * 2)
        self.b3 = block(width * 2, width * 4); self.b4 = block(width * 4, width * 8)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool3d(1), nn.Flatten(),
            nn.Linear(width * 8, 256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, n_out))

    def spatial_features(self, x):
        x = self.stem(x); x = self.b2(x); x = self.b3(x); x = self.b4(x)
        return x


class Projector(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, out_dim))
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x):
        return self.norm(self.net(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm-dir", default="outputs/vlm")
    ap.add_argument("--epoch", type=int, default=1)
    ap.add_argument("--cnn", default="outputs/classifier/findings_cnn.pt")
    ap.add_argument("--vol-dir", default="headline_preprocessed/volumes")
    ap.add_argument("--index", default="outputs/reports_mining/master_index_clean.csv")
    ap.add_argument("--val-split", default="outputs/splits/internal_val_split.csv")
    ap.add_argument("--metric-script", default="scripts/headline_metric.py")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--max-new", type=int, default=340)
    ap.add_argument("--mbr-n", type=int, default=5)
    ap.add_argument("--out-dir", default="outputs/vlm")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vlm_dir = Path(args.vlm_dir)

    proj_ck = torch.load(vlm_dir / f"projector_ep{args.epoch}.pt",
                         map_location="cpu", weights_only=False)
    pool_to = tuple(proj_ck["pool_to"]); base_model = proj_ck["base_model"]

    ck = torch.load(args.cnn, map_location="cpu", weights_only=False)
    cnn = Small3DCNN(n_out=len(ck["findings"]))
    cnn.load_state_dict(ck["state"]); cnn.to(dev).eval()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    llm = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.bfloat16).to(dev)
    llm = PeftModel.from_pretrained(llm, vlm_dir / f"lora_ep{args.epoch}")
    llm.eval()
    projector = Projector(256, llm.config.hidden_size).to(dev).to(torch.bfloat16)
    projector.load_state_dict(proj_ck["projector"]); projector.eval()
    print("model loaded")

    master = pd.read_csv(args.index)
    rep_map = dict(zip(master["StudyID"].astype(str), master["Report"].astype(str)))
    val_ids = [s for s in pd.read_csv(args.val_split)["StudyID"].astype(str)
               if s in rep_map][:args.limit]
    refs = [rep_map[s] for s in val_ids]
    n = len(val_ids)
    ref_med = float(np.median([len(r.split()) for r in refs]))
    print(f"{n} studies   reference median length {ref_med:.0f} words")

    emb_w = llm.get_input_embeddings()
    pre_ids = tok(f"<|im_start|>user\n{PROMPT}\n", add_special_tokens=False,
                  return_tensors="pt").input_ids.to(dev)
    post_ids = tok("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False,
                   return_tensors="pt").input_ids.to(dev)

    def img_embeds(sid):
        arr = np.load(Path(args.vol_dir) / f"{sid}.npz")["x"].astype(np.float32) / 255.0
        vol = torch.from_numpy(arr).unsqueeze(0).to(dev)
        with torch.no_grad():
            feat = cnn.spatial_features(vol)
            feat = torch.nn.functional.adaptive_avg_pool3d(feat, pool_to)
            B, C, d, h, w = feat.shape
            feat = feat.permute(0, 2, 3, 4, 1).reshape(B, d * h * w, C)
            return projector(feat.to(torch.bfloat16))

    def generate(sid, n_ret=1, **kw):
        img = img_embeds(sid)
        inp = torch.cat([emb_w(pre_ids), img, emb_w(post_ids)], dim=1)
        att = torch.ones(inp.shape[:2], dtype=torch.long, device=dev)
        with torch.no_grad():
            out = llm.generate(inputs_embeds=inp, attention_mask=att,
                               max_new_tokens=args.max_new,
                               pad_token_id=tok.pad_token_id,
                               eos_token_id=tok.eos_token_id,
                               num_return_sequences=n_ret, **kw)
        return [tok.decode(o, skip_special_tokens=True).strip() for o in out]

    spec = importlib.util.spec_from_file_location("hm", args.metric_script)
    hm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hm)
    hm._lazy_imports()
    scorer = hm.make_scorer()

    strategies = {
        "greedy":       dict(num_beams=1, do_sample=False),
        "minlen140":    dict(num_beams=1, do_sample=False, min_new_tokens=140),
        "minlen180":    dict(num_beams=1, do_sample=False, min_new_tokens=180),
        "beam4":        dict(num_beams=4, do_sample=False),
        "beam4_len1.3": dict(num_beams=4, do_sample=False, length_penalty=1.3),
    }

    results = []
    for name, kw in strategies.items():
        print(f"\n--- {name} ---")
        gens = []
        for i, sid in enumerate(val_ids):
            gens.append(generate(sid, **kw)[0])
            if (i + 1) % 25 == 0:
                print(f"  {i+1}/{n}", flush=True)
        med = float(np.median([len(g.split()) for g in gens]))
        res = hm.evaluate(scorer, gens, refs)
        res["strategy"] = name; res["med_len"] = med
        results.append(res)
        pd.DataFrame({"study_id": val_ids, "report": gens}).to_csv(
            Path(args.out_dir) / f"gen_{name}.csv", index=False)
        print(f"  Score={res['Score']:.4f}  BERT={res['BERTScore']:.4f}  "
              f"med_len={med:.0f} (ref {ref_med:.0f})")

    # ---- MBR: sample N per scan, pick the most central by BERTScore ----
    print(f"\n--- mbr (sample {args.mbr_n}, pick most central) ---")
    gens = []
    for i, sid in enumerate(val_ids):
        cands = generate(sid, n_ret=args.mbr_n, do_sample=True,
                         temperature=0.9, top_p=0.95, num_beams=1)
        cands = [c for c in cands if c.strip()] or [""]
        K = len(cands)
        if K == 1:
            gens.append(cands[0])
        else:
            pa, pb, ia, ib = [], [], [], []
            for a in range(K):
                for b in range(a + 1, K):
                    pa.append(cands[a]); pb.append(cands[b]); ia.append(a); ib.append(b)
            f1 = hm.bertscore_f1(scorer, pa, pb)
            tot = np.zeros(K)
            np.add.at(tot, np.array(ia), f1)
            np.add.at(tot, np.array(ib), f1)
            gens.append(cands[int((tot / (K - 1)).argmax())])
        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{n}", flush=True)
    med = float(np.median([len(g.split()) for g in gens]))
    res = hm.evaluate(scorer, gens, refs)
    res["strategy"] = f"mbr{args.mbr_n}"; res["med_len"] = med
    results.append(res)
    pd.DataFrame({"study_id": val_ids, "report": gens}).to_csv(
        Path(args.out_dir) / f"gen_mbr{args.mbr_n}.csv", index=False)
    print(f"  Score={res['Score']:.4f}  BERT={res['BERTScore']:.4f}  med_len={med:.0f}")

    df = pd.DataFrame(results).set_index("strategy").sort_values("Score", ascending=False)
    cols = ["Score", "BERTScore", "METEOR", "ROUGE-L", "BLEU-4", "med_len", "n"]
    print("\n" + "=" * 82)
    print(f"DECODE SWEEP   (VLM greedy was 0.1934 | retrieval 0.1935 on 400)")
    print("=" * 82)
    print(df[cols].round(4).to_string())
    df[cols].to_csv(Path(args.out_dir) / "decode_sweep.csv")
    best = df["Score"].idxmax()
    print(f"\nbest strategy: {best} = {df.loc[best,'Score']:.4f}")
    print(f"  its median length {df.loc[best,'med_len']:.0f} vs reference {ref_med:.0f}")


if __name__ == "__main__":
    main()

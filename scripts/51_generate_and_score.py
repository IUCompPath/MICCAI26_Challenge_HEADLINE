#!/usr/bin/env python3
"""
Generate reports with the trained VLM and score them.

This is the moment of truth: does generation beat retrieval?
    retrieval baseline   0.1935 local / 0.2400 official
    retrieval oracle     0.2790 (on the 100-study cache)
    generation           ???  -- not bounded by the retrieval oracle at all

CRITICAL: WE CHECK FOR GENERIC COLLAPSE
---------------------------------------
The classic fine-tuned-RRG failure is emitting near-identical boilerplate for
every scan ("No acute intracranial abnormality."). That can still post a
mediocre-but-not-terrible average score while being clinically useless - and it
is exactly the failure our whole project has shown this metric punishes.

So we measure, alongside the score:
  - how many UNIQUE reports were generated
  - mean pairwise similarity BETWEEN our own outputs (self-similarity)
  - length distribution
and compare each against the real reports' diversity. If self-similarity is far
above the references', the model has collapsed regardless of the score.

Usage:
    python scripts/51_generate_and_score.py --epoch 0
    python scripts/51_generate_and_score.py --epoch 1 --limit 100   # quick check
"""
import argparse
import importlib.util
import json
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
    ap.add_argument("--epoch", type=int, default=0)
    ap.add_argument("--cnn", default="outputs/classifier/findings_cnn.pt")
    ap.add_argument("--vol-dir", default="headline_preprocessed/volumes")
    ap.add_argument("--index", default="outputs/reports_mining/master_index_clean.csv")
    ap.add_argument("--val-split", default="outputs/splits/internal_val_split.csv")
    ap.add_argument("--metric-script", default="scripts/headline_metric.py")
    ap.add_argument("--limit", type=int, default=0, help="0 = all val studies")
    ap.add_argument("--max-new", type=int, default=300)
    ap.add_argument("--beams", type=int, default=1, help=">1 enables beam search")
    ap.add_argument("--out-dir", default="outputs/vlm")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vlm_dir = Path(args.vlm_dir)

    # ---- checkpoint ----
    proj_ck = torch.load(vlm_dir / f"projector_ep{args.epoch}.pt",
                         map_location="cpu", weights_only=False)
    pool_to = tuple(proj_ck["pool_to"])
    base_model = proj_ck["base_model"]
    print(f"epoch {args.epoch}  base {base_model}  pool_to {pool_to}")

    # ---- vision ----
    ck = torch.load(args.cnn, map_location="cpu", weights_only=False)
    cnn = Small3DCNN(n_out=len(ck["findings"]))
    cnn.load_state_dict(ck["state"]); cnn.to(dev).eval()

    # ---- LLM + LoRA ----
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    llm = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.bfloat16).to(dev)
    llm = PeftModel.from_pretrained(llm, vlm_dir / f"lora_ep{args.epoch}")
    llm.eval()
    hidden = llm.config.hidden_size

    projector = Projector(256, hidden).to(dev).to(torch.bfloat16)
    projector.load_state_dict(proj_ck["projector"])
    projector.eval()
    print("model loaded")

    # ---- data ----
    master = pd.read_csv(args.index)
    rep_map = dict(zip(master["StudyID"].astype(str), master["Report"].astype(str)))
    val_ids = [s for s in pd.read_csv(args.val_split)["StudyID"].astype(str)
               if s in rep_map]
    if args.limit:
        val_ids = val_ids[:args.limit]
    refs = [rep_map[s] for s in val_ids]
    print(f"generating for {len(val_ids)} studies "
          f"(beams={args.beams}, max_new={args.max_new})")

    emb_w = llm.get_input_embeddings()
    pre_ids = tok(f"<|im_start|>user\n{PROMPT}\n", add_special_tokens=False,
                  return_tensors="pt").input_ids.to(dev)
    post_ids = tok("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False,
                   return_tensors="pt").input_ids.to(dev)

    gens = []
    with torch.no_grad():
        for i, sid in enumerate(val_ids):
            arr = np.load(Path(args.vol_dir) / f"{sid}.npz")["x"].astype(np.float32) / 255.0
            vol = torch.from_numpy(arr).unsqueeze(0).to(dev)
            feat = cnn.spatial_features(vol)
            feat = torch.nn.functional.adaptive_avg_pool3d(feat, pool_to)
            B, C, d, h, w = feat.shape
            feat = feat.permute(0, 2, 3, 4, 1).reshape(B, d * h * w, C)
            img_tok = projector(feat.to(torch.bfloat16))

            inp = torch.cat([emb_w(pre_ids), img_tok, emb_w(post_ids)], dim=1)
            att = torch.ones(inp.shape[:2], dtype=torch.long, device=dev)
            out = llm.generate(
                inputs_embeds=inp, attention_mask=att,
                max_new_tokens=args.max_new,
                num_beams=args.beams,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id)
            text = tok.decode(out[0], skip_special_tokens=True).strip()
            gens.append(text)
            if (i + 1) % 25 == 0:
                print(f"  {i+1}/{len(val_ids)}", flush=True)

    pd.DataFrame({"study_id": val_ids, "report": gens}).to_csv(
        Path(args.out_dir) / f"generated_ep{args.epoch}.csv", index=False)

    # ---- GENERIC COLLAPSE CHECK ----
    print("\n" + "=" * 66)
    print("COLLAPSE CHECK  (is the model writing the same thing every time?)")
    print("=" * 66)
    uniq = len(set(gens))
    print(f"  unique outputs      : {uniq}/{len(gens)} "
          f"({100*uniq/len(gens):.0f}%)   [references: "
          f"{len(set(refs))}/{len(refs)}]")
    glen = np.array([len(g.split()) for g in gens])
    rlen = np.array([len(r.split()) for r in refs])
    print(f"  length  ours        : median {np.median(glen):.0f}  "
          f"IQR {np.percentile(glen,25):.0f}-{np.percentile(glen,75):.0f}")
    print(f"  length  references  : median {np.median(rlen):.0f}  "
          f"IQR {np.percentile(rlen,25):.0f}-{np.percentile(rlen,75):.0f}")

    spec = importlib.util.spec_from_file_location("hm", args.metric_script)
    hm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hm)
    hm._lazy_imports()
    scorer = hm.make_scorer()

    # self-similarity: sample random pairs of OUR outputs vs random pairs of refs
    rng = np.random.RandomState(0)
    n_pairs = min(300, len(gens) * 2)
    ia = rng.randint(0, len(gens), n_pairs); ib = rng.randint(0, len(gens), n_pairs)
    keep = ia != ib
    ia, ib = ia[keep], ib[keep]
    self_gen = hm.bertscore_f1(scorer, [gens[a] for a in ia], [gens[b] for b in ib]).mean()
    self_ref = hm.bertscore_f1(scorer, [refs[a] for a in ia], [refs[b] for b in ib]).mean()
    print(f"  self-similarity ours: {self_gen:.4f}")
    print(f"  self-similarity refs: {self_ref:.4f}")
    if self_gen > self_ref + 0.08:
        print("  *** WARNING: outputs are far more similar to each other than real")
        print("      reports are. The model has COLLAPSED toward boilerplate. ***")
    else:
        print("  -> diversity looks comparable to real reports. No collapse.")

    # ---- SCORE ----
    print("\n=== scoring against references ===")
    res = hm.evaluate(scorer, gens, refs)
    row = pd.DataFrame([dict(res, system=f"vlm_ep{args.epoch}")]).set_index("system")
    cols = ["Score", "BERTScore", "METEOR", "ROUGE-L", "BLEU-4", "n"]
    print(row[cols].round(4).to_string())
    row[cols].to_csv(Path(args.out_dir) / f"vlm_score_ep{args.epoch}.csv")

    print("\n" + "=" * 66)
    print(f"  VLM epoch {args.epoch}      : {res['Score']:.4f}")
    print(f"  retrieval baseline : 0.1935  (local, 400 studies)")
    print("=" * 66)
    if res["Score"] > 0.1935:
        print("*** GENERATION BEATS RETRIEVAL. Containerize this. ***")
    else:
        print("does not beat retrieval yet - try more epochs / beams / bigger model")

    print("\n--- example generation ---")
    print(f"GENERATED: {gens[0][:400]}")
    print(f"\nREFERENCE: {refs[0][:400]}")


if __name__ == "__main__":
    main()

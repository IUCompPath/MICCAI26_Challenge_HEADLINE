#!/usr/bin/env python3
"""
IMAGE ABLATION: does the VLM actually look at the scan?

THE PROBLEM
-----------
The trained VLM scores 0.2051 vs retrieval's 0.2102 on the same 100 studies -
competitive but not ahead. And its outputs are 4x more similar to EACH OTHER
than real reports are (self-sim 0.41 vs 0.11), despite greedy decoding, which
means different scans are producing near-identical text.

Two very different causes, two very different fixes:

  (A) The model IGNORES the image and just emits its language prior.
      -> fix the VISION pathway: unfreeze the CNN, more image tokens, a
         stronger projector, longer training.

  (B) The model USES the image but decoding/objective collapses it to the
      "average" report.
      -> fix the OBJECTIVE: entropy regularisation (the EAST trick that won
         RRG24), or sampling/MBR at decode time.

THE TEST
--------
Generate the same studies three ways:
    correct   - the study's own scan
    shuffled  - a DIFFERENT patient's scan
    zeroed    - no image signal at all

If score and text barely move between correct and shuffled, the image is doing
nothing (cause A). If they move a lot, vision matters (cause B).

Usage:
    python scripts/52_image_ablation.py --epoch 1 --limit 50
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
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--max-new", type=int, default=300)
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
    print(f"ablating on {n} studies")

    emb_w = llm.get_input_embeddings()
    pre_ids = tok(f"<|im_start|>user\n{PROMPT}\n", add_special_tokens=False,
                  return_tensors="pt").input_ids.to(dev)
    post_ids = tok("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False,
                   return_tensors="pt").input_ids.to(dev)

    def load_vol(sid):
        arr = np.load(Path(args.vol_dir) / f"{sid}.npz")["x"].astype(np.float32) / 255.0
        return torch.from_numpy(arr).unsqueeze(0).to(dev)

    def gen_one(vol_tensor, zero=False):
        with torch.no_grad():
            if zero:
                img_tok = torch.zeros(1, pool_to[0]*pool_to[1]*pool_to[2],
                                      llm.config.hidden_size,
                                      dtype=torch.bfloat16, device=dev)
            else:
                feat = cnn.spatial_features(vol_tensor)
                feat = torch.nn.functional.adaptive_avg_pool3d(feat, pool_to)
                B, C, d, h, w = feat.shape
                feat = feat.permute(0, 2, 3, 4, 1).reshape(B, d*h*w, C)
                img_tok = projector(feat.to(torch.bfloat16))
            inp = torch.cat([emb_w(pre_ids), img_tok, emb_w(post_ids)], dim=1)
            att = torch.ones(inp.shape[:2], dtype=torch.long, device=dev)
            out = llm.generate(inputs_embeds=inp, attention_mask=att,
                               max_new_tokens=args.max_new, num_beams=1,
                               do_sample=False, pad_token_id=tok.pad_token_id,
                               eos_token_id=tok.eos_token_id)
        return tok.decode(out[0], skip_special_tokens=True).strip()

    # shuffled pairing: study i gets study perm[i]'s scan (never its own)
    rng = np.random.RandomState(0)
    perm = rng.permutation(n)
    for i in range(n):
        if perm[i] == i:
            perm[i] = (i + 1) % n

    gens_correct, gens_shuffled, gens_zero = [], [], []
    for i, sid in enumerate(val_ids):
        gens_correct.append(gen_one(load_vol(sid)))
        gens_shuffled.append(gen_one(load_vol(val_ids[perm[i]])))
        gens_zero.append(gen_one(None, zero=True))
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{n}", flush=True)

    pd.DataFrame({"study_id": val_ids, "correct": gens_correct,
                  "shuffled": gens_shuffled, "zero": gens_zero}).to_csv(
        Path(args.out_dir) / f"ablation_ep{args.epoch}.csv", index=False)

    spec = importlib.util.spec_from_file_location("hm", args.metric_script)
    hm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hm)
    hm._lazy_imports()
    scorer = hm.make_scorer()

    print("\n" + "=" * 72)
    print("IMAGE ABLATION")
    print("=" * 72)
    rows = []
    for name, gens in [("correct", gens_correct), ("shuffled", gens_shuffled),
                       ("zeroed", gens_zero)]:
        r = hm.evaluate(scorer, gens, refs)
        r["variant"] = name
        r["unique"] = len(set(gens))
        rows.append(r)
        print(f"  {name:9s} Score={r['Score']:.4f}  unique={len(set(gens))}/{n}")

    df = pd.DataFrame(rows).set_index("variant")
    cols = ["Score", "BERTScore", "METEOR", "ROUGE-L", "BLEU-4", "unique", "n"]
    print()
    print(df[cols].round(4).to_string())

    # how much does the TEXT change when the image is wrong?
    print("\n=== text change when the image is swapped ===")
    sim_cs = hm.bertscore_f1(scorer, gens_correct, gens_shuffled).mean()
    sim_cz = hm.bertscore_f1(scorer, gens_correct, gens_zero).mean()
    print(f"  BERTScore(correct, shuffled) : {sim_cs:.4f}")
    print(f"  BERTScore(correct, zeroed)   : {sim_cz:.4f}")
    print("  (1.00 = identical text -> the image changed nothing)")

    drop = df.loc["correct", "Score"] - df.loc["shuffled", "Score"]
    print("\n" + "=" * 72)
    print("VERDICT")
    print("=" * 72)
    print(f"  score drop when image is wrong: {drop:+.4f}")
    if drop < 0.005 and sim_cs > 0.85:
        print("  => The model IGNORES the image. It learned the language prior only.")
        print("     FIX: strengthen the vision pathway - unfreeze the CNN, more")
        print("     image tokens, deeper projector, train longer.")
    elif drop < 0.005:
        print("  => Wrong images barely hurt the score, but the text does change.")
        print("     Vision is weakly used. FIX: strengthen vision AND consider")
        print("     entropy regularisation.")
    else:
        print("  => The model USES the image (wrong image hurts the score).")
        print("     The collapse is a decoding/objective issue.")
        print("     FIX: entropy regularisation (EAST), or sampling + MBR.")

    print("\n--- same study, three inputs ---")
    print(f"CORRECT : {gens_correct[0][:220]}")
    print(f"SHUFFLED: {gens_shuffled[0][:220]}")
    print(f"ZEROED  : {gens_zero[0][:220]}")


if __name__ == "__main__":
    main()

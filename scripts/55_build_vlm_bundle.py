#!/usr/bin/env python3
"""
Build the model bundle for the ENSEMBLE container (retrieval + generation).

WHAT THE CONTAINER WILL DO
    scan -> CNN -> (a) embedding  -> retrieve top-K real reports
                   (b) spatial tokens -> VLM -> generate 1 report
         -> BERTScore consensus over K+1 candidates -> emit the winner

Measured on 100 studies: retrieval 0.2102, generation 0.2051, ensemble 0.2183.

TWO DECISIONS BAKED IN HERE
---------------------------
1. MERGE the LoRA into the base weights. Shipping the adapter would make the
   container depend on matching peft/transformers versions - and we trained on
   transformers 5.13.1 while the container pins 4.44.2. Merging removes peft
   from the container entirely and eliminates adapter-format risk.

2. Save fp16, NOT bf16. The T4 is Turing (compute 7.5); bf16 needs Ampere (8.0+).
   We trained in bf16, so we convert here - and then VERIFY the fp16 model still
   generates coherent text before packaging, since bf16->fp16 narrows range.

Bundle contents (~4.6 GB):
    vlm/                 merged Qwen, fp16
    projector.pt         CNN->LLM projector + pool_to
    findings_cnn.pt      frozen vision encoder
    train_pool.npz       retrieval embeddings + centering
    train_reports.json   16,468 candidate reports
    roberta-large/       BERTScore model (offline)

Usage:
    python scripts/55_build_vlm_bundle.py --epoch 1 --out vlm_bundle
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm-dir", default="outputs/vlm")
    ap.add_argument("--epoch", type=int, default=1)
    ap.add_argument("--cnn", default="outputs/classifier/findings_cnn.pt")
    ap.add_argument("--train-emb", default="outputs/classifier/findings_embeddings.npz")
    ap.add_argument("--master-index", default="outputs/reports_mining/master_index_clean.csv")
    ap.add_argument("--roberta-src", default="model_bundle/roberta-large")
    ap.add_argument("--out", default="vlm_bundle")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    vlm_dir = Path(args.vlm_dir)

    # ---- 1. merge LoRA into base, convert to fp16 ----
    proj_ck = torch.load(vlm_dir / f"projector_ep{args.epoch}.pt",
                         map_location="cpu", weights_only=False)
    base_model = proj_ck["base_model"]
    pool_to = tuple(proj_ck["pool_to"])
    print(f"base model: {base_model}   pool_to: {pool_to}")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    print("loading base + adapter ...")
    tok = AutoTokenizer.from_pretrained(base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.float32)
    merged = PeftModel.from_pretrained(base, vlm_dir / f"lora_ep{args.epoch}")
    print("merging LoRA into base weights ...")
    merged = merged.merge_and_unload()
    merged = merged.half()              # fp16 for the T4 (Turing has no bf16)
    merged.config.torch_dtype = "float16"

    vlm_out = out / "vlm"
    merged.save_pretrained(vlm_out, safe_serialization=True)
    tok.save_pretrained(vlm_out)
    print(f"  saved merged fp16 VLM -> {vlm_out}")

    # ---- 2. VERIFY the fp16 merged model still generates sensibly ----
    print("\nverifying fp16 merged model generates coherent text ...")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = merged.to(dev).eval()

    class Projector(torch.nn.Module):
        def __init__(self, in_dim, out_dim, hidden=2048):
            super().__init__()
            self.net = torch.nn.Sequential(
                torch.nn.Linear(in_dim, hidden), torch.nn.GELU(),
                torch.nn.Linear(hidden, out_dim))
            self.norm = torch.nn.LayerNorm(out_dim)
        def forward(self, x):
            return self.norm(self.net(x))

    proj = Projector(256, m.config.hidden_size)
    proj.load_state_dict(proj_ck["projector"])
    proj = proj.half().to(dev).eval()

    PROMPT = ("You are a neuroradiologist. Write the radiology report for this "
              "non-contrast head CT.")
    emb_w = m.get_input_embeddings()
    pre = tok(f"<|im_start|>user\n{PROMPT}\n", add_special_tokens=False,
              return_tensors="pt").input_ids.to(dev)
    post = tok("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False,
               return_tensors="pt").input_ids.to(dev)
    n_img = pool_to[0] * pool_to[1] * pool_to[2]
    # random image tokens just to confirm the plumbing + fp16 numerics work
    fake = torch.randn(1, n_img, 256, device=dev, dtype=torch.float16) * 0.5
    with torch.no_grad():
        img_tok = proj(fake)
        inp = torch.cat([emb_w(pre), img_tok, emb_w(post)], dim=1)
        att = torch.ones(inp.shape[:2], dtype=torch.long, device=dev)
        o = m.generate(inputs_embeds=inp, attention_mask=att, max_new_tokens=60,
                       do_sample=False, pad_token_id=tok.pad_token_id,
                       eos_token_id=tok.eos_token_id)
    sample = tok.decode(o[0], skip_special_tokens=True).strip()
    print(f"  fp16 sample output: {sample[:200]}")
    if len(sample) < 20 or "nan" in sample.lower():
        print("  *** WARNING: fp16 output looks degenerate. Check bf16->fp16 "
              "conversion before trusting this bundle. ***")
    else:
        print("  fp16 generation looks healthy.")
    merged.to("cpu")

    # ---- 3. projector + vision encoder ----
    torch.save({"projector": proj_ck["projector"], "pool_to": pool_to},
               out / "projector.pt")
    shutil.copy(args.cnn, out / "findings_cnn.pt")
    print(f"\nsaved projector.pt and findings_cnn.pt")

    # ---- 4. retrieval pool ----
    z = np.load(args.train_emb, allow_pickle=True)
    emb = z["X"].astype(np.float32)
    sids = np.array([str(s) for s in z["study_id"]])
    master = pd.read_csv(args.master_index)
    rep_map = dict(zip(master["StudyID"].astype(str), master["Report"].astype(str)))
    keep = np.array([s in rep_map and rep_map[s] != "" for s in sids])
    emb, sids = emb[keep], sids[keep]
    reports = [rep_map[s] for s in sids]
    center = emb.mean(0, keepdims=True).astype(np.float32)
    np.savez_compressed(out / "train_pool.npz", emb=emb, center=center,
                        study_id=np.array(sids, dtype=object))
    with open(out / "train_reports.json", "w", encoding="utf-8") as f:
        json.dump({"study_id": list(sids), "report": reports}, f, ensure_ascii=False)
    print(f"saved retrieval pool: {len(reports)} reports, emb {emb.shape}")

    # ---- 5. roberta for BERTScore ----
    rob_src = Path(args.roberta_src)
    if rob_src.exists():
        shutil.copytree(rob_src, out / "roberta-large", dirs_exist_ok=True)
        need = ["vocab.json", "merges.txt", "model.safetensors", "config.json"]
        missing = [f for f in need if not (out / "roberta-large" / f).exists()]
        if missing:
            print(f"  *** WARNING: roberta missing {missing} - offline BERTScore "
                  f"will fail in the container ***")
        else:
            print("copied roberta-large (vocab.json + merges.txt present)")
    else:
        print(f"  *** WARNING: {rob_src} not found - copy roberta-large manually ***")

    # ---- summary ----
    total = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print("\n=== bundle ===")
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.stat().st_size > 5e6:
            print(f"  {p.stat().st_size/1e6:8.1f} MB  {p.relative_to(out)}")
    print(f"  {'-'*40}\n  {total:8.1f} MB  TOTAL")
    print(f"\nbundle at {out.resolve()}")
    print("Next: tar it ->  tar -czf vlm_model.tar.gz -C vlm_bundle .")


if __name__ == "__main__":
    main()

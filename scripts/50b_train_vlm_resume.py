#!/usr/bin/env python3
"""
GAP 4: vision-language generation.  CNN spatial features -> projector -> Qwen (LoRA).

WHY GENERATION
--------------
Retrieval is capped: 7 independent attacks all stuck at ~0.1935 local / 0.2400
official, because a retrieved report can only ever be some OTHER patient's text.
The sanity-check leaderboard confirms the teams above us are generating
("head ct lora", "Stacked fp16 merged model"). Generation is the only route to
text that is BOTH house-style AND specific to this scan.

ARCHITECTURE
------------
    soft-tissue volume [3,32,224,224]
      -> findings CNN (FROZEN - already detects hemorrhage AUC .90 / infarct .84)
      -> layer-4 feature map [256, 2, 14, 14]
      -> adaptive pool -> [256, 2, 8, 8] = 128 spatial tokens
      -> projector (trainable MLP) -> 128 tokens x 1536
      -> spliced into Qwen2.5-1.5B's embedding stream
      -> LoRA-adapted Qwen generates the report

THREE DELIBERATE CHOICES
  1. FREEZE the CNN. It already encodes findings well and we have limited data;
     joint training would likely destroy that signal.
  2. SPATIAL tokens, not the pooled 256-d vector we use for retrieval. You
     cannot write "left frontal hematoma" from a single global vector.
  3. Train on the FULL report text, so the model learns house style - the
     section headers, the prior-comparison sentences (which we PROVED are house
     style, not noise), the phrasing conventions. That is what BERTScore rewards.

Loss is next-token prediction on the REPORT tokens only; image and prompt
positions are masked out with -100.

Usage:
    # verify shapes + a few steps first (minutes)
    python scripts/50_train_vlm.py --smoke

    # real run
    python scripts/50_train_vlm.py --epochs 2 --batch 2 --accum 8
"""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

print(f"[startup] cuda: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"[startup] gpu: {torch.cuda.get_device_name(0)}")

FINDINGS = ["hemorrhage", "infarct", "midline_shift"]
PROMPT = ("You are a neuroradiologist. Write the radiology report for this "
          "non-contrast head CT.")


# ── frozen vision encoder (must match the trained checkpoint exactly) ──────────
class Small3DCNN(nn.Module):
    def __init__(self, n_out=3, width=32):
        super().__init__()
        def block(ci, co):
            return nn.Sequential(
                nn.Conv3d(ci, co, 3, padding=1), nn.BatchNorm3d(co), nn.GELU(),
                nn.Conv3d(co, co, 3, padding=1), nn.BatchNorm3d(co), nn.GELU(),
                nn.MaxPool3d(2))
        self.stem = block(3, width)
        self.b2 = block(width, width * 2)
        self.b3 = block(width * 2, width * 4)
        self.b4 = block(width * 4, width * 8)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool3d(1), nn.Flatten(),
            nn.Linear(width * 8, 256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, n_out))

    def spatial_features(self, x):
        """[B,3,32,224,224] -> [B,256,2,14,14]  (before any pooling)"""
        x = self.stem(x); x = self.b2(x); x = self.b3(x); x = self.b4(x)
        return x


class Projector(nn.Module):
    """CNN channel dim -> LLM hidden dim, per spatial token."""

    def __init__(self, in_dim, out_dim, hidden=2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(),
            nn.Linear(hidden, out_dim))
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x):
        return self.norm(self.net(x))


class VLMDataset(Dataset):
    def __init__(self, study_ids, reports, vol_dir, augment=False):
        self.ids = study_ids
        self.reports = reports
        self.vol_dir = Path(vol_dir)
        self.augment = augment

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        sid = self.ids[i]
        arr = np.load(self.vol_dir / f"{sid}.npz")["x"].astype(np.float32) / 255.0
        if self.augment and np.random.rand() < 0.5:
            arr = arr[:, :, :, ::-1].copy()
        return torch.from_numpy(arr), self.reports[i]


def collate_vlm(batch):
    return torch.stack([x[0] for x in batch]), [x[1] for x in batch]


def build_batch(vols, reports, tok, llm, cnn, projector, pool_to, device, max_len=320):
    """Assemble inputs_embeds = [prompt tokens][image tokens][report tokens]
    with labels masked to the report only."""
    B = vols.shape[0]

    # vision -> tokens
    with torch.no_grad():
        feat = cnn.spatial_features(vols.to(device))              # [B,256,2,14,14]
    feat = torch.nn.functional.adaptive_avg_pool3d(feat, pool_to)  # [B,256,d,h,w]
    B_, C, d, h, w = feat.shape
    feat = feat.permute(0, 2, 3, 4, 1).reshape(B_, d * h * w, C)   # [B,T,256]
    img_tok = projector(feat.to(projector.net[0].weight.dtype))    # [B,T,H]
    n_img = img_tok.shape[1]

    emb_w = llm.get_input_embeddings()

    # text pieces
    pre_ids = tok(f"<|im_start|>user\n{PROMPT}\n", add_special_tokens=False,
                  return_tensors="pt").input_ids.to(device)
    post_ids = tok("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False,
                   return_tensors="pt").input_ids.to(device)

    seqs, labels = [], []
    for b in range(B):
        rep_ids = tok(reports[b] + tok.eos_token, add_special_tokens=False,
                      truncation=True, max_length=max_len,
                      return_tensors="pt").input_ids.to(device)
        pre_e = emb_w(pre_ids)[0]
        post_e = emb_w(post_ids)[0]
        rep_e = emb_w(rep_ids)[0]
        seq = torch.cat([pre_e, img_tok[b], post_e, rep_e], dim=0)
        lab = torch.cat([
            torch.full((pre_e.shape[0] + n_img + post_e.shape[0],), -100,
                       dtype=torch.long, device=device),
            rep_ids[0]], dim=0)
        seqs.append(seq); labels.append(lab)

    L = max(s.shape[0] for s in seqs)
    H = seqs[0].shape[1]
    inp = torch.zeros(B, L, H, dtype=seqs[0].dtype, device=device)
    lab = torch.full((B, L), -100, dtype=torch.long, device=device)
    att = torch.zeros(B, L, dtype=torch.long, device=device)
    for b, (s, l) in enumerate(zip(seqs, labels)):
        inp[b, :s.shape[0]] = s
        lab[b, :l.shape[0]] = l
        att[b, :s.shape[0]] = 1
    return inp, att, lab, n_img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--cnn", default="outputs/classifier/findings_cnn.pt")
    ap.add_argument("--vol-dir", default="headline_preprocessed/volumes")
    ap.add_argument("--index", default="outputs/reports_mining/master_index_clean.csv")
    ap.add_argument("--train-split", default="outputs/splits/internal_train_split.csv")
    ap.add_argument("--val-split", default="outputs/splits/internal_val_split.csv")
    ap.add_argument("--out-dir", default="outputs/vlm")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--pool-d", type=int, default=2)
    ap.add_argument("--pool-hw", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--epoch-offset", type=int, default=0)
    ap.add_argument("--resume", default="",
                    help="epoch dir to resume from, e.g. outputs/vlm/lora_ep1")
    ap.add_argument("--resume-proj", default="",
                    help="projector checkpoint to resume from")
    ap.add_argument("--smoke", action="store_true",
                    help="verify shapes + a few steps on a handful of samples")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    pool_to = (args.pool_d, args.pool_hw, args.pool_hw)
    n_tokens = args.pool_d * args.pool_hw * args.pool_hw
    print(f"image tokens per study: {n_tokens}")

    # ---- data ----
    master = pd.read_csv(args.index)
    rep_map = dict(zip(master["StudyID"].astype(str), master["Report"].astype(str)))
    tr_ids = [s for s in pd.read_csv(args.train_split)["StudyID"].astype(str)
              if s in rep_map]
    va_ids = [s for s in pd.read_csv(args.val_split)["StudyID"].astype(str)
              if s in rep_map]
    if args.smoke:
        tr_ids, va_ids = tr_ids[:8], va_ids[:4]
    print(f"train {len(tr_ids)}  val {len(va_ids)}")

    tr_ds = VLMDataset(tr_ids, [rep_map[s] for s in tr_ids], args.vol_dir, augment=True)
    tr_dl = DataLoader(tr_ds, batch_size=args.batch, shuffle=True,
                       num_workers=0 if args.smoke else args.workers,
                       pin_memory=True, drop_last=True,
                       collate_fn=collate_vlm)

    # ---- frozen vision encoder ----
    ck = torch.load(args.cnn, map_location="cpu", weights_only=False)
    cnn = Small3DCNN(n_out=len(ck["findings"]))
    cnn.load_state_dict(ck["state"])
    cnn.to(dev).eval()
    for p in cnn.parameters():
        p.requires_grad = False
    print(f"frozen CNN loaded (findings: {ck['findings']})")

    # ---- LLM + LoRA ----
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    print(f"loading {args.base_model} ...")
    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    llm = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, device_map=None).to(dev)
    llm.config.use_cache = False
    hidden = llm.config.hidden_size
    print(f"  hidden size: {hidden}")

    lcfg = LoraConfig(
        r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
        bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"])
    if args.resume:
        from peft import PeftModel
        print(f"RESUMING from {args.resume}")
        llm = PeftModel.from_pretrained(llm, args.resume, is_trainable=True)
    else:
        llm = get_peft_model(llm, lcfg)
    llm.print_trainable_parameters()

    projector = Projector(256, hidden).to(dev).to(torch.bfloat16)
    if args.resume_proj:
        _pc = torch.load(args.resume_proj, map_location="cpu", weights_only=False)
        projector.load_state_dict(_pc["projector"])
        print(f"RESUMED projector from {args.resume_proj}")

    params = list(projector.parameters()) + \
        [p for p in llm.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params if p.requires_grad)
    print(f"trainable params (projector + LoRA): {n_train/1e6:.1f}M")

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    steps_per_epoch = max(1, len(tr_dl) // args.accum)
    total_steps = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=max(1, total_steps), pct_start=0.05)

    # ---- smoke test ----
    if args.smoke:
        print("\n=== SMOKE TEST ===")
        vols, reps = next(iter(tr_dl))
        print(f"  volume batch: {tuple(vols.shape)}")
        inp, att, lab, n_img = build_batch(vols, reps, tok, llm, cnn, projector,
                                           pool_to, dev)
        print(f"  image tokens: {n_img}")
        print(f"  inputs_embeds: {tuple(inp.shape)}")
        print(f"  attention_mask: {tuple(att.shape)}  labels: {tuple(lab.shape)}")
        n_sup = int((lab != -100).sum())
        print(f"  supervised (report) tokens: {n_sup} of {lab.numel()} "
              f"({100*n_sup/lab.numel():.0f}%)")
        assert n_sup > 0, "no supervised tokens - label masking is wrong"
        out = llm(inputs_embeds=inp, attention_mask=att, labels=lab)
        print(f"  initial loss: {out.loss.item():.4f}  "
              f"(random ~= ln(vocab) = {math.log(len(tok)):.1f})")
        print("\n  running 3 optimizer steps to confirm the loss moves...")
        for step in range(3):
            vols, reps = next(iter(tr_dl))
            inp, att, lab, _ = build_batch(vols, reps, tok, llm, cnn, projector,
                                           pool_to, dev)
            loss = llm(inputs_embeds=inp, attention_mask=att, labels=lab).loss
            loss.backward()
            opt.step(); opt.zero_grad()
            print(f"    step {step+1}: loss {loss.item():.4f}")
        print(f"\n  peak GPU memory: {torch.cuda.max_memory_allocated()/1e9:.1f} GB")
        print("\n=== SMOKE TEST PASSED - architecture works. ===")
        print("Next: run without --smoke to train for real.")
        return

    # ---- training ----
    print(f"\ntraining {args.epochs} epochs, "
          f"effective batch {args.batch * args.accum}")
    llm.train(); projector.train()
    gstep = 0
    for ep in range(args.epochs):
        run_loss, nb = 0.0, 0
        for it, (vols, reps) in enumerate(tr_dl):
            inp, att, lab, _ = build_batch(vols, reps, tok, llm, cnn, projector,
                                           pool_to, dev)
            loss = llm(inputs_embeds=inp, attention_mask=att, labels=lab).loss
            (loss / args.accum).backward()
            run_loss += loss.item(); nb += 1
            if (it + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(); gstep += 1
                if gstep % 20 == 0:
                    print(f"  ep{ep} step {gstep}/{total_steps} "
                          f"loss {run_loss/max(1,nb):.4f} "
                          f"lr {sched.get_last_lr()[0]:.2e}", flush=True)
                    run_loss, nb = 0.0, 0
        # save each epoch
        llm.save_pretrained(out_dir / f"lora_ep{ep + args.epoch_offset}")
        torch.save({"projector": projector.state_dict(),
                    "pool_to": pool_to, "base_model": args.base_model},
                   out_dir / f"projector_ep{ep + args.epoch_offset}.pt")
        print(f"saved epoch {ep} -> {out_dir}")

    print("\n=== training done. Next: generate on the val split and score. ===")


if __name__ == "__main__":
    main()

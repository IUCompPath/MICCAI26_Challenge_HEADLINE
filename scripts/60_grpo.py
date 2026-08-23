#!/usr/bin/env python3
"""
GRPO: optimize the ACTUAL challenge metric, not next-token likelihood.

WHY THIS AND NOT MORE SFT
SFT maximizes the likelihood of the reference tokens. That is a proxy: a good
paraphrase is penalized, a bland-but-likely sentence is rewarded. GRPO optimizes
the metric we are actually scored on. e-Health CSIRO won BioNLP RRG24 with
exactly this idea (self-critical sequence training on the target metric).

THE ALGORITHM (no value network - that is the "group" trick)
  1. for each scan, sample G completions
  2. score each with the real metric -> reward R_i
  3. advantage A_i = (R_i - mean_group) / std_group
  4. loss = -mean_i A_i * mean_t logprob(token_t)   [length-normalized]
  5. + entropy bonus, to stop the policy collapsing onto safe boilerplate

THE ARCHITECTURAL WRINKLE
Our model runs on inputs_embeds (image tokens spliced between text embeds), and
generate() with inputs_embeds returns ONLY the new tokens. So to get log-probs we
must re-embed the completions, concatenate to the prompt embeds, forward again,
and align logits to completion positions. Logits at position i predict token i+1,
so completion token t (absolute position P+t) is predicted by logits[P+t-1].
That off-by-one is the most likely bug, so the smoke test checks it directly.

KNOWN FAILURE MODE: reward hacking. The policy finds generic phrasing that scores
adequately and collapses onto it. We watch generation length and diversity every
few steps, and the entropy bonus pushes against it.

Usage:
    python scripts/60_grpo.py --smoke            # validate, ~5 min
    python scripts/60_grpo.py --steps 300        # real run
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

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
        self.stem = block(3, width); self.b2 = block(width, width*2)
        self.b3 = block(width*2, width*4); self.b4 = block(width*4, width*8)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool3d(1), nn.Flatten(),
            nn.Linear(width*8, 256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, n_out))

    def spatial_features(self, x):
        x = self.stem(x); x = self.b2(x); x = self.b3(x); return self.b4(x)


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
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--lora", default="outputs/vlm/lora_ep1")
    ap.add_argument("--projector", default="outputs/vlm/projector_ep1.pt")
    ap.add_argument("--cnn", default="outputs/classifier/findings_cnn.pt")
    ap.add_argument("--vol-dir", default="headline_preprocessed/volumes")
    ap.add_argument("--index", default="outputs/reports_mining/master_index_clean.csv")
    ap.add_argument("--train-split", default="outputs/splits/internal_train_split.csv")
    ap.add_argument("--metric-script", default="scripts/headline_metric.py")
    ap.add_argument("--out-dir", default="outputs/vlm_grpo")
    ap.add_argument("--group", type=int, default=4, help="samples per scan (G)")
    ap.add_argument("--scans-per-step", type=int, default=2)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--max-new", type=int, default=280)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--entropy-coef", type=float, default=0.01)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    dev = torch.device("cuda")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    # ---- data ----
    master = pd.read_csv(args.index)
    rep_map = dict(zip(master["StudyID"].astype(str), master["Report"].astype(str)))
    ids = [s for s in pd.read_csv(args.train_split)["StudyID"].astype(str)
           if s in rep_map]
    print(f"{len(ids)} training scans available")

    # ---- models ----
    ck = torch.load(args.cnn, map_location="cpu", weights_only=False)
    cnn = Small3DCNN(n_out=len(ck["findings"]))
    cnn.load_state_dict(ck["state"]); cnn.to(dev).eval()
    for p in cnn.parameters():
        p.requires_grad = False

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16).to(dev)
    base.config.use_cache = True
    llm = PeftModel.from_pretrained(base, args.lora, is_trainable=True)
    hidden = llm.config.hidden_size

    pck = torch.load(args.projector, map_location="cpu", weights_only=False)
    projector = Projector(256, hidden).to(dev).to(torch.bfloat16)
    projector.load_state_dict(pck["projector"])
    pool_to = tuple(pck["pool_to"])
    print(f"loaded policy from {args.lora}, pool_to={pool_to}")

    params = list(projector.parameters()) + [p for p in llm.parameters()
                                             if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    emb_w = llm.get_input_embeddings()
    pre_ids = tok(f"<|im_start|>user\n{PROMPT}\n", add_special_tokens=False,
                  return_tensors="pt").input_ids.to(dev)
    post_ids = tok("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False,
                   return_tensors="pt").input_ids.to(dev)

    spec = importlib.util.spec_from_file_location("hm", args.metric_script)
    hm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hm)
    hm._lazy_imports()
    scorer = hm.make_scorer()

    def reward(texts, refs):
        """The actual challenge metric."""
        b = hm.bertscore_f1(scorer, texts, refs)
        m = hm.meteor(texts, refs); r = hm.rouge_l(texts, refs)
        bl = hm.bleu4(texts, refs)
        return 0.70*b + 0.30*(m + r + bl)/3.0

    def prompt_embeds(sid):
        a = np.load(Path(args.vol_dir)/f"{sid}.npz")["x"].astype(np.float32)/255.
        v = torch.from_numpy(a).unsqueeze(0).to(dev)
        with torch.no_grad():
            f = cnn.spatial_features(v)
            f = torch.nn.functional.adaptive_avg_pool3d(f, pool_to)
            b, c, d, h, w = f.shape
            f = f.permute(0, 2, 3, 4, 1).reshape(b, d*h*w, c)
        it = projector(f.to(torch.bfloat16))          # keeps grad
        return torch.cat([emb_w(pre_ids), it, emb_w(post_ids)], dim=1)

    rng = np.random.RandomState(0)
    n_steps = 3 if args.smoke else args.steps
    n_scans = 2 if args.smoke else args.scans_per_step
    G = args.group

    print(f"\nGRPO: {n_steps} steps, {n_scans} scans/step, G={G} samples/scan, "
          f"lr={args.lr}, entropy={args.entropy_coef}")
    if args.smoke:
        print("SMOKE MODE - validating the pieces most likely to be wrong\n")

    hist = []
    for step in range(n_steps):
        batch_ids = [ids[i] for i in rng.randint(0, len(ids), n_scans)]
        step_rewards, step_losses, gen_lens = [], [], []
        opt.zero_grad()

        for sid in batch_ids:
            ref = rep_map[sid]
            pe = prompt_embeds(sid)                       # [1,P,H] with grad
            P = pe.shape[1]

            # ---- sample G completions ----
            with torch.no_grad():
                pe_rep = pe.detach().repeat(G, 1, 1)
                att = torch.ones(pe_rep.shape[:2], dtype=torch.long, device=dev)
                out = llm.generate(inputs_embeds=pe_rep, attention_mask=att,
                                   max_new_tokens=args.max_new, do_sample=True,
                                   temperature=args.temperature, top_p=0.95,
                                   num_beams=1, pad_token_id=tok.pad_token_id,
                                   eos_token_id=tok.eos_token_id)
            comp_ids = out                                 # [G, T] new tokens only
            texts = tok.batch_decode(comp_ids, skip_special_tokens=True)
            texts = [t.strip() for t in texts]
            gen_lens += [len(t.split()) for t in texts]

            # ---- rewards + group-normalized advantages ----
            R = reward(texts, [ref]*G)
            step_rewards += R.tolist()
            A = (R - R.mean()) / (R.std() + 1e-6)
            A_t = torch.tensor(A, dtype=torch.bfloat16, device=dev)

            # ---- log-probs of the sampled completions ----
            comp_emb = emb_w(comp_ids)                     # [G,T,H]
            seq = torch.cat([pe.repeat(G, 1, 1), comp_emb], dim=1)
            att2 = torch.ones(seq.shape[:2], dtype=torch.long, device=dev)
            logits = llm(inputs_embeds=seq, attention_mask=att2).logits
            # logits[:, i] predicts token i+1, so completion token t is at P+t
            # and predicted by logits[:, P+t-1]
            sl = logits[:, P-1:-1, :]                      # [G,T,V]
            logp = F.log_softmax(sl.float(), dim=-1)
            tok_lp = logp.gather(-1, comp_ids.unsqueeze(-1)).squeeze(-1)  # [G,T]

            mask = (comp_ids != tok.pad_token_id).float()
            if mask.sum() == 0:
                continue
            seq_lp = (tok_lp * mask).sum(1) / mask.sum(1).clamp(min=1)

            ent = -(logp.exp() * logp).sum(-1)
            ent = (ent * mask).sum(1) / mask.sum(1).clamp(min=1)

            loss = -(A_t.float() * seq_lp).mean() - args.entropy_coef * ent.mean()
            (loss / n_scans).backward()
            step_losses.append(float(loss))

            if args.smoke:
                print(f"  scan {sid}")
                print(f"    rewards      : {np.round(R, 4).tolist()}")
                print(f"    reward spread: {R.std():.4f}  "
                      f"{'OK' if R.std() > 1e-4 else '*** ZERO - no signal ***'}")
                print(f"    advantages   : {np.round(A, 3).tolist()}  "
                      f"(sum {A.sum():+.3f}, should be ~0)")
                print(f"    prompt len P={P}, completion T={comp_ids.shape[1]}, "
                      f"logits slice {tuple(sl.shape)}")
                print(f"    mean logprob : {float(seq_lp.mean()):.4f}  "
                      f"{'OK' if float(seq_lp.mean()) < 0 else '*** should be negative ***'}")
                print(f"    entropy      : {float(ent.mean()):.4f}")
                print(f"    loss         : {float(loss):+.4f}")
                print(f"    gen words    : {[len(t.split()) for t in texts]}")

        torch.nn.utils.clip_grad_norm_(params, 1.0)

        if args.smoke:
            gn = sum((p.grad.norm().item()**2) for p in params
                     if p.grad is not None) ** 0.5
            print(f"  grad norm: {gn:.4f}  "
                  f"{'OK - gradients flow' if gn > 1e-8 else '*** ZERO GRAD ***'}")
        opt.step()

        mr = float(np.mean(step_rewards))
        hist.append(mr)
        if args.smoke or step % 10 == 0:
            print(f"step {step:4d} | reward {mr:.4f} | loss "
                  f"{np.mean(step_losses):+.4f} | gen words "
                  f"{int(np.median(gen_lens))}", flush=True)

        if not args.smoke and (step+1) % args.save_every == 0:
            llm.save_pretrained(out_dir/f"lora_step{step+1}")
            torch.save({"projector": projector.state_dict(), "pool_to": pool_to,
                        "base_model": args.base_model},
                       out_dir/f"projector_step{step+1}.pt")
            print(f"  saved checkpoint at step {step+1}")

    if args.smoke:
        print("\n=== SMOKE TEST COMPLETE ===")
        print("Check above: reward spread non-zero, advantages sum ~0,")
        print("log-probs negative, grad norm non-zero. If all OK, scale up.")
    else:
        llm.save_pretrained(out_dir/"lora_final")
        torch.save({"projector": projector.state_dict(), "pool_to": pool_to,
                    "base_model": args.base_model}, out_dir/"projector_final.pt")
        k = max(1, len(hist)//10)
        print(f"\nreward: first {np.mean(hist[:k]):.4f} -> "
              f"last {np.mean(hist[-k:]):.4f}")
        print(f"saved -> {out_dir}")


if __name__ == "__main__":
    main()

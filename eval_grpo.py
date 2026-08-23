import sys, json, importlib.util
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn

CKPT = sys.argv[1]                      # e.g. outputs/vlm_grpo/lora_step100
PROJ = sys.argv[2]                      # e.g. outputs/vlm_grpo/projector_step100.pt
dev = 'cuda'
PROMPT = ("You are a neuroradiologist. Write the radiology report for this "
          "non-contrast head CT.")

class CNN(nn.Module):
    def __init__(s, n=3, w=32):
        super().__init__()
        def b(a, c):
            return nn.Sequential(nn.Conv3d(a,c,3,padding=1), nn.BatchNorm3d(c), nn.GELU(),
                                 nn.Conv3d(c,c,3,padding=1), nn.BatchNorm3d(c), nn.GELU(),
                                 nn.MaxPool3d(2))
        s.stem=b(3,w); s.b2=b(w,w*2); s.b3=b(w*2,w*4); s.b4=b(w*4,w*8)
        s.head=nn.Sequential(nn.AdaptiveAvgPool3d(1), nn.Flatten(),
                             nn.Linear(w*8,256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256,n))
    def sf(s,x):
        x=s.stem(x); x=s.b2(x); x=s.b3(x); return s.b4(x)

class Proj(nn.Module):
    def __init__(s,i,o,h=2048):
        super().__init__()
        s.net=nn.Sequential(nn.Linear(i,h), nn.GELU(), nn.Linear(h,o)); s.norm=nn.LayerNorm(o)
    def forward(s,x): return s.norm(s.net(x))

c = np.load('outputs/cache/findonly_p80_sub100.npz', allow_pickle=True)
P = int(c['pool']); GB = c['GB']
sids = [str(x) for x in c['val_sids']]
refs = [str(x) for x in c['val_reports']]
pools = [json.loads(s) for s in c['pool_reports']]
clen = c['cand_len']

ck = torch.load('outputs/classifier/findings_cnn.pt', map_location='cpu', weights_only=False)
cnn = CNN(n=len(ck['findings'])); cnn.load_state_dict(ck['state']); cnn.to(dev).eval()

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
tok = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-1.5B-Instruct')
if tok.pad_token is None: tok.pad_token = tok.eos_token
llm = AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-1.5B-Instruct',
                                           torch_dtype=torch.bfloat16).to(dev)
llm = PeftModel.from_pretrained(llm, CKPT); llm.eval()
pc = torch.load(PROJ, map_location='cpu', weights_only=False)
proj = Proj(256, llm.config.hidden_size); proj.load_state_dict(pc['projector'])
proj = proj.to(dev).to(torch.bfloat16).eval()
pool_to = tuple(pc['pool_to'])
print('loaded', CKPT)

e = llm.get_input_embeddings()
pre = e(tok(f"<|im_start|>user\n{PROMPT}\n", add_special_tokens=False,
            return_tensors='pt').input_ids.to(dev))
post = e(tok("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False,
             return_tensors='pt').input_ids.to(dev))

gens = []
for i, sid in enumerate(sids):
    a = np.load(f'headline_preprocessed/volumes/{sid}.npz')['x'].astype(np.float32)/255.
    v = torch.from_numpy(a).unsqueeze(0).to(dev)
    with torch.no_grad():
        f = cnn.sf(v); f = torch.nn.functional.adaptive_avg_pool3d(f, pool_to)
        b,ch,d,h,w = f.shape; f = f.permute(0,2,3,4,1).reshape(b,d*h*w,ch)
        inp = torch.cat([pre, proj(f.to(torch.bfloat16)), post], dim=1)
        at = torch.ones(inp.shape[:2], dtype=torch.long, device=dev)
        o = llm.generate(inputs_embeds=inp, attention_mask=at, max_new_tokens=300,
                         num_beams=1, do_sample=False, pad_token_id=tok.pad_token_id,
                         eos_token_id=tok.eos_token_id)
    gens.append(tok.decode(o[0], skip_special_tokens=True).strip())
    if (i+1) % 25 == 0: print(' ', i+1, '/', len(sids), flush=True)

spec = importlib.util.spec_from_file_location('hm', 'scripts/headline_metric.py')
hm = importlib.util.module_from_spec(spec); spec.loader.exec_module(hm)
hm._lazy_imports(); sc = hm.make_scorer()

med = int(np.median([len(g.split()) for g in gens]))
gen_only = hm.evaluate(sc, gens, refs)

picks, npick = [], 0
for i in range(len(sids)):
    texts = pools[i] + [gens[i]]
    N = len(texts)
    pa, pb, ia, ib = [], [], [], []
    for x in range(N):
        for y in range(max(x+1, P), N):
            pa.append(texts[x]); pb.append(texts[y]); ia.append(x); ib.append(y)
    f1 = hm.bertscore_f1(sc, pa, pb)          # harness scorer, matches the cache
    G = np.zeros((N, N)); G[:P,:P] = GB[i]
    for t,(x,y) in enumerate(zip(ia,ib)): G[x,y]=f1[t]; G[y,x]=f1[t]
    cen = G.sum(1)/(N-1)
    cl = np.concatenate([clen[i], [len(gens[i].split())]])
    ld = np.abs(np.log(np.clip(cl/np.median(clen), 0.2, 5.0)))
    p = int((cen - 0.01*ld).argmax())
    if p >= P: npick += 1
    picks.append(texts[p])
ens = hm.evaluate(sc, picks, refs)

print(f"\n=== {CKPT} ===")
print(f"  median gen length : {med}   (references ~104 on this subset)")
print(f"  generation alone  : {gen_only['Score']:.4f}")
print(f"  ENSEMBLE          : {ens['Score']:.4f}   gen picked {npick}/{len(sids)}")
print(f"  baseline (SFT ep1): 0.2156")
import json, numpy as np, pandas as pd, torch, torch.nn as nn
from pathlib import Path
B = Path('vlm_bundle')
dev = 'cuda'
PROMPT = ("You are a neuroradiologist. Write the radiology report for this "
          "non-contrast head CT.")

class CNN(nn.Module):
    def __init__(s, n=3, w=32):
        super().__init__()
        def blk(a, b):
            return nn.Sequential(nn.Conv3d(a,b,3,padding=1), nn.BatchNorm3d(b), nn.GELU(),
                                 nn.Conv3d(b,b,3,padding=1), nn.BatchNorm3d(b), nn.GELU(),
                                 nn.MaxPool3d(2))
        s.stem=blk(3,w); s.b2=blk(w,w*2); s.b3=blk(w*2,w*4); s.b4=blk(w*4,w*8)
        s.head=nn.Sequential(nn.AdaptiveAvgPool3d(1), nn.Flatten(),
                             nn.Linear(w*8,256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256,n))
    def sf(s,x):
        x=s.stem(x); x=s.b2(x); x=s.b3(x); return s.b4(x)

class Proj(nn.Module):
    def __init__(s, i, o, h=2048):
        super().__init__()
        s.net=nn.Sequential(nn.Linear(i,h), nn.GELU(), nn.Linear(h,o))
        s.norm=nn.LayerNorm(o)
    def forward(s,x): return s.norm(s.net(x))

ck=torch.load(B/'findings_cnn.pt', map_location='cpu', weights_only=False)
cnn=CNN(n=len(ck['findings'])); cnn.load_state_dict(ck['state']); cnn.to(dev).eval()

from transformers import AutoModelForCausalLM, AutoTokenizer
tok=AutoTokenizer.from_pretrained(str(B/'vlm'))
if tok.pad_token is None: tok.pad_token=tok.eos_token
llm=AutoModelForCausalLM.from_pretrained(str(B/'vlm'), torch_dtype=torch.float16).to(dev).eval()
pck=torch.load(B/'projector.pt', map_location='cpu', weights_only=False)
proj=Proj(256, llm.config.hidden_size); proj.load_state_dict(pck['projector'])
proj=proj.half().to(dev).eval()
pool_to=tuple(pck['pool_to'])

e=llm.get_input_embeddings()
pre=e(tok(f"<|im_start|>user\n{PROMPT}\n", add_special_tokens=False,
          return_tensors='pt').input_ids.to(dev))
post=e(tok("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False,
           return_tensors='pt').input_ids.to(dev))

ids=[str(x) for x in pd.read_csv('outputs/splits/internal_val_split.csv')['StudyID']][:100]
out=[]
for i,sid in enumerate(ids):
    a=np.load(f'headline_preprocessed/volumes/{sid}.npz')['x'].astype(np.float32)/255.
    v=torch.from_numpy(a).unsqueeze(0).to(dev)
    with torch.no_grad():
        f=cnn.sf(v); f=torch.nn.functional.adaptive_avg_pool3d(f,pool_to)
        b,c,d,h,w=f.shape; f=f.permute(0,2,3,4,1).reshape(b,d*h*w,c)
        it=proj(f.half())
        inp=torch.cat([pre,it,post],dim=1)
        at=torch.ones(inp.shape[:2],dtype=torch.long,device=dev)
        o=llm.generate(inputs_embeds=inp, attention_mask=at, max_new_tokens=300,
                       num_beams=1, do_sample=False, pad_token_id=tok.pad_token_id,
                       eos_token_id=tok.eos_token_id)
    out.append(tok.decode(o[0], skip_special_tokens=True).strip())
    if (i+1)%25==0: print(i+1,'/',len(ids),flush=True)

pd.DataFrame({'study_id':ids,'report':out}).to_csv('outputs/vlm/generated_merged_fp16.csv',index=False)
old=pd.read_csv('outputs/vlm/generated_ep1.csv'); old['study_id']=old['study_id'].astype(str)
om=dict(zip(old['study_id'], old['report'].astype(str)))
same=sum(1 for s,t in zip(ids,out) if om.get(s,'').strip()==t.strip())
print(f"\nidentical to bf16 LoRA generations: {same}/{len(ids)}")
print(f"merged fp16 median words: {int(np.median([len(t.split()) for t in out]))}")
print(f"bf16 LoRA  median words: {int(np.median([len(om[s].split()) for s in ids]))}")
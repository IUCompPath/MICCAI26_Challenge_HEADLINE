"""
HEADLINE26 inference — retrieval + finding-aware consensus (no LLM).

This keeps the challenge's I/O scaffolding EXACTLY as provided (find_mha,
load_geometry, extract_subvolume, the stacking loop, the output writer) and
only replaces the three participant functions with our system:

  load_model      -> load the 3D CNN classifier + the 16,468-study embedding
                     pool + their reports + offline roberta-large for BERTScore.
  preprocess      -> our 3-window HU preprocessing on the soft-tissue sub-volume
                     (brain / blood / stroke), cropped and resized, matching how
                     the classifier was trained.
  generate_report -> CNN gives a finding-aware embedding for the scan; retrieve
                     the top-K nearest training studies; pick the report that
                     agrees most with the pool by BERTScore (consensus).

This reproduces our 0.24 validation system. Consensus uses BERTScore ONLY
(the 70% term of the official metric) to avoid any NLTK/network dependency -
the container has no internet.

Everything the model needs is mounted at /opt/ml/model/ :
    findings_cnn.pt, train_pool.npz, train_reports.json, roberta-large/
"""

import glob
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn as nn

MODEL_PATH = Path("/opt/ml/model")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

INPUT_PATH = Path("/input")
OUTPUT_PATH = Path("/output")

BONE_SLUG = "stacked-head-non-contrast-ct-bone-recon"
SOFT_SLUG = "stacked-head-non-contrast-ct-soft-tissue-recon"
BONE_GEOMETRY_RELPATH = "stacked-head-non-contrast-ct-bone-reconstruction-volume-geometry.json"
SOFT_GEOMETRY_RELPATH = "stacked-head-non-contrast-ct-soft-tissue-reconstruction-volume-geometry.json"

# ── our preprocessing constants (must match training / script 20) ──────────────
WINDOWS = [("brain", 40, 80), ("blood", 80, 200), ("stroke", 40, 40)]
TARGET_SHAPE = (32, 224, 224)
TOP_K = 80
MAX_NEW = 300
PROMPT = ("You are a neuroradiologist. Write the radiology report for this "
          "non-contrast head CT.")          # retrieval pool size (matches the 0.2400 submission)
LENGTH_LAMBDA = 0.01


# ── our model architecture (must match training exactly) ───────────────────────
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
        x = self.stem(x); x = self.b2(x); x = self.b3(x); x = self.b4(x)
        return x

    def features(self, x):
        x = self.spatial_features(x)
        for layer in list(self.head)[:-1]:
            x = layer(x)
        return x


class Projector(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, out_dim))
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x):
        return self.norm(self.net(x))


# ── a small container to hold everything load_model returns ────────────────────
class ReportGenerator:
    def __init__(self, cnn, pool_emb, pool_center, pool_reports, pool_len,
                 bertscorer, device):
        self.llm = None; self.tok = None; self.projector = None
        self.pool_to = (2, 8, 8); self.pre = None; self.post = None
        self.cnn = cnn
        self.pool_emb = pool_emb          # [N,256] centered + L2-normed
        self.pool_center = pool_center    # [1,256]
        self.pool_reports = pool_reports  # list[str], len N
        self.pool_len = pool_len          # [N] word counts
        self.median_len = float(np.median(pool_len))
        self.bertscorer = bertscorer
        self.device = device


def _l2norm(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    n[n == 0] = 1
    return x / n


# ── participant functions ──────────────────────────────────────────────────────

def load_model(model_path, initial_device, target_device, dtype=torch.float16):
    """Load our CNN + embedding pool + reports + offline BERTScore model."""
    mp = Path(model_path)

    # 3D CNN classifier
    ck = torch.load(mp / "findings_cnn.pt", map_location="cpu", weights_only=False)
    cnn = Small3DCNN(n_out=len(ck["findings"]))
    cnn.load_state_dict(ck["state"])
    cnn.to(target_device).eval()

    # embedding pool (already centered? no - we store raw + center, do it here)
    z = np.load(mp / "train_pool.npz", allow_pickle=True)
    raw = z["emb"].astype(np.float32)
    center = z["center"].astype(np.float32)
    pool_emb = _l2norm(raw - center)              # [N,256]

    with open(mp / "train_reports.json", "r", encoding="utf-8") as f:
        rep = json.load(f)
    pool_reports = rep["report"]
    pool_len = np.array([len(r.split()) for r in pool_reports], dtype=np.float32)

    # offline BERTScore, pointed at the baked-in roberta-large
    from bert_score import BERTScorer
    bertscorer = BERTScorer(
        model_type=str(mp / "roberta-large"),
        num_layers=17,                 # roberta-large default layer for BERTScore
        rescale_with_baseline=False,   # no baseline file offline; consensus only
                                       # needs RELATIVE ranking, not calibrated values
        lang="en",
        device=str(target_device),
    )

    import time as _t
    _t0 = _t.time()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    _tok = AutoTokenizer.from_pretrained(str(mp / "vlm"))
    if _tok.pad_token is None:
        _tok.pad_token = _tok.eos_token
    _llm = AutoModelForCausalLM.from_pretrained(
        str(mp / "vlm"), torch_dtype=torch.float16).to(target_device).eval()
    _pck = torch.load(mp / "projector.pt", map_location="cpu", weights_only=False)
    _proj = Projector(256, _llm.config.hidden_size)
    _proj.load_state_dict(_pck["projector"])
    _proj = _proj.half().to(target_device).eval()
    print(f"  [t] VLM+projector loaded  {_t.time()-_t0:5.1f}s")

    print(f"loaded: CNN + pool({pool_emb.shape}) + {len(pool_reports)} reports + BERTScorer")
    _g = ReportGenerator(cnn, pool_emb, center, pool_reports, pool_len,
                         bertscorer, target_device)
    _g.llm = _llm; _g.tok = _tok; _g.projector = _proj
    _g.pool_to = tuple(_pck["pool_to"])
    _e = _llm.get_input_embeddings()
    _g.pre = _e(_tok(f"<|im_start|>user\n{PROMPT}\n", add_special_tokens=False,
                     return_tensors="pt").input_ids.to(target_device))
    _g.post = _e(_tok("<|im_end|>\n<|im_start|>assistant\n",
                      add_special_tokens=False,
                      return_tensors="pt").input_ids.to(target_device))
    return _g


def _apply_window(vol_hu, level, width):
    lo = level - width / 2.0
    hi = level + width / 2.0
    v = np.clip(vol_hu, lo, hi)
    v = (v - lo) / max(1e-6, (hi - lo))
    return (v * 255.0).astype(np.float32)


def _crop_to_head(vol_hu):
    mask = vol_hu > -200
    if not mask.any():
        return vol_hu
    zs, ys, xs = np.where(mask)
    return vol_hu[zs.min():zs.max()+1, ys.min():ys.max()+1, xs.min():xs.max()+1]


def _resize(vol, target):
    from scipy.ndimage import zoom
    d, h, w = vol.shape
    td, th, tw = target
    return zoom(vol, (td/max(1,d), th/max(1,h), tw/max(1,w)), order=1)


def preprocess(soft_path, bone_path, device):
    """3-window HU preprocessing on the SOFT-TISSUE volume (our classifier only
    uses soft tissue). Returns a [1,3,D,H,W] float tensor in [0,1]."""
    vol = sitk.GetArrayFromImage(sitk.ReadImage(soft_path)).astype(np.float32)
    vol = _crop_to_head(vol)
    vol = _resize(vol, TARGET_SHAPE)
    chans = [_apply_window(vol, lvl, wid) / 255.0 for _, lvl, wid in WINDOWS]
    arr = np.stack(chans, axis=0)                          # [3,D,H,W]
    return torch.from_numpy(arr).unsqueeze(0).to(device)   # [1,3,D,H,W]


def generate_report(model, images, device):
    """images: [1,3,D,H,W]. Returns a list with one report string."""
    gen = model  # ReportGenerator

    # 1. finding-aware embedding for this scan
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        emb = gen.cnn.features(images).float().cpu().numpy()   # [1,256]
    q = _l2norm(emb - gen.pool_center)                         # [1,256]

    # 2. retrieve top-K nearest training studies
    sims = (q @ gen.pool_emb.T)[0]                             # [N]
    K = min(TOP_K, len(sims))
    top = np.argpartition(-sims, K - 1)[:K]
    top = top[np.argsort(-sims[top])]
    cand_reports = [gen.pool_reports[i] for i in top]
    cand_len = gen.pool_len[top]

    import time as _t
    _t1 = _t.time()
    with torch.no_grad():
        _f = gen.cnn.spatial_features(images)
        _f = torch.nn.functional.adaptive_avg_pool3d(_f, gen.pool_to)
        _b, _c, _d, _h, _w = _f.shape
        _f = _f.permute(0, 2, 3, 4, 1).reshape(_b, _d * _h * _w, _c)
        _it = gen.projector(_f.half())
        _inp = torch.cat([gen.pre, _it, gen.post], dim=1)
        _at = torch.ones(_inp.shape[:2], dtype=torch.long, device=device)
        _o = gen.llm.generate(inputs_embeds=_inp, attention_mask=_at,
                              max_new_tokens=MAX_NEW, num_beams=1, do_sample=False,
                              pad_token_id=gen.tok.pad_token_id,
                              eos_token_id=gen.tok.eos_token_id)
    _txt = gen.tok.decode(_o[0], skip_special_tokens=True).strip()
    print(f"    [t] generation {_t.time()-_t1:5.1f}s ({len(_txt)} chars)")
    if _txt:
        cand_reports = cand_reports + [_txt]
        cand_len = np.concatenate([cand_len, np.array([len(_txt.split())],
                                                      dtype=np.float32)])
        K = K + 1

    # 3. BERTScore consensus: pick the report most similar to the others in the
    #    pool (highest mean pairwise BERTScore-F1). Ranking only -> no baseline
    #    calibration needed. One batched scoring call over all K*(K-1) pairs.
    pa, pb, _ia, _ib = [], [], [], []
    for a in range(K):
        for b in range(a + 1, K):
            pa.append(cand_reports[a]); pb.append(cand_reports[b])
            _ia.append(a); _ib.append(b)
    _, _, F1 = gen.bertscorer.score(pa, pb)
    F1 = F1.numpy()
    _tot = np.zeros(K, dtype=np.float64)
    np.add.at(_tot, np.array(_ia), F1)
    np.add.at(_tot, np.array(_ib), F1)
    centrality = (_tot / max(1, K - 1)).astype(np.float32)
    print(f"    candidates={K}  ({len(pa)} upper-tri pairs)")
    if _txt:
        _gc = float(centrality[K-1]); _rc = centrality[:K-1]
        _rank = int((_rc > _gc).sum()) + 1
        print(f"    gen centrality {_gc:.4f} | best retrieved {float(_rc.max()):.4f} | mean {float(_rc.mean()):.4f} | gen rank {_rank}/{K}")

    # 4. light length prior toward the median report length
    log_dev = np.abs(np.log(np.clip(cand_len / gen.median_len, 0.2, 5.0)))
    score = centrality - LENGTH_LAMBDA * log_dev
    best = int(score.argmax())

    print(f"    picked " + ("GENERATED" if (_txt and best == K - 1) else f"retrieved#{best}"))
    return [cand_reports[best]]


def decode_output(output_tokens):
    return output_tokens  # unused for retrieval


def postprocess(report):
    return report.strip()


# ── I/O scaffolding (UNCHANGED from the starter kit) ───────────────────────────

def find_mha(slug):
    location = INPUT_PATH / "images" / slug
    for pattern in ("*.mha", "*.nii.gz", "*.nii"):
        matches = glob.glob(str(location / pattern))
        if matches:
            return Path(matches[0])
    raise RuntimeError(f"No image found under {location}")


def load_geometry(relpath):
    path = INPUT_PATH / relpath
    if not path.is_file():
        raise FileNotFoundError(
            f"Geometry socket not found at {path}. It is required to "
            "correctly reconstruct each sub-volume's geometry and crop its padding."
        )
    print(f"Geometry socket: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_subvolume(img4d, k, geometry, tmp_path):
    arr = sitk.GetArrayFromImage(img4d)   # (n, z, y, x)
    sub = arr[k]
    size_x, size_y, size_z = geometry["unpadded_size"]
    sub = sub[:size_z, :size_y, :size_x]
    img3d = sitk.GetImageFromArray(sub)
    img3d.SetSpacing(tuple(geometry["spacing"]))
    img3d.SetOrigin(tuple(geometry["origin"]))
    img3d.SetDirection(tuple(geometry["direction"]))
    sitk.WriteImage(img3d, tmp_path)


def run():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    bone_path = find_mha(BONE_SLUG)
    soft_path = find_mha(SOFT_SLUG)
    print(f"Bone recon:        {bone_path}")
    print(f"Soft tissue recon: {soft_path}")

    bone4d = sitk.ReadImage(str(bone_path))
    soft4d = sitk.ReadImage(str(soft_path))
    n_subvol = bone4d.GetSize()[3] if bone4d.GetDimension() == 4 else 1
    print(f"Sub-volumes to process: {n_subvol}")

    bone_geometry = load_geometry(BONE_GEOMETRY_RELPATH)
    soft_geometry = load_geometry(SOFT_GEOMETRY_RELPATH)
    if len(bone_geometry) != n_subvol or len(soft_geometry) != n_subvol:
        raise RuntimeError(
            f"Geometry length mismatch: bone={len(bone_geometry)} "
            f"soft={len(soft_geometry)} n_subvol={n_subvol}")

    print("\nLoading model ...")
    model = load_model(str(MODEL_PATH), initial_device=torch.device("cpu"),
                       target_device=device, dtype=torch.float16)

    reports = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        for k in range(n_subvol):
            print(f"\n── [{k + 1}/{n_subvol}] ──")
            bone_tmp = str(Path(tmp_dir) / f"bone_{k}.nii.gz")
            soft_tmp = str(Path(tmp_dir) / f"soft_{k}.nii.gz")
            extract_subvolume(bone4d, k, bone_geometry[k], bone_tmp)
            extract_subvolume(soft4d, k, soft_geometry[k], soft_tmp)

            images = preprocess(soft_tmp, bone_tmp, device)
            print(f"  Image tensor: {images.shape}")
            generated = generate_report(model, images, device)
            report = postprocess(generated[0])
            print(f"  Report ({len(report)} chars): {report[:100]} ...")
            reports.append(report)

            del images, generated
            if device.type == "cuda":
                torch.cuda.empty_cache()

    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    out_file = OUTPUT_PATH / "radiology-text-reports.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(reports, f, indent=4, ensure_ascii=False)
    print(f"\nWrote -> {out_file}  ({len(reports)} reports)")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())

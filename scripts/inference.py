"""
HEADLINE26 inference — retrieval + finding-aware consensus (no LLM).

UPGRADE over the sanity-checked version:
  1. TOP_K 30 -> 80.  Local: 0.1809 -> 0.1898. This is the gain we are collecting.
  2. Consensus grid computes only the UPPER TRIANGLE. BERTScore-F1 is symmetric
     (F1 = 2PR/(P+R); swapping candidate/reference swaps P and R, F1 unchanged),
     so score(a,b) == score(b,a). Halves the work: 6320 -> 3160 pairs per study,
     which keeps pool 80 inside the 20-minute T4 budget.
  3. Per-stage timing prints, so the sanity-check log shows where runtime goes.

Pipeline per study:
  3-window preprocess (soft tissue) -> 3D CNN finding embedding -> retrieve
  top-80 from the baked-in 16,468-study pool -> BERTScore consensus (+ light
  length prior) -> emit that report.

Everything needed is mounted at /opt/ml/model/ :
    findings_cnn.pt, train_pool.npz, train_reports.json, roberta-large/
No network required.
"""

import glob
import json
import os
import tempfile
import time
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

# ── preprocessing constants (must match training / script 20) ─────────────────
WINDOWS = [("brain", 40, 80), ("blood", 80, 200), ("stroke", 40, 40)]
TARGET_SHAPE = (32, 224, 224)

TOP_K = 80              # was 30. Local 0.1809 -> 0.1898.
LENGTH_LAMBDA = 0.01


class Small3DCNN(nn.Module):
    """Must match the training architecture exactly."""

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

    def features(self, x):
        x = self.stem(x); x = self.b2(x); x = self.b3(x); x = self.b4(x)
        for layer in list(self.head)[:-1]:
            x = layer(x)
        return x


class ReportGenerator:
    def __init__(self, cnn, pool_emb, pool_center, pool_reports, pool_len,
                 bertscorer, device):
        self.cnn = cnn
        self.pool_emb = pool_emb
        self.pool_center = pool_center
        self.pool_reports = pool_reports
        self.pool_len = pool_len
        self.median_len = float(np.median(pool_len))
        self.bertscorer = bertscorer
        self.device = device


def _l2norm(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    n[n == 0] = 1
    return x / n


# ── participant functions ─────────────────────────────────────────────────────

def load_model(model_path, initial_device, target_device, dtype=torch.float16):
    t0 = time.time()
    mp = Path(model_path)

    ck = torch.load(mp / "findings_cnn.pt", map_location="cpu", weights_only=False)
    cnn = Small3DCNN(n_out=len(ck["findings"]))
    cnn.load_state_dict(ck["state"])
    cnn.to(target_device).eval()
    print(f"  [t] CNN loaded            {time.time()-t0:5.1f}s")

    t1 = time.time()
    z = np.load(mp / "train_pool.npz", allow_pickle=True)
    raw = z["emb"].astype(np.float32)
    center = z["center"].astype(np.float32)
    pool_emb = _l2norm(raw - center)

    with open(mp / "train_reports.json", "r", encoding="utf-8") as f:
        rep = json.load(f)
    pool_reports = rep["report"]
    pool_len = np.array([len(r.split()) for r in pool_reports], dtype=np.float32)
    print(f"  [t] pool+reports loaded   {time.time()-t1:5.1f}s")

    t2 = time.time()
    from bert_score import BERTScorer
    bertscorer = BERTScorer(
        model_type=str(mp / "roberta-large"),
        num_layers=17,
        rescale_with_baseline=False,   # ranking only; monotonic transform
        lang="en",
        device=str(target_device),
    )
    print(f"  [t] BERTScorer loaded     {time.time()-t2:5.1f}s")

    print(f"loaded: CNN + pool{pool_emb.shape} + {len(pool_reports)} reports "
          f"(total {time.time()-t0:.1f}s)")
    return ReportGenerator(cnn, pool_emb, center, pool_reports, pool_len,
                           bertscorer, target_device)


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
    return zoom(vol, (td/max(1, d), th/max(1, h), tw/max(1, w)), order=1)


def preprocess(soft_path, bone_path, device):
    """3-window HU preprocessing on the SOFT-TISSUE volume -> [1,3,D,H,W]."""
    vol = sitk.GetArrayFromImage(sitk.ReadImage(soft_path)).astype(np.float32)
    vol = _crop_to_head(vol)
    vol = _resize(vol, TARGET_SHAPE)
    chans = [_apply_window(vol, lvl, wid) / 255.0 for _, lvl, wid in WINDOWS]
    arr = np.stack(chans, axis=0)
    return torch.from_numpy(arr).unsqueeze(0).to(device)


def generate_report(model, images, device):
    """images: [1,3,D,H,W]. Returns [report_string]."""
    gen = model

    # 1. finding-aware embedding for this scan
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        emb = gen.cnn.features(images).float().cpu().numpy()
    q = _l2norm(emb - gen.pool_center)

    # 2. retrieve top-K
    sims = (q @ gen.pool_emb.T)[0]
    K = min(TOP_K, len(sims))
    top = np.argpartition(-sims, K - 1)[:K]
    top = top[np.argsort(-sims[top])]
    cand_reports = [gen.pool_reports[i] for i in top]
    cand_len = gen.pool_len[top]

    # 3. BERTScore consensus, UPPER TRIANGLE ONLY.
    #    F1 is symmetric: F1(a,b) == F1(b,a), so computing a<b and mirroring
    #    halves the pairs (pool 80: 6320 -> 3160) with identical results.
    t0 = time.time()
    pa, pb, ia, ib = [], [], [], []
    for a in range(K):
        for b in range(a + 1, K):
            pa.append(cand_reports[a]); pb.append(cand_reports[b])
            ia.append(a); ib.append(b)
    _, _, F1 = gen.bertscorer.score(pa, pb)
    F1 = F1.numpy()
    ia = np.array(ia); ib = np.array(ib)

    total = np.zeros(K, dtype=np.float64)
    np.add.at(total, ia, F1)     # candidate a accumulates each pair
    np.add.at(total, ib, F1)     # and so does candidate b (mirrored)
    centrality = total / max(1, K - 1)
    print(f"    [t] consensus {len(pa)} pairs  {time.time()-t0:5.1f}s")

    # 4. light length prior toward the median report length
    log_dev = np.abs(np.log(np.clip(cand_len / gen.median_len, 0.2, 5.0)))
    score = centrality - LENGTH_LAMBDA * log_dev
    best = int(score.argmax())
    return [cand_reports[best]]


def decode_output(output_tokens):
    return output_tokens


def postprocess(report):
    return report.strip()


# ── I/O scaffolding (unchanged from the starter kit) ──────────────────────────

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
            "correctly reconstruct each sub-volume's geometry and crop its padding.")
    print(f"Geometry socket: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_subvolume(img4d, k, geometry, tmp_path):
    arr = sitk.GetArrayFromImage(img4d)
    sub = arr[k]
    size_x, size_y, size_z = geometry["unpadded_size"]
    sub = sub[:size_z, :size_y, :size_x]
    img3d = sitk.GetImageFromArray(sub)
    img3d.SetSpacing(tuple(geometry["spacing"]))
    img3d.SetOrigin(tuple(geometry["origin"]))
    img3d.SetDirection(tuple(geometry["direction"]))
    sitk.WriteImage(img3d, tmp_path)


def run():
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}   TOP_K={TOP_K}")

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
    print(f"[t] elapsed after model load: {time.time()-t_start:.1f}s\n")

    reports = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        for k in range(n_subvol):
            t_sub = time.time()
            print(f"── [{k + 1}/{n_subvol}] ──")
            bone_tmp = str(Path(tmp_dir) / f"bone_{k}.nii.gz")
            soft_tmp = str(Path(tmp_dir) / f"soft_{k}.nii.gz")
            extract_subvolume(bone4d, k, bone_geometry[k], bone_tmp)
            extract_subvolume(soft4d, k, soft_geometry[k], soft_tmp)

            images = preprocess(soft_tmp, bone_tmp, device)
            generated = generate_report(model, images, device)
            report = postprocess(generated[0])
            print(f"  Report ({len(report)} chars): {report[:100]} ...")
            print(f"  [t] study total {time.time()-t_sub:.1f}s\n")
            reports.append(report)

            del images, generated
            if device.type == "cuda":
                torch.cuda.empty_cache()

    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    out_file = OUTPUT_PATH / "radiology-text-reports.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(reports, f, indent=4, ensure_ascii=False)
    print(f"Wrote -> {out_file}  ({len(reports)} reports)")
    print(f"[t] TOTAL RUNTIME: {time.time()-t_start:.1f}s  (limit is 20 min = 1200s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())

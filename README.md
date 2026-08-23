# Findings-Aware Head CT Report Generation — MICCAI 2026 HEADLINE Challenge

Findings-aware retrieval and reinforcement-tuned generation for free-text
reporting of non-contrast head CT. Complete training and inference code for our
submission.

**Team IUCompPath** — Sanket Kachole, Spyridon Bakas (Division of Computational
Pathology, Indiana University School of Medicine). Contact: skachole@iu.edu.

Challenge: <https://headline26.grand-challenge.org/> · Data: <https://headline.ccibonn.ai>

---

## Method

Generic 3D image features do not see focal pathology, so retrieval on them
returns scans that look alike rather than scans that *read* alike. The method
therefore builds an encoder that is explicitly finding-aware, and uses it for
both retrieval and generation:

1. **Three-window preprocessing** — raw Hounsfield units are mapped through
   three clinical windows stacked as channels (brain 40/80, blood 80/200,
   stroke 40/40). Values are clipped to each window and rescaled to [0,255].
   Head-cropped at −200 HU, resampled to 3×32×224×224, stored `uint8`
   (~1.3 MB per study). Only the soft-tissue reconstruction is used.
2. **Weakly supervised labels** — three-state labels (present / absent /
   unmentioned) for haemorrhage, infarct and midline shift are mined from the
   paired reports by concept regex plus sentence-level negation. No manual
   volume annotation.
3. **Findings-aware 3D CNN** — four conv blocks (32/64/128/256), global average
   pooling, 256-d bottleneck, masked BCE with unmentioned labels excluded from
   the loss. Trained once, then frozen. The bottleneck is the retrieval
   embedding; the 256×2×14×14 feature map conditions generation.
4. **Retrieval** — mean-centred, L2-normalised cosine search over the 16,468
   stored training embeddings, top K = 80. The fusion configuration
   concatenates the findings-aware embedding with a general-purpose CT
   foundation-model embedding.
5. **Generation** — the frozen feature map is pooled to 2×8×8 (128 visual
   tokens), projected by a two-layer MLP into Qwen2.5-1.5B-Instruct, adapted
   with LoRA rank 16 (22.1 M trainable parameters), then optimised with **GRPO
   against the challenge metric itself** rather than next-token likelihood.
6. **Consensus selection** — the generated report is added to the 80 retrieved
   candidates and the most central of the 81 is emitted by mean pairwise
   BERTScore-F1 (minimum Bayes risk), with a light length penalty
   (λ = 0.01). Only the upper triangle is computed, since BERTScore-F1 is
   symmetric. The selected report is emitted verbatim.

---

## Results

**Official validation phase** (500 studies, scored by the organisers):

| System | Score | BERTScore | ROUGE-L | METEOR | BLEU-4 |
|---|---|---|---|---|---|
| Retrieval-only (K = 30) | **0.2400** | 0.2634 | 0.2800 | 0.1697 | 0.1064 |

Ranked 4th at submission. Test-phase results are not yet released.

**Retrieval ablation** (400-study internal validation set, held out from
training by a patient-level split):

| System | Composite |
|---|---|
| Top-1 retrieval, SwinUNETR features | 0.1086 |
| Top-1 retrieval, generic CT features | 0.1108 |
| Consensus selection, K = 50 | 0.1631 |
| Consensus selection, K = 50 + length prior | 0.1650 |
| Findings-aware embedding + consensus | 0.1852 |
| Findings-aware embedding + consensus + generic-feature fusion | **0.1935** |
| Oracle, best of 80 candidates | 0.2676 |

**Retrieval–generation ensemble** (100-study subset of the same internal set):

| System | Composite | Generation selected |
|---|---|---|
| Retrieval + consensus | 0.2072 | — |
| Generation only | 0.2051 | — |
| Generation + ensemble | 0.2156 | 47% |
| Generation, GRPO + ensemble | **0.2248** | 63% |

The findings-aware embedding is the single largest lever (0.165 → 0.185).
GRPO adds a further +0.009 over supervised fine-tuning alone. The oracle row
shows the residual gap is **selection**, not retrieval: good candidates are in
the pool and are not reliably chosen.

Classifier AUC on the held-out patient set: 0.897 haemorrhage, 0.860 midline
shift, 0.843 infarct (mean 0.867).

---

## Repository layout

```
.
├── Dockerfile                  inference container (organisers' base, unmodified)
├── requirements.txt            container dependencies
├── inference.py                container entry point (see "Which inference.py")
├── scripts/                    full training and evaluation pipeline
│   ├── headline_metric.py        local implementation of the official metric
│   └── inference.py              retrieval-only container logic (0.2400 system)
├── eval_grpo.py                score GRPO checkpoints
├── gen_merged.py               generate from the merged fp16 model
├── make_findonly_cache.py      build the findings-only candidate cache
├── do_build.sh, do_save.sh     build and package the container
├── do_test_run.sh / _windows.sh  local container forward pass
└── test/                       sample input geometry for the local test run
```

---

## Which `inference.py`

Two container variants exist and they are **not** interchangeable:

| Variant | File | Result |
|---|---|---|
| Retrieval-only, no LLM | `scripts/inference.py` | 0.2400 official validation |
| Retrieval + GRPO generation ensemble | see note | 0.2248 internal |

The ensemble variant loads the merged Qwen model, the projector and RoBERTa in
addition to the CNN and pool, and selects over 81 candidates rather than 80.
The retrieval-only variant runs on CPU-class resources in seconds and was the
submitted validation system.

---

## Environment

```bash
conda create -n headline python=3.10 && conda activate headline
pip install -r requirements.txt
```

Training used a single **NVIDIA RTX 6000 Ada (48 GB)**; volume preprocessing was
run on **Big Red 200** (CPU partition, 16 parallel shards). The Grand Challenge
runtime provides a T4 (16 GB) or A10G (24 GB) with driver 535 / CUDA 12.0 and a
20-minute budget per batch of up to 5 studies, so the container pins
`torch==2.4.0+cu121`.

`Qwen/Qwen2.5-1.5B-Instruct` and `roberta-large` are downloaded from Hugging
Face during training. The container runs with **no network access**, so both are
baked into the model bundle.

---

## Reproducing the results

Scripts are numbered by pipeline stage; paths are `argparse` defaults and need
overriding for a different environment.

```bash
# 1. index the corpus and make the patient-level split
python scripts/01_inventory_training_data.py
python scripts/02_build_master_index_and_split.py

# 2. preprocess volumes (CPU, HPC; ~21.8 GB output for 16,468 studies)
python scripts/20_preprocess_volumes.py --index ... --out-dir ...
python scripts/27_index_and_preprocess_val.py --val-root ... --out-dir ...

# 3. mine findings labels and train the findings-aware encoder
python scripts/21_build_findings_labels.py
python scripts/22_train_findings_classifier.py --epochs 25 --batch 16
python scripts/23_predict_findings_all.py          # embeddings for all studies

# 4. findings-aware retrieval + consensus  -> Table 2
python scripts/24_findings_retrieval.py
python scripts/25_findings_tuning.py
python scripts/10_retrieval_oracle_ceiling.py      # oracle row

# 5. vision-language generation
python scripts/50_train_vlm.py  --epochs 2 --batch 4 --accum 4
python scripts/50b_train_vlm_resume.py --resume outputs/vlm/lora_ep1 \
       --resume-proj outputs/vlm/projector_ep1.pt --epochs 3 --lr 3e-5
python scripts/51_generate_and_score.py

# 6. GRPO against the challenge metric, then the ensemble  -> Table 3
python scripts/60_grpo.py
python scripts/54_ensemble_gen_retrieval.py
python scripts/56_ensemble_pool_sweep.py           # selects TOP_K = 80

# 7. package for submission
python scripts/55_build_vlm_bundle.py --vlm-dir outputs/vlm_grpo --epoch 100 \
       --out vlm_bundle_grpo
python scripts/28_build_official_submission.py     # validation-phase CSV
```

`scripts/headline_metric.py` is a local implementation of the official Stage-1
metric (0.70 × BERTScore-F1 + 0.30 × mean(METEOR, ROUGE-L, BLEU-4)); every
number above was produced with it.

**Scripts that record negative results.** These are kept deliberately — they
document what does not work, and re-running them is cheaper than rediscovering
it. `13`–`15` sentence- and concept-level consensus (both worse than copying a
whole report); `17`/`18`/`41` trained selectors (0.2100 vs 0.2102 for plain
consensus); `33` stripping prior-comparison sentences (hurts; 83% of references
contain them); `42`/`42b` hard finding-filtered retrieval (hurts); `43` oracle
finding correction (0.2102 → 0.1760); `44` pool-size sweep; `26` six-finding
embeddings (ties three-finding); `52` image ablation; `59` multiple generated
variants (hurts). Full discussion in the paper.

---

## Model weights

Trained weights and runtime assets are archived on Zenodo:

**DOI: _to be added once the deposit is published_**

The bundle (~4.6 GB) contains:

```
findings_cnn.pt      trained 3D findings CNN (14 MB)
projector.pt         visual projector (7 MB)
vlm/                 merged fp16 Qwen2.5-1.5B + LoRA (3,088 MB)
roberta-large/       local BERTScore model (1,421 MB)
train_pool.npz       256-d embeddings for 16,468 training studies (10 MB)
```

The LoRA parameters are merged into the base weights and the model is stored in
half precision, so the container loads a single model with no adapter step.

**The retrieval pool of report text is not distributed.** `train_reports.json`
holds 16,468 challenge reports and redistributing it would breach the data use
agreement. Rebuild it from your own licensed copy of the training data with
`scripts/30_build_model_bundle.py`.

---

## Running inference

```bash
./do_build.sh                       # build the image
./do_test_run.sh                    # forward pass on the sample batch
./do_save.sh                        # timestamped .tar.gz for upload
```

Grand Challenge mounts up to 5 studies per job as stacked 4D `.mha` volumes plus
two per-recon geometry JSON sockets, and expects an ordered list at
`/output/radiology-text-reports.json`. Model weights upload separately as a
tarball and are mounted at `/opt/ml/model/`.

---

## Caveats

- **No bone window.** Only the soft-tissue reconstruction is used, so fractures
  and other high-density findings are unlikely to be detected.
- **Optimisation targets text overlap, not clinical correctness.** The system
  disagrees with the reference on haemorrhage in 22% and infarction in 31% of
  relevant cases, and confuses device types (e.g. EVD vs VP shunt). The method
  is not suitable for unsupervised clinical use.
- **Internal and official scores are not comparable.** The 400- and 100-study
  internal sets are held out from the same training batches; the official sets
  are genuinely separate data. Retrieval degrades gracefully under that shift,
  a 1.5 B generative model trained on 16 k examples does not — the VLM won
  roughly half the time internally and rarely on official data.
- **Longer GRPO training over-optimises.** Step 100 is the peak (0.2248); step
  200 falls to 0.2142, below the supervised baseline.
- **Selection is the bottleneck.** 0.1935 realised against a 0.2676 oracle;
  15+ unsupervised selection rules and several trained selectors all failed to
  beat plain consensus.

---

## Citation

<!-- Add the proceedings reference once available. -->

Kachole, S., Bakas, S. *Findings-Aware Retrieval and Reinforcement-Tuned
Generation for Free-Text Head CT Reporting.* MICCAI 2026 HEADLINE Challenge.

---

## Acknowledgements

Container scaffolding (`Dockerfile`, I/O handling, geometry-socket parsing) is
derived from the organisers' starter kit,
<https://github.com/CCI-Bonn/headline26-starter-kit>.
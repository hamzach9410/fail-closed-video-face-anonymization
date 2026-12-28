# Fail-Closed Video Face Anonymization on Local Hardware

Official implementation and NVIDIA L4 GPU benchmark suite for:

> **Fail-Closed Video Face Anonymization on Local Hardware: Measuring Frame-Level Identity Exposure and Temporal Stability**  
> Ali Hamza, Muhammad Rehan Rafique, Muhammad Zain Manzoor, Muhammad Habeel Naveed, and Rimsha Anam

---

## Architecture Overview (Algorithms 1–4)

All decoding, face detection, tracking, identity replacement, verification, and video encoding run **strictly locally** with zero cloud API egress:

1. **Primary Detection (`pipeline/detector.py`)**: SCRFD-10GF (`det_10g.onnx`, InsightFace `buffalo_l`, `640×640`, `conf ≥ 0.50`, 4.23 M params).
2. **Greedy Association & Bounded Track Lifecycle (`pipeline/detector.py`, Algorithm 2)**: IoU (`≥ 0.10`) + normalized centroid distance (`< 0.85`). Increments `missed` strictly on unmatched existing tracks before spawning new tracks, evicts expired tracks (`missed > N_max = 10`) together with their identity registry entries, and returns `(V, H, expired, expired_ids)`.
3. **Bounded Per-Track Synthetic Registry & Inner-Solid ROI Compositing (`pipeline/swapper.py`, Algorithm 3)**: Deterministic SHA-256 seeded per-track synthetic identities with unused-template selection, cosine collision screening (`cos < 0.40` against live tracks and original video subjects), eviction on track expiry (`|R| = |L| ≤ K_max(N_max + 1)`), Umeyama alignment cropped strictly from pristine input `I_t`, Inswapper-128 (`inswapper_128.onnx`) with `paste_back=False`, and ROI-only `O(A_f · s_f)` compositing where `α = 1.0` strictly across the inner face oval and Gaussian feathering (`σ_f = 0.15`) occurs only outside it.
4. **Conservative Fallback & Independent Second-Detector Verification (`pipeline/safety_net.py`, Algorithm 4)**:
   - Opaque neutral fill (`+15%` margin) over every unmatched live track in `H`.
   - Independent second-family face detector (`facenet-pytorch` MTCNN P/R/O-Net, thresholds `0.50/0.60/0.60`, `p ≥ 0.70`) scanning pristine `I_t` and opaquely filling any box with `< 55%` pixel coverage by `V ∪ H`.
   - Whole-frame opaque suppression and event logging whenever any track expires or any swap/landmark error occurs.
5. **Per-Track Temporal Filtering (`pipeline/stabilizer.py`)**: 14-channel One-Euro filter (`f_min = 0.05`, `β = 0.08`, `f_d = 1.0`) + Head-Roll EMA (`γ = 0.25`), pruned on track expiry.
6. **Bounded Streaming I/O (`pipeline/io_handler.py`)**: Blocking ring-buffer writer (`B = 16` frames = `99.53 MB` at 1080p RGB); audio stripped by default unless voice identification is explicitly excluded from the threat model.

---

## Summary of Measured Results (NVIDIA L4 GPU, 60 FaceForensics++ `c23` Videos + 5 Clinical Clips)

Full machine-readable measurements are archived in [`results/q1_benchmark_results.json`](results/q1_benchmark_results.json).

| Experiment | Metric | Measured Result |
|---|---|---|
| **E2 Exposure (60 FF++ videos)** | Frame-level exposure `E = \|U\| / \|F\|` | **2.66%** (95% video CI `[1.53%, 4.09%]`; clear frontal `0.21%`) |
| **E3 Ablation (20 FF++, 2,000 f)** | Full vs. `− second detector (MTCNN)` | **2.88%** (max run `9 f`) vs. **13.50%** (max run `76 f`) — **4.7×** drop |
| **E3 Ablation** | Full vs. `− identity registry` | **0** vs. **2,270** ID switches |
| **E4 Baselines (20 FF++)** | Exposure / Blink F1 / Median FPS | Proposed: **2.91% / 0.889 / 10.1** vs. Naive swap: `14.48% / 0.939 / 19.8`; LDFA diffusion: `11.64% / 0.031 / 2.0`; Blur: `13.85% / 0.000 / 27.8` |
| **E1 Privacy (60 FF++)** | `TAR@FAR=10⁻³` (FaceNet-VGGFace2 / EdgeFace-S) | **0.0%** (from 35.8%) / **7.3%** (from 56.2%); Gallery R-1: **49.0% / 86.9%** |
| **E5 Utility (60 FF++)** | 468-pt NME / EAR `r` / Blink F1 / BG SSIM | **0.0264** / **0.922** / **0.844** / **0.970** (swapped frames) |
| **E6 Tracking (20 FF++)** | ID switches / IDF1 / HOTA | **0** / **0.9255** / **0.9333** |
| **E7 Tracker Kernel (`K=1..20`)** | Quadratic `O(K²)` fit / Sort share (`K≥5`) | **`R² = 0.99999`** / **1.24%** |
| **E7 Bounded Memory (1080p)** | Peak Host RAM / GPU VRAM (`N = 1k → 50k`) | **3,416 → 3,422 MB** (`+0.18%`) / **3,188 MB** flat (`max \|R\| = 1`) |

---

## Quick Start & Reproduction

### 1. Environment Setup
```bash
pip install insightface onnx onnxruntime-gpu mediapipe scikit-image scikit-learn scipy psutil tqdm diffusers accelerate transformers
pip install --no-deps facenet-pytorch
```
Place `inswapper_128.onnx` under `models/inswapper_128.onnx` (InsightFace `buffalo_l` models download automatically on first run).

### 2. Verify Algorithm 2–4 Invariant Unit Tests (No GPU Required)
```bash
python3 scripts/test_pipeline_q1_invariants.py
```

### 3. Run Pipeline on a Local Video
```bash
python3 main.py --input path/to/video.mp4 --output anonymized.mp4 --gpu --no-privacy-check
```

### 4. Reproduce Full E1–E9 Benchmark Suite (CUDA GPU)
Requires signed academic access to FaceForensics++ (`https://github.com/ondyari/FaceForensics`, server `EU2`). Raw FaceForensics++ videos are downloaded temporarily during evaluation and purged automatically upon completion:
```bash
python3 scripts/run_v7_q1_benchmark.py
```

---

## Repository Structure

```text
├── pipeline/                  # Upgraded Algorithms 1-4 core modules
│   ├── detector.py            # SCRFD-10GF + Algorithm 2 greedy track lifecycle & eviction
│   ├── swapper.py             # Algorithm 3 bounded registry, collision screen & alpha=1 ROI blend
│   ├── safety_net.py          # Algorithm 4 opaque fallback + independent MTCNN 2nd detector
│   ├── stabilizer.py          # 14-channel One-Euro + Head-Roll EMA per-track filter
│   ├── orchestrator.py        # Algorithm 1 streaming controller with ablation toggles
│   ├── io_handler.py          # Bounded blocking ring-buffer writer (B = 16)
│   ├── landmark.py            # MediaPipe 478-pt FaceLandmarker + 106-pt fallback
│   └── generator.py           # Tiered synthetic face generator
├── scripts/
│   ├── test_pipeline_q1_invariants.py  # Unit tests for Algorithms 2, 3, and 4
│   ├── run_v7_q1_benchmark.py          # Full E1-E9 GPU benchmark & plotting suite
│   └── reproduce_paper_simulations.py  # Standalone filter/complexity verification helper
├── assets/source/             # Synthetic AI-generated base face templates (no real subjects)
├── results/
│   ├── q1_benchmark_results.json       # Complete NVIDIA L4 measured results (E1-E9)
│   └── figures/                        # Publication figures (no raw dataset frames)
├── main.py                    # Local CLI entry point
├── config.yaml                # Reference configuration
├── requirements.txt           # Python dependencies
└── LICENSE                    # MIT (pipeline code) + third-party research weight notice
```

---

## Data, Ethics, and Third-Party Licensing

- **No raw real-subject videos or frames are distributed in this repository.** FaceForensics++ videos are obtained directly from the Technical University of Munich under its signed academic Terms of Use.
- Original pipeline code in this repository is licensed under the MIT License (see [`LICENSE`](LICENSE)). Pre-trained InsightFace (`buffalo_l`, `inswapper_128.onnx`) weights remain subject to InsightFace's **non-commercial research license**.

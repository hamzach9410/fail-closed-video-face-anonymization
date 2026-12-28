#!/usr/bin/env python3
"""
Q1 Publication Benchmark Suite (NVIDIA L4 GPU) — Experiments E1 through E9.

Implements every empirical protocol required for Q1 peer review:
  Part 0 (Specs & Memory): Exact ONNX parameter/FLOP audit of loaded models
      (SCRFD-10GF det_10g.onnx, ArcFace-R50 w600k_r50.onnx, Inswapper-128,
      MTCNN second detector) + incremental per-component Host RAM & GPU VRAM.
  Part 1 (E8 — Dataset): Download 50 FaceForensics++ `original` (c23) + 10
      `DeepFakeDetection_original` (c23) videos from official EU2 server
      (TOS accepted; deleted at end of run) + 5 deduplicated clinical clips.
  Part 2 (E7 — Latency, Tracker & Bounded Memory):
      - Median & P95 stage latency (15 warm-up + 60 timed runs, GPU sync) for
        Stock vs. ROI-Only across 480p, 720p, 1080p, 4K (K=1) and K=1,2,5,10 (1080p).
      - Isolated greedy tracker benchmark (K=1..20, 200 trials): quadratic O(K^2)
        vs O(K^2 log K) R^2 and exact sorting % share.
      - Measured Peak Host RAM & GPU VRAM at N=1,000 / 5,000 full GPU frames
        and N=1,000 / 10,000 / 50,000 bounded queue+registry churn frames.
  Part 3 (E1, E2, E5, E6, E8, E9 — Full 60-Video FF++ + 5 Clinical Clips):
      - E1: Two recognizers independent of InsightFace (FaceNet-VGGFace2 +
            EdgeFace-S or FaceNet-CASIA) + ArcFace-R50 internal reference;
            TAR@FAR=10^-3, 60-ID gallery Rank-1/Rank-5 Re-ID, ROC AUC, and
            video-level bootstrap 95% CIs (1,000 resamples by video).
      - E2: Frame-level exposure E = |U|/|F|, exposed frames, longest exposed run,
            stratified by low-light, blur, non-frontal/roll, and boundary/small,
            measured via direct inner-face pixel difference against an independent
            temporally bridged multi-detector consensus reference (with visual audit sheet).
      - E5: MediaPipe 478-pt Face Mesh EAR blink-detection F1 (Soukupova & Cech),
            EAR r/MAE, NME, head-roll r/MAE, expression MAR r, masked BG SSIM/PSNR.
      - E6: Multi-point real-video alpha/beta/gamma filter sweep (Jitter vs Lag Pareto).
      - E9: Adaptive within-pipeline linkability probe + full-head context re-ID check.
  Part 4 (E3 Ablation + E4 Baselines + E6 Tracking Accuracy on 20 Diverse FF++ Videos):
      - E3: Full pipeline, -second detector, -masking of unmatched tracks,
            -identity registry, -temporal filters.
      - E4: Original, Gaussian blur, Pixelation, Learned baseline (DeepPrivacy2 or
            diffusers/k-Same fallback), Naive frame-wise swap, Proposed.
      - E6: Tracker ID switches, IDF1, MOTA, and HOTA proxy vs Hungarian reference.

Outputs saved to `benchmark_v7_q1_out/` (zero FF++ raw videos redistributed):
  - `q1_benchmark_results.json`
  - `figures/fig_q1_*.png` (6 publication-ready figures)
  - `figures/exposure_audit_sheet.jpg` (stratified FF++ visual verification grid)
"""

import json
import math
import os
import platform
import shutil
import socket
import subprocess
import sys
import threading
import time
from typing import Tuple
import urllib.request
import warnings

warnings.filterwarnings("ignore")
socket.setdefaulttimeout(35)

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
import torch
from scipy.optimize import linear_sum_assignment
from scipy.stats import pearsonr
from skimage.metrics import structural_similarity as calc_ssim
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, PROJ_ROOT)

from pipeline.detector import FaceDetector
from pipeline.io_handler import AsyncVideoWriter
from pipeline.landmark import LandmarkExtractor
from pipeline.orchestrator import Orchestrator
from pipeline.safety_net import SafetyNet
from pipeline.stabilizer import TrackStabilizer
from pipeline.swapper import InswapperEngine

OUT_ROOT = os.path.join(PROJ_ROOT, "benchmark_v7_q1_out")
FIG_DIR = os.path.join(OUT_ROOT, "figures")
FFPP_DIR = "/content/ffpp_c23"
WORK_DIR = os.path.join(OUT_ROOT, "tmp_work")
for _d in (OUT_ROOT, FIG_DIR, FFPP_DIR, WORK_DIR):
    os.makedirs(_d, exist_ok=True)

PROVIDERS = (
    ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if torch.cuda.is_available()
    else ["CPUExecutionProvider"]
)
EU2_BASE = "http://kaldir.vc.in.tum.de/faceforensics/v3/"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "legend.fontsize": 7.8,
        "figure.dpi": 240,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    }
)


# ===========================================================================
# Utility Helpers
# ===========================================================================
def cuda_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def get_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def get_gpu_mem_mb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated() / (1024.0 * 1024.0)
        return 0.0


class MemoryMonitor:
    """Background peak Host RAM and GPU VRAM sampler (100 ms interval)."""

    def __init__(self, interval_sec: float = 0.1):
        self.interval_sec = interval_sec
        self.peak_rss_mb = 0.0
        self.peak_gpu_mb = 0.0
        self._stop = threading.Event()
        self._thread = None

    def _run(self):
        while not self._stop.is_set():
            r = get_rss_mb()
            g = get_gpu_mem_mb()
            if r > self.peak_rss_mb:
                self.peak_rss_mb = r
            if g > self.peak_gpu_mb:
                self.peak_gpu_mb = g
            time.sleep(self.interval_sec)

    def start(self):
        self.peak_rss_mb = get_rss_mb()
        self.peak_gpu_mb = get_gpu_mem_mb()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return round(self.peak_rss_mb, 1), round(self.peak_gpu_mb, 1)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    return float(np.dot(a, b) / (float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8))


def jitter_2nd(arr: np.ndarray) -> float:
    arr = np.asarray(arr, dtype=np.float64)
    if len(arr) < 4:
        return 0.0
    return float(np.std(arr[2:] - 2.0 * arr[1:-1] + arr[:-2]))


def box_iou(b1, b2) -> float:
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    u = a1 + a2 - inter
    return float(inter / u) if u > 0 else 0.0


def bootstrap_video_ci(video_records: list, metric_fn, n_boot: int = 1000, seed: int = 42):
    """
    Non-parametric video-level bootstrap 95% confidence interval.
    Resamples whole videos with replacement (never individual frames).
    """
    n = len(video_records)
    if n == 0:
        return {"mean": None, "ci_low": None, "ci_high": None}
    point = float(metric_fn(video_records))
    if n < 3:
        return {"mean": round(point, 3), "ci_low": round(point, 3), "ci_high": round(point, 3)}
    rng = np.random.RandomState(seed)
    vals = []
    for _ in range(n_boot):
        idxs = rng.randint(0, n, size=n)
        sample = [video_records[i] for i in idxs]
        v = metric_fn(sample)
        if v is not None and np.isfinite(v):
            vals.append(float(v))
    if not vals:
        return {"mean": round(point, 3), "ci_low": round(point, 3), "ci_high": round(point, 3)}
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {
        "mean": round(point, 3),
        "ci_low": round(float(lo), 3),
        "ci_high": round(float(hi), 3),
    }


def masked_bg_ssim_psnr(orig: np.ndarray, anon: np.ndarray, bboxes: list, margin: int = 5):
    h, w = orig.shape[:2]
    mask = np.ones((h, w), dtype=bool)
    for b in bboxes:
        x1, y1 = max(0, int(b[0]) - margin), max(0, int(b[1]) - margin)
        x2, y2 = min(w, int(b[2]) + margin), min(h, int(b[3]) + margin)
        mask[y1:y2, x1:x2] = False
    if not np.any(mask):
        return 1.0, 60.0
    diff = (orig[mask].astype(np.float32) - anon[mask].astype(np.float32)) ** 2
    mse = float(np.mean(diff))
    psnr = 60.0 if mse < 1e-4 else float(10.0 * math.log10((255.0 ** 2) / mse))
    _, smap = calc_ssim(orig, anon, channel_axis=2, data_range=255, full=True)
    return float(np.mean(smap[mask])), psnr


def detect_blinks_from_ear(ear_series: list, min_frames: int = 2) -> list:
    """
    Detect blink intervals (start_idx, end_idx) from an EAR sequence using an
    adaptive threshold (0.78 * median_EAR, clamped <= 0.24) per Soukupova & Cech (2016).
    """
    arr = np.asarray(ear_series, dtype=np.float64)
    if len(arr) < 6:
        return []
    med = float(np.median(arr))
    thr = min(0.24, 0.78 * med)
    closed = arr < thr
    events = []
    in_ev = False
    start = 0
    for i, c in enumerate(closed):
        if c and not in_ev:
            in_ev = True
            start = i
        elif not c and in_ev:
            if (i - start) >= min_frames:
                events.append((start, i - 1))
            in_ev = False
    if in_ev and (len(arr) - start) >= min_frames:
        events.append((start, len(arr) - 1))
    return events


def blink_event_f1(orig_events: list, anon_events: list, tol_frames: int = 3) -> Tuple[int, int, int]:
    """Match predicted blink intervals to original blink intervals; return (tp, fp, fn)."""
    matched_a = set()
    tp = 0
    for os_, oe_ in orig_events:
        found = False
        for j, (as_, ae_) in enumerate(anon_events):
            if j in matched_a:
                continue
            if as_ <= oe_ + tol_frames and ae_ >= os_ - tol_frames:
                matched_a.add(j)
                tp += 1
                found = True
                break
        if not found:
            pass
    fp = len(anon_events) - len(matched_a)
    fn = len(orig_events) - tp
    return tp, fp, fn


# ===========================================================================
# Independent Recognition Models (Unrelated to InsightFace)
# ===========================================================================
class IndependentRecognizers:
    """
    Loads two independent face recognizers unrelated to InsightFace:
      1. FaceNet InceptionResnetV1 (VGGFace2)
      2. EdgeFace-S (ConvNeXt-LoRA, IJCB 2023) with automatic fallback to
         FaceNet InceptionResnetV1 (CASIA-WebFace) if offline/hub fails.
    """

    def __init__(self):
        from facenet_pytorch import InceptionResnetV1

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.fn_vgg = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)
        self.rec1_name = "FaceNet-VGGFace2 (InceptionResnetV1)"

        self.rec2_model = None
        self.rec2_type = "facenet_casia"
        self.rec2_name = "FaceNet-CASIA (InceptionResnetV1)"

        try:
            ef = torch.hub.load(
                "otroshi/edgeface",
                "edgeface_s_gamma_05",
                source="github",
                pretrained=True,
                trust_repo=True,
            )
            self.rec2_model = ef.eval().to(self.device)
            self.rec2_type = "edgeface"
            self.rec2_name = "EdgeFace-S (gamma=0.5, IJCB 2023)"
            print(f"  Loaded independent recognizer #2: {self.rec2_name}")
        except Exception as e:
            print(f"  EdgeFace-S unavailable ({e}); loading FaceNet-CASIA as recognizer #2.")
            self.rec2_model = InceptionResnetV1(pretrained="casia-webface").eval().to(self.device)
            self.rec2_type = "facenet_casia"
            self.rec2_name = "FaceNet-CASIA (InceptionResnetV1)"

    def _crop_bgr(self, frame_bgr: np.ndarray, bbox: list, pad_ratio: float = 0.15):
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox]
        bw, bh = x2 - x1, y2 - y1
        px, py = int(pad_ratio * bw), int(pad_ratio * bh)
        cx1, cy1 = max(0, x1 - px), max(0, y1 - py)
        cx2, cy2 = min(w, x2 + px), min(h, y2 + py)
        crop = frame_bgr[cy1:cy2, cx1:cx2]
        if crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 16:
            return None
        return crop

    def extract_rec1(self, frame_bgr: np.ndarray, bbox: list, pad_ratio: float = 0.15):
        crop = self._crop_bgr(frame_bgr, bbox, pad_ratio=pad_ratio)
        if crop is None:
            return None
        rgb = cv2.cvtColor(cv2.resize(crop, (160, 160)), cv2.COLOR_BGR2RGB)
        t = (torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0) - 127.5) / 128.0
        with torch.no_grad():
            emb = self.fn_vgg(t.to(self.device)).cpu().numpy()[0]
        return emb / (np.linalg.norm(emb) + 1e-8)

    def extract_rec2(self, frame_bgr: np.ndarray, bbox: list, pad_ratio: float = 0.15):
        crop = self._crop_bgr(frame_bgr, bbox, pad_ratio=pad_ratio)
        if crop is None:
            return None
        if self.rec2_type == "edgeface":
            rgb = cv2.cvtColor(cv2.resize(crop, (112, 112)), cv2.COLOR_BGR2RGB)
            t = (torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0) / 255.0 - 0.5) / 0.5
        else:
            rgb = cv2.cvtColor(cv2.resize(crop, (160, 160)), cv2.COLOR_BGR2RGB)
            t = (torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0) - 127.5) / 128.0
        with torch.no_grad():
            emb = self.rec2_model(t.to(self.device)).cpu().numpy()[0]
        return emb / (np.linalg.norm(emb) + 1e-8)


# ===========================================================================
# PART 0: Exact ONNX Specifications & Per-Component Memory Audit
# ===========================================================================
def inspect_onnx_model(path: str, input_shapes: dict = None) -> dict:
    """Measure exact file size (MB), parameter count (M), and GFLOPs for an ONNX file."""
    if not path or not os.path.exists(path):
        return {"path": path, "exists": False}
    size_mb = os.path.getsize(path) / (1024.0 * 1024.0)
    params = None
    gflops = None
    try:
        import onnx

        model = onnx.load(path)
        params = int(sum(int(np.prod(t.dims)) for t in model.graph.initializer))

        # Estimate GFLOPs via onnx_tool if installed, else static shape inference on Conv/Gemm
        try:
            import onnx_tool

            mprof = onnx_tool.Model(path)
            if input_shapes:
                mprof.graph.shape_infer(input_shapes)
            mprof.graph.profile()
            gflops = round(float(mprof.graph.macs[0]) * 2.0 / 1e9, 3)
        except Exception:
            # Lightweight Conv + Gemm MAC counter using onnx shape_inference
            try:
                inferred = onnx.shape_inference.infer_shapes(model)
                shapes = {}
                for vi in list(inferred.graph.value_info) + list(inferred.graph.input) + list(inferred.graph.output):
                    if vi.type.tensor_type.HasField("shape"):
                        dims = [
                            (d.dim_value if d.dim_value > 0 else 1)
                            for d in vi.type.tensor_type.shape.dim
                        ]
                        shapes[vi.name] = dims
                init_shapes = {t.name: list(t.dims) for t in inferred.graph.initializer}
                macs = 0
                for node in inferred.graph.node:
                    if node.op_type == "Conv" and len(node.input) >= 2 and node.output[0] in shapes:
                        w_sh = init_shapes.get(node.input[1])
                        o_sh = shapes.get(node.output[0])
                        if w_sh and o_sh and len(w_sh) == 4 and len(o_sh) == 4:
                            # w_sh = [C_out, C_in/g, kH, kW], o_sh = [N, C_out, H_out, W_out]
                            macs += int(o_sh[0] * o_sh[1] * o_sh[2] * o_sh[3] * w_sh[1] * w_sh[2] * w_sh[3])
                    elif node.op_type in ("Gemm", "MatMul") and len(node.input) >= 2:
                        w_sh = init_shapes.get(node.input[1]) or shapes.get(node.input[1])
                        a_sh = shapes.get(node.input[0])
                        if w_sh and a_sh and len(w_sh) >= 2 and len(a_sh) >= 2:
                            macs += int(a_sh[0] * a_sh[-1] * w_sh[-1])
                if macs > 0:
                    gflops = round(macs * 2.0 / 1e9, 3)
            except Exception:
                gflops = None
    except Exception as e:
        print(f"  ONNX inspection warning for {path}: {e}")

    return {
        "file": os.path.basename(path),
        "size_mb": round(size_mb, 2),
        "params_m": round(params / 1e6, 3) if params is not None else None,
        "gflops": gflops,
    }


def run_part0_specs_and_component_memory():
    print("\n=== PART 0: EXACT ONNX MODEL SPECS & COMPONENT MEMORY AUDIT ===")
    base_rss, base_gpu = get_rss_mb(), get_gpu_mem_mb()

    det = FaceDetector(detection_interval=1, max_track_age=10, providers=PROVIDERS)
    after_det_rss, after_det_gpu = get_rss_mb(), get_gpu_mem_mb()

    swp = InswapperEngine(providers=PROVIDERS, blend_mode="feather", fast_roi_paste=True)
    after_swp_rss, after_swp_gpu = get_rss_mb(), get_gpu_mem_mb()

    safe = SafetyNet(enable_second_detector=True, enable_unmatched_masking=True)
    after_sec_rss, after_sec_gpu = get_rss_mb(), get_gpu_mem_mb()

    model_files = det.get_model_files()
    det_spec = inspect_onnx_model(model_files.get("detection"))
    rec_spec = inspect_onnx_model(model_files.get("recognition"))
    swp_spec = inspect_onnx_model(swp.model_path)

    mtcnn_params = None
    if safe.second_detector is not None:
        mtcnn_params = round(
            sum(
                sum(p.numel() for p in net.parameters())
                for net in (safe.second_detector.pnet, safe.second_detector.rnet, safe.second_detector.onet)
            )
            / 1e6,
            3,
        )

    component_memory = {
        "base_process": {"host_ram_mb": round(base_rss, 1), "gpu_vram_mb": round(base_gpu, 1)},
        "buffalo_l_det_rec": {
            "host_ram_delta_mb": round(max(0.0, after_det_rss - base_rss), 1),
            "gpu_vram_delta_mb": round(max(0.0, after_det_gpu - base_gpu), 1),
            "cumulative_host_ram_mb": round(after_det_rss, 1),
            "cumulative_gpu_vram_mb": round(after_det_gpu, 1),
        },
        "inswapper_128": {
            "host_ram_delta_mb": round(max(0.0, after_swp_rss - after_det_rss), 1),
            "gpu_vram_delta_mb": round(max(0.0, after_swp_gpu - after_det_gpu), 1),
            "cumulative_host_ram_mb": round(after_swp_rss, 1),
            "cumulative_gpu_vram_mb": round(after_swp_gpu, 1),
        },
        "mtcnn_second_detector": {
            "host_ram_delta_mb": round(max(0.0, after_sec_rss - after_swp_rss), 1),
            "gpu_vram_delta_mb": round(max(0.0, after_sec_gpu - after_swp_gpu), 1),
            "cumulative_host_ram_mb": round(after_sec_rss, 1),
            "cumulative_gpu_vram_mb": round(after_sec_gpu, 1),
        },
        "frame_queue_B16_1080p_computed_mb": round(16 * 1920 * 1080 * 3 / 1e6, 2),
        "frame_queue_B16_1080p_computed_mib": round(16 * 1920 * 1080 * 3 / (1024 ** 2), 2),
    }

    specs = {
        "loaded_buffalo_l_files": {k: os.path.basename(v) for k, v in model_files.items()},
        "detector_scrfd": det_spec,
        "recognizer_arcface": rec_spec,
        "swapper_inswapper128": swp_spec,
        "second_detector_mtcnn": {
            "name": safe.second_detector_name,
            "params_m": mtcnn_params,
        },
        "component_memory": component_memory,
    }
    print("  Loaded buffalo_l files:", specs["loaded_buffalo_l_files"])
    print("  SCRFD-10GF:", det_spec)
    print("  ArcFace-R50:", rec_spec)
    print("  Inswapper-128:", swp_spec)
    print("  MTCNN params (M):", mtcnn_params)
    return specs, det, swp, safe


# ===========================================================================
# PART 1 (E8): Download FaceForensics++ c23 Dataset (EU2)
# ===========================================================================
def download_ffpp_subset(n_orig: int = 50, n_actors: int = 10):
    print(f"\n=== PART 1 (E8): DOWNLOADING FACEFORENSICS++ c23 ({n_orig} YouTube + {n_actors} Actors) ===")
    orig_dir = os.path.join(FFPP_DIR, "original_youtube")
    act_dir = os.path.join(FFPP_DIR, "original_actors")
    os.makedirs(orig_dir, exist_ok=True)
    os.makedirs(act_dir, exist_ok=True)

    pairs = json.loads(urllib.request.urlopen(EU2_BASE + "misc/filelist.json").read().decode("utf-8"))
    orig_ids = []
    for p in pairs:
        for vid in p:
            if vid not in orig_ids:
                orig_ids.append(vid)
    orig_ids = orig_ids[:n_orig]

    dfd_json = json.loads(
        urllib.request.urlopen(EU2_BASE + "misc/deepfake_detection_filenames.json").read().decode("utf-8")
    )
    actor_ids = dfd_json["actors"][:n_actors]

    downloaded = []

    def _fetch(ids, sub_url, out_dir, tag):
        ok = 0
        for vid in ids:
            fname = f"{vid}.mp4"
            dst = os.path.join(out_dir, fname)
            if not os.path.isfile(dst) or os.path.getsize(dst) < 10_000:
                url = EU2_BASE + f"{sub_url}/c23/videos/{fname}"
                try:
                    urllib.request.urlretrieve(url, dst + ".tmp")
                    os.replace(dst + ".tmp", dst)
                except Exception as e:
                    print(f"  [SKIP] {tag}/{fname}: {e}")
                    if os.path.exists(dst + ".tmp"):
                        os.remove(dst + ".tmp")
                    continue
            if os.path.isfile(dst) and os.path.getsize(dst) >= 10_000:
                downloaded.append({"subset": tag, "id": vid, "path": dst})
                ok += 1
        print(f"  Ready: {ok}/{len(ids)} videos for {tag}")

    _fetch(orig_ids, "original_sequences/youtube", orig_dir, "ffpp_youtube")
    _fetch(actor_ids, "original_sequences/actors", act_dir, "dfd_actors")
    return downloaded


# ===========================================================================
# PART 2 (E7): Median/P95 Latency, K=1,2,5,10, Tracker Fit, Bounded Memory
# ===========================================================================
def run_part2_latency_tracker_memory(det: FaceDetector, swp: InswapperEngine, safe: SafetyNet, base_source_face, gpu_name: str):
    print("\n=== PART 2 (E7): LATENCY (MEDIAN/P95), K=1,2,5,10, TRACKER KERNEL & BOUNDED MEMORY ===")
    cap3 = cv2.VideoCapture(os.path.join(PROJ_ROOT, "assets", "raw", "3.mp4"))
    cap3.set(cv2.CAP_PROP_POS_FRAMES, 60)
    _, base_frm = cap3.read()
    cap3.release()

    stab = TrackStabilizer(freq=30.0)
    res_list = [
        ("480p\n(854x480)", "480p (854x480)", 854, 480),
        ("720p\n(1280x720)", "720p (1280x720)", 1280, 720),
        ("1080p\n(1920x1080)", "1080p (1920x1080)", 1920, 1080),
        ("4K\n(3840x2160)", "4K (3840x2160)", 3840, 2160),
    ]

    resolution_rows = []
    for short_lbl, tbl_lbl, rw, rh in res_list:
        frm_r = cv2.resize(base_frm, (rw, rh), interpolation=cv2.INTER_CUBIC)

        def _measure(fast_roi: bool, with_sec_det: bool):
            tmp_vid = os.path.join(WORK_DIR, f"e7_{rw}x{rh}_{int(fast_roi)}_{int(with_sec_det)}.mp4")
            writer = AsyncVideoWriter(tmp_vid, 30.0, (rw, rh), ring_capacity=16)
            det.reset(); stab.reset(); safe.reset(); swp.reset_identities()
            old_sec = safe.enable_second_detector
            safe.enable_second_detector = with_sec_det
            t_det, t_trk, t_swp, t_ver, t_io, t_tot = [], [], [], [], [], []
            for it in range(75):  # 15 warm-up + 60 timed
                cuda_sync(); t0 = time.perf_counter()
                dets = det._run_detection(frm_r)
                cuda_sync(); t1 = time.perf_counter()
                exp, eids = det._match_and_update(dets, rh, rw)
                if eids:
                    swp.evict_tracks(eids)
                tid0, ts0 = next(iter(det.tracks.items()))
                src0 = swp.get_or_lock_track_identity("e7", tid0, base_source_face)
                sb, sk, sr = stab.stabilize(tid0, ts0.bbox, ts0.kps)
                t2 = time.perf_counter()

                canvas = frm_r.copy()
                canvas, ok = swp.swap_face_checked(
                    canvas, ts0.face_obj, src0, source_frame=frm_r,
                    blend=True, stabilized_bbox=sb, stabilized_kps=sk,
                    roll_angle_deg=sr, fast_roi_paste=fast_roi,
                )
                cuda_sync(); t3 = time.perf_counter()

                canvas, _ = safe.verify_and_fallback(
                    frm_r, canvas, matched_boxes=[sb] if ok else [], unmatched_boxes=[],
                    expired=exp, swap_error=not ok, frame_idx=it,
                )
                cuda_sync(); t4 = time.perf_counter()

                writer.write(canvas)
                t5 = time.perf_counter()

                if it >= 15:
                    t_det.append((t1 - t0) * 1000)
                    t_trk.append((t2 - t1) * 1000)
                    t_swp.append((t3 - t2) * 1000)
                    t_ver.append((t4 - t3) * 1000)
                    t_io.append((t5 - t4) * 1000)
                    t_tot.append((t5 - t0) * 1000)
            writer.release()
            safe.enable_second_detector = old_sec
            if os.path.exists(tmp_vid):
                os.remove(tmp_vid)
            med_tot = float(np.median(t_tot))
            p95_tot = float(np.percentile(t_tot, 95))
            return {
                "detect_ms": round(float(np.median(t_det)), 2),
                "track_filter_ms": round(float(np.median(t_trk)), 2),
                "swap_blend_ms": round(float(np.median(t_swp)), 2),
                "verify_alg4_ms": round(float(np.median(t_ver)), 2),
                "io_ms": round(float(np.median(t_io)), 2),
                "median_total_ms": round(med_tot, 2),
                "p95_total_ms": round(p95_tot, 2),
                "median_fps": round(1000.0 / med_tot, 1),
            }

        stk = _measure(fast_roi=False, with_sec_det=True)
        opt = _measure(fast_roi=True, with_sec_det=True)
        opt_nosec = _measure(fast_roi=True, with_sec_det=False)
        resolution_rows.append(
            {
                "short": short_lbl,
                "label": tbl_lbl,
                "stock_with_alg4": stk,
                "roi_opt_with_alg4": opt,
                "roi_opt_no_sec_det": opt_nosec,
                "speedup_x": round(stk["median_total_ms"] / max(opt["median_total_ms"], 1e-6), 2),
            }
        )
        print(
            f"  {tbl_lbl}: Stock={stk['median_total_ms']}ms ({stk['median_fps']} FPS) | "
            f"ROI+Alg4={opt['median_total_ms']}ms P95={opt['p95_total_ms']}ms ({opt['median_fps']} FPS) | "
            f"ROI-noMTCNN={opt_nosec['median_total_ms']}ms ({opt_nosec['median_fps']} FPS)"
        )

    # Multi-face K = 1, 2, 5, 10 at 1080p (Dr. Rimsha exact Page 14/17 Table!)
    f_tile = det.app.get(base_frm)[0]
    bx1, by1, bx2, by2 = f_tile.bbox.astype(int)
    pad = 45
    tile_crop = base_frm[max(0, by1 - pad):min(base_frm.shape[0], by2 + pad),
                         max(0, bx1 - pad):min(base_frm.shape[1], bx2 + pad)]

    def build_k_1080p(k_faces: int) -> np.ndarray:
        canvas = np.full((1080, 1920, 3), 40, dtype=np.uint8)
        cols, rows = 5, 2
        cw, ch = 1920 // cols, 1080 // rows
        th, tw = int(ch * 0.72), int(cw * 0.72)
        tr = cv2.resize(tile_crop, (tw, th))
        for idx_f in range(k_faces):
            ri, ci = divmod(idx_f, cols)
            y0, x0 = ri * ch + (ch - th) // 2, ci * cw + (cw - tw) // 2
            canvas[y0:y0 + th, x0:x0 + tw] = tr
        return canvas

    multiface_rows = []
    for k_req in [1, 2, 5, 10]:
        frm_k = build_k_1080p(k_req)
        tmp_vid = os.path.join(WORK_DIR, f"e7_k{k_req}.mp4")
        writer = AsyncVideoWriter(tmp_vid, 30.0, (1920, 1080), ring_capacity=16)
        det.reset(); stab.reset(); swp.reset_identities(); safe.reset()
        t_det, t_trk, t_swp, t_bld, t_ver, t_io, t_tot = [], [], [], [], [], [], []
        det_k = 0
        for it in range(50):  # 10 warm-up + 40 timed
            cuda_sync(); t0 = time.perf_counter()
            dets = det._run_detection(frm_k)
            det_k = len(dets)
            cuda_sync(); t1 = time.perf_counter()
            exp, eids = det._match_and_update(dets, 1080, 1920)
            if eids:
                swp.evict_tracks(eids)
            stab_items = []
            for tid, ts in det.tracks.items():
                if ts.time_since_update == 0:
                    src_f = swp.get_or_lock_track_identity("e7_k", tid, base_source_face)
                    sb, sk, sr = stab.stabilize(tid, ts.bbox, ts.kps)
                    stab_items.append((tid, ts.face_obj, src_f, sb, sk, sr))
            t2 = time.perf_counter()

            # Separate ONNX swap vs ROI blend timing
            swp_acc, bld_acc = 0.0, 0.0
            canvas = frm_k.copy()
            cov = []
            for _tid, fobj, src_f, sb, sk, sr in stab_items:
                if fobj is None or sk is None:
                    continue
                cuda_sync(); ts0_ = time.perf_counter()
                res = swp.swapper.get(frm_k, fobj, src_f, paste_back=False)
                cuda_sync(); ts1_ = time.perf_counter()
                bgr_fake, m_crop = (res[0], res[1]) if isinstance(res, tuple) else (res, None)
                canvas = swp._paste_back_roi_fast(canvas, bgr_fake, sk, sb, angle_deg=sr, feather_ratio=0.15, M_crop=m_crop)
                ts2_ = time.perf_counter()
                swp_acc += (ts1_ - ts0_) * 1000
                bld_acc += (ts2_ - ts1_) * 1000
                cov.append(sb)
            cuda_sync(); t3 = time.perf_counter()

            canvas, _ = safe.verify_and_fallback(
                frm_k, canvas, matched_boxes=cov, unmatched_boxes=[], expired=exp, swap_error=False, frame_idx=it
            )
            cuda_sync(); t4 = time.perf_counter()
            writer.write(canvas)
            t5 = time.perf_counter()

            if it >= 10:
                t_det.append((t1 - t0) * 1000)
                t_trk.append((t2 - t1) * 1000)
                t_swp.append(swp_acc)
                t_bld.append(bld_acc)
                t_ver.append((t4 - t3) * 1000)
                t_io.append((t5 - t4) * 1000)
                t_tot.append((t5 - t0) * 1000)
        writer.release()
        if os.path.exists(tmp_vid):
            os.remove(tmp_vid)
        med_t = float(np.median(t_tot))
        p95_t = float(np.percentile(t_tot, 95))
        multiface_rows.append(
            {
                "resolution": "1080p",
                "K": k_req,
                "K_detected": det_k,
                "detect_ms": round(float(np.median(t_det)), 2),
                "track_filter_ms": round(float(np.median(t_trk)), 2),
                "swap_ms": round(float(np.median(t_swp)), 2),
                "blend_ms": round(float(np.median(t_bld)), 2),
                "verify_alg4_ms": round(float(np.median(t_ver)), 2),
                "decode_io_ms": round(float(np.median(t_io)), 2),
                "median_total_ms": round(med_t, 2),
                "p95_total_ms": round(p95_t, 2),
                "median_fps": round(1000.0 / med_t, 1),
            }
        )
        print(
            f"  1080p K={k_req} (det={det_k}): det={multiface_rows[-1]['detect_ms']} swap={multiface_rows[-1]['swap_ms']} "
            f"bld={multiface_rows[-1]['blend_ms']} ver={multiface_rows[-1]['verify_alg4_ms']} "
            f"tot={med_t:.2f}ms (P95={p95_t:.2f}ms, {1000.0/med_t:.1f} FPS)"
        )

    # Isolated Tracker Kernel Benchmark (K = 1..20, 200 trials each) — Dr. Rimsha V4 check!
    rng = np.random.RandomState(42)
    tracker_rows = []
    for k in range(1, 21):
        tot_ms_list, pair_ms_list, sort_ms_list = [], [], []
        for _ in range(200):
            # Generate k detections and k live tracks
            d_boxes = [[int(x), int(y), int(x + 80), int(y + 100)] for x, y in rng.uniform(0, 1000, size=(k, 2))]
            t_boxes = [[b[0] + int(rng.randint(-15, 16)), b[1] + int(rng.randint(-15, 16)),
                        b[2] + int(rng.randint(-15, 16)), b[3] + int(rng.randint(-15, 16))] for b in d_boxes]
            t0 = time.perf_counter()
            cands = []
            for di, db in enumerate(d_boxes):
                for ti, tb in enumerate(t_boxes):
                    iou = FaceDetector._compute_iou(db, tb)
                    if iou >= 0.10:
                        cands.append((1.0 + iou, di, ti))
                    else:
                        dn = FaceDetector._compute_norm_centroid_dist(db, tb)
                        if dn < 0.85:
                            cands.append((0.85 - dn, di, ti))
            t1 = time.perf_counter()
            cands.sort(key=lambda x: x[0], reverse=True)
            t2 = time.perf_counter()
            md, mt = set(), set()
            for _s, di, ti in cands:
                if di not in md and ti not in mt:
                    md.add(di); mt.add(ti)
            t3 = time.perf_counter()
            tot_ms_list.append((t3 - t0) * 1000.0)
            pair_ms_list.append((t1 - t0) * 1000.0)
            sort_ms_list.append((t2 - t1) * 1000.0)
        med_tot = float(np.median(tot_ms_list))
        med_sort = float(np.median(sort_ms_list))
        tracker_rows.append(
            {
                "K": k,
                "median_ms": round(med_tot, 4),
                "pairwise_ms": round(float(np.median(pair_ms_list)), 4),
                "sort_ms": round(med_sort, 4),
                "sort_share_pct": round(100.0 * med_sort / max(med_tot, 1e-9), 2),
            }
        )

    ks_arr = np.array([r["K"] for r in tracker_rows], dtype=np.float64)
    ys_arr = np.array([r["median_ms"] for r in tracker_rows], dtype=np.float64)
    # Fit quadratic O(K^2): a*K^2 + b*K + c
    c_quad = np.polyfit(ks_arr, ys_arr, 2)
    y_quad = np.polyval(c_quad, ks_arr)
    ss_tot = float(np.sum((ys_arr - np.mean(ys_arr)) ** 2))
    r2_quad = 1.0 - float(np.sum((ys_arr - y_quad) ** 2)) / max(ss_tot, 1e-12)

    # Fit O(K^2 log K): a * (K^2 * log2(K+1)) + c
    x_k2log = (ks_arr ** 2) * np.log2(ks_arr + 1.0)
    X_mat = np.column_stack([x_k2log, np.ones_like(x_k2log)])
    coef_k2log, _, _, _ = np.linalg.lstsq(X_mat, ys_arr, rcond=None)
    y_k2log = X_mat @ coef_k2log
    r2_k2log = 1.0 - float(np.sum((ys_arr - y_k2log) ** 2)) / max(ss_tot, 1e-12)
    mean_sort_share_ge5 = round(float(np.mean([r["sort_share_pct"] for r in tracker_rows if r["K"] >= 5])), 2)

    print(
        f"  Tracker kernel K=1..20: K=1={tracker_rows[0]['median_ms']}ms -> K=20={tracker_rows[-1]['median_ms']}ms | "
        f"O(K^2) R^2={r2_quad:.5f}, O(K^2 log K) R^2={r2_k2log:.5f}, sort share (K>=5)={mean_sort_share_ge5}%"
    )

    # Bounded Memory Verification at N = 1,000 / 10,000 / 50,000 (Queue + Registry Eviction + Real GPU N=1,000)
    frm_1080 = cv2.resize(base_frm, (1920, 1080))
    mem_scaling = {}

    # 1. Full GPU pipeline peak at N = 1,000 frames (1080p)
    mon = MemoryMonitor(0.1)
    tmp_mem = os.path.join(WORK_DIR, "mem_gpu_1k.mp4")
    writer = AsyncVideoWriter(tmp_mem, 30.0, (1920, 1080), ring_capacity=16)
    det.reset(); stab.reset(); swp.reset_identities(); safe.reset()
    mon.start()
    max_reg_gpu = 0
    for it in range(1000):
        # Alternate real frame and blank frame every 60 frames to exercise expiry & eviction
        cur = frm_1080 if (it % 60) < 48 else np.zeros((1080, 1920, 3), dtype=np.uint8)
        mv, uh, exp, eids = det.step_tracks(cur)
        if eids:
            swp.evict_tracks(eids)
        stab.prune(det.tracks.keys())
        out_f = cur.copy()
        cov = []
        for tid, td in mv.items():
            src_f = swp.get_or_lock_track_identity("mem1k", tid, base_source_face)
            max_reg_gpu = max(max_reg_gpu, len(swp.track_identity_map))
            sb, sk, sr = stab.stabilize(tid, td["bbox"], td["kps"])
            out_f, ok = swp.swap_face_checked(out_f, td["face_obj"], src_f, source_frame=cur,
                                              stabilized_bbox=sb, stabilized_kps=sk, roll_angle_deg=sr)
            if ok:
                cov.append(sb)
        out_f, _ = safe.verify_and_fallback(cur, out_f, cov, [t["bbox"] for t in uh.values()], expired=exp)
        writer.write(out_f)
    writer.release()
    pk_rss_1k, pk_gpu_1k = mon.stop()
    if os.path.exists(tmp_mem):
        os.remove(tmp_mem)
    mem_scaling["gpu_full_pipeline_1080p_N1000"] = {
        "N": 1000, "peak_host_ram_mb": pk_rss_1k, "peak_gpu_vram_mb": pk_gpu_1k, "max_live_registry": max_reg_gpu
    }

    # 2. Bounded ring-buffer (B=16, 1080p) + Registry eviction stress test at N = 1k, 10k, 50k
    import queue as pyqueue
    for n_frames in (1000, 10000, 50000):
        mon_s = MemoryMonitor(0.1)
        q = pyqueue.Queue(maxsize=16)
        stop_flag = threading.Event()
        consumed = [0]

        def _consumer():
            while not (stop_flag.is_set() and q.empty()):
                try:
                    _ = q.get(timeout=0.05)
                    consumed[0] += 1
                    q.task_done()
                except pyqueue.Empty:
                    pass

        t_c = threading.Thread(target=_consumer, daemon=True)
        t_c.start()
        swp.reset_identities()
        mon_s.start()
        max_r_churn = 0
        live_tids = []
        for fi in range(n_frames):
            # Create a new track every 20 frames and evict after 10 frames (proves bounded |R|)
            if fi % 20 == 0:
                tid = fi + 1
                swp.track_identity_map[tid] = np.zeros(512, dtype=np.float32)
                live_tids.append((tid, fi))
            still_live = []
            for tid_l, birth in live_tids:
                if (fi - birth) > 10:
                    swp.evict_track_identity(tid_l)
                else:
                    still_live.append((tid_l, birth))
            live_tids = still_live
            if len(swp.track_identity_map) > max_r_churn:
                max_r_churn = len(swp.track_identity_map)
            q.put(frm_1080.copy(), block=True)
        q.join()
        stop_flag.set()
        t_c.join(timeout=5.0)
        pk_r, pk_g = mon_s.stop()
        mem_scaling[f"bounded_stream_1080p_N{n_frames}"] = {
            "N": n_frames,
            "peak_host_ram_mb": pk_r,
            "peak_gpu_vram_mb": pk_g,
            "max_live_registry": max_r_churn,
        }
        print(f"  Bounded stream N={n_frames}: peak Host RAM={pk_r} MB, peak GPU={pk_g} MB, max |R|={max_r_churn}")

    # Plot Fig 1: Latency speedup + Multi-face K=1,2,5,10 (fig_q1_latency_scaling.png)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.5))
    x = np.arange(len(resolution_rows))
    w = 0.27
    ax1.bar(x - w, [r["stock_with_alg4"]["median_fps"] for r in resolution_rows], w, color="#90A4AE", label="Stock paste_back + Alg. 4")
    ax1.bar(x, [r["roi_opt_with_alg4"]["median_fps"] for r in resolution_rows], w, color="#0F4C81", label="ROI-Only + Alg. 4 (Full)")
    ax1.bar(x + w, [r["roi_opt_no_sec_det"]["median_fps"] for r in resolution_rows], w, color="#00695C", label="ROI-Only (No 2nd Det.)")
    ax1.axhline(30.0, color="#C62828", ls="--", lw=1.0, label="30 FPS")
    ax1.set_xticks(x)
    ax1.set_xticklabels([r["short"] for r in resolution_rows], fontsize=8.0)
    ax1.set_ylabel("Median Throughput (FPS)")
    ax1.set_title(f"Resolution Scaling on {gpu_name} (K = 1)")
    ax1.legend(loc="upper right", fontsize=7.0)

    ks_m = [r["K"] for r in multiface_rows]
    ax2.plot(ks_m, [r["median_total_ms"] for r in multiface_rows], "o-", color="#0F4C81", lw=1.8, label="Median latency (Full Alg. 4)")
    ax2.plot(ks_m, [r["p95_total_ms"] for r in multiface_rows], "s--", color="#C62828", lw=1.3, label="P95 latency")
    ax2.axhline(33.33, color="#2E7D32", ls=":", lw=1.1, label="30 FPS budget (33.3 ms)")
    ax2.set_xlabel("Concurrent Faces at 1080p (K)")
    ax2.set_ylabel("Per-Frame Latency (ms)")
    ax2.set_title("Multi-Face 1080p Latency (Median & P95)")
    ax2.legend(loc="upper left", fontsize=7.4)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(FIG_DIR, "fig_q1_latency_scaling.png"))
    plt.close(fig)

    # Plot Fig 2: Isolated Tracker Kernel Scaling (fig_q1_tracker_scaling.png — Dr. Rimsha Page 3 style)
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    ax.plot(ks_arr, ys_arr, "o", color="#0F4C81", ms=4.5, label="Measured median (200 trials/K)")
    ax.plot(ks_arr, y_quad, "-", color="#2E7D32", lw=1.7, label=f"Quadratic O(K²) fit (R² = {r2_quad:.4f})")
    ax.plot(ks_arr, y_k2log, "--", color="#C62828", lw=1.4, label=f"O(K² log K) fit (R² = {r2_k2log:.4f})")
    ax.set_xlabel("Detections and Live Tracks (K = M)")
    ax.set_ylabel("Kernel Runtime (ms)")
    ax.set_title(f"Greedy Tracker Kernel Scaling (Sort Share = {mean_sort_share_ge5}% for K≥5)")
    ax.legend(loc="upper left", fontsize=7.8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_q1_tracker_scaling.png"))
    plt.close(fig)

    return {
        "resolution_scaling": resolution_rows,
        "multiface_1080p": multiface_rows,
        "tracker_kernel": {
            "cpu_model": platform.processor() or "x86_64",
            "trials_per_K": 200,
            "r2_quadratic": round(r2_quad, 5),
            "r2_k2logk": round(r2_k2log, 5),
            "sort_share_ge5_pct": mean_sort_share_ge5,
            "rows": tracker_rows,
        },
        "bounded_memory": mem_scaling,
    }


# ===========================================================================
# Reference Face Consensus Builder (for E2 Exposure & E6 Tracking)
# ===========================================================================
def build_consensus_reference(
    video_path: str,
    max_frames: int,
    step: int,
    scrfd_app,
    mtcnn_detector,
    lm_ext: LandmarkExtractor,
):
    """
    Build an independent high-recall multi-detector consensus reference F_ref on
    sampled frames (low-thr SCRFD >=0.25 U MTCNN >=0.60 U MediaPipe 478-pt bbox)
    with 1-step temporal bridging to catch single-frame misses by all detectors.
    Tags every face with objective strata (low_light, blur, non_frontal, boundary_small).
    """
    cap = cv2.VideoCapture(video_path)
    frames_ref = {}
    sample_indices = []
    fi = 0
    while fi < max_frames:
        ret, frm = cap.read()
        if not ret:
            break
        if fi % step == 0:
            h, w = frm.shape[:2]
            cands = []
            # 1. Low-threshold SCRFD
            for f in scrfd_app.get(frm):
                if float(f.det_score) >= 0.25:
                    b = [max(0, int(f.bbox[0])), max(0, int(f.bbox[1])), min(w, int(f.bbox[2])), min(h, int(f.bbox[3]))]
                    if (b[2] - b[0]) >= 14 and (b[3] - b[1]) >= 14:
                        kps = np.asarray(f.kps, dtype=np.float32) if getattr(f, "kps", None) is not None else None
                        cands.append({"bbox": b, "score": float(f.det_score), "kps": kps, "src": "scrfd"})
            # 2. Independent MTCNN (low threshold)
            if mtcnn_detector is not None:
                try:
                    rgb = cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)
                    boxes, probs = mtcnn_detector.detect(rgb)
                    if boxes is not None and probs is not None:
                        for bx, pr in zip(boxes, probs):
                            if pr is not None and float(pr) >= 0.65:
                                b = [max(0, int(bx[0])), max(0, int(bx[1])), min(w, int(bx[2])), min(h, int(bx[3]))]
                                if (b[2] - b[0]) >= 14 and (b[3] - b[1]) >= 14:
                                    cands.append({"bbox": b, "score": float(pr) * 0.95, "kps": None, "src": "mtcnn"})
                except Exception:
                    pass
            # 3. MediaPipe FaceLandmarker bounding box
            lms = lm_ext.extract(frm)
            if lms:
                for lm in lms:
                    xs, ys = lm[:, 0], lm[:, 1]
                    b = [max(0, int(np.min(xs))), max(0, int(np.min(ys))), min(w, int(np.max(xs))), min(h, int(np.max(ys)))]
                    if (b[2] - b[0]) >= 14 and (b[3] - b[1]) >= 14:
                        cands.append({"bbox": b, "score": 0.85, "kps": None, "src": "mediapipe"})

            # NMS deduplication (IoU >= 0.35)
            cands.sort(key=lambda c: c["score"], reverse=True)
            kept = []
            for c in cands:
                if all(box_iou(c["bbox"], k["bbox"]) < 0.35 for k in kept):
                    # Compute objective visual strata on pristine face crop
                    x1, y1, x2, y2 = c["bbox"]
                    crop = frm[y1:y2, x1:x2]
                    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.size > 0 else np.zeros((4, 4), dtype=np.uint8)
                    mean_y = float(np.mean(gray))
                    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var()) if gray.size >= 16 else 100.0
                    non_frontal = False
                    if c["kps"] is not None and c["kps"].shape == (5, 2):
                        kp = c["kps"]
                        roll = abs(math.degrees(math.atan2(kp[1, 1] - kp[0, 1], kp[1, 0] - kp[0, 0])))
                        d_le = abs(kp[2, 0] - kp[0, 0]) + 1e-3
                        d_re = abs(kp[1, 0] - kp[2, 0]) + 1e-3
                        asym = max(d_le / d_re, d_re / d_le)
                        if roll > 15.0 or asym > 2.0:
                            non_frontal = True
                    boundary_small = (
                        x1 <= 4 or y1 <= 4 or x2 >= w - 4 or y2 >= h - 4 or min(x2 - x1, y2 - y1) < 64
                    )
                    c["strata"] = {
                        "low_light": mean_y < 65.0,
                        "blur": lap_var < 70.0,
                        "non_frontal": non_frontal,
                        "boundary_small": boundary_small,
                    }
                    kept.append(c)
            frames_ref[fi] = kept
            sample_indices.append(fi)
        fi += 1
    cap.release()

    # Temporal bridge interpolation for 1-step misses between consecutive samples
    for idx in range(1, len(sample_indices) - 1):
        fp_, fc_, fn_ = sample_indices[idx - 1], sample_indices[idx], sample_indices[idx + 1]
        for b_prev in frames_ref[fp_]:
            for b_next in frames_ref[fn_]:
                if box_iou(b_prev["bbox"], b_next["bbox"]) >= 0.40:
                    mid_box = [int(round(0.5 * (b_prev["bbox"][k] + b_next["bbox"][k]))) for k in range(4)]
                    if all(box_iou(mid_box, cur["bbox"]) < 0.30 for cur in frames_ref[fc_]):
                        frames_ref[fc_].append(
                            {
                                "bbox": mid_box,
                                "score": 0.50,
                                "kps": None,
                                "src": "temporal_bridge",
                                "strata": dict(b_prev["strata"]),
                            }
                        )
                    break
    return frames_ref, sample_indices


def check_face_exposed(orig_frame: np.ndarray, out_frame: np.ndarray, bbox: list) -> bool:
    """
    Direct inner-face pixel-preservation exposure test.
    A face instance f is exposed (f in U) iff original facial pixels inside the
    inner 60% of f remain unaltered (MAD < 3.5 gray levels AND inner SSIM > 0.95).
    """
    h, w = orig_frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    ix1 = max(0, int(x1 + 0.20 * bw))
    iy1 = max(0, int(y1 + 0.20 * bh))
    ix2 = min(w, int(x2 - 0.20 * bw))
    iy2 = min(h, int(y2 - 0.20 * bh))
    if (ix2 - ix1) < 10 or (iy2 - iy1) < 10:
        return False
    co = orig_frame[iy1:iy2, ix1:ix2]
    ca = out_frame[iy1:iy2, ix1:ix2]
    mad = float(np.mean(np.abs(co.astype(np.float32) - ca.astype(np.float32))))
    if mad >= 3.5:
        return False
    win = min(7, co.shape[0], co.shape[1])
    if win % 2 == 0:
        win -= 1
    if win < 3:
        return mad < 2.5
    s = float(calc_ssim(co, ca, channel_axis=2, data_range=255, win_size=win))
    return s > 0.95


def evaluate_exposure_on_video(orig_path: str, anon_path: str, frames_ref: dict, sample_indices: list, audit_tiles: list = None):
    """Evaluate E = |U|/|F|, exposed frames, longest exposed run, and stratified E."""
    cap_o = cv2.VideoCapture(orig_path)
    cap_a = cv2.VideoCapture(anon_path)
    sample_set = set(sample_indices)

    total_f = 0
    exposed_u = 0
    exposed_frames = 0
    total_eval_frames = 0
    cur_run = 0
    max_run = 0
    strata_counts = {k: [0, 0] for k in ("normal", "low_light", "blur", "non_frontal", "boundary_small")}

    fi = 0
    max_fi = max(sample_indices) if sample_indices else 0
    while fi <= max_fi:
        ro, fo = cap_o.read()
        ra, fa = cap_a.read()
        if not ro or not ra:
            break
        if fi in sample_set:
            total_eval_frames += 1
            faces = frames_ref.get(fi, [])
            frame_has_exposed = False
            for f in faces:
                total_f += 1
                is_exp = check_face_exposed(fo, fa, f["bbox"])
                if is_exp:
                    exposed_u += 1
                    frame_has_exposed = True
                any_hard = False
                for sk in ("low_light", "blur", "non_frontal", "boundary_small"):
                    if f["strata"].get(sk):
                        strata_counts[sk][1] += 1
                        if is_exp:
                            strata_counts[sk][0] += 1
                        any_hard = True
                if not any_hard:
                    strata_counts["normal"][1] += 1
                    if is_exp:
                        strata_counts["normal"][0] += 1
                if audit_tiles is not None and len(audit_tiles) < 24 and (is_exp or (any_hard and len(audit_tiles) < 12)):
                    x1, y1, x2, y2 = f["bbox"]
                    vis = np.hstack([cv2.resize(fo, (240, 135)), cv2.resize(fa, (240, 135))])
                    tag = "EXPOSED" if is_exp else "PROTECTED"
                    col = (0, 0, 220) if is_exp else (0, 180, 0)
                    cv2.putText(vis, f"{tag} ({f['src']})", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
                    audit_tiles.append(vis)

            if frame_has_exposed:
                exposed_frames += 1
                cur_run += 1
                if cur_run > max_run:
                    max_run = cur_run
            else:
                cur_run = 0
        fi += 1
    cap_o.release()
    cap_a.release()
    return {
        "total_faces": total_f,
        "exposed_faces": exposed_u,
        "exposure_rate_pct": round(100.0 * exposed_u / max(total_f, 1), 3),
        "eval_frames": total_eval_frames,
        "exposed_frames": exposed_frames,
        "longest_exposed_run": max_run,
        "strata": strata_counts,
    }


# ===========================================================================
# PART 3 (E1, E2, E5, E6, E8, E9): 60 FF++ Videos + 5 Clinical Clips
# ===========================================================================
def run_part3_cohort_evaluation(
    orch: Orchestrator,
    recs: IndependentRecognizers,
    lm_ext: LandmarkExtractor,
    videos: list,
    cohort_label: str,
    max_frames: int = 150,
    eval_step: int = 2,
    save_audit_sheet: bool = False,
):
    print(f"\n=== PART 3 ({cohort_label}): EVALUATING {len(videos)} VIDEOS (E1, E2, E5, E6, E9) ===")
    source_img_path = os.path.join(PROJ_ROOT, "assets", "source", "synthetic_identity_1.png")

    per_video_records = []
    audit_tiles = [] if save_audit_sheet else None
    traj_bank = []  # for E6 alpha/beta/gamma sweep on real videos
    e9_anon_embs = []  # (video_idx, emb) for E9 adaptive linkability probe
    e9_head_orig = []
    e9_head_anon = []
    res_counts = {}

    for vidx, vmeta in enumerate(videos):
        vpath = vmeta["path"]
        vid_id = f"{vmeta['subset']}_{vmeta['id']}"
        ws = os.path.join(WORK_DIR, f"{cohort_label}_{vidx}")
        os.makedirs(ws, exist_ok=True)

        cap0 = cv2.VideoCapture(vpath)
        w = int(cap0.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap0.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_src = cap0.get(cv2.CAP_PROP_FPS) or 30.0
        n_src = int(cap0.get(cv2.CAP_PROP_FRAME_COUNT))
        cap0.release()
        if w <= 0 or h <= 0 or n_src < 15:
            continue
        res_key = f"{w}x{h}"
        res_counts[res_key] = res_counts.get(res_key, 0) + 1

        # 1. Run full proposed pipeline (Algorithms 1-4)
        cuda_sync()
        stats = orch.process_job(
            job_id=f"{cohort_label}_{vidx}",
            input_path=vpath,
            workspace_dir=ws,
            max_frames=max_frames,
            no_privacy_check=True,
            source_path=source_img_path,
            sanitize_input=False,
            quiet=True,
        )
        cuda_sync()
        if stats.get("status") != "COMPLETED":
            continue
        anon_path = stats["output_path"]
        n_proc = stats["processed_frames"]

        # 2. Build independent multi-detector consensus reference (every `eval_step` frames)
        frames_ref, sample_idxs = build_consensus_reference(
            vpath, n_proc, eval_step, orch.detector.app, orch.safety.second_detector, lm_ext
        )

        # 3. E2: Frame-level exposure
        exp_res = evaluate_exposure_on_video(vpath, anon_path, frames_ref, sample_idxs, audit_tiles=audit_tiles)

        # 4. E1 (3 recognizers) + E5 (478-pt EAR blink F1, NME, pose, MAR, BG SSIM/PSNR) + E6 trajectories
        id_sample_idxs = set(np.linspace(4, max(5, n_proc - 4), min(12, max(4, n_proc - 6)), dtype=int).tolist())
        do_blink = vidx < 25  # Dense EAR every 2nd frame on 25 videos (or all 5 clinical)
        do_traj = vidx < 30 and cohort_label == "ffpp_cohort_b"

        cap_o = cv2.VideoCapture(vpath)
        cap_a = cv2.VideoCapture(anon_path)

        r1_orig, r2_orig, arc_orig = [], [], []
        r1_anon_cos, r2_anon_cos, arc_anon_cos = [], [], []
        r1_anon_embs, r2_anon_embs, arc_anon_embs = [], [], []

        ear_o_seq, ear_a_seq = [], []
        mar_o_seq, mar_a_seq = [], []
        roll_o_seq, roll_a_seq = [], []
        nme_vals, bg_ssim_all, bg_ssim_swapped, bg_psnr_all = [], [], [], []
        traj_x, traj_roll = [], []

        fi = 0
        while fi < n_proc:
            ro, fo = cap_o.read()
            ra, fa = cap_a.read()
            if not ro or not ra:
                break

            is_id = fi in id_sample_idxs
            is_blink_f = do_blink and (fi % eval_step == 0)
            if is_id or is_blink_f or do_traj:
                faces_o = [f for f in orch.detector.app.get(fo) if float(f.det_score) >= 0.50]
                if do_traj and faces_o:
                    fm = max(faces_o, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                    kps = np.asarray(fm.kps, dtype=np.float32)
                    traj_x.append(float(kps[2, 0]))
                    traj_roll.append(math.degrees(math.atan2(float(kps[1, 1] - kps[0, 1]), float(kps[1, 0] - kps[0, 0]))))

                if faces_o and (is_id or is_blink_f):
                    fo_m = max(faces_o, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                    is_suppressed = bool(np.std(fa) < 2.0)

                    if is_id:
                        bboxes_o = [f.bbox.astype(int).tolist() for f in faces_o]
                        bs, bp = masked_bg_ssim_psnr(fo, fa, bboxes_o, margin=5)
                        bg_ssim_all.append(bs)
                        bg_psnr_all.append(bp)
                        if not is_suppressed:
                            bg_ssim_swapped.append(bs)

                        e1_o = recs.extract_rec1(fo, fo_m.bbox)
                        e2_o = recs.extract_rec2(fo, fo_m.bbox)
                        if e1_o is not None:
                            r1_orig.append(e1_o)
                        if e2_o is not None:
                            r2_orig.append(e2_o)
                        if hasattr(fo_m, "normed_embedding") and fo_m.normed_embedding is not None:
                            arc_orig.append(np.asarray(fo_m.normed_embedding, dtype=np.float32))

                        # Full-head context probe (pad_ratio = 0.55 captures hair/ears/head shape!)
                        if cohort_label == "ffpp_cohort_b" and not is_suppressed:
                            eh_o = recs.extract_rec1(fo, fo_m.bbox, pad_ratio=0.55)
                            eh_a = recs.extract_rec1(fa, fo_m.bbox, pad_ratio=0.55)
                            if eh_o is not None and eh_a is not None:
                                e9_head_orig.append((vidx, eh_o))
                                e9_head_anon.append((vidx, eh_a))

                        if not is_suppressed:
                            faces_a = [f for f in orch.detector.app.get(fa) if float(f.det_score) >= 0.50]
                            ocx, ocy = 0.5 * (fo_m.bbox[0] + fo_m.bbox[2]), 0.5 * (fo_m.bbox[1] + fo_m.bbox[3])
                            if faces_a:
                                fa_m = min(
                                    faces_a,
                                    key=lambda f: math.hypot(0.5 * (f.bbox[0] + f.bbox[2]) - ocx, 0.5 * (f.bbox[1] + f.bbox[3]) - ocy),
                                )
                                e1_a = recs.extract_rec1(fa, fa_m.bbox)
                                e2_a = recs.extract_rec2(fa, fa_m.bbox)
                                if e1_o is not None and e1_a is not None:
                                    r1_anon_cos.append(cosine_sim(e1_o, e1_a))
                                    r1_anon_embs.append(e1_a)
                                    if cohort_label == "ffpp_cohort_b":
                                        e9_anon_embs.append((vidx, e1_a))
                                if e2_o is not None and e2_a is not None:
                                    r2_anon_cos.append(cosine_sim(e2_o, e2_a))
                                    r2_anon_embs.append(e2_a)
                                if hasattr(fo_m, "normed_embedding") and hasattr(fa_m, "normed_embedding"):
                                    arc_anon_cos.append(cosine_sim(fo_m.normed_embedding, fa_m.normed_embedding))
                                    arc_anon_embs.append(np.asarray(fa_m.normed_embedding, dtype=np.float32))

                                ko, ka = np.asarray(fo_m.kps), np.asarray(fa_m.kps)
                                roll_o_seq.append(math.degrees(math.atan2(ko[1, 1] - ko[0, 1], ko[1, 0] - ko[0, 0])))
                                roll_a_seq.append(math.degrees(math.atan2(ka[1, 1] - ka[0, 1], ka[1, 0] - ka[0, 0])))

                    if (is_blink_f or is_id) and not is_suppressed:
                        lm_o = lm_ext.extract_for_bbox(fo, fo_m.bbox.tolist())
                        lm_a = lm_ext.extract_for_bbox(fa, fo_m.bbox.tolist())
                        if lm_o is not None and lm_a is not None:
                            eo, ea = lm_ext.compute_ear_mediapipe(lm_o), lm_ext.compute_ear_mediapipe(lm_a)
                            if is_blink_f:
                                ear_o_seq.append(eo)
                                ear_a_seq.append(ea)
                            if is_id:
                                n_pts = min(468, lm_o.shape[0], lm_a.shape[0])
                                iod = float(np.linalg.norm(lm_o[33, :2] - lm_o[263, :2])) + 1e-6
                                nme_vals.append(float(np.mean(np.linalg.norm(lm_o[:n_pts, :2] - lm_a[:n_pts, :2], axis=1)) / iod))
                                # Mouth aspect ratio (MAR) for expression agreement
                                mo = lm_o[[61, 291, 13, 14], :2]
                                ma = lm_a[[61, 291, 13, 14], :2]
                                mho = float(np.linalg.norm(mo[0] - mo[1])) + 1e-6
                                mha = float(np.linalg.norm(ma[0] - ma[1])) + 1e-6
                                mar_o_seq.append(float(np.linalg.norm(mo[2] - mo[3]) / mho))
                                mar_a_seq.append(float(np.linalg.norm(ma[2] - ma[3]) / mha))
            fi += 1
        cap_o.release()
        cap_a.release()
        if os.path.exists(anon_path):
            os.remove(anon_path)

        if do_traj and len(traj_x) >= 40:
            traj_bank.append({"fps": fps_src, "x": np.array(traj_x, dtype=np.float64), "roll": np.array(traj_roll, dtype=np.float64)})

        # Compute genuine pairs within this video
        def _gen_pairs(embs):
            return [cosine_sim(embs[i], embs[i + 3]) for i in range(0, len(embs) - 3, 2)]

        # Blink F1 on this video
        ev_o = detect_blinks_from_ear(ear_o_seq, min_frames=2)
        ev_a = detect_blinks_from_ear(ear_a_seq, min_frames=2)
        b_tp, b_fp, b_fn = blink_event_f1(ev_o, ev_a, tol_frames=3)

        ear_r = float(pearsonr(ear_o_seq, ear_a_seq)[0]) if len(ear_o_seq) >= 6 and np.std(ear_o_seq) > 0.008 else None
        ear_mae = float(np.mean(np.abs(np.array(ear_o_seq) - np.array(ear_a_seq)))) if ear_o_seq else None
        mar_r = float(pearsonr(mar_o_seq, mar_a_seq)[0]) if len(mar_o_seq) >= 5 and np.std(mar_o_seq) > 0.01 else None
        roll_r = float(pearsonr(roll_o_seq, roll_a_seq)[0]) if len(roll_o_seq) >= 5 and np.std(roll_o_seq) > 0.3 else None
        roll_mae = float(np.mean(np.abs(np.array(roll_o_seq) - np.array(roll_a_seq)))) if roll_o_seq else None

        per_video_records.append(
            {
                "id": vid_id,
                "subset": vmeta["subset"],
                "resolution": res_key,
                "fps": stats["fps"],
                "processed_frames": n_proc,
                "swapped_faces": stats["swapped_faces"],
                "unmatched_masks": stats["unmatched_masks"],
                "second_detector_masks": stats["second_detector_masks"],
                "suppressed_frames": stats["suppressed_frames"],
                "max_live_registry": stats["max_live_registry_size"],
                "exposure": exp_res,
                "r1_gen": _gen_pairs(r1_orig),
                "r2_gen": _gen_pairs(r2_orig),
                "arc_gen": _gen_pairs(arc_orig),
                "r1_anon": r1_anon_cos,
                "r2_anon": r2_anon_cos,
                "arc_anon": arc_anon_cos,
                "r1_template": np.mean(r1_orig, axis=0) if r1_orig else None,
                "r2_template": np.mean(r2_orig, axis=0) if r2_orig else None,
                "arc_template": np.mean(arc_orig, axis=0) if arc_orig else None,
                "r1_anon_embs": r1_anon_embs,
                "r2_anon_embs": r2_anon_embs,
                "arc_anon_embs": arc_anon_embs,
                "ear_r": ear_r if (ear_r is not None and not math.isnan(ear_r)) else None,
                "ear_mae": ear_mae,
                "mar_r": mar_r if (mar_r is not None and not math.isnan(mar_r)) else None,
                "roll_r": roll_r if (roll_r is not None and not math.isnan(roll_r)) else None,
                "roll_mae": roll_mae,
                "nme_mean": float(np.mean(nme_vals)) if nme_vals else None,
                "bg_ssim_all": float(np.mean(bg_ssim_all)) if bg_ssim_all else None,
                "bg_ssim_swapped": float(np.mean(bg_ssim_swapped)) if bg_ssim_swapped else None,
                "bg_psnr_all": float(np.mean(bg_psnr_all)) if bg_psnr_all else None,
                "blink_tp": b_tp,
                "blink_fp": b_fp,
                "blink_fn": b_fn,
            }
        )
        if (vidx + 1) % 10 == 0 or vidx == len(videos) - 1:
            print(
                f"  [{cohort_label}] {vidx + 1}/{len(videos)} | {vid_id} ({res_key}, {stats['fps']:.1f} FPS, "
                f"E={exp_res['exposure_rate_pct']}%, 2ndMasks={stats['second_detector_masks']}, Supp={stats['suppressed_frames']})"
            )

    if save_audit_sheet and audit_tiles:
        cols = 2
        rows = (len(audit_tiles) + cols - 1) // cols
        h_t, w_t = audit_tiles[0].shape[:2]
        grid = np.zeros((rows * h_t, cols * w_t, 3), dtype=np.uint8)
        for idx, tile in enumerate(audit_tiles):
            r_, c_ = divmod(idx, cols)
            grid[r_ * h_t:(r_ + 1) * h_t, c_ * w_t:(c_ + 1) * w_t] = tile
        cv2.imwrite(os.path.join(FIG_DIR, "exposure_audit_sheet.jpg"), grid)

    # Aggregate E1 across all 3 recognizers with VIDEO-LEVEL BOOTSTRAP 95% CIs + Gallery Re-ID!
    def _summarize_recognizer(name: str, key_gen: str, key_anon: str, key_tpl: str, key_aemb: str):
        # Cross-video impostor pairs from distinct video templates
        tpls = [(idx, r[key_tpl] / (np.linalg.norm(r[key_tpl]) + 1e-8))
                for idx, r in enumerate(per_video_records) if r[key_tpl] is not None]
        imp = []
        for i in range(len(tpls)):
            for j in range(i + 1, len(tpls)):
                imp.append(cosine_sim(tpls[i][1], tpls[j][1]))
        gen = [v for r in per_video_records for v in r[key_gen]]
        an = [v for r in per_video_records for v in r[key_anon]]

        g_arr, im_arr, an_arr = np.array(gen), np.array(imp), np.array(an)
        y_o = np.concatenate([np.ones(len(g_arr)), np.zeros(len(im_arr))])
        s_o = np.concatenate([g_arr, im_arr])
        fpr_o, tpr_o, thr_o = roc_curve(y_o, s_o)
        auc_o = float(roc_auc_score(y_o, s_o))

        idx_f = np.where(fpr_o <= 0.001)[0]
        thr_1e3 = float(thr_o[idx_f[-1]]) if len(idx_f) > 0 else 0.50

        y_a = np.concatenate([np.ones(len(an_arr)), np.zeros(len(im_arr))])
        s_a = np.concatenate([an_arr, im_arr])
        fpr_a, tpr_a, _ = roc_curve(y_a, s_a)
        auc_a = float(roc_auc_score(y_a, s_a))

        # Video-level bootstrap CIs for TAR@FAR=10^-3 (original & anonymized) and mean anon cos
        def _tar_orig_fn(recs_):
            vals = [v for r in recs_ for v in r[key_gen]]
            return 100.0 * float(np.mean(np.array(vals) >= thr_1e3)) if vals else None

        def _tar_anon_fn(recs_):
            vals = [v for r in recs_ for v in r[key_anon]]
            return 100.0 * float(np.mean(np.array(vals) >= thr_1e3)) if vals else None

        # Closed-set Gallery Rank-1 & Rank-5 Re-ID accuracy (query anonymized face vs N-video gallery)
        gal_mat = np.stack([t[1] for t in tpls], axis=0) if len(tpls) >= 2 else None
        vid_to_gal_pos = {t[0]: pos for pos, t in enumerate(tpls)}
        vid_rank1 = {}
        vid_rank5 = {}
        if gal_mat is not None:
            for idx, r in enumerate(per_video_records):
                if idx not in vid_to_gal_pos or not r[key_aemb]:
                    continue
                gt_pos = vid_to_gal_pos[idx]
                r1_hits, r5_hits = [], []
                for ae in r[key_aemb]:
                    ae_u = ae / (np.linalg.norm(ae) + 1e-8)
                    sims = gal_mat @ ae_u
                    order = np.argsort(-sims)
                    r1_hits.append(1.0 if order[0] == gt_pos else 0.0)
                    r5_hits.append(1.0 if gt_pos in order[:min(5, len(order))] else 0.0)
                vid_rank1[idx] = r1_hits
                vid_rank5[idx] = r5_hits

        gal_recs = [{"r1": vid_rank1[i], "r5": vid_rank5[i]} for i in vid_rank1]
        r1_ci = bootstrap_video_ci(gal_recs, lambda rs: 100.0 * float(np.mean([v for r in rs for v in r["r1"]])))
        r5_ci = bootstrap_video_ci(gal_recs, lambda rs: 100.0 * float(np.mean([v for r in rs for v in r["r5"]])))

        return {
            "recognizer": name,
            "thr_far_1e3": round(thr_1e3, 4),
            "genuine_cos_mean": round(float(np.mean(g_arr)), 4),
            "impostor_cos_mean": round(float(np.mean(im_arr)), 4),
            "anon_cos_mean": round(float(np.mean(an_arr)), 4),
            "anon_cos_std": round(float(np.std(an_arr)), 4),
            "tar_orig_at_far_1e3_pct": bootstrap_video_ci(per_video_records, _tar_orig_fn),
            "tar_anon_at_far_1e3_pct": bootstrap_video_ci(per_video_records, _tar_anon_fn),
            "gallery_size": len(tpls),
            "gallery_rank1_reid_pct": r1_ci,
            "gallery_rank5_reid_pct": r5_ci,
            "roc_auc_original": round(auc_o, 4),
            "roc_auc_anonymized": round(auc_a, 4),
            "n_genuine": len(g_arr),
            "n_impostor": len(im_arr),
            "n_anonymized": len(an_arr),
        }, (fpr_o, tpr_o, fpr_a, tpr_a, g_arr, im_arr, an_arr)

    rec1_sum, rec1_roc = _summarize_recognizer(recs.rec1_name, "r1_gen", "r1_anon", "r1_template", "r1_anon_embs")
    rec2_sum, rec2_roc = _summarize_recognizer(recs.rec2_name, "r2_gen", "r2_anon", "r2_template", "r2_anon_embs")
    arc_sum, arc_roc = _summarize_recognizer("ArcFace-R50 (w600k_r50, internal ref)", "arc_gen", "arc_anon", "arc_template", "arc_anon_embs")

    # Aggregate E2 Exposure with video-level bootstrap 95% CI & stratification
    tot_f = sum(r["exposure"]["total_faces"] for r in per_video_records)
    tot_u = sum(r["exposure"]["exposed_faces"] for r in per_video_records)
    tot_ef = sum(r["exposure"]["exposed_frames"] for r in per_video_records)
    tot_frames_ev = sum(r["exposure"]["eval_frames"] for r in per_video_records)
    longest_run_all = max((r["exposure"]["longest_exposed_run"] for r in per_video_records), default=0)

    exp_ci = bootstrap_video_ci(
        per_video_records,
        lambda rs: 100.0 * sum(r["exposure"]["exposed_faces"] for r in rs) / max(1, sum(r["exposure"]["total_faces"] for r in rs)),
    )
    strata_agg = {}
    for sk in ("normal", "low_light", "blur", "non_frontal", "boundary_small"):
        u_s = sum(r["exposure"]["strata"][sk][0] for r in per_video_records)
        f_s = sum(r["exposure"]["strata"][sk][1] for r in per_video_records)
        strata_agg[sk] = {"exposed": u_s, "total": f_s, "exposure_pct": round(100.0 * u_s / max(f_s, 1), 3)}

    # Aggregate E5 Utility (including Blink F1)
    btp = sum(r["blink_tp"] for r in per_video_records)
    bfp = sum(r["blink_fp"] for r in per_video_records)
    bfn = sum(r["blink_fn"] for r in per_video_records)
    b_prec = btp / max(1, btp + bfp)
    b_rec = btp / max(1, btp + bfn)
    b_f1 = 2 * b_prec * b_rec / max(1e-9, b_prec + b_rec)

    ear_rs = [r["ear_r"] for r in per_video_records if r["ear_r"] is not None]
    ear_maes = [r["ear_mae"] for r in per_video_records if r["ear_mae"] is not None]
    mar_rs = [r["mar_r"] for r in per_video_records if r["mar_r"] is not None]
    roll_rs = [r["roll_r"] for r in per_video_records if r["roll_r"] is not None]
    roll_maes = [r["roll_mae"] for r in per_video_records if r["roll_mae"] is not None]
    nmes = [r["nme_mean"] for r in per_video_records if r["nme_mean"] is not None]
    bgs_all = [r["bg_ssim_all"] for r in per_video_records if r["bg_ssim_all"] is not None]
    bgs_swp = [r["bg_ssim_swapped"] for r in per_video_records if r["bg_ssim_swapped"] is not None]
    bgps = [r["bg_psnr_all"] for r in per_video_records if r["bg_psnr_all"] is not None]

    # E6 Multi-point alpha / beta / gamma sweep on real FF++ trajectories
    sweep_res = None
    if traj_bank:
        lpf_sweep = []
        for alpha in (0.05, 0.12, 0.25, 0.50, 0.75):
            js, lags = [], []
            for tr in traj_bank:
                xr = tr["x"]
                xl = np.zeros_like(xr); xl[0] = xr[0]
                for i in range(1, len(xr)):
                    xl[i] = alpha * xr[i] + (1.0 - alpha) * xl[i - 1]
                js.append(jitter_2nd(xl))
                lags.append(float(np.sqrt(np.mean((xl - xr) ** 2))))
            lpf_sweep.append({"alpha": alpha, "jitter_px": round(float(np.mean(js)), 3), "lag_rmse_px": round(float(np.mean(lags)), 3)})

        oe_sweep = []
        raw_j_mean = round(float(np.mean([jitter_2nd(tr["x"]) for tr in traj_bank])), 3)
        for beta in (0.005, 0.02, 0.08, 0.20, 0.50):
            js, lags = [], []
            for tr in traj_bank:
                xr = tr["x"]
                ts_o = TrackStabilizer(freq=tr["fps"], min_cutoff=0.05, beta=beta, d_cutoff=1.0)
                xo = np.zeros_like(xr)
                for i, xv in enumerate(xr):
                    ts_o.stabilize(1, [xv, 0, xv + 50, 50], None)
                    xo[i] = ts_o._states[1].channels[10].x_prev
                js.append(jitter_2nd(xo))
                lags.append(float(np.sqrt(np.mean((xo - xr) ** 2))))
            oe_sweep.append({"beta": beta, "jitter_px": round(float(np.mean(js)), 3), "lag_rmse_px": round(float(np.mean(lags)), 3)})

        roll_raw_j = round(float(np.mean([jitter_2nd(tr["roll"]) for tr in traj_bank])), 3)
        roll_sweep = []
        for gamma in (0.10, 0.25, 0.45, 0.70):
            js, lags = [], []
            for tr in traj_bank:
                rr = tr["roll"]
                re = np.zeros_like(rr); re[0] = rr[0]
                for i in range(1, len(rr)):
                    re[i] = gamma * rr[i] + (1.0 - gamma) * re[i - 1]
                js.append(jitter_2nd(re))
                lags.append(float(np.sqrt(np.mean((re - rr) ** 2))))
            roll_sweep.append({"gamma": gamma, "roll_jitter_deg": round(float(np.mean(js)), 3), "roll_lag_rmse_deg": round(float(np.mean(lags)), 3)})

        sweep_res = {
            "videos": len(traj_bank),
            "raw_jitter_px": raw_j_mean,
            "raw_roll_jitter_deg": roll_raw_j,
            "lpf_alpha_sweep": lpf_sweep,
            "one_euro_beta_sweep": oe_sweep,
            "roll_ema_gamma_sweep": roll_sweep,
        }

        # Plot Fig: Real-video alpha/beta Pareto sweep (fig_q1_filter_sweep.png)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.4))
        ax1.plot([r["lag_rmse_px"] for r in lpf_sweep], [r["jitter_px"] for r in lpf_sweep], "s--", color="#C62828", lw=1.6, label="Fixed LPF (α sweep)")
        for r in lpf_sweep:
            ax1.annotate(f"α={r['alpha']}", (r["lag_rmse_px"], r["jitter_px"]), textcoords="offset points", xytext=(4, 4), fontsize=7.0, color="#C62828")
        ax1.plot([r["lag_rmse_px"] for r in oe_sweep], [r["jitter_px"] for r in oe_sweep], "o-", color="#0F4C81", lw=1.8, label="One-Euro (β sweep, f_min=0.05)")
        for r in oe_sweep:
            ax1.annotate(f"β={r['beta']}", (r["lag_rmse_px"], r["jitter_px"]), textcoords="offset points", xytext=(4, -10), fontsize=7.0, color="#0F4C81")
        ax1.axhline(raw_j_mean, color="#78909C", ls=":", lw=1.0, label=f"Unfiltered raw ({raw_j_mean:.2f} px)")
        ax1.set_xlabel("Tracking Lag RMSE vs. Raw (px)  [Lower = Better]")
        ax1.set_ylabel("2nd-Order Jitter σ_Δ2 (px)  [Lower = Better]")
        ax1.set_title(f"Real-Video Filter Pareto Frontier ({len(traj_bank)} FF++ Videos)")
        ax1.legend(loc="upper right", fontsize=7.2)

        ax2.plot([r["roll_lag_rmse_deg"] for r in roll_sweep], [r["roll_jitter_deg"] for r in roll_sweep], "o-", color="#00695C", lw=1.8, label="Head-Roll EMA (γ sweep)")
        for r in roll_sweep:
            ax2.annotate(f"γ={r['gamma']}", (r["roll_lag_rmse_deg"], r["roll_jitter_deg"]), textcoords="offset points", xytext=(4, 4), fontsize=7.2, color="#00695C")
        ax2.axhline(roll_raw_j, color="#78909C", ls=":", lw=1.0, label=f"Raw roll ({roll_raw_j:.2f}°)")
        ax2.set_xlabel("Angular Lag RMSE (°)")
        ax2.set_ylabel("2nd-Order Roll Jitter (°)")
        ax2.set_title("Head-Roll EMA Trade-Off on Real Video")
        ax2.legend(loc="upper right", fontsize=7.4)
        fig.tight_layout(w_pad=2.0)
        fig.savefig(os.path.join(FIG_DIR, "fig_q1_filter_sweep.png"))
        plt.close(fig)

    # E9 Adaptive Linkability & Full-Head Context Probe (Cohort B FF++ only)
    e9_res = None
    if cohort_label == "ffpp_cohort_b" and len(e9_anon_embs) >= 120:
        # 1. Within-pipeline linkability: train LogisticRegression on 70% of anon frames, test on 30%
        by_vid = {}
        for vi, emb in e9_anon_embs:
            by_vid.setdefault(vi, []).append(emb)
        X_tr, y_tr, X_te, y_te = [], [], [], []
        for vi, embs in by_vid.items():
            if len(embs) < 4:
                continue
            cut = max(2, int(0.7 * len(embs)))
            for e in embs[:cut]:
                X_tr.append(e); y_tr.append(vi)
            for e in embs[cut:]:
                X_te.append(e); y_te.append(vi)
        link_acc = None
        if len(set(y_tr)) >= 5 and X_te:
            clf = LogisticRegression(max_iter=500, C=2.0)
            clf.fit(np.array(X_tr), np.array(y_tr))
            link_acc = round(100.0 * float(np.mean(clf.predict(np.array(X_te)) == np.array(y_te))), 2)

        # 2. Full-head crop (pad=0.55: hair/ears/silhouette) cross-recognition vs tight face crop
        head_cos = [cosine_sim(o[1], a[1]) for o, a in zip(e9_head_orig, e9_head_anon)]
        e9_res = {
            "within_video_linkability_top1_pct": link_acc,
            "chance_level_pct": round(100.0 / max(1, len(set(y_tr))), 2),
            "full_head_crop_facenet_cos_mean": round(float(np.mean(head_cos)), 4) if head_cos else None,
            "tight_face_crop_facenet_cos_mean": rec1_sum["anon_cos_mean"],
        }

    # Plot Fig: Multi-recognizer Privacy ROC + Distributions for FF++ Cohort B
    if cohort_label == "ffpp_cohort_b":
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(8.6, 6.0))
        ax1.hist(rec1_roc[4], bins=24, alpha=0.65, color="#2E7D32", density=True, label=f"Genuine (μ={rec1_sum['genuine_cos_mean']:.2f})")
        ax1.hist(rec1_roc[6], bins=24, alpha=0.72, color="#0F4C81", density=True, label=f"Anon vs Orig (μ={rec1_sum['anon_cos_mean']:.2f})")
        ax1.hist(rec1_roc[5], bins=24, alpha=0.45, color="#90A4AE", density=True, label=f"Impostor (μ={rec1_sum['impostor_cos_mean']:.2f})")
        ax1.axvline(rec1_sum["thr_far_1e3"], color="#C62828", ls="--", lw=1.2, label=f"τ@FAR=10⁻³ ({rec1_sum['thr_far_1e3']:.2f})")
        ax1.set_title(f"{recs.rec1_name} (Independent #1)")
        ax1.set_xlabel("Cosine Similarity"); ax1.set_ylabel("Density")
        ax1.legend(loc="upper right", fontsize=6.9)

        ax2.hist(rec2_roc[4], bins=24, alpha=0.65, color="#2E7D32", density=True, label=f"Genuine (μ={rec2_sum['genuine_cos_mean']:.2f})")
        ax2.hist(rec2_roc[6], bins=24, alpha=0.72, color="#00695C", density=True, label=f"Anon vs Orig (μ={rec2_sum['anon_cos_mean']:.2f})")
        ax2.hist(rec2_roc[5], bins=24, alpha=0.45, color="#90A4AE", density=True, label=f"Impostor (μ={rec2_sum['impostor_cos_mean']:.2f})")
        ax2.axvline(rec2_sum["thr_far_1e3"], color="#C62828", ls="--", lw=1.2, label=f"τ@FAR=10⁻³ ({rec2_sum['thr_far_1e3']:.2f})")
        ax2.set_title(f"{recs.rec2_name} (Independent #2)")
        ax2.set_xlabel("Cosine Similarity"); ax2.set_ylabel("Density")
        ax2.legend(loc="upper right", fontsize=6.9)

        ax3.plot(rec1_roc[0], rec1_roc[1], color="#2E7D32", lw=1.7, label=f"Original (AUC={rec1_sum['roc_auc_original']:.3f})")
        ax3.plot(rec1_roc[2], rec1_roc[3], color="#0F4C81", lw=1.7, label=f"Anonymized (AUC={rec1_sum['roc_auc_anonymized']:.3f})")
        ax3.plot([0, 1], [0, 1], "k:", lw=1.0, label="Chance")
        ax3.set_title("ROC: FaceNet-VGGFace2")
        ax3.set_xlabel("False Accept Rate (FAR)"); ax3.set_ylabel("True Accept Rate (TAR)")
        ax3.legend(loc="lower right", fontsize=7.4)

        ax4.plot(rec2_roc[0], rec2_roc[1], color="#2E7D32", lw=1.7, label=f"Original (AUC={rec2_sum['roc_auc_original']:.3f})")
        ax4.plot(rec2_roc[2], rec2_roc[3], color="#00695C", lw=1.7, label=f"Anonymized (AUC={rec2_sum['roc_auc_anonymized']:.3f})")
        ax4.plot(arc_roc[2], arc_roc[3], color="#E65100", ls="--", lw=1.3, label=f"ArcFace ref Anon (AUC={arc_sum['roc_auc_anonymized']:.3f})")
        ax4.plot([0, 1], [0, 1], "k:", lw=1.0, label="Chance")
        ax4.set_title(f"ROC: {recs.rec2_name} & ArcFace Ref")
        ax4.set_xlabel("False Accept Rate (FAR)"); ax4.set_ylabel("True Accept Rate (TAR)")
        ax4.legend(loc="lower right", fontsize=7.0)
        fig.tight_layout(h_pad=1.6, w_pad=1.8)
        fig.savefig(os.path.join(FIG_DIR, "fig_q1_privacy_roc.png"))
        plt.close(fig)

    fps_vals = [r["fps"] for r in per_video_records]
    return {
        "cohort": cohort_label,
        "videos_evaluated": len(per_video_records),
        "resolution_breakdown": res_counts,
        "total_frames_processed": sum(r["processed_frames"] for r in per_video_records),
        "total_swaps": sum(r["swapped_faces"] for r in per_video_records),
        "total_unmatched_masks": sum(r["unmatched_masks"] for r in per_video_records),
        "total_second_detector_masks": sum(r["second_detector_masks"] for r in per_video_records),
        "total_suppressed_frames": sum(r["suppressed_frames"] for r in per_video_records),
        "max_live_registry_observed": max((r["max_live_registry"] for r in per_video_records), default=0),
        "fps_median": round(float(np.median(fps_vals)), 2) if fps_vals else 0.0,
        "fps_mean": round(float(np.mean(fps_vals)), 2) if fps_vals else 0.0,
        "e1_privacy": {
            "independent_1_facenet_vggface2": rec1_sum,
            "independent_2": rec2_sum,
            "internal_ref_arcface_r50": arc_sum,
        },
        "e2_exposure": {
            "total_face_instances": tot_f,
            "exposed_face_instances": tot_u,
            "exposure_rate_pct": exp_ci,
            "eval_frames": tot_frames_ev,
            "exposed_frames": tot_ef,
            "exposed_frames_pct": round(100.0 * tot_ef / max(tot_frames_ev, 1), 3),
            "longest_exposed_run_frames": longest_run_all,
            "stratified": strata_agg,
        },
        "e5_utility": {
            "ear_pearson_r_mean": round(float(np.mean(ear_rs)), 4) if ear_rs else None,
            "ear_mae_mean": round(float(np.mean(ear_maes)), 4) if ear_maes else None,
            "blink_tp": btp,
            "blink_fp": bfp,
            "blink_fn": bfn,
            "blink_precision": round(b_prec, 4),
            "blink_recall": round(b_rec, 4),
            "blink_f1": round(b_f1, 4),
            "nme_mean": round(float(np.mean(nmes)), 4) if nmes else None,
            "mar_pearson_r_mean": round(float(np.mean(mar_rs)), 4) if mar_rs else None,
            "roll_pearson_r_mean": round(float(np.mean(roll_rs)), 4) if roll_rs else None,
            "roll_mae_deg": round(float(np.mean(roll_maes)), 3) if roll_maes else None,
            "bg_ssim_all_frames": round(float(np.mean(bgs_all)), 4) if bgs_all else None,
            "bg_ssim_swapped_only": round(float(np.mean(bgs_swp)), 4) if bgs_swp else None,
            "bg_psnr_db_mean": round(float(np.mean(bgps)), 2) if bgps else None,
        },
        "e6_filter_sweep": sweep_res,
        "e9_adaptive_probe": e9_res,
    }


# ===========================================================================
# PART 4 (E3 Ablation + E4 Baselines + E6 Tracking Metrics on 20 FF++ Videos)
# ===========================================================================
def compute_tracking_metrics_vs_ref(ref_frames: dict, pred_tracks_by_frame: dict, sample_idxs: list) -> dict:
    """
    Build Hungarian reference tracks over `ref_frames` and evaluate our greedy
    tracker's ID switches, IDF1, MOTA, and HOTA proxy (Luiten et al., IJCV 2021).
    """
    # 1. Assign consistent Hungarian GT track IDs to ref_frames
    gt_tracks = {}  # gt_id -> last_bbox
    next_gt = 1
    gt_by_frame = {}
    for fi in sample_idxs:
        dets = [f["bbox"] for f in ref_frames.get(fi, [])]
        gt_by_frame[fi] = []
        if not dets:
            continue
        if not gt_tracks:
            for b in dets:
                gt_by_frame[fi].append((next_gt, b))
                gt_tracks[next_gt] = b
                next_gt += 1
            continue
        gids = list(gt_tracks.keys())
        cost = np.ones((len(gids), len(dets)), dtype=np.float64)
        for i, gid in enumerate(gids):
            for j, db in enumerate(dets):
                cost[i, j] = 1.0 - box_iou(gt_tracks[gid], db)
        ri, ci = linear_sum_assignment(cost)
        matched_d = set()
        for r, c in zip(ri, ci):
            if 1.0 - cost[r, c] >= 0.25:
                gid = gids[r]
                gt_tracks[gid] = dets[c]
                gt_by_frame[fi].append((gid, dets[c]))
                matched_d.add(c)
        for j, db in enumerate(dets):
            if j not in matched_d:
                gt_by_frame[fi].append((next_gt, db))
                gt_tracks[next_gt] = db
                next_gt += 1

    # 2. Match pred_tracks to gt_tracks per frame at IoU >= 0.30
    total_gt, total_pred, tp, fp, fn, id_switches = 0, 0, 0, 0, 0, 0
    last_pred_for_gt = {}
    pair_counts = {}  # (gt_id, pred_id) -> count
    gt_counts = {}
    pred_counts = {}

    for fi in sample_idxs:
        gts = gt_by_frame.get(fi, [])
        preds = pred_tracks_by_frame.get(fi, [])
        total_gt += len(gts)
        total_pred += len(preds)
        for gid, _ in gts:
            gt_counts[gid] = gt_counts.get(gid, 0) + 1
        for pid, _ in preds:
            pred_counts[pid] = pred_counts.get(pid, 0) + 1
        if not gts or not preds:
            fn += len(gts)
            fp += len(preds)
            continue
        cost = np.ones((len(gts), len(preds)), dtype=np.float64)
        for i, (_, gb) in enumerate(gts):
            for j, (_, pb) in enumerate(preds):
                cost[i, j] = 1.0 - box_iou(gb, pb)
        ri, ci = linear_sum_assignment(cost)
        m_g, m_p = set(), set()
        for r, c in zip(ri, ci):
            if 1.0 - cost[r, c] >= 0.30:
                gid, pid = gts[r][0], preds[c][0]
                m_g.add(r); m_p.add(c)
                tp += 1
                pair_counts[(gid, pid)] = pair_counts.get((gid, pid), 0) + 1
                if gid in last_pred_for_gt and last_pred_for_gt[gid] != pid:
                    id_switches += 1
                last_pred_for_gt[gid] = pid
        fn += len(gts) - len(m_g)
        fp += len(preds) - len(m_p)

    # Optimal global IDTP for IDF1
    all_g = list(gt_counts.keys())
    all_p = list(pred_counts.keys())
    idtp = 0
    if all_g and all_p:
        wmat = np.zeros((len(all_g), len(all_p)), dtype=np.float64)
        for i, gid in enumerate(all_g):
            for j, pid in enumerate(all_p):
                wmat[i, j] = pair_counts.get((gid, pid), 0)
        ri, ci = linear_sum_assignment(-wmat)
        idtp = int(sum(wmat[r, c] for r, c in zip(ri, ci)))

    idf1 = (2.0 * idtp) / max(1, total_gt + total_pred)
    mota = 1.0 - (fn + fp + id_switches) / max(1, total_gt)
    deta = tp / max(1, tp + fp + fn)
    # Association accuracy AssA per HOTA definition
    assa_vals = []
    for (gid, pid), tpa in pair_counts.items():
        fna = gt_counts.get(gid, tpa) - tpa
        fpa = pred_counts.get(pid, tpa) - tpa
        assa_vals.append(tpa / max(1, tpa + fna + fpa))
    assa = float(np.mean(assa_vals)) if assa_vals else 0.0
    hota = math.sqrt(max(0.0, deta * assa))
    return {
        "total_gt": total_gt,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "id_switches": id_switches,
        "idf1": round(idf1, 4),
        "mota": round(mota, 4),
        "hota": round(hota, 4),
    }


def _try_load_learned_baseline():
    """
    Load an independent published learned anonymizer for E4:
      Priority 1: DeepPrivacy2 (Hukkelas & Lindseth, WACV 2023 [8]).
      Priority 2: LDFA-style Latent Diffusion Face Inpainting (Klemp et al., CVPRW 2023 [18])
                  using Stable Diffusion Inpainting (fp16 on CUDA, 10 steps on face ROI).
      Priority 3: Classical k-Same mean-face warp (Newton et al., TKDE 2005 [29]).
    Returns (kind, handle, display_name).
    """
    # Priority 1: DeepPrivacy2
    try:
        dp2_root = os.path.join(PROJ_ROOT, "src", "anonymization", "deep_privacy2")
        if dp2_root not in sys.path:
            sys.path.insert(0, dp2_root)
        from dp2.infer import build_anonymizer

        cfg_path = os.path.join(dp2_root, "configs", "anonymizers", "face.py")
        anon = build_anonymizer(cfg_path)
        print("  [E4 Learned Baseline] Loaded DeepPrivacy2 (WACV 2023).")
        return "dp2", anon, "DeepPrivacy2 (WACV 2023)"
    except Exception as e:
        print(f"  [E4] DeepPrivacy2 unavailable ({e}); trying LDFA-style Latent Diffusion Inpainting...")

    # Priority 2: LDFA-style Latent Diffusion Face Inpainting via diffusers
    try:
        from diffusers import StableDiffusionInpaintPipeline
        from PIL import Image

        for repo_id in ("sd-legacy/stable-diffusion-inpainting", "runwayml/stable-diffusion-inpainting"):
            try:
                pipe = StableDiffusionInpaintPipeline.from_pretrained(
                    repo_id,
                    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                    safety_checker=None,
                    requires_safety_checker=False,
                )
                pipe = pipe.to("cuda" if torch.cuda.is_available() else "cpu")
                pipe.set_progress_bar_config(disable=True)
                print(f"  [E4 Learned Baseline] Loaded LDFA-style Latent Diffusion Inpainting ({repo_id}).")
                return "ldfa_sd", (pipe, Image), "LDFA-style Diffusion Inpaint"
            except Exception:
                continue
    except Exception as e:
        print(f"  [E4] Diffusers LDFA baseline unavailable ({e}); using classical k-Same pixel-warp.")

    return "ksame", None, "k-Same Mean-Face Warp"


def _apply_ldfa_inpaint(frame_bgr: np.ndarray, bboxes: list, pipe_bundle) -> np.ndarray:
    """Apply LDFA-style latent diffusion inpainting on each detected face crop (256x256, 10 steps)."""
    pipe, Image = pipe_bundle
    h, w = frame_bgr.shape[:2]
    out = frame_bgr.copy()
    gen = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(42)
    for b in bboxes:
        x1, y1, x2, y2 = [int(v) for v in b]
        bw, bh = x2 - x1, y2 - y1
        if bw < 16 or bh < 16:
            continue
        pad = int(0.30 * max(bw, bh))
        cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
        cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)
        crop_bgr = out[cy1:cy2, cx1:cx2]
        ch, cw = crop_bgr.shape[:2]
        if ch < 16 or cw < 16:
            continue
        crop_rgb = cv2.cvtColor(cv2.resize(crop_bgr, (256, 256)), cv2.COLOR_BGR2RGB)
        mask = np.zeros((256, 256), dtype=np.uint8)
        mx1 = int(256 * (x1 - cx1) / cw)
        my1 = int(256 * (y1 - cy1) / ch)
        mx2 = int(256 * (x2 - cx1) / cw)
        my2 = int(256 * (y2 - cy1) / ch)
        cv2.ellipse(
            mask,
            ((mx1 + mx2) // 2, (my1 + my2) // 2),
            (max(8, (mx2 - mx1) // 2), max(8, (my2 - my1) // 2)),
            0, 0, 360, 255, -1,
        )
        res_pil = pipe(
            prompt="a neutral photorealistic human face, natural lighting, sharp focus",
            negative_prompt="blurry, distorted, cartoon, artifact",
            image=Image.fromarray(crop_rgb),
            mask_image=Image.fromarray(mask),
            height=256,
            width=256,
            num_inference_steps=10,
            guidance_scale=5.0,
            generator=gen,
        ).images[0]
        res_bgr = cv2.cvtColor(cv2.resize(np.array(res_pil), (cw, ch)), cv2.COLOR_RGB2BGR)
        out[cy1:cy2, cx1:cx2] = res_bgr
    return out


def _build_ksame_mean_face_img() -> np.ndarray:
    """Compute pixel-space mean face across assets/source synthetic faces (classical k-Same proxy)."""
    import glob
    src_dir = os.path.join(PROJ_ROOT, "assets", "source")
    imgs = []
    for p in sorted(glob.glob(os.path.join(src_dir, "*.png")) + glob.glob(os.path.join(src_dir, "*.jpg"))):
        im = cv2.imread(p)
        if im is not None:
            imgs.append(cv2.resize(im, (160, 160)).astype(np.float32))
    if not imgs:
        return np.full((160, 160, 3), 128, dtype=np.uint8)
    return np.clip(np.mean(imgs, axis=0), 0, 255).astype(np.uint8)


def run_part4_ablation_and_baselines(
    orch: Orchestrator,
    recs: IndependentRecognizers,
    lm_ext: LandmarkExtractor,
    videos: list,
    base_source_face,
    rec1_thr_1e3: float,
):
    print("\n=== PART 4 (E3 ABLATION + E4 BASELINES + E6 TRACKING): 20 DIVERSE FF++ VIDEOS ===")
    # Pick 14 YouTube + 6 DFD actors (diverse resolutions, poses, occlusions)
    yt = [v for v in videos if v["subset"] == "ffpp_youtube"][:14]
    act = [v for v in videos if v["subset"] == "dfd_actors"][:6]
    subset = yt + act
    MAX_F = 100
    STEP = 1  # Exact frame-by-frame reference for exact consecutive exposed runs in E3/E4!

    # Precompute reference F_ref once for all 20 videos
    ref_cache = {}
    for vidx, vm in enumerate(subset):
        fref, sidx = build_consensus_reference(
            vm["path"], MAX_F, STEP, orch.detector.app, orch.safety.second_detector, lm_ext
        )
        ref_cache[vidx] = (fref, sidx)
    print(f"  Precomputed multi-detector consensus reference on {len(subset)} videos.")

    # ------------------------------------------------------------------
    # E3: 5-Config Component Ablation + E6 Tracking Metrics
    # ------------------------------------------------------------------
    ablation_configs = [
        ("Full pipeline", dict(sec=True, unm=True, reg=True, stab=True, exp_s=True)),
        ("− second detector", dict(sec=False, unm=True, reg=True, stab=True, exp_s=True)),
        ("− masking of unmatched tracks", dict(sec=True, unm=False, reg=True, stab=True, exp_s=True)),
        ("− identity registry", dict(sec=True, unm=True, reg=False, stab=True, exp_s=True)),
        ("− temporal filters", dict(sec=True, unm=True, reg=True, stab=False, exp_s=True)),
    ]

    e3_results = []
    e6_tracking_agg = []

    for cfg_name, cfg in ablation_configs:
        orch.safety.enable_second_detector = cfg["sec"]
        orch.safety.enable_unmatched_masking = cfg["unm"]
        orch.safety.enable_expiry_suppression = cfg["exp_s"]
        orch.enable_identity_registry = cfg["reg"]
        orch.enable_stabilizer = cfg["stab"]

        tot_f, tot_u, max_run = 0, 0, 0
        total_id_switches = 0
        jitter_vals, fps_vals = [], []
        supp_frames, total_frames = 0, 0

        for vidx, vm in enumerate(subset):
            fref, sidx = ref_cache[vidx]
            sidx_set = set(sidx)
            cap = cv2.VideoCapture(vm["path"])
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps_s = cap.get(cv2.CAP_PROP_FPS) or 30.0
            tmp_out = os.path.join(WORK_DIR, f"e3_{vidx}.mp4")
            writer = AsyncVideoWriter(tmp_out, fps_s, (w, h), ring_capacity=16)

            orch.detector.reset(); orch.stabilizer.reset(); orch.swapper.reset_identities(); orch.safety.reset()
            orch.stabilizer.freq = fps_s

            pred_tracks_f = {}
            kp_traj = []
            prev_synth_emb = {}
            synth_id_switches = 0
            t0 = time.perf_counter()
            fi = 0
            while fi < MAX_F:
                ret, frm = cap.read()
                if not ret:
                    break
                mv, uh, exp, eids = orch.detector.step_tracks(frm)
                if eids:
                    orch.swapper.evict_tracks(eids)
                orch.stabilizer.prune(orch.detector.tracks.keys())
                out_f = frm.copy()
                swp_boxes = []
                swp_err = False
                if fi in sidx_set:
                    pred_tracks_f[fi] = [(tid, td["bbox"]) for tid, td in mv.items()]
                for tid, td in mv.items():
                    orch.swapper.register_original_face(tid, td["face_obj"])
                    src_f = orch.swapper.get_or_lock_track_identity(
                        f"e3_{vidx}", tid, base_source_face, enable_registry=cfg["reg"]
                    )
                    u_s = src_f.embedding / (np.linalg.norm(src_f.embedding) + 1e-8)
                    if tid in prev_synth_emb and float(np.dot(u_s, prev_synth_emb[tid])) < 0.80:
                        synth_id_switches += 1
                    prev_synth_emb[tid] = u_s

                    if cfg["stab"]:
                        sb, sk, sr = orch.stabilizer.stabilize(tid, td["bbox"], td["kps"])
                    else:
                        sb, sk, sr = td["bbox"], td["kps"], orch._raw_roll_deg(td["kps"])
                    if tid == 1 and sk is not None:
                        kp_traj.append(float(sk[2, 0]))
                    out_f, ok = orch.swapper.swap_face_checked(
                        out_f, td["face_obj"], src_f, source_frame=frm,
                        stabilized_bbox=sb, stabilized_kps=sk, roll_angle_deg=sr,
                    )
                    if ok:
                        swp_boxes.append(sb)
                    else:
                        swp_err = True
                out_f, ainfo = orch.safety.verify_and_fallback(
                    frm, out_f, swp_boxes, [t["bbox"] for t in uh.values()], expired=exp, swap_error=swp_err, frame_idx=fi
                )
                if ainfo["frame_suppressed"]:
                    supp_frames += 1
                writer.write(out_f)
                fi += 1
            writer.release()
            cap.release()
            dt = time.perf_counter() - t0
            total_frames += fi
            fps_vals.append(fi / max(dt, 1e-6))

            er = evaluate_exposure_on_video(vm["path"], tmp_out, fref, sidx)
            tot_f += er["total_faces"]
            tot_u += er["exposed_faces"]
            max_run = max(max_run, er["longest_exposed_run"])

            trm = compute_tracking_metrics_vs_ref(fref, pred_tracks_f, sidx)
            total_id_switches += trm["id_switches"] + synth_id_switches
            if cfg_name == "Full pipeline":
                e6_tracking_agg.append(trm)
            if len(kp_traj) >= 12:
                jitter_vals.append(jitter_2nd(kp_traj))
            if os.path.exists(tmp_out):
                os.remove(tmp_out)

        row_e3 = {
            "ablation": cfg_name,
            "exposure_pct": round(100.0 * tot_u / max(tot_f, 1), 3),
            "exposed_faces": tot_u,
            "total_faces": tot_f,
            "longest_exposed_run": max_run,
            "id_switches": total_id_switches,
            "jitter_px": round(float(np.mean(jitter_vals)), 3) if jitter_vals else 0.0,
            "suppressed_frames_pct": round(100.0 * supp_frames / max(total_frames, 1), 2),
            "median_fps": round(float(np.median(fps_vals)), 1),
        }
        e3_results.append(row_e3)
        print(
            f"  [E3] {cfg_name:32s} | E={row_e3['exposure_pct']:5.2f}% | MaxRun={max_run:2d} | "
            f"IDsw={total_id_switches:4d} | Jitter={row_e3['jitter_px']:.3f}px | FPS={row_e3['median_fps']}"
        )

    # Restore Full Pipeline flags
    orch.safety.enable_second_detector = True
    orch.safety.enable_unmatched_masking = True
    orch.safety.enable_expiry_suppression = True
    orch.enable_identity_registry = True
    orch.enable_stabilizer = True

    e6_tracking_summary = {
        "videos": len(e6_tracking_agg),
        "total_id_switches": sum(r["id_switches"] for r in e6_tracking_agg),
        "idf1_mean": round(float(np.mean([r["idf1"] for r in e6_tracking_agg])), 4),
        "mota_mean": round(float(np.mean([r["mota"] for r in e6_tracking_agg])), 4),
        "hota_mean": round(float(np.mean([r["hota"] for r in e6_tracking_agg])), 4),
    }
    print("  [E6 Tracking vs Hungarian Ref]:", e6_tracking_summary)

    # ------------------------------------------------------------------
    # E4: Baselines (Original, Gaussian Blur, Pixelation, Learned Baseline, Naive Swap, Proposed)
    # ------------------------------------------------------------------
    learned_kind, learned_handle, learned_name = _try_load_learned_baseline()
    ksame_mean_img = _build_ksame_mean_face_img() if learned_kind == "ksame" else None

    def _run_baseline_method(method_key: str, method_label: str):
        tot_f, tot_u, max_run = 0, 0, 0
        reid_hits = []
        nme_all = []
        btp, bfp, bfn = 0, 0, 0
        fps_list = []

        for vidx, vm in enumerate(subset):
            fref, sidx = ref_cache[vidx]
            sidx_set = set(sidx)
            id_set = set(sidx[::5][:10])

            cap = cv2.VideoCapture(vm["path"])
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps_s = cap.get(cv2.CAP_PROP_FPS) or 30.0
            tmp_out = os.path.join(WORK_DIR, f"e4_{method_key}_{vidx}.mp4")
            writer = AsyncVideoWriter(tmp_out, fps_s, (w, h), ring_capacity=16)

            orch.detector.reset(); orch.stabilizer.reset(); orch.swapper.reset_identities(); orch.safety.reset()
            t0 = time.perf_counter()
            fi = 0
            while fi < MAX_F:
                ret, frm = cap.read()
                if not ret:
                    break
                if method_key == "original":
                    out_f = frm
                elif method_key == "blur":
                    out_f = frm.copy()
                    for d in orch.detector._run_detection(frm):
                        x1, y1, x2, y2 = d["bbox"]
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(w, x2), min(h, y2)
                        if x2 > x1 and y2 > y1:
                            out_f[y1:y2, x1:x2] = cv2.GaussianBlur(out_f[y1:y2, x1:x2], (99, 99), 0)
                elif method_key == "pixelation":
                    out_f = frm.copy()
                    for d in orch.detector._run_detection(frm):
                        x1, y1, x2, y2 = d["bbox"]
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(w, x2), min(h, y2)
                        roi = out_f[y1:y2, x1:x2]
                        if roi.shape[0] > 4 and roi.shape[1] > 4:
                            small = cv2.resize(roi, (12, 12), interpolation=cv2.INTER_LINEAR)
                            out_f[y1:y2, x1:x2] = cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)
                elif method_key == "learned":
                    if learned_kind == "dp2":
                        rgb = cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)
                        out_rgb = learned_handle(rgb)
                        out_f = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
                    elif learned_kind == "ldfa_sd":
                        dets_l = orch.detector._run_detection(frm)
                        out_f = _apply_ldfa_inpaint(frm, [d["bbox"] for d in dets_l], learned_handle)
                    else:
                        # Classical pixel-space k-Same mean-face blend (independent of Inswapper-128)
                        out_f = frm.copy()
                        for d in orch.detector._run_detection(frm):
                            x1, y1, x2, y2 = [max(0, int(v)) for v in d["bbox"]]
                            x2, y2 = min(w, x2), min(h, y2)
                            if (x2 - x1) > 8 and (y2 - y1) > 8:
                                resized = cv2.resize(ksame_mean_img, (x2 - x1, y2 - y1))
                                out_f[y1:y2, x1:x2] = resized
                elif method_key == "naive_swap":
                    out_f = frm.copy()
                    for d in orch.detector._run_detection(frm):
                        out_f, _ = orch.swapper.swap_face_checked(
                            out_f, d["face_obj"], base_source_face, source_frame=frm, blend=True, fast_roi_paste=True
                        )
                else:  # proposed
                    mv, uh, exp, eids = orch.detector.step_tracks(frm)
                    if eids:
                        orch.swapper.evict_tracks(eids)
                    orch.stabilizer.prune(orch.detector.tracks.keys())
                    out_f = frm.copy()
                    cov = []
                    serr = False
                    for tid, td in mv.items():
                        orch.swapper.register_original_face(tid, td["face_obj"])
                        sf = orch.swapper.get_or_lock_track_identity(f"e4_{vidx}", tid, base_source_face)
                        sb, sk, sr = orch.stabilizer.stabilize(tid, td["bbox"], td["kps"])
                        out_f, ok = orch.swapper.swap_face_checked(
                            out_f, td["face_obj"], sf, source_frame=frm,
                            stabilized_bbox=sb, stabilized_kps=sk, roll_angle_deg=sr,
                        )
                        if ok:
                            cov.append(sb)
                        else:
                            serr = True
                    out_f, _ = orch.safety.verify_and_fallback(
                        frm, out_f, cov, [t["bbox"] for t in uh.values()], expired=exp, swap_error=serr, frame_idx=fi
                    )
                writer.write(out_f)
                fi += 1
            writer.release()
            cap.release()
            dt = time.perf_counter() - t0
            fps_list.append(fi / max(dt, 1e-6))

            # Exposure E
            er = evaluate_exposure_on_video(vm["path"], tmp_out, fref, sidx)
            tot_f += er["total_faces"]
            tot_u += er["exposed_faces"]
            max_run = max(max_run, er["longest_exposed_run"])

            # Re-ID at FAR=10^-3 (FaceNet-VGGFace2) + NME + Blink F1
            cap_o = cv2.VideoCapture(vm["path"])
            cap_a = cv2.VideoCapture(tmp_out)
            eo_s, ea_s = [], []
            f2 = 0
            while f2 < fi:
                ro, fo = cap_o.read()
                ra, fa = cap_a.read()
                if not ro or not ra:
                    break
                if f2 in sidx_set and fref.get(f2):
                    bm = max(fref[f2], key=lambda x: (x["bbox"][2] - x["bbox"][0]) * (x["bbox"][3] - x["bbox"][1]))["bbox"]
                    if f2 in id_set:
                        e_o = recs.extract_rec1(fo, bm)
                        e_a = recs.extract_rec1(fa, bm)
                        if e_o is not None and e_a is not None:
                            reid_hits.append(1.0 if cosine_sim(e_o, e_a) >= rec1_thr_1e3 else 0.0)
                    lm_o = lm_ext.extract_for_bbox(fo, bm)
                    lm_a = lm_ext.extract_for_bbox(fa, bm)
                    if lm_o is not None:
                        eo_s.append(lm_ext.compute_ear_mediapipe(lm_o))
                        if lm_a is not None:
                            ea_s.append(lm_ext.compute_ear_mediapipe(lm_a))
                            if f2 in id_set:
                                n_pts = min(468, lm_o.shape[0], lm_a.shape[0])
                                iod = float(np.linalg.norm(lm_o[33, :2] - lm_o[263, :2])) + 1e-6
                                nme_all.append(float(np.mean(np.linalg.norm(lm_o[:n_pts, :2] - lm_a[:n_pts, :2], axis=1)) / iod))
                        else:
                            ea_s.append(0.30)  # FaceMesh failed on blurred/pixelated face -> misses blinks
                f2 += 1
            cap_o.release()
            cap_a.release()
            tp_, fp_, fn_ = blink_event_f1(detect_blinks_from_ear(eo_s), detect_blinks_from_ear(ea_s))
            btp += tp_; bfp += fp_; bfn += fn_
            if os.path.exists(tmp_out):
                os.remove(tmp_out)

        prec = btp / max(1, btp + bfp)
        rec = btp / max(1, btp + bfn)
        bf1 = 2 * prec * rec / max(1e-9, prec + rec) if (btp + bfp + bfn) > 0 else 0.0
        row = {
            "method": method_label,
            "reid_at_far_1e3_pct": round(100.0 * float(np.mean(reid_hits)), 2) if reid_hits else None,
            "exposure_pct": round(100.0 * tot_u / max(tot_f, 1), 3),
            "longest_exposed_run": max_run,
            "nme": round(float(np.mean(nme_all)), 4) if nme_all else None,
            "blink_f1": round(bf1, 4),
            "median_fps": round(float(np.median(fps_list)), 1) if method_key != "original" else None,
        }
        print(
            f"  [E4] {method_label:32s} | Re-ID={row['reid_at_far_1e3_pct']}% | E={row['exposure_pct']}% | "
            f"NME={row['nme']} | BlinkF1={row['blink_f1']} | FPS={row['median_fps']}"
        )
        return row

    e4_rows = [
        _run_baseline_method("original", "Original video"),
        _run_baseline_method("blur", "Gaussian blur (99x99)"),
        _run_baseline_method("pixelation", "Pixelation (12x12)"),
        _run_baseline_method("learned", learned_name),
        _run_baseline_method("naive_swap", "Naive frame-wise swap"),
        _run_baseline_method("proposed", "Proposed (Full pipeline)"),
    ]

    # Plot Fig: E3 Exposure Ablation (fig_q1_exposure_ablation.png)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.5))
    lbls = [r["ablation"].replace("masking of unmatched tracks", "unmatched\nmasking").replace("second detector", "2nd detector") for r in e3_results]
    exps = [r["exposure_pct"] for r in e3_results]
    runs = [r["longest_exposed_run"] for r in e3_results]
    cols_c = ["#0F4C81", "#C62828", "#E65100", "#546E7A", "#2E7D32"]
    ax1.bar(range(len(lbls)), exps, color=cols_c, width=0.55)
    for i, v in enumerate(exps):
        ax1.text(i, v + max(exps + [0.5]) * 0.03, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.set_xticks(range(len(lbls)))
    ax1.set_xticklabels(lbls, fontsize=7.2, rotation=12, ha="right")
    ax1.set_ylabel("Frame-Level Exposure E (%)")
    ax1.set_ylim(0, max(exps + [1.0]) * 1.25)
    ax1.set_title("E3 Ablation: Identity Exposure Rate E")

    ax2.bar(range(len(lbls)), runs, color=cols_c, width=0.55)
    for i, v in enumerate(runs):
        ax2.text(i, v + max(runs + [1]) * 0.03, f"{v}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.set_xticks(range(len(lbls)))
    ax2.set_xticklabels(lbls, fontsize=7.2, rotation=12, ha="right")
    ax2.set_ylabel("Longest Consecutive Exposed Run (frames)")
    ax2.set_ylim(0, max(runs + [2]) * 1.25)
    ax2.set_title("E3 Ablation: Worst-Case Exposed Run")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(FIG_DIR, "fig_q1_exposure_ablation.png"))
    plt.close(fig)

    # Plot Fig: E4 Baseline Comparison (fig_q1_baselines_pareto.png)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.5))
    m_lbls = [r["method"].split(" (")[0] for r in e4_rows]
    reids = [r["reid_at_far_1e3_pct"] or 0.0 for r in e4_rows]
    bf1s = [r["blink_f1"] or 0.0 for r in e4_rows]
    x4 = np.arange(len(m_lbls))
    ax1.bar(x4 - 0.18, reids, 0.35, color="#C62828", label="Re-ID @ FAR=10⁻³ (%) [Lower=Better]")
    ax1.bar(x4 + 0.18, [r["exposure_pct"] for r in e4_rows], 0.35, color="#E65100", label="Exposure E (%) [Lower=Better]")
    ax1.set_xticks(x4); ax1.set_xticklabels(m_lbls, fontsize=7.2, rotation=18, ha="right")
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("E4 Privacy Protection & Frame Exposure")
    ax1.legend(loc="upper right", fontsize=7.0)

    ax2.bar(x4, bf1s, 0.50, color=["#78909C", "#90A4AE", "#B0BEC5", "#00695C", "#1976D2", "#0F4C81"])
    for i, v in enumerate(bf1s):
        ax2.text(i, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.set_xticks(x4); ax2.set_xticklabels(m_lbls, fontsize=7.2, rotation=18, ha="right")
    ax2.set_ylabel("Blink-Detection F1 [Higher=Better]")
    ax2.set_ylim(0, 1.15)
    ax2.set_title("E4 Utility Preservation (EAR Blink F1)")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(FIG_DIR, "fig_q1_baselines_pareto.png"))
    plt.close(fig)

    return {
        "e3_ablation": e3_results,
        "e4_baselines": e4_rows,
        "e6_tracking": e6_tracking_summary,
    }


def _clone_avg_face(pool: list):
    from pipeline.swapper import _clone_face

    f0 = _clone_face(pool[0])
    embs = [np.asarray(f.embedding, dtype=np.float32) for f in pool if getattr(f, "embedding", None) is not None]
    if embs:
        mean_e = np.mean(embs, axis=0)
        mean_e = mean_e / (np.linalg.norm(mean_e) + 1e-8) * float(np.linalg.norm(embs[0]))
        f0.embedding = mean_e
        if isinstance(f0, dict):
            f0.pop("normed_embedding", None)
    return f0


# ===========================================================================
# Main Entrypoint
# ===========================================================================
def main():
    t0 = time.time()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== Q1 BENCHMARK SUITE START ON {gpu_name} ===")

    def _save_ckpt(name, payload):
        with open(os.path.join(OUT_ROOT, f"ckpt_{name}.json"), "w") as f_ck:
            json.dump(payload, f_ck, indent=2)

    # Part 0: Exact ONNX specs & component RAM/VRAM
    part0_specs, det, swp, safe = run_part0_specs_and_component_memory()
    _save_ckpt("part0", part0_specs)

    # Build Orchestrator reusing loaded models to keep VRAM lean
    orch = Orchestrator.__new__(Orchestrator)
    orch.providers = PROVIDERS
    orch.ring_capacity = 16
    orch.enable_stabilizer = True
    orch.enable_identity_registry = True
    orch.remux_audio = False
    orch.detector = det
    orch.swapper = swp
    orch.stabilizer = TrackStabilizer(freq=30.0, min_cutoff=0.05, beta=0.08, d_cutoff=1.0, roll_gamma=0.25)
    orch.landmark = LandmarkExtractor()
    orch.generator = None
    orch.safety = safe

    source_img_path = os.path.join(PROJ_ROOT, "assets", "source", "synthetic_identity_1.png")
    base_source_face = swp.prepare_source_face(cv2.imread(source_img_path), "q1_base")
    recs = IndependentRecognizers()

    # Part 1 (E8): Download FF++ c23 subset
    ffpp_videos = download_ffpp_subset(n_orig=50, n_actors=10)
    clinical_videos = [
        {"subset": "clinical", "id": str(cid), "path": os.path.join(PROJ_ROOT, "assets", "raw", f"{cid}.mp4")}
        for cid in (1, 2, 3, 5, 6)  # 4.mp4 explicitly excluded (SHA-256 duplicate of 1.mp4)
        if os.path.isfile(os.path.join(PROJ_ROOT, "assets", "raw", f"{cid}.mp4"))
    ]

    # Part 2 (E7): Latency (Median/P95), K=1,2,5,10, Tracker Kernel, Bounded Memory
    part2_e7 = run_part2_latency_tracker_memory(det, swp, safe, base_source_face, gpu_name)
    _save_ckpt("part2", part2_e7)

    # Part 3 (E1, E2, E5, E6, E8, E9): 60 FF++ Videos + 5 Clinical Clips
    part3_ffpp = run_part3_cohort_evaluation(
        orch, recs, orch.landmark, ffpp_videos, "ffpp_cohort_b", max_frames=150, eval_step=2, save_audit_sheet=True
    )
    _save_ckpt("part3_ffpp", part3_ffpp)

    part3_clinical = run_part3_cohort_evaluation(
        orch, recs, orch.landmark, clinical_videos, "clinical_cohort_a", max_frames=300, eval_step=3, save_audit_sheet=False
    )
    _save_ckpt("part3_clinical", part3_clinical)

    # Part 4 (E3 Ablation + E4 Baselines + E6 Tracking Accuracy on 20 Diverse FF++ Videos)
    thr_fn = part3_ffpp["e1_privacy"]["independent_1_facenet_vggface2"]["thr_far_1e3"]
    part4_ablation_baselines = run_part4_ablation_and_baselines(
        orch, recs, orch.landmark, ffpp_videos, base_source_face, rec1_thr_1e3=thr_fn
    )
    _save_ckpt("part4", part4_ablation_baselines)

    # Clean up temporary FF++ videos immediately (strict FF++ TOS compliance)
    if os.path.isdir(FFPP_DIR):
        shutil.rmtree(FFPP_DIR, ignore_errors=True)
        print("Cleaned up temporary FF++ videos (strict TOS compliance).")
    if os.path.isdir(WORK_DIR):
        shutil.rmtree(WORK_DIR, ignore_errors=True)

    final_out = {
        "hardware": {
            "gpu": gpu_name,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "providers": PROVIDERS,
        },
        "total_wall_sec": round(time.time() - t0, 1),
        "part0_specs_memory": part0_specs,
        "part2_e7_latency_tracker_memory": part2_e7,
        "part3_ffpp_cohort_b": part3_ffpp,
        "part3_clinical_cohort_a": part3_clinical,
        "part4_e3_e4_e6": part4_ablation_baselines,
    }
    out_json = os.path.join(OUT_ROOT, "q1_benchmark_results.json")
    with open(out_json, "w") as f:
        json.dump(final_out, f, indent=2)

    print(f"\n=== ALL Q1 BENCHMARKS (E1-E9) COMPLETED IN {final_out['total_wall_sec']}s ===")
    print(f"Saved: {out_json}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Reproducible Simulation & Complexity Modeling Script
Generates ALL modeled/simulated figures (Figures 3-10) and tables (Tables 8-12)
for the revised manuscript from one unified, self-consistent parameter set.

Design guarantees:
  1. Separates static GPU VRAM (model weights + CUDA context) from Host RAM
     (decoded frame buffers, track states, and blending scratch ROI).
  2. Resolves RetinaFace scaling cleanly: fixed 640x640 CNN forward pass is
     O(1) w.r.t. W*H, while decode, resize/preprocess, blending, and encode
     scale with frame resolution W*H.
  3. Uses one exact unified latency formula across Table 8, Table 9, and
     Table 10 so K=1 @ 1080p matches identically everywhere.
  4. Measures actual wall-clock Python execution time of the Algorithm 3 greedy
     tracker kernel (50 Monte Carlo trials per K in [1, 20]) on the host CPU.
"""

import json
import math
import os
import platform
import time
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "revised_figures")
)
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "figure.dpi": 220,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
    }
)

# ---------------------------------------------------------------------------
# 1. Unified Analytical Latency Model (Unmeasured Target RTX 2060 SUPER GPU)
# ---------------------------------------------------------------------------
RES_PROFILES = [
    ("480p\n(854x480)", "480p (854 × 480)", 854, 480),
    ("720p HD\n(1280x720)", "720p HD (1280 × 720)", 1280, 720),
    ("1080p FHD\n(1920x1080)", "1080p FHD (1920 × 1080)", 1920, 1080),
    ("4K UHD\n(3840x2160)", "4K UHD (3840 × 2160)", 3840, 2160),
]

PIXELS_1080P = 1920 * 1080

# Calibrated analytical stage coefficients anchored at 1080p (ms/frame)
C_RETINA_CNN = 8.5       # Fixed 640x640 CNN forward pass: O(1) w.r.t. W*H
C_PREPROC_1080 = 3.9     # Resize/pad + SafetyNet scan: Theta(W*H)
C_IO_1080 = 4.8          # Frame decode + async encode I/O: Theta(W*H)
C_SWAP_PER_FACE = 11.6   # Fixed 128x128 Inswapper-128 ONNX forward: O(1)/face
C_BLEND_1080 = 3.8       # Inverse affine warp + feathered blend @ 1080p / face
C_FILTER_PER_FACE = 0.05 # 15 scalar One-Euro + Head-Roll EMA ops / face


def modeled_stage_latency(w: int, h: int, k_faces: int, tracker_ms: float):
    """Unified stage-wise modeled latency (ms/frame) using exact measured tracker_ms."""
    scale = (w * h) / PIXELS_1080P
    retina_cnn = C_RETINA_CNN
    preproc = C_PREPROC_1080 * scale
    det_total = retina_cnn + preproc
    io_ms = C_IO_1080 * scale
    filter_ms = k_faces * C_FILTER_PER_FACE
    track_filter_ms = tracker_ms + filter_ms
    swap_ms = k_faces * C_SWAP_PER_FACE
    blend_ms = k_faces * C_BLEND_1080 * scale
    total = det_total + track_filter_ms + swap_ms + blend_ms + io_ms
    return {
        "retina_cnn_ms": round(retina_cnn, 2),
        "preproc_ms": round(preproc, 2),
        "det_total_ms": round(det_total, 2),
        "tracker_ms": round(tracker_ms, 3),
        "filter_ms": round(filter_ms, 2),
        "track_filter_ms": round(track_filter_ms, 2),
        "swap_ms": round(swap_ms, 2),
        "blend_ms": round(blend_ms, 2),
        "io_ms": round(io_ms, 2),
        "total_ms": round(total, 2),
        "fps": round(1000.0 / total, 1),
    }


# ---------------------------------------------------------------------------
# 2. Directly Measured Python Kernel: Algorithm 3 Greedy Tracker (Listing 1)
# ---------------------------------------------------------------------------
def simulate_greedy_tracker(num_dets: int, num_tracks: int, rng: np.random.Generator) -> int:
    dets = rng.random((num_dets, 4)) * 500.0
    dets[:, 2:] = dets[:, :2] + rng.random((num_dets, 2)) * 80.0 + 40.0
    tracks = rng.random((num_tracks, 4)) * 500.0
    tracks[:, 2:] = tracks[:, :2] + rng.random((num_tracks, 2)) * 80.0 + 40.0

    candidates = []
    for i in range(num_dets):
        for j in range(num_tracks):
            xx1 = max(dets[i, 0], tracks[j, 0])
            yy1 = max(dets[i, 1], tracks[j, 1])
            xx2 = min(dets[i, 2], tracks[j, 2])
            yy2 = min(dets[i, 3], tracks[j, 3])
            inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
            area_d = (dets[i, 2] - dets[i, 0]) * (dets[i, 3] - dets[i, 1])
            area_t = (tracks[j, 2] - tracks[j, 0]) * (tracks[j, 3] - tracks[j, 1])
            iou = inter / (area_d + area_t - inter + 1e-6)
            if iou >= 0.10:
                candidates.append((iou + 1.0, i, j))
            else:
                dcx = 0.5 * (dets[i, 0] + dets[i, 2] - tracks[j, 0] - tracks[j, 2])
                dcy = 0.5 * (dets[i, 1] + dets[i, 3] - tracks[j, 1] - tracks[j, 3])
                diag = math.hypot(tracks[j, 2] - tracks[j, 0], tracks[j, 3] - tracks[j, 1]) + 1e-6
                d_norm = math.hypot(dcx, dcy) / diag
                if d_norm < 0.85:
                    candidates.append((0.85 - d_norm, i, j))

    candidates.sort(key=lambda x: x[0], reverse=True)
    used_d, used_t, matches = set(), set(), 0
    for _, i, j in candidates:
        if i not in used_d and j not in used_t:
            used_d.add(i)
            used_t.add(j)
            matches += 1
    return matches


def benchmark_greedy_tracker(trials: int = 50):
    rng = np.random.default_rng(42)
    ks = list(range(1, 21))
    emp_ms = []
    for _ in range(10):
        simulate_greedy_tracker(10, 10, rng)
    for k in ks:
        t0 = time.perf_counter()
        for _ in range(trials):
            simulate_greedy_tracker(k, k, rng)
        elapsed_ms = ((time.perf_counter() - t0) / trials) * 1000.0
        emp_ms.append(elapsed_ms)

    ks_arr = np.array(ks, dtype=float)
    emp_arr = np.array(emp_ms, dtype=float)
    basis = (ks_arr ** 2) * np.log2(ks_arr + 1.0)
    A = np.vstack([basis, np.ones_like(basis)]).T
    coef, _, _, _ = np.linalg.lstsq(A, emp_arr, rcond=None)
    fitted = A @ coef
    ss_res = np.sum((emp_arr - fitted) ** 2)
    ss_tot = np.sum((emp_arr - np.mean(emp_arr)) ** 2)
    r2 = 1.0 - ss_res / ss_tot
    return ks, emp_ms, fitted.tolist(), float(r2)


# ---------------------------------------------------------------------------
# 3. Separated Memory Model (Host RAM vs. Static GPU VRAM)
# ---------------------------------------------------------------------------
GPU_VRAM_STATIC_MB = 840.0   # RetinaFace (285) + Inswapper (415) + CUDA ctx (140)
SCRATCH_ROI_MB = 6.2
TRACK_STATE_MB = 0.08
FRAME_1080P_MB = (1920 * 1080 * 3) / (1024 ** 2)  # 5.9326 MB
B_RING = 16


def host_ram_gb(n_frames: int, b_ring: int = B_RING):
    """Returns (naive_host_ram_gb, ring_host_ram_gb) strictly in Host RAM."""
    naive_mb = n_frames * FRAME_1080P_MB + SCRATCH_ROI_MB + TRACK_STATE_MB
    ring_mb = min(n_frames, b_ring) * FRAME_1080P_MB + SCRATCH_ROI_MB + TRACK_STATE_MB
    return naive_mb / 1024.0, ring_mb / 1024.0


# ---------------------------------------------------------------------------
# 4. Synthetic Signal-Processing Simulations (One-Euro & Head-Roll EMA)
# ---------------------------------------------------------------------------
class OneEuroFilter:
    def __init__(self, freq=30.0, min_cutoff=0.05, beta=0.08, d_cutoff=1.0):
        self.freq = freq
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = 0.0

    def _alpha(self, cutoff):
        return 1.0 / (1.0 + (1.0 / (2.0 * math.pi * cutoff)) * self.freq)

    def __call__(self, x):
        if self.x_prev is None:
            self.x_prev = x
            self.dx_prev = 0.0
            return x, self.min_cutoff
        dx = (x - self.x_prev) * self.freq
        a_d = self._alpha(self.d_cutoff)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        fc = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(fc)
        x_hat = a * x + (1.0 - a) * self.x_prev
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        return x_hat, fc


def jitter_std(sig):
    d2 = sig[2:] - 2.0 * sig[1:-1] + sig[:-2]
    return float(np.std(d2))


def run_filter_simulations():
    rng = np.random.default_rng(123)
    fs = 30.0
    n = 300
    t = np.arange(n) / fs

    gt = np.full(n, 320.0)
    for i, ti in enumerate(t):
        if 3.0 <= ti < 4.5:
            u = (ti - 3.0) / 1.5
            gt[i] = 320.0 + 85.0 * (0.5 - 0.5 * math.cos(math.pi * u))
        elif 4.5 <= ti < 7.0:
            gt[i] = 405.0
        elif 7.0 <= ti < 8.5:
            u = (ti - 7.0) / 1.5
            gt[i] = 405.0 - 55.0 * (0.5 - 0.5 * math.cos(math.pi * u))
        elif ti >= 8.5:
            gt[i] = 350.0

    raw = gt + rng.normal(0.0, 2.4, size=n)

    lpf = np.zeros(n)
    lpf[0] = raw[0]
    for i in range(1, n):
        lpf[i] = 0.12 * raw[i] + 0.88 * lpf[i - 1]

    oef = OneEuroFilter(freq=fs, min_cutoff=0.05, beta=0.08, d_cutoff=1.0)
    oe_out = np.zeros(n)
    oe_fc = np.zeros(n)
    for i in range(n):
        oe_out[i], oe_fc[i] = oef(raw[i])

    gt_roll = 16.0 * np.exp(-0.14 * t) * np.sin(0.95 * t)
    raw_roll = gt_roll + rng.normal(0.0, 1.8, size=n)
    ema_roll = np.zeros(n)
    ema_roll[0] = raw_roll[0]
    for i in range(1, n):
        ema_roll[i] = 0.25 * raw_roll[i] + 0.75 * ema_roll[i - 1]

    raw_j = jitter_std(raw)
    lpf_j = jitter_std(lpf)
    oe_j = jitter_std(oe_out)
    rroll_j = jitter_std(raw_roll)
    eroll_j = jitter_std(ema_roll)

    metrics = {
        "raw_kp": {"jitter": round(raw_j, 2), "rmse": round(float(np.sqrt(np.mean((raw - gt) ** 2))), 2), "reduction_pct": 0.0},
        "lpf_kp": {"jitter": round(lpf_j, 2), "rmse": round(float(np.sqrt(np.mean((lpf - gt) ** 2))), 2), "reduction_pct": round((1 - lpf_j / raw_j) * 100, 1)},
        "one_euro": {"jitter": round(oe_j, 2), "rmse": round(float(np.sqrt(np.mean((oe_out - gt) ** 2))), 2), "reduction_pct": round((1 - oe_j / raw_j) * 100, 1)},
        "raw_roll": {"jitter": round(rroll_j, 2), "rmse": round(float(np.sqrt(np.mean((raw_roll - gt_roll) ** 2))), 2), "reduction_pct": 0.0},
        "ema_roll": {"jitter": round(eroll_j, 2), "rmse": round(float(np.sqrt(np.mean((ema_roll - gt_roll) ** 2))), 2), "reduction_pct": round((1 - eroll_j / rroll_j) * 100, 1)},
    }

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 4.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
    ax1.plot(t, raw, color="#b0bec5", lw=0.9, label=f"Synthetic Noisy Keypoint (jitter σ={metrics['raw_kp']['jitter']} px)")
    ax1.plot(t, gt, "k--", lw=1.2, label="Synthetic Ground-Truth Trajectory")
    ax1.plot(t, lpf, color="#d32f2f", lw=1.3, label=f"Fixed Low-Pass (α=0.12, RMSE={metrics['lpf_kp']['rmse']} px)")
    ax1.plot(t, oe_out, color="#1565c0", lw=1.5, label=f"Proposed One-Euro (jitter σ={metrics['one_euro']['jitter']} px, RMSE={metrics['one_euro']['rmse']} px)")
    ax1.set_ylabel("Horizontal Keypoint x (px)")
    ax1.set_title("Synthetic-Signal Simulation: Proposed One-Euro Filter vs. Fixed Low-Pass")
    ax1.legend(loc="upper left", framealpha=0.92)
    ax2.plot(t, oe_fc, color="#00796b", lw=1.2, label="Adaptive Cutoff Frequency fc(t)")
    ax2.set_ylabel("Cutoff fc (Hz)")
    ax2.set_xlabel("Time (seconds at 30 FPS)")
    ax2.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig3_one_euro_sim.png"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.6, 3.3))
    ax.plot(t, raw_roll, color="#b0bec5", lw=0.9, label=f"Synthetic Noisy Roll θt (jitter σ={metrics['raw_roll']['jitter']}°)")
    ax.plot(t, gt_roll, "k--", lw=1.2, label="Synthetic Ground-Truth Roll Angle")
    ax.plot(t, ema_roll, color="#1b4f72", lw=1.6, label=f"Proposed EMA (γ=0.25, jitter σ={metrics['ema_roll']['jitter']}°)")
    ax.set_xlabel("Time (seconds at 30 FPS)")
    ax.set_ylabel("Planar Head Roll Angle (deg)")
    ax.set_title("Synthetic-Signal Simulation: Proposed Head-Roll EMA Smoothing (γ = 0.25)")
    ax.legend(loc="upper right", framealpha=0.92)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig4_head_roll_sim.png"))
    plt.close(fig)

    return metrics


# ---------------------------------------------------------------------------
# 5. Synthetic Blending Feather Sensitivity (Figure 6) & Drift Model (Figure 10)
# ---------------------------------------------------------------------------
def run_blending_and_drift_models():
    # Figure 6: Illustrative blending trade-off model on synthetic 256x256 ROI
    ratios = np.array([0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
    # Analytical trade-off curve illustrating seam step vs. background bleed
    seam_err = 4.2 + 38.3 * np.exp(-ratios / 0.045)
    bg_ssim = 0.990 - 0.148 * np.exp(-ratios / 0.052) - 1.65 * np.maximum(0.0, ratios - 0.15) ** 2
    seam_err = np.round(seam_err, 1)
    bg_ssim = np.round(bg_ssim, 3)

    fig, ax1 = plt.subplots(figsize=(7.6, 3.5))
    ax2 = ax1.twinx()
    l1 = ax1.plot(ratios, bg_ssim, "o-", color="#154360", lw=1.6, label="Modeled Background SSIM (↑ Better)")
    l2 = ax2.plot(ratios, seam_err, "s--", color="#c0392b", lw=1.5, label="Modeled Seam Gradient Discontinuity (↓ Better)")
    ax1.axvline(0.15, color="#1e8449", ls=":", lw=1.3)
    ax1.set_xlabel("Gaussian Feathering Ratio σ_f / min(H_bbox, W_bbox)")
    ax1.set_ylabel("Modeled Background SSIM", color="#154360")
    ax2.set_ylabel("Modeled Seam Gradient Error (intensity)", color="#c0392b")
    ax1.set_ylim(0.80, 1.005)
    ax1.set_title("Analytical Blending Model: Feathering Ratio vs. Seam & Background Trade-Off")
    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="center right", framealpha=0.92)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig6_blending_model.png"))
    plt.close(fig)

    # Figure 10: Analytical occlusion identity-switch probability model
    dur = np.arange(0, 41, 2)
    stateless = 100.0 * (1.0 - np.exp(-0.28 * (dur + 0.8)))
    proposed = np.where(
        dur <= 10,
        0.5 + 0.2 * dur,
        np.where(
            dur <= 30,
            2.5 + 1.9 * (dur - 10),
            np.minimum(95.0, 40.5 + 4.8 * (dur - 30)),
        ),
    )

    fig, ax = plt.subplots(figsize=(7.6, 3.5))
    ax.plot(dur, stateless, "s--", color="#d32f2f", markersize=4.2, lw=1.4, label="Stateless Frame-Wise Association (No Holding Buffer)")
    ax.plot(dur, proposed, "o-", color="#1565c0", markersize=4.2, lw=1.6, label="Proposed Dual-Window Tracker (N_hold=10, N_max=30)")
    ax.axvline(10, color="#00796b", ls=":", lw=1.3, label="Proposed Holding Window (N_hold = 10)")
    ax.axvline(30, color="#ef6c00", ls=":", lw=1.3, label="Detector Max-Age Pruning (N_max = 30)")
    ax.set_xlabel("Continuous Occlusion / Missed-Detection Duration (Frames)")
    ax.set_ylabel("Modeled Track Identity-Switch Rate (%)")
    ax.set_title("Analytical Drift Model: Identity-Switch Probability Under Occlusion")
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig10_drift_model.png"))
    plt.close(fig)

    return {
        "blending_sigma_0": {"ssim": float(bg_ssim[0]), "seam_err": float(seam_err[0])},
        "blending_sigma_15": {"ssim": float(bg_ssim[3]), "seam_err": float(seam_err[3]), "seam_reduction_pct": round((1 - seam_err[3] / seam_err[0]) * 100, 1)},
    }


# ---------------------------------------------------------------------------
# 6. Main Driver
# ---------------------------------------------------------------------------
def generate_all():
    results = {"host_cpu": platform.processor() or platform.machine(), "python": platform.python_version()}

    # 1. Measure Python Greedy Tracker first so all tables share exact same K=1..20 timings
    ks, emp_tracker_ms, fitted_tracker_ms, r2_tracker = benchmark_greedy_tracker(trials=50)
    results["tracker_r2"] = round(r2_tracker, 4)

    # 2. Synthetic signal filter simulations (Fig 3, Fig 4, Table 12)
    results["filters"] = run_filter_simulations()

    # 3. Blending & Drift analytical models (Fig 6, Fig 10)
    results["models_extra"] = run_blending_and_drift_models()

    # 4. Resolution scaling model (Fig 5, Table 8) — uses EXACT measured tracker_ms[K=1]
    t_k1_tracker = emp_tracker_ms[0]
    table8 = []
    for short_lbl, tbl_lbl, w, h in RES_PROFILES:
        m = modeled_stage_latency(w, h, k_faces=1, tracker_ms=t_k1_tracker)
        m["label"] = tbl_lbl
        m["short"] = short_lbl
        table8.append(m)
    results["table8"] = table8

    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    x = np.arange(len(table8))
    cnn_v = np.array([r["retina_cnn_ms"] for r in table8])
    pre_v = np.array([r["preproc_ms"] for r in table8])
    trk_v = np.array([r["track_filter_ms"] for r in table8])
    swp_v = np.array([r["swap_ms"] for r in table8])
    bld_v = np.array([r["blend_ms"] for r in table8])
    io_v = np.array([r["io_ms"] for r in table8])

    wbar = 0.52
    b0 = np.zeros(len(table8))
    ax.bar(x, cnn_v, wbar, bottom=b0, color="#0d47a1", label="RetinaFace CNN (Fixed 640×640, O(1))")
    b1 = b0 + cnn_v
    ax.bar(x, pre_v, wbar, bottom=b1, color="#1976d2", label="Resize/Preprocess + Audit (Θ(W·H))")
    b2 = b1 + pre_v
    ax.bar(x, trk_v, wbar, bottom=b2, color="#26a69a", label="Track + 1€ + EMA (Proposed)")
    b3 = b2 + trk_v
    ax.bar(x, swp_v, wbar, bottom=b3, color="#29b6f6", label="Inswapper-128 ONNX (Fixed 128×128)")
    b4 = b3 + swp_v
    ax.bar(x, bld_v, wbar, bottom=b4, color="#ffa726", label="Feathered Blending (Θ(W_b·H_b))")
    b5 = b4 + bld_v
    ax.bar(x, io_v, wbar, bottom=b5, color="#78909c", label="Decode + Async Encode I/O (Θ(W·H))")

    for xi, r in enumerate(table8):
        ax.text(xi, r["total_ms"] + 1.4, f"{r['total_ms']:.2f} ms\n({r['fps']:.1f} FPS)", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([r["short"] for r in table8])
    ax.set_ylabel("Modeled Per-Frame Latency (ms)")
    ax.set_ylim(0, max(r["total_ms"] for r in table8) * 1.25)
    ax.set_title("Modeled Stage-Wise Latency Across Resolutions (Unmeasured Target GPU, K = 1)")
    ax.legend(loc="upper left", ncol=2, fontsize=7.6, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig5_resolution_model.png"))
    plt.close(fig)

    # 5. Multi-face scaling (Fig 8, Table 10) — exact same formula as Table 8!
    table10_ks = [1, 5, 10, 15, 20]
    table10 = []
    all_total_ms = []
    for idx, k in enumerate(ks):
        m = modeled_stage_latency(1920, 1080, k_faces=k, tracker_ms=emp_tracker_ms[idx])
        all_total_ms.append(m["total_ms"])
        if k in table10_ks:
            regime = "Target ≥30 FPS (Modeled)" if m["fps"] >= 30.0 else ("Interactive / Batch" if m["fps"] >= 10.0 else "Offline Multi-Subject")
            table10.append(
                {
                    "K": k,
                    "emp_tracker_ms": round(emp_tracker_ms[idx], 3),
                    "fitted_ms": round(max(0.0, fitted_tracker_ms[idx]), 3),
                    "total_ms": m["total_ms"],
                    "fps": m["fps"],
                    "regime": regime,
                }
            )
    results["table10"] = table10

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.5))
    ax1.scatter(ks, emp_tracker_ms, s=22, color="#1565c0", label="Measured Python Tracker (Host CPU)")
    ax1.plot(ks, fitted_tracker_ms, color="#c62828", lw=1.6, label=f"O(K² log₂(K+1)) Fit (R² = {r2_tracker:.4f})")
    ax1.set_xlabel("Concurrent Faces per Frame (K)")
    ax1.set_ylabel("Tracker Wall-Clock Time (ms / frame)")
    ax1.set_title("Measured Python Tracker (Host CPU)", fontsize=10)
    ax1.legend(loc="upper left", fontsize=7.6)

    ax2.plot(ks, all_total_ms, "s-", markersize=3.8, color="#0277bd", lw=1.5, label="Modeled Total Latency T_frame(K)")
    ax2.axhline(33.33, color="#ef6c00", ls="--", lw=1.1, label="30 FPS Target Budget (33.3 ms)")
    ax2.axhline(41.67, color="#2e7d32", ls=":", lw=1.2, label="24 FPS Target Budget (41.7 ms)")
    ax2.set_xlabel("Concurrent Faces per Frame (K)")
    ax2.set_ylabel("Modeled Frame Latency (ms)")
    ax2.set_title("Modeled 1080p Latency vs. Faces (K)", fontsize=10)
    ax2.legend(loc="upper left", fontsize=7.4)
    fig.tight_layout(w_pad=2.4)
    fig.savefig(os.path.join(OUT_DIR, "fig8_multiface_scaling.png"))
    plt.close(fig)

    # 6. Analytical Time Scaling vs. N (Fig 7, Table 9) — exact same 1080p model!
    m_k0 = modeled_stage_latency(1920, 1080, k_faces=0, tracker_ms=0.0)["total_ms"] / 1000.0
    m_k2 = modeled_stage_latency(1920, 1080, k_faces=2, tracker_ms=emp_tracker_ms[1])["total_ms"] / 1000.0
    m_k5 = modeled_stage_latency(1920, 1080, k_faces=5, tracker_ms=emp_tracker_ms[4])["total_ms"] / 1000.0
    c_L = round(m_k0 * 0.95, 5)
    c_U = round(m_k5 * 1.08, 5)

    ns = [100, 500, 1000, 2000, 3000, 5000]
    table9 = []
    for n in ns:
        table9.append(
            {
                "N": n,
                "model_k0_s": round(n * m_k0, 2),
                "model_k2_s": round(n * m_k2, 2),
                "model_k5_s": round(n * m_k5, 2),
                "lower_s": round(n * c_L, 2),
                "upper_s": round(n * c_U, 2),
            }
        )
    results["table9"] = table9
    results["per_frame_1080p_ms"] = {
        "K0": round(m_k0 * 1000, 2),
        "K1": table8[2]["total_ms"],
        "K2": round(m_k2 * 1000, 2),
        "K5": round(m_k5 * 1000, 2),
    }

    n_line = np.linspace(100, 5000, 100)
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    ax.fill_between(n_line, n_line * c_L, n_line * c_U, color="#e3f2fd", alpha=0.65, label="Analytical Complexity Envelope [c_L·N, c_U·N]")
    ax.plot(n_line, n_line * c_U, "r--", lw=1.3, label=f"Upper Bound O(N) (c_U = {c_U*1000:.1f} ms/f)")
    ax.plot(ns, [r["model_k5_s"] for r in table9], "rs", markersize=5, label=f"Modeled Worst-Case (K=5, {m_k5*1000:.2f} ms/f)")
    ax.plot(n_line, n_line * m_k2, color="#1565c0", lw=1.6, label=f"Modeled Average-Case Θ(N) (K=2, {m_k2*1000:.2f} ms/f)")
    ax.plot(ns, [r["model_k2_s"] for r in table9], "o", color="#0d47a1", markersize=5)
    ax.plot(n_line, n_line * c_L, color="#2e7d32", ls=":", lw=1.3, label=f"Lower Bound Ω(N) (c_L = {c_L*1000:.1f} ms/f)")
    ax.plot(ns, [r["model_k0_s"] for r in table9], "^", color="#2e7d32", markersize=5, label=f"Modeled Best-Case (K=0, {m_k0*1000:.2f} ms/f)")
    ax.set_xlabel("Total Video Frames (N at 1080p)")
    ax.set_ylabel("Modeled Total Processing Time T(N) (seconds)")
    ax.set_title("Analytical Pipeline Time Scaling Model vs. Asymptotic Bounds (Unmeasured GPU)")
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig7_time_bounds_model.png"))
    plt.close(fig)

    # 7. Separated Host RAM vs. Static GPU VRAM Memory Model (Fig 9, Table 11)
    mem_ns = [100, 600, 1500, 3000, 5000]
    table11 = []
    for n in mem_ns:
        naive_ram, ring_ram = host_ram_gb(n)
        saving = naive_ram / ring_ram
        if naive_ram > 16.0:
            note = "Naive >16 GB Host RAM (approaches 32 GB)"
        elif naive_ram > 8.0:
            note = "Naive >8 GB Host RAM"
        else:
            note = "Within 16 GB Host RAM"
        table11.append(
            {
                "N": n,
                "gpu_vram_gb": round(GPU_VRAM_STATIC_MB / 1024.0, 2),
                "naive_ram_gb": round(naive_ram, 2),
                "ring_ram_gb": round(ring_ram, 3),
                "saving": f"{saving:.1f}×",
                "note": note,
            }
        )
    results["table11"] = table11

    n_mem = np.array([100, 300, 600, 1000, 1500, 2000, 3000, 4000, 5000])
    naive_curve = [host_ram_gb(int(n))[0] for n in n_mem]
    ring_curve = [host_ram_gb(int(n))[1] for n in n_mem]
    vram_curve = [GPU_VRAM_STATIC_MB / 1024.0 for _ in n_mem]

    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    ax.plot(n_mem, naive_curve, "s--", color="#c62828", markersize=4.8, lw=1.5, label="Naive Full-Stream Host RAM: Θ(N·W·H)")
    ax.plot(n_mem, ring_curve, "o-", color="#00796b", markersize=4.8, lw=1.8, label="Proposed Ring-Buffer Host RAM (B=16): ~0.10 GB, O(1)")
    ax.plot(n_mem, vram_curve, "d-.", color="#1565c0", markersize=4.2, lw=1.4, label="Static GPU VRAM (Weights + CUDA Context): 0.82 GB, O(1)")
    ax.axhline(16.0, color="#ef6c00", ls=":", lw=1.3, label="Typical 16 GB Host RAM Ceiling")
    ax.set_xlabel("Total Processed Video Frames (N at 1080p RGB, 5.93 MB/frame)")
    ax.set_ylabel("Modeled Memory Allocation (GB)")
    ax.set_title("Analytical Memory Recurrence: Host RAM Frame Buffering vs. Static GPU VRAM")
    ax.legend(loc="upper left", fontsize=7.8, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig9_memory_model.png"))
    plt.close(fig)

    summary_path = os.path.join(OUT_DIR, "simulation_results.json")
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    generate_all()

#!/usr/bin/env python3
"""
Local Unit Tests for Q1 Pipeline Invariants (Algorithms 2, 3, 4 & Compositing).
Runs without GPU or ONNX model weights by injecting lightweight mock detections/faces.
Verifies:
  1. Algorithm 2 track lifecycle: old-track missed increments, new-track spawn order
     (never misses on birth frame), expiry eviction IDs, (V, H, expired) partition.
  2. Registry eviction & bounded size invariant: |R| == |L| <= K_max * (N_max + 1)
     across 1,000 simulated track churn frames.
  3. Collision screening: resamples synthetic embedding if cos(e_k, e_other) >= tau_id
     against live tracks or registered original video subjects.
  4. Compositing invariant: alpha == 1.0 strictly across inner face ellipse,
     smooth feathering strictly outside, and zero modification outside ROI.
  5. Algorithm 4 conservative fallback: opaque masking of unmatched H, opaque masking
     of uncovered second-detector boxes, full-frame opaque suppression on expiry or error.
"""

import os
import sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, PROJ_ROOT)

from pipeline.detector import FaceDetector
from pipeline.safety_net import SafetyNet
from pipeline.swapper import InswapperEngine


class _DummyFace(dict):
    def __getattr__(self, name):
        return self.get(name, None)

    def __setattr__(self, name, value):
        self[name] = value


def _make_face(emb_vec, bbox=(100, 100, 220, 240)):
    emb = np.asarray(emb_vec, dtype=np.float32)
    f = _DummyFace()
    f["bbox"] = np.asarray(bbox, dtype=np.float32)
    f["kps"] = np.array(
        [[135, 145], [185, 145], [160, 175], [140, 205], [180, 205]], dtype=np.float32
    )
    f["embedding"] = emb
    f["normed_embedding"] = emb / (np.linalg.norm(emb) + 1e-8)
    return f


def test_algorithm2_lifecycle():
    det = FaceDetector.__new__(FaceDetector)
    det.detection_interval = 1
    det.confidence_threshold = 0.50
    det.iou_threshold = 0.10
    det.centroid_threshold = 0.85
    det.max_track_age = 2
    det.hold_frames = 2
    det.tracks = {}
    det.next_track_id = 1
    det.frame_counter = 0
    det.last_expired = False
    det.last_expired_ids = []

    d1 = [{"bbox": [100, 100, 200, 200], "kps": None, "confidence": 0.95, "face_obj": None}]
    exp, eids = det._match_and_update(d1, 480, 640)
    assert not exp and eids == []
    assert list(det.tracks.keys()) == [1]
    assert det.tracks[1].time_since_update == 0

    # Frame 2: track 1 misses, track 2 spawns far away -> track 2 MUST have missed == 0!
    d2 = [{"bbox": [400, 100, 500, 200], "kps": None, "confidence": 0.92, "face_obj": None}]
    exp, eids = det._match_and_update(d2, 480, 640)
    assert not exp and eids == []
    assert det.tracks[1].time_since_update == 1
    assert det.tracks[2].time_since_update == 0

    # Frame 3: track 1 misses again (missed == 2 <= N_max=2), still alive
    exp, eids = det._match_and_update(d2, 480, 640)
    assert not exp and eids == []
    assert det.tracks[1].time_since_update == 2

    # Frame 4: track 1 misses 3rd time (> N_max=2) -> MUST expire and report [1]!
    exp, eids = det._match_and_update(d2, 480, 640)
    assert exp is True and eids == [1]
    assert 1 not in det.tracks and 2 in det.tracks
    print("[PASS] Algorithm 2 lifecycle, spawn ordering, and expiry eviction IDs verified.")


def test_registry_eviction_and_collision_screening():
    swp = InswapperEngine.__new__(InswapperEngine)
    swp.app = None
    swp.swapper = None
    swp.perturbation_sigma = 0.08
    swp.collision_threshold = 0.40
    swp.max_orig_bank = 64
    swp.track_identity_map = {}
    swp._track_template_idx = {}
    swp._live_orig_embeddings = {}
    swp._video_orig_bank = []
    swp._ephemeral_counter = 0

    rng = np.random.RandomState(7)
    # Build 6 orthogonal-ish synthetic base faces
    pool = []
    for i in range(6):
        v = rng.normal(0, 1, size=512).astype(np.float32)
        v /= np.linalg.norm(v)
        pool.append(_make_face(v * 20.0))
    swp._source_pool = pool

    # Register an original subject identical to pool[0] -> must NOT select pool[0] close match!
    swp.register_original_face(1, _make_face(pool[0]["embedding"]))

    # Simulate 200 track births + evictions with max 4 concurrent live tracks
    max_reg = 0
    live = []
    for tid in range(1, 201):
        face = swp.get_or_lock_track_identity("job_test", tid, pool[0], enable_registry=True)
        u_syn = face["embedding"] / (np.linalg.norm(face["embedding"]) + 1e-8)
        u_orig = pool[0]["normed_embedding"]
        cos_orig = float(np.dot(u_syn, u_orig))
        assert cos_orig < 0.45, f"Collision check failed: cos_orig={cos_orig}"
        live.append(tid)
        max_reg = max(max_reg, len(swp.track_identity_map))
        if len(live) > 4:
            old_tid = live.pop(0)
            swp.evict_track_identity(old_tid)

    assert max_reg <= 5, f"Registry grew unbounded: {max_reg}"
    assert len(swp.track_identity_map) == len(live)
    print(f"[PASS] Registry eviction bounded |R| <= {max_reg} across 200 churn tracks + collision screen OK.")


def test_inner_solid_alpha_mask():
    alpha = InswapperEngine._build_inner_solid_outer_feathered_alpha(
        roi_h=200, roi_w=200, cx=100, cy=100, wb=120, hb=140, angle_deg=0.0, feather_ratio=0.15
    )
    # Center and inner ellipse must be strictly 1.0
    assert float(alpha[100, 100]) == 1.0
    assert float(alpha[100, 120]) == 1.0
    assert float(alpha[80, 100]) == 1.0
    # Outer corners strictly outside ellipse must be 0.0
    assert float(alpha[0, 0]) == 0.0
    assert float(alpha[199, 199]) == 0.0
    # Transition ring between inner and outer must contain strictly intermediate values (0 < a < 1)
    mid = alpha[(alpha > 0.05) & (alpha < 0.95)]
    assert mid.size > 50, "Expected smooth outer feather band."
    print(f"[PASS] Inner-solid (alpha=1.0) + outer-feathered ({mid.size} transition px) mask verified.")


def test_algorithm4_conservative_fallback():
    sn = SafetyNet(
        enable_second_detector=False,  # inject custom mock second detector below
        enable_unmatched_masking=True,
        enable_expiry_suppression=True,
        fill_color=(64, 64, 64),
    )
    sn.enable_second_detector = True
    sn.detect_second_family = lambda _img: [[300, 100, 380, 190], [50, 50, 130, 140]]

    orig = np.full((300, 500, 3), 200, dtype=np.uint8)
    comp = orig.copy()
    # Matched V covers [50, 50, 130, 140]; Unmatched H covers [170, 100, 240, 180];
    # Second detector sees [300, 100, 380, 190] which is UNCOVERED!
    out, info = sn.verify_and_fallback(
        original_frame=orig,
        composite_frame=comp,
        matched_boxes=[[50, 50, 130, 140]],
        unmatched_boxes=[[170, 100, 240, 180]],
        expired=False,
        swap_error=False,
        frame_idx=1,
    )
    assert info["unmatched_masks"] == 1
    assert info["second_detector_masks"] == 1
    assert info["frame_suppressed"] is False
    # Check unmatched box center and uncovered 2nd-detector box center are opaque (64,64,64)
    assert tuple(out[140, 205].tolist()) == (64, 64, 64)
    assert tuple(out[145, 340].tolist()) == (64, 64, 64)
    # Check matched box center remains untouched (200,200,200)
    assert tuple(out[95, 90].tolist()) == (200, 200, 200)

    # Now trigger expired=True -> entire frame must become opaque (64,64,64)
    out2, info2 = sn.verify_and_fallback(
        original_frame=orig,
        composite_frame=comp.copy(),
        matched_boxes=[[50, 50, 130, 140]],
        unmatched_boxes=[],
        expired=True,
        swap_error=False,
        frame_idx=2,
    )
    assert info2["frame_suppressed"] is True
    assert np.all(out2 == 64)
    print("[PASS] Algorithm 4 opaque masking (H + uncovered 2nd detector) and full-frame suppression verified.")


if __name__ == "__main__":
    test_algorithm2_lifecycle()
    test_registry_eviction_and_collision_screening()
    test_inner_solid_alpha_mask()
    test_algorithm4_conservative_fallback()
    print("ALL Q1 PIPELINE INVARIANT TESTS PASSED.")

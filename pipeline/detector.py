"""
Face Detector and Greedy Track Lifecycle Manager (Algorithm 2).

Uses SCRFD-10GF (det_10g.onnx from InsightFace buffalo_l) for detection and
five-point landmark extraction, paired with greedy IoU (>= 0.10) + normalized
centroid distance (< 0.85) association and bounded track lifecycle eviction:
  - Matched pairs update track state and reset missed = 0.
  - Unmatched OLD tracks increment missed by 1 and extrapolate box linearly.
  - Any OLD track with missed > N_max is deleted and reported in expired_ids
    (triggering identity-registry eviction and conservative frame suppression).
  - Unmatched detections spawn new tracks AFTER old-track updates (missed = 0).
  - Returns (V, H, expired, expired_ids) where V = {missed == 0} and H = {missed > 0}.
"""

import logging
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class FaceDetector:
    """
    SCRFD-10GF (det_10g.onnx, InsightFace buffalo_l) detector + Algorithm 2 tracker.
    """

    def __init__(
        self,
        detection_interval: int = 1,
        confidence_threshold: float = 0.50,
        iou_threshold: float = 0.10,
        centroid_threshold: float = 0.85,
        hold_frames: Optional[int] = None,
        max_track_age: int = 10,
        providers: Optional[List[str]] = None,
        det_size: tuple = (640, 640),
    ):
        self.detection_interval = max(1, int(detection_interval))
        self.confidence_threshold = float(confidence_threshold)
        self.iou_threshold = float(iou_threshold)
        self.centroid_threshold = float(centroid_threshold)
        self.max_track_age = int(max_track_age)
        self.hold_frames = int(hold_frames) if hold_frames is not None else self.max_track_age
        self.providers = providers or ["CPUExecutionProvider"]
        self.det_size = tuple(det_size)

        self.app = None
        self.frame_counter = 0

        # Live track map L: track_id -> _TrackState
        self.tracks: Dict[int, "_TrackState"] = {}
        self.next_track_id = 1
        self.last_expired: bool = False
        self.last_expired_ids: List[int] = []

        self._init_detector()

    def _init_detector(self):
        """Initialize InsightFace buffalo_l SCRFD-10GF detector + ArcFace-R50 recognizer."""
        try:
            from insightface.app import FaceAnalysis

            self.app = FaceAnalysis(
                name="buffalo_l",
                allowed_modules=["detection", "recognition", "genderage", "landmark_2d_106"],
                providers=self.providers,
            )
            ctx_id = 0 if "CUDAExecutionProvider" in self.providers else -1
            self.app.prepare(ctx_id=ctx_id, det_size=self.det_size)
            logger.info(
                f"SCRFD-10GF (buffalo_l) initialized (s_det={self.detection_interval}, "
                f"det_size={self.det_size}, providers={self.providers})"
            )
        except Exception as e:
            logger.error(f"SCRFD-10GF initialization failed: {e}")
            raise

    def get_model_files(self) -> Dict[str, str]:
        """Return exact loaded ONNX model file paths inside InsightFace buffalo_l."""
        out: Dict[str, str] = {}
        if self.app is None:
            return out
        for key, mod in getattr(self.app, "models", {}).items():
            mfile = getattr(mod, "model_file", None)
            if mfile:
                out[str(key)] = str(mfile)
        det_mod = getattr(self.app, "det_model", None)
        if det_mod is not None and getattr(det_mod, "model_file", None):
            out["detection"] = str(det_mod.model_file)
        return out

    def step_tracks(
        self, frame: np.ndarray
    ) -> Tuple[Dict[int, Dict], Dict[int, Dict], bool, List[int]]:
        """
        Execute Algorithm 2 on frame t.

        Returns:
            (matched_V, unmatched_H, expired, expired_ids)
              - matched_V:   dict of live tracks with missed == 0
              - unmatched_H: dict of live tracks with 1 <= missed <= max_track_age
              - expired:     True iff at least one track exceeded max_track_age and was evicted
              - expired_ids: list of evicted track IDs (caller must evict from identity registry)
        """
        self.frame_counter += 1
        h, w = frame.shape[:2]

        run_detection = (
            (self.frame_counter - 1) % self.detection_interval == 0
            or len(self.tracks) == 0
        )

        expired = False
        expired_ids: List[int] = []

        if run_detection:
            detections = self._run_detection(frame)
            expired, expired_ids = self._match_and_update(detections, h, w)
        else:
            # Causal linear extrapolation on skipped detector frames (CPU stride profile)
            for ts in self.tracks.values():
                ts.extrapolate_linear(w, h)

        self.last_expired = expired
        self.last_expired_ids = list(expired_ids)

        matched_v: Dict[int, Dict] = {}
        unmatched_h: Dict[int, Dict] = {}
        for tid, ts in self.tracks.items():
            packed = {
                "bbox": list(ts.bbox),
                "kps": ts.kps.copy() if ts.kps is not None else None,
                "confidence": ts.confidence,
                "face_obj": ts.face_obj,
                "age": ts.age,
                "missed": ts.time_since_update,
                "is_held": ts.time_since_update > 0,
            }
            if ts.time_since_update == 0:
                matched_v[tid] = packed
            else:
                unmatched_h[tid] = packed

        return matched_v, unmatched_h, expired, expired_ids

    def detect_and_track(self, frame: np.ndarray) -> Dict[int, Dict]:
        """Backward-compatible wrapper returning V union H."""
        matched_v, unmatched_h, _expired, _expired_ids = self.step_tracks(frame)
        merged = dict(matched_v)
        merged.update(unmatched_h)
        return merged

    def _run_detection(self, frame: np.ndarray) -> List[Dict]:
        """Run SCRFD-10GF detection and filter by confidence_threshold."""
        if self.app is None:
            return []

        faces = self.app.get(frame)
        detections = []
        for face in faces:
            if float(face.det_score) < self.confidence_threshold:
                continue
            kps = getattr(face, "kps", None)
            detections.append(
                {
                    "bbox": face.bbox.astype(np.int32).tolist(),
                    "kps": np.asarray(kps, dtype=np.float32).copy() if kps is not None else None,
                    "confidence": float(face.det_score),
                    "face_obj": face,
                }
            )
        return detections

    def _match_and_update(
        self, detections: List[Dict], frame_h: int, frame_w: int
    ) -> Tuple[bool, List[int]]:
        """
        Algorithm 2: Greedy association and track lifecycle.
          1-4: Build candidate pairs C with IoU >= 0.10 or d_norm < 0.85.
          5-6: Sort C descending and greedily assign 1-to-1.
          7:   Matched (i, j): update l_j with d_i; l_j.missed <- 0.
          8:   Unmatched OLD tracks: l_j.missed <- l_j.missed + 1; extrapolate box.
          9-11: Evict any track with missed > N_max and set expired <- True.
          12:  Unmatched detections: create new tracks with missed <- 0 (AFTER step 8-11).
        """
        old_track_ids = list(self.tracks.keys())
        n_det = len(detections)
        n_trk = len(old_track_ids)

        if n_det == 0 and n_trk == 0:
            return False, []

        matched_dets = set()
        matched_trks = set()

        if n_det > 0 and n_trk > 0:
            candidates = []
            for d_idx, det in enumerate(detections):
                d_box = det["bbox"]
                for t_idx, tid in enumerate(old_track_ids):
                    t_box = self.tracks[tid].bbox
                    iou = self._compute_iou(d_box, t_box)
                    if iou >= self.iou_threshold:
                        candidates.append((1.0 + iou, d_idx, t_idx))
                    else:
                        d_norm = self._compute_norm_centroid_dist(d_box, t_box)
                        if d_norm < self.centroid_threshold:
                            candidates.append((self.centroid_threshold - d_norm, d_idx, t_idx))

            # Step 5: Sort candidates descending by score
            candidates.sort(key=lambda x: x[0], reverse=True)

            # Steps 6-7: Greedy 1-to-1 assignment and matched updates
            for _score, d_idx, t_idx in candidates:
                if d_idx in matched_dets or t_idx in matched_trks:
                    continue
                tid = old_track_ids[t_idx]
                self.tracks[tid].update(detections[d_idx])
                matched_dets.add(d_idx)
                matched_trks.add(t_idx)

        # Step 8: Increment missed ONLY on unmatched OLD tracks and extrapolate position
        for t_idx in range(n_trk):
            if t_idx not in matched_trks:
                tid = old_track_ids[t_idx]
                ts = self.tracks[tid]
                ts.mark_missed()
                ts.extrapolate_linear(frame_w, frame_h)

        # Steps 9-11: Expire tracks with missed > N_max and record IDs for registry eviction
        expired = False
        expired_ids: List[int] = []
        for tid in old_track_ids:
            if self.tracks[tid].time_since_update > self.max_track_age:
                del self.tracks[tid]
                expired_ids.append(tid)
                expired = True

        # Step 12: Spawn new tracks for unmatched detections AFTER step 8-11
        for d_idx in range(n_det):
            if d_idx not in matched_dets:
                self._create_track(detections[d_idx])

        return expired, expired_ids

    def _create_track(self, detection: Dict):
        tid = self.next_track_id
        self.next_track_id += 1
        self.tracks[tid] = _TrackState(
            bbox=detection["bbox"],
            kps=detection.get("kps"),
            confidence=detection["confidence"],
            face_obj=detection.get("face_obj"),
        )

    def _prune_tracks(self) -> List[int]:
        """Compatibility helper; Algorithm 2 already prunes inside _match_and_update."""
        dead = [
            tid
            for tid, ts in self.tracks.items()
            if ts.time_since_update > self.max_track_age
        ]
        for tid in dead:
            del self.tracks[tid]
        return dead

    def reset(self):
        """Reset all tracks and frame counters between videos."""
        self.tracks.clear()
        self.next_track_id = 1
        self.frame_counter = 0
        self.last_expired = False
        self.last_expired_ids = []

    @staticmethod
    def _compute_iou(bbox1: list, bbox2: list) -> float:
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = max(0, bbox1[2] - bbox1[0]) * max(0, bbox1[3] - bbox1[1])
        area2 = max(0, bbox2[2] - bbox2[0]) * max(0, bbox2[3] - bbox2[1])
        union = area1 + area2 - inter
        return inter / union if union > 0 else 0.0

    @staticmethod
    def _compute_norm_centroid_dist(det_bbox: list, trk_bbox: list) -> float:
        dcx = 0.5 * (det_bbox[0] + det_bbox[2]) - 0.5 * (trk_bbox[0] + trk_bbox[2])
        dcy = 0.5 * (det_bbox[1] + det_bbox[3]) - 0.5 * (trk_bbox[1] + trk_bbox[3])
        diag = math.hypot(trk_bbox[2] - trk_bbox[0], trk_bbox[3] - trk_bbox[1]) + 1e-6
        return math.hypot(dcx, dcy) / diag


class _TrackState:
    """Per-track spatial state with linear centroid velocity estimation."""

    __slots__ = (
        "bbox",
        "kps",
        "confidence",
        "face_obj",
        "time_since_update",
        "age",
        "hits",
        "vx",
        "vy",
    )

    def __init__(self, bbox: list, kps: Optional[np.ndarray], confidence: float, face_obj=None):
        self.bbox = list(bbox)
        self.kps = kps.copy() if kps is not None else None
        self.confidence = float(confidence)
        self.face_obj = face_obj
        self.time_since_update = 0
        self.age = 1
        self.hits = 1
        self.vx = 0.0
        self.vy = 0.0

    def update(self, detection: Dict):
        old_cx = 0.5 * (self.bbox[0] + self.bbox[2])
        old_cy = 0.5 * (self.bbox[1] + self.bbox[3])
        new_bbox = list(detection["bbox"])
        new_cx = 0.5 * (new_bbox[0] + new_bbox[2])
        new_cy = 0.5 * (new_bbox[1] + new_bbox[3])

        dt = max(1, self.time_since_update + 1)
        self.vx = 0.5 * self.vx + 0.5 * ((new_cx - old_cx) / dt)
        self.vy = 0.5 * self.vy + 0.5 * ((new_cy - old_cy) / dt)

        self.bbox = new_bbox
        new_kps = detection.get("kps")
        self.kps = new_kps.copy() if new_kps is not None else self.kps
        self.confidence = float(detection["confidence"])
        self.face_obj = detection.get("face_obj")
        self.time_since_update = 0
        self.hits += 1
        self.age += 1

    def mark_missed(self):
        self.time_since_update += 1
        self.age += 1
        self.confidence *= 0.88

    def extrapolate_linear(self, frame_w: int, frame_h: int):
        """Extrapolate bbox and keypoints by linear centroid velocity."""
        dx = int(round(self.vx))
        dy = int(round(self.vy))
        x1 = max(0, min(frame_w - 2, self.bbox[0] + dx))
        y1 = max(0, min(frame_h - 2, self.bbox[1] + dy))
        w_box = self.bbox[2] - self.bbox[0]
        h_box = self.bbox[3] - self.bbox[1]
        x2 = min(frame_w, x1 + w_box)
        y2 = min(frame_h, y1 + h_box)
        self.bbox = [x1, y1, x2, y2]
        if self.kps is not None:
            self.kps = self.kps.copy()
            self.kps[:, 0] = np.clip(self.kps[:, 0] + dx, 0, frame_w - 1)
            self.kps[:, 1] = np.clip(self.kps[:, 1] + dy, 0, frame_h - 1)
        self.confidence *= 0.96
        self.age += 1

    def propagate_linear(self, frame_w: int, frame_h: int):
        """Alias kept for backward compatibility."""
        self.extrapolate_linear(frame_w, frame_h)

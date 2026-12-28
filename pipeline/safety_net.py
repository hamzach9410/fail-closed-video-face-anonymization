"""
Conservative Fallback and Verification Stage (Algorithm 4).

Implements the fail-closed verification policy:
  1. For every live, unmatched track in H: fill an expanded predicted box in O
     with an opaque neutral colour (no stale face-swap extrapolation).
  2. Run an independent second face detector from a different model family at a
     low threshold on pristine I_t (default: facenet-pytorch MTCNN P/R/O-Net,
     independent of InsightFace SCRFD-10GF; OpenCV Haar fallback if unavailable).
  3. For every box a detected by the second detector that is NOT sufficiently
     covered by a swapped (V) or filled (H) region: fill expanded a with an
     opaque neutral colour.
  4. If any track expired on this frame, or any swap raised an error or had
     invalid landmarks: suppress the entire frame (O <- opaque frame) and log.
"""

import logging
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class TrackingLostError(RuntimeError):
    """Retained for backward compatibility with legacy CLI error handlers."""
    pass


class SafetyNet:
    """
    Conservative fallback and second-detector verification layer (Algorithm 4).
    """

    def __init__(
        self,
        enable_second_detector: bool = True,
        enable_unmatched_masking: bool = True,
        enable_expiry_suppression: bool = True,
        mtcnn_thresholds: Tuple[float, float, float] = (0.50, 0.60, 0.60),
        mtcnn_min_face_size: int = 24,
        mtcnn_min_prob: float = 0.70,
        expand_ratio: float = 0.15,
        coverage_threshold: float = 0.55,
        fill_color: Tuple[int, int, int] = (64, 64, 64),
        device: Optional[str] = None,
        strict_fail_closed: bool = True,
        blur_ksize: tuple = (99, 99),
        enforce_privacy: bool = True,
    ):
        self.enable_second_detector = bool(enable_second_detector)
        self.enable_unmatched_masking = bool(enable_unmatched_masking)
        self.enable_expiry_suppression = bool(enable_expiry_suppression and strict_fail_closed)
        self.mtcnn_thresholds = tuple(float(t) for t in mtcnn_thresholds)
        self.mtcnn_min_face_size = int(mtcnn_min_face_size)
        self.mtcnn_min_prob = float(mtcnn_min_prob)
        self.expand_ratio = float(expand_ratio)
        self.coverage_threshold = float(coverage_threshold)
        self.fill_color = tuple(int(c) for c in fill_color)
        self.strict_fail_closed = bool(strict_fail_closed)
        self.blur_ksize = blur_ksize
        self.enforce_privacy = bool(enforce_privacy)

        self.second_detector = None
        self.second_detector_name = "disabled"
        self._haar_cascade = None
        self._device = device
        self.event_log: List[Dict] = []

        if self.enable_second_detector:
            self._init_second_detector()

    def _init_second_detector(self):
        """Initialize MTCNN (PyTorch 3-stage cascade, independent of SCRFD-10GF)."""
        try:
            import torch
            from facenet_pytorch import MTCNN

            dev = self._device or ("cuda:0" if torch.cuda.is_available() else "cpu")
            self.second_detector = MTCNN(
                keep_all=True,
                min_face_size=self.mtcnn_min_face_size,
                thresholds=list(self.mtcnn_thresholds),
                factor=0.709,
                post_process=False,
                device=dev,
            )
            self._device = dev
            self.second_detector_name = (
                f"MTCNN(facenet-pytorch, thr={self.mtcnn_thresholds}, "
                f"p>={self.mtcnn_min_prob}, dev={dev})"
            )
            logger.info(f"Algorithm 4 second detector initialized: {self.second_detector_name}")
            return
        except Exception as e:
            logger.warning(f"MTCNN unavailable ({e}); falling back to OpenCV Haar cascade.")
            self.second_detector = None

        try:
            haar_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            clf = cv2.CascadeClassifier(haar_path)
            if not clf.empty():
                self._haar_cascade = clf
                self.second_detector_name = "OpenCV-HaarCascade-fallback"
                logger.info(f"Algorithm 4 second detector initialized: {self.second_detector_name}")
            else:
                self.second_detector_name = "unavailable"
        except Exception as e:
            logger.warning(f"OpenCV Haar fallback failed: {e}")
            self.second_detector_name = "unavailable"

    def detect_second_family(self, original_frame: np.ndarray) -> List[List[int]]:
        """Run independent second face detector on pristine frame I_t."""
        if not self.enable_second_detector:
            return []
        h, w = original_frame.shape[:2]

        if self.second_detector is not None:
            try:
                rgb = cv2.cvtColor(original_frame, cv2.COLOR_BGR2RGB)
                boxes, probs = self.second_detector.detect(rgb)
                if boxes is None or probs is None:
                    return []
                out: List[List[int]] = []
                for box, prob in zip(boxes, probs):
                    if prob is None or float(prob) < self.mtcnn_min_prob:
                        continue
                    x1 = max(0, int(round(box[0])))
                    y1 = max(0, int(round(box[1])))
                    x2 = min(w, int(round(box[2])))
                    y2 = min(h, int(round(box[3])))
                    if (x2 - x1) >= 12 and (y2 - y1) >= 12:
                        out.append([x1, y1, x2, y2])
                return out
            except Exception as e:
                logger.debug(f"MTCNN inference skipped on frame: {e}")
                return []

        if self._haar_cascade is not None:
            gray = cv2.cvtColor(original_frame, cv2.COLOR_BGR2GRAY)
            rects = self._haar_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=3, minSize=(24, 24)
            )
            return [[int(x), int(y), int(x + rw), int(y + rh)] for (x, y, rw, rh) in rects]

        return []

    @staticmethod
    def _expand_box(bbox: list, frame_w: int, frame_h: int, ratio: float) -> List[int]:
        x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        px = max(6, int(round((x2 - x1) * ratio)))
        py = max(6, int(round((y2 - y1) * ratio)))
        return [
            max(0, x1 - px),
            max(0, y1 - py),
            min(frame_w, x2 + px),
            min(frame_h, y2 + py),
        ]

    @staticmethod
    def _covered_fraction(box_a: List[int], covered_boxes: List[List[int]]) -> float:
        """Exact fraction of pixels inside box_a covered by union of covered_boxes."""
        ax1, ay1, ax2, ay2 = box_a
        aw, ah = ax2 - ax1, ay2 - ay1
        if aw <= 0 or ah <= 0 or not covered_boxes:
            return 0.0

        # Fast path: check single-box containment first
        area_a = float(aw * ah)
        overlapping = []
        for cb in covered_boxes:
            ix1 = max(ax1, int(cb[0]))
            iy1 = max(ay1, int(cb[1]))
            ix2 = min(ax2, int(cb[2]))
            iy2 = min(ay2, int(cb[3]))
            if ix2 > ix1 and iy2 > iy1:
                if (ix2 - ix1) * (iy2 - iy1) >= 0.99 * area_a:
                    return 1.0
                overlapping.append((ix1 - ax1, iy1 - ay1, ix2 - ax1, iy2 - ay1))

        if not overlapping:
            return 0.0
        if len(overlapping) == 1:
            ox1, oy1, ox2, oy2 = overlapping[0]
            return float((ox2 - ox1) * (oy2 - oy1)) / area_a

        mask = np.zeros((ah, aw), dtype=np.uint8)
        for ox1, oy1, ox2, oy2 in overlapping:
            mask[oy1:oy2, ox1:ox2] = 1
        return float(np.count_nonzero(mask)) / area_a

    def apply_opaque_mask(
        self, frame: np.ndarray, bbox: list, expand_ratio: Optional[float] = None
    ) -> Tuple[np.ndarray, List[int]]:
        """Fill an expanded bounding box with an opaque neutral colour."""
        h, w = frame.shape[:2]
        ratio = self.expand_ratio if expand_ratio is None else float(expand_ratio)
        eb = self._expand_box(bbox, w, h, ratio)
        frame[eb[1]:eb[3], eb[0]:eb[2]] = self.fill_color
        return frame, eb

    def apply_opaque_frame(self, frame: np.ndarray) -> np.ndarray:
        """Replace entire frame with opaque neutral colour (strict fail-closed suppression)."""
        return np.full_like(frame, self.fill_color)

    def verify_and_fallback(
        self,
        original_frame: np.ndarray,
        composite_frame: np.ndarray,
        matched_boxes: List[List[int]],
        unmatched_boxes: List[List[int]],
        expired: bool = False,
        swap_error: bool = False,
        frame_idx: int = 0,
    ) -> Tuple[np.ndarray, Dict]:
        """
        Execute Algorithm 4 line-by-line on frame t.

        Returns:
            (output_frame, audit_info)
        """
        info = {
            "unmatched_masks": 0,
            "second_detector_hits": 0,
            "second_detector_masks": 0,
            "frame_suppressed": False,
            "suppression_reason": None,
        }

        out = composite_frame
        covered: List[List[int]] = [list(b) for b in matched_boxes]

        # Lines 1-2: Mask every live, unmatched track in H with an expanded opaque box
        if self.enable_unmatched_masking and unmatched_boxes:
            for box in unmatched_boxes:
                out, eb = self.apply_opaque_mask(out, box)
                covered.append(eb)
                info["unmatched_masks"] += 1

        # Lines 3-5: Run second detector from a different model family on pristine I_t
        if self.enable_second_detector:
            sec_boxes = self.detect_second_family(original_frame)
            info["second_detector_hits"] = len(sec_boxes)
            for a_box in sec_boxes:
                if self._covered_fraction(a_box, covered) < self.coverage_threshold:
                    out, eb = self.apply_opaque_mask(out, a_box)
                    covered.append(eb)
                    info["second_detector_masks"] += 1

        # Lines 6-7: Suppress entire frame on track expiry, swap error, or invalid landmarks
        if self.enable_expiry_suppression and (expired or swap_error):
            reasons = []
            if expired:
                reasons.append("track_expired")
            if swap_error:
                reasons.append("swap_or_landmark_error")
            reason_str = "+".join(reasons)
            out = self.apply_opaque_frame(out)
            info["frame_suppressed"] = True
            info["suppression_reason"] = reason_str
            self.event_log.append({"frame": int(frame_idx), "reason": reason_str})
            logger.debug(f"Frame {frame_idx} suppressed conservatively ({reason_str}).")

        return out, info

    # ------------------------------------------------------------------
    # Legacy helpers retained for backward compatibility with older scripts
    # ------------------------------------------------------------------
    def apply_emergency_blur(self, frame: np.ndarray, bbox: list, pad: int = 30) -> np.ndarray:
        if bbox is None:
            return frame
        h, w = frame.shape[:2]
        x1 = max(0, int(bbox[0]) - pad)
        y1 = max(0, int(bbox[1]) - pad)
        x2 = min(w, int(bbox[2]) + pad)
        y2 = min(h, int(bbox[3]) + pad)
        roi = frame[y1:y2, x1:x2]
        if roi.size > 0:
            frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, self.blur_ksize, 0)
        return frame

    def apply_fullframe_blur(self, frame: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(frame, self.blur_ksize, 0)

    def audit_frame(
        self,
        processed_frame: np.ndarray,
        original_frame: np.ndarray,
        covered_bboxes: List[list],
    ) -> Tuple[np.ndarray, Dict]:
        """Legacy wrapper delegating to verify_and_fallback."""
        return self.verify_and_fallback(
            original_frame=original_frame,
            composite_frame=processed_frame,
            matched_boxes=covered_bboxes,
            unmatched_boxes=[],
            expired=False,
            swap_error=False,
        )

    def reset(self):
        """Reset per-video suppression event log."""
        self.event_log.clear()

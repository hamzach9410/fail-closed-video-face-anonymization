"""
Dense Facial Landmark & Kinematic Extractor
Supports:
  1. MediaPipe legacy `mp.solutions.face_mesh` (468 points)
  2. MediaPipe Tasks API `mediapipe.tasks.vision.FaceLandmarker` (478 points, Python 3.13 / mediapipe >=0.10.20)
  3. InsightFace `2d106det` 106-point landmarks as built-in fallback
"""

import logging
import os
import urllib.request
from typing import Dict, List, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_TASK_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


class LandmarkExtractor:
    """
    Dense facial landmark extractor (MediaPipe 468/478-pt with InsightFace 106-pt fallback).
    """

    def __init__(self, max_faces: int = 10, refine_landmarks: bool = True):
        self.max_faces = max_faces
        self.refine_landmarks = refine_landmarks
        self.face_mesh = None
        self.landmarker = None
        self.backend = "insightface_106_fallback"
        self._initialize()

    def _initialize(self):
        # 1. Try MediaPipe legacy solutions API
        try:
            try:
                import mediapipe.python.solutions.face_mesh as mp_face_mesh
            except (ImportError, AttributeError):
                import mediapipe as mp
                mp_face_mesh = mp.solutions.face_mesh

            self.face_mesh = mp_face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=self.max_faces,
                refine_landmarks=self.refine_landmarks,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.backend = "mediapipe_468"
            logger.info(f"MediaPipe legacy 468-pt Face Mesh initialized (max_faces={self.max_faces})")
            return
        except Exception:
            self.face_mesh = None

        # 2. Try MediaPipe Tasks API (mediapipe >= 0.10.20 / 1.x on Python 3.13)
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            model_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))
            os.makedirs(model_dir, exist_ok=True)
            model_path = os.path.join(model_dir, "face_landmarker.task")
            if not os.path.exists(model_path) or os.path.getsize(model_path) < 100000:
                logger.info("Downloading MediaPipe face_landmarker.task model...")
                urllib.request.urlretrieve(_TASK_MODEL_URL, model_path)

            base_options = mp_python.BaseOptions(model_asset_path=model_path)
            options = mp_vision.FaceLandmarkerOptions(
                base_options=base_options,
                num_faces=self.max_faces,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.landmarker = mp_vision.FaceLandmarker.create_from_options(options)
            self._mp_image_cls = mp.Image
            self._mp_srgb = mp.ImageFormat.SRGB
            self.backend = "mediapipe_tasks_478"
            logger.info(f"MediaPipe Tasks FaceLandmarker (478-pt) initialized (max_faces={self.max_faces})")
            return
        except Exception as e:
            logger.warning(f"MediaPipe Tasks FaceLandmarker unavailable ({e}); using InsightFace 106-pt fallback.")
            self.landmarker = None
            self.backend = "insightface_106_fallback"

    def extract(self, frame: np.ndarray) -> Optional[List[np.ndarray]]:
        """Extract 468x3 or 478x3 landmarks for each face via MediaPipe."""
        h, w, _ = frame.shape

        if self.face_mesh is not None:
            try:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.face_mesh.process(rgb)
                if not results.multi_face_landmarks:
                    return None
                out = []
                for face_lm in results.multi_face_landmarks:
                    pts = [[lm.x * w, lm.y * h, lm.z * w] for lm in face_lm.landmark]
                    out.append(np.array(pts, dtype=np.float32))
                return out
            except Exception as e:
                logger.error(f"MediaPipe legacy extraction failed: {e}")
                return None

        if self.landmarker is not None:
            try:
                rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                mp_img = self._mp_image_cls(image_format=self._mp_srgb, data=rgb)
                res = self.landmarker.detect(mp_img)
                if not res.face_landmarks:
                    return None
                out = []
                for face_lm in res.face_landmarks:
                    pts = [[lm.x * w, lm.y * h, lm.z * w] for lm in face_lm]
                    out.append(np.array(pts, dtype=np.float32))
                return out
            except Exception as e:
                logger.error(f"MediaPipe Tasks extraction failed: {e}")
                return None

        return None

    def extract_for_bbox(self, frame: np.ndarray, bbox: list) -> Optional[np.ndarray]:
        """Return MediaPipe dense landmarks closest to bbox center, or None."""
        all_landmarks = self.extract(frame)
        if not all_landmarks:
            return None

        center = np.array([(bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0])
        best, best_dist = None, float("inf")
        for lm in all_landmarks:
            dist = float(np.linalg.norm(center - lm[1][:2]))
            if dist < best_dist:
                best_dist = dist
                best = lm
        return best

    @staticmethod
    def compute_ear_mediapipe(lm: np.ndarray) -> float:
        """
        6-point per-eye EAR averaged across left and right eyes on MediaPipe 468/478-pt mesh.
        Left eye:  [33, 160, 158, 133, 153, 144]
        Right eye: [362, 385, 387, 263, 373, 380]
        """
        def _eye_ear(idxs):
            p = lm[idxs, :2]
            v1 = np.linalg.norm(p[1] - p[5])
            v2 = np.linalg.norm(p[2] - p[4])
            h = np.linalg.norm(p[0] - p[3])
            return float((v1 + v2) / (2.0 * h)) if h > 1e-6 else 0.0

        left = _eye_ear([33, 160, 158, 133, 153, 144])
        right = _eye_ear([362, 385, 387, 263, 373, 380])
        return 0.5 * (left + right)

    @staticmethod
    def compute_ear_106(lm106: np.ndarray) -> float:
        """
        6-point per-eye EAR on InsightFace 2d106det landmarks (averaged across both eyes).
        """
        def _eye_ear(c1, u1, u2, c2, l2, l1):
            v1 = np.linalg.norm(lm106[u1, :2] - lm106[l1, :2])
            v2 = np.linalg.norm(lm106[u2, :2] - lm106[l2, :2])
            h = np.linalg.norm(lm106[c1, :2] - lm106[c2, :2])
            return float((v1 + v2) / (2.0 * h)) if h > 1e-6 else 0.0

        left = _eye_ear(35, 41, 42, 39, 37, 36)
        right = _eye_ear(89, 95, 96, 93, 91, 90)
        return 0.5 * (left + right)

    def compute_motion_features(
        self,
        landmarks_current: np.ndarray,
        landmarks_previous: Optional[np.ndarray],
    ) -> Dict[str, float]:
        ear = (
            self.compute_ear_mediapipe(landmarks_current)
            if landmarks_current.shape[0] >= 468
            else self.compute_ear_106(landmarks_current)
        )
        if landmarks_previous is None or landmarks_previous.shape != landmarks_current.shape:
            return {"velocity": 0.0, "amplitude": 0.0, "eye_aspect_ratio": ear, "mouth_aspect_ratio": 0.0}

        disp = landmarks_current[:, :2] - landmarks_previous[:, :2]
        norms = np.linalg.norm(disp, axis=1)
        velocity = float(np.mean(norms))
        amplitude = float(np.max(norms))

        mar = 0.0
        if landmarks_current.shape[0] >= 468:
            m = landmarks_current[[61, 291, 13, 14], :2]
            mh = float(np.linalg.norm(m[0] - m[1]))
            mar = float(np.linalg.norm(m[2] - m[3]) / mh) if mh > 1e-6 else 0.0

        return {
            "velocity": velocity,
            "amplitude": amplitude,
            "eye_aspect_ratio": ear,
            "mouth_aspect_ratio": mar,
        }

    def close(self):
        if self.face_mesh is not None:
            self.face_mesh.close()
            self.face_mesh = None
        if self.landmarker is not None:
            self.landmarker.close()
            self.landmarker = None

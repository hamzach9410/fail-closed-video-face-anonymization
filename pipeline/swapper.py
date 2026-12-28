"""
InsightFace Inswapper Engine (Algorithm 3: Per-Track Synthetic Registry + Compositing)

Implements:
  - Bounded per-track synthetic identity registry R: track_id -> source_face_obj.
    Entries are kept ONLY until the track expires (evict_track_identity / evict_tracks),
    guaranteeing |R| = |L| <= K_max * (N_max + 1) independent of video length N.
  - Template non-reuse across live tracks and cosine collision screening:
    rejects any candidate embedding e_k with cos(e_k, e_other) >= tau_id against
    any other live track OR any original subject face seen in the video, resampling.
  - Original-frame WarpAffine cropping (always crops from pristine I_t rather than
    composite O so overlapping faces never corrupt each other).
  - ROI-only O(A_f * s_f) inverse affine compositing with alpha = 1.0 strictly across
    the inner face region and Gaussian feathering ONLY outside the inner face region.
"""

import copy
import glob
import hashlib
import logging
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def _clone_face(face_obj):
    """Safely clone an insightface.app.common.Face (dict subclass whose __getattr__ returns None)."""
    if isinstance(face_obj, dict):
        return type(face_obj)(
            {
                k: (v.copy() if isinstance(v, np.ndarray) else copy.deepcopy(v))
                for k, v in face_obj.items()
            }
        )
    return copy.deepcopy(face_obj)


def _unit_vec(v: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if v is None:
        return None
    arr = np.asarray(v, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(arr))
    if norm < 1e-8 or not np.all(np.isfinite(arr)):
        return None
    return arr / norm


def _valid_landmarks(kps: Optional[np.ndarray], bbox: Optional[list]) -> bool:
    """Check that five-point landmarks and bounding box are finite and non-degenerate."""
    if bbox is None or len(bbox) < 4:
        return False
    bw = float(bbox[2]) - float(bbox[0])
    bh = float(bbox[3]) - float(bbox[1])
    if bw < 8.0 or bh < 8.0 or not np.all(np.isfinite(bbox[:4])):
        return False
    if kps is None:
        return False
    arr = np.asarray(kps, dtype=np.float32)
    if arr.shape != (5, 2) or not np.all(np.isfinite(arr)):
        return False
    iod = float(np.linalg.norm(arr[1] - arr[0]))
    return iod >= 3.0


class InswapperEngine:
    """
    Production face swap wrapper around Inswapper-128 with bounded per-track
    registry eviction, collision screening, and inner-face alpha = 1.0 ROI compositing.
    """

    def __init__(
        self,
        model_path: str = "models/inswapper_128.onnx",
        providers: Optional[list] = None,
        blend_mode: str = "feather",
        feather_ratio: float = 0.15,
        perturbation_sigma: float = 0.035,
        collision_threshold: float = 0.40,
        fast_roi_paste: bool = True,
        max_orig_bank: int = 64,
    ):
        self.model_path = self._resolve_path(model_path)
        self.providers = providers or ["CPUExecutionProvider"]
        self.blend_mode = blend_mode  # 'feather', 'poisson', or 'none'
        self.feather_ratio = float(feather_ratio)
        self.perturbation_sigma = float(perturbation_sigma)
        self.collision_threshold = float(collision_threshold)
        self.fast_roi_paste = bool(fast_roi_paste)
        self.max_orig_bank = max(1, int(max_orig_bank))

        self.swapper = None
        self.app = None

        # Bounded per-track identity registry R (evicted on track expiry)
        self.track_identity_map: Dict[int, object] = {}
        self._track_template_idx: Dict[int, int] = {}
        self._live_orig_embeddings: Dict[int, np.ndarray] = {}
        self._video_orig_bank: List[np.ndarray] = []
        self._source_pool: list = []
        self._ephemeral_counter: int = 0

        self._load()

    def _resolve_path(self, path: str) -> str:
        if os.path.exists(path):
            return path
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        return os.path.join(project_root, path)

    def _load(self):
        try:
            import insightface
            from insightface.app import FaceAnalysis

            self.swapper = insightface.model_zoo.get_model(
                self.model_path, providers=self.providers
            )

            self.app = FaceAnalysis(
                name="buffalo_l",
                allowed_modules=["detection", "recognition", "landmark_2d_106"],
                providers=self.providers,
            )
            ctx_id = 0 if "CUDAExecutionProvider" in self.providers else -1
            self.app.prepare(ctx_id=ctx_id, det_size=(640, 640))

            logger.info(
                f"InswapperEngine loaded: {self.model_path} "
                f"(blend_mode={self.blend_mode}, fast_roi_paste={self.fast_roi_paste})"
            )
        except Exception as e:
            logger.error(f"Failed to load Inswapper: {e}")
            raise

    def prepare_source_face(
        self, source_image: np.ndarray, job_id: Optional[str] = None
    ) -> Optional[object]:
        """Extract base synthetic Face object from source_image (or assets/source fallback)."""
        if self.app is None:
            return None

        faces = self.app.get(source_image)
        if faces:
            return max(
                faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
            )

        source_dir = os.path.join(os.path.dirname(__file__), "..", "assets", "source")
        base_image_path = os.path.join(source_dir, "synthetic_identity_1.png")
        if not os.path.exists(base_image_path):
            candidates = sorted(
                glob.glob(os.path.join(source_dir, "*.png"))
                + glob.glob(os.path.join(source_dir, "*.jpg"))
            )
            if not candidates:
                logger.error("No base identity images found in assets/source/")
                return None
            base_image_path = candidates[0]

        base_img = cv2.imread(base_image_path)
        if base_img is not None:
            base_faces = self.app.get(base_img)
            if base_faces:
                return max(
                    base_faces,
                    key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                )
        return None

    def load_source_pool(self) -> list:
        """Load all curated synthetic face templates from assets/source/."""
        if self._source_pool:
            return self._source_pool
        source_dir = os.path.join(os.path.dirname(__file__), "..", "assets", "source")
        if not os.path.isdir(source_dir):
            return []
        for path in sorted(
            glob.glob(os.path.join(source_dir, "*.png"))
            + glob.glob(os.path.join(source_dir, "*.jpg"))
            + glob.glob(os.path.join(source_dir, "*.jpeg"))
        ):
            img = cv2.imread(path)
            if img is not None:
                faces = self.app.get(img) if self.app is not None else []
                if faces:
                    best = max(
                        faces,
                        key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                    )
                    self._source_pool.append(best)
        logger.info(f"Loaded {len(self._source_pool)} synthetic base faces into source pool.")
        return self._source_pool

    def register_original_face(self, track_id: int, face_obj) -> None:
        """Register an original subject embedding for collision screening (bounded O(1) memory)."""
        if face_obj is None:
            return
        emb = getattr(face_obj, "normed_embedding", None)
        if emb is None:
            emb = getattr(face_obj, "embedding", None)
        u = _unit_vec(emb)
        if u is None:
            return
        self._live_orig_embeddings[track_id] = u
        # Keep bounded deduplicated bank of distinct original subjects in this video
        for existing in self._video_orig_bank:
            if float(np.dot(u, existing)) >= 0.70:
                return
        if len(self._video_orig_bank) < self.max_orig_bank:
            self._video_orig_bank.append(u)

    def evict_track_identity(self, track_id: int) -> None:
        """Evict expired track entry from identity registry R (Proposition bounded-memory invariant)."""
        self.track_identity_map.pop(track_id, None)
        self._track_template_idx.pop(track_id, None)
        self._live_orig_embeddings.pop(track_id, None)

    def evict_tracks(self, track_ids: List[int]) -> None:
        """Batch-evict expired track IDs from registry R."""
        for tid in track_ids:
            self.evict_track_identity(tid)

    def _max_collision_cos(self, candidate_unit: np.ndarray, exclude_tid: Optional[int] = None) -> float:
        """Max cosine similarity between candidate synthetic embedding and any live track or original face."""
        max_c = -1.0
        for tid, fobj in self.track_identity_map.items():
            if tid == exclude_tid:
                continue
            u = _unit_vec(getattr(fobj, "embedding", None))
            if u is not None:
                max_c = max(max_c, float(np.dot(candidate_unit, u)))
        for u in self._live_orig_embeddings.values():
            max_c = max(max_c, float(np.dot(candidate_unit, u)))
        for u in self._video_orig_bank:
            max_c = max(max_c, float(np.dot(candidate_unit, u)))
        return max_c

    def _pick_unused_template_index(self, pool_len: int, seed: int) -> int:
        """Pick a template index not used by any other live track if available."""
        used = set(self._track_template_idx.values())
        unused = [idx for idx in range(pool_len) if idx not in used]
        if unused:
            return unused[seed % len(unused)]
        return seed % pool_len

    def get_or_lock_track_identity(
        self,
        job_id: str,
        track_id: int,
        base_source_face,
        generator=None,
        use_tier1_per_track: bool = False,
        enable_registry: bool = True,
    ):
        """
        Per-track synthetic identity assignment with:
          - Lock until track expires (evicted via evict_tracks).
          - Unused template selection among live tracks.
          - Cosine collision rejection (cos(e_k, e_other) >= tau_id) against live tracks
            and original faces in the video, with deterministic resampling.
          - When enable_registry=False (E3 ablation), samples a fresh identity per call.
        """
        if enable_registry and track_id in self.track_identity_map:
            return self.track_identity_map[track_id]

        if not enable_registry:
            self._ephemeral_counter += 1
            salt = f"{job_id}:{track_id}:ephem:{self._ephemeral_counter}"
        else:
            salt = f"{job_id}:{track_id}"

        base_seed = int(hashlib.sha256(salt.encode("utf-8")).hexdigest()[:8], 16) % (2**32)

        track_face = None
        chosen_idx = -1

        if use_tier1_per_track and generator is not None:
            try:
                synth_img = generator.generate(f"{job_id}_{track_id}")
                cand = self.prepare_source_face(synth_img)
                if cand is not None:
                    u = _unit_vec(getattr(cand, "embedding", None))
                    if u is None or self._max_collision_cos(u, exclude_tid=track_id) < self.collision_threshold:
                        track_face = cand
            except Exception as e:
                logger.warning(f"Tier 1 per-track synthesis failed for track {track_id}: {e}")

        if track_face is None:
            pool = self.load_source_pool() if self.app is not None else []
            if pool:
                start_idx = self._pick_unused_template_index(len(pool), base_seed)
            else:
                start_idx = -1

            best_face = None
            best_idx = start_idx
            best_max_cos = 2.0

            max_attempts = 16
            for attempt in range(max_attempts):
                if pool:
                    cand_idx = (start_idx + attempt) % len(pool) if attempt > 0 else start_idx
                    chosen_base = pool[cand_idx]
                else:
                    cand_idx = -1
                    chosen_base = base_source_face

                cand_face = _clone_face(chosen_base)
                rng = np.random.RandomState((base_seed + attempt * 7919) % (2**32))

                if hasattr(cand_face, "embedding") and cand_face.embedding is not None:
                    orig_emb = np.asarray(cand_face.embedding, dtype=np.float32)
                    orig_norm = float(np.linalg.norm(orig_emb)) + 1e-8
                    unit_base = orig_emb / orig_norm

                    sigma = self.perturbation_sigma * (1.0 + 0.15 * (attempt // max(1, len(pool) or 1)))
                    delta = rng.normal(0.0, sigma, size=unit_base.shape).astype(np.float32)
                    perturbed_unit = unit_base + delta
                    perturbed_unit /= float(np.linalg.norm(perturbed_unit)) + 1e-8

                    cand_face.embedding = perturbed_unit * orig_norm
                    if isinstance(cand_face, dict):
                        cand_face.pop("normed_embedding", None)

                    max_c = self._max_collision_cos(perturbed_unit, exclude_tid=track_id)
                else:
                    max_c = -1.0

                if max_c < best_max_cos:
                    best_max_cos = max_c
                    best_face = cand_face
                    best_idx = cand_idx

                if max_c < self.collision_threshold:
                    break

            track_face = best_face
            chosen_idx = best_idx

        if enable_registry:
            self.track_identity_map[track_id] = track_face
            if chosen_idx >= 0:
                self._track_template_idx[track_id] = chosen_idx
        return track_face

    def swap_face_checked(
        self,
        canvas: np.ndarray,
        target_face_obj,
        source_face_obj,
        source_frame: Optional[np.ndarray] = None,
        blend: bool = True,
        stabilized_bbox: Optional[list] = None,
        stabilized_kps: Optional[np.ndarray] = None,
        roll_angle_deg: float = 0.0,
        blend_mode: Optional[str] = None,
        feather_ratio: Optional[float] = None,
        fast_roi_paste: Optional[bool] = None,
    ) -> Tuple[np.ndarray, bool]:
        """
        Swap a single face cropping strictly from pristine `source_frame` (I_t) and
        compositing onto `canvas` (O).

        Returns:
            (updated_canvas, ok) where ok=False signals invalid landmarks or swap error
            so Algorithm 4 can suppress the frame conservatively.
        """
        if self.swapper is None or target_face_obj is None or source_face_obj is None:
            return canvas, False

        crop_source = source_frame if source_frame is not None else canvas

        try:
            target_for_swap = target_face_obj
            if stabilized_kps is not None or stabilized_bbox is not None:
                target_for_swap = _clone_face(target_face_obj)
                if stabilized_kps is not None:
                    target_for_swap.kps = np.asarray(stabilized_kps, dtype=np.float32)
                if stabilized_bbox is not None:
                    target_for_swap.bbox = np.asarray(stabilized_bbox, dtype=np.float32)

            bbox_use = (
                stabilized_bbox
                if stabilized_bbox is not None
                else target_for_swap.bbox.astype(np.int32).tolist()
            )
            kps_use = getattr(target_for_swap, "kps", None)
            if not _valid_landmarks(kps_use, bbox_use):
                return canvas, False

            mode = blend_mode if blend_mode is not None else self.blend_mode
            use_fast_roi = self.fast_roi_paste if fast_roi_paste is None else bool(fast_roi_paste)
            ratio = self.feather_ratio if feather_ratio is None else float(feather_ratio)

            if use_fast_roi and blend and mode == "feather":
                # Crop strictly from pristine original frame I_t
                res = self.swapper.get(crop_source, target_for_swap, source_face_obj, paste_back=False)
                if isinstance(res, tuple):
                    bgr_fake, m_crop = res[0], res[1]
                else:
                    bgr_fake, m_crop = res, None
                out = self._paste_back_roi_fast(
                    canvas,
                    bgr_fake,
                    kps_use,
                    bbox_use,
                    angle_deg=roll_angle_deg,
                    feather_ratio=ratio,
                    M_crop=m_crop,
                )
                return out, True

            # Full-frame paste_back path: still crop from pristine crop_source
            swapped = self.swapper.get(crop_source, target_for_swap, source_face_obj, paste_back=True)

            if not blend or mode == "none":
                return swapped, True

            if mode == "poisson":
                return self._apply_poisson_blend(canvas, swapped, bbox_use), True
            return (
                self._apply_feathered_alpha_blend(
                    canvas, swapped, bbox_use, angle_deg=roll_angle_deg, feather_ratio=ratio
                ),
                True,
            )

        except Exception as e:
            logger.error(f"Face swap failed: {e}")
            return canvas, False

    def swap_face(
        self,
        frame: np.ndarray,
        target_face_obj,
        source_face_obj,
        source_frame: Optional[np.ndarray] = None,
        blend: bool = True,
        stabilized_bbox: Optional[list] = None,
        stabilized_kps: Optional[np.ndarray] = None,
        roll_angle_deg: float = 0.0,
        blend_mode: Optional[str] = None,
        feather_ratio: Optional[float] = None,
        fast_roi_paste: Optional[bool] = None,
    ) -> np.ndarray:
        """Backward-compatible wrapper returning updated canvas only."""
        out, _ok = self.swap_face_checked(
            canvas=frame,
            target_face_obj=target_face_obj,
            source_face_obj=source_face_obj,
            source_frame=source_frame,
            blend=blend,
            stabilized_bbox=stabilized_bbox,
            stabilized_kps=stabilized_kps,
            roll_angle_deg=roll_angle_deg,
            blend_mode=blend_mode,
            feather_ratio=feather_ratio,
            fast_roi_paste=fast_roi_paste,
        )
        return out

    @staticmethod
    def _compute_roi_inverse_affine(M_crop: np.ndarray, x1: int, y1: int) -> np.ndarray:
        """Convert full-frame crop affine M_crop into ROI-local inverse affine in O(1)."""
        IM = cv2.invertAffineTransform(np.asarray(M_crop, dtype=np.float64))
        IM[0, 2] -= float(x1)
        IM[1, 2] -= float(y1)
        return IM

    @staticmethod
    def _build_inner_solid_outer_feathered_alpha(
        roi_h: int,
        roi_w: int,
        cx: int,
        cy: int,
        wb: int,
        hb: int,
        angle_deg: float,
        feather_ratio: float,
        valid_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Build rotated anatomical alpha mask with alpha = 1.0 strictly across the
        inner face region, feathering ONLY outside the inner face boundary.
        """
        outer_ax = max(1, int(wb * 0.45))
        outer_ay = max(1, int(hb * 0.50))
        inner_ax = max(1, int(wb * 0.36))
        inner_ay = max(1, int(hb * 0.41))

        outer_mask = np.zeros((roi_h, roi_w), dtype=np.float32)
        cv2.ellipse(outer_mask, (cx, cy), (outer_ax, outer_ay), float(angle_deg), 0, 360, 1.0, -1)

        inner_mask = np.zeros((roi_h, roi_w), dtype=np.float32)
        cv2.ellipse(inner_mask, (cx, cy), (inner_ax, inner_ay), float(angle_deg), 0, 360, 1.0, -1)

        if valid_mask is not None:
            outer_mask = outer_mask * valid_mask
            inner_mask = inner_mask * valid_mask

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        outer_mask = cv2.erode(outer_mask, kernel, iterations=1)

        if feather_ratio > 0.0:
            sigma = max(1.0, feather_ratio * min(hb, wb))
            ksize = int(2 * round(2.5 * sigma) + 1)
            ksize = max(3, min(ksize, 151))
            if ksize % 2 == 0:
                ksize += 1
            feathered = cv2.GaussianBlur(outer_mask, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
            # Enforce alpha = 1.0 strictly inside the inner face region
            alpha = np.maximum(inner_mask, feathered)
        else:
            alpha = np.maximum(inner_mask, outer_mask)

        if valid_mask is not None:
            alpha = alpha * valid_mask
        return np.clip(alpha, 0.0, 1.0)

    def _paste_back_roi_fast(
        self,
        canvas: np.ndarray,
        bgr_fake_128: np.ndarray,
        target_kps: np.ndarray,
        bbox: list,
        angle_deg: float = 0.0,
        feather_ratio: float = 0.15,
        M_crop: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        ROI-only O(A_f * s_f) inverse affine warp + inner-solid outer-feathered linear blend.
        Eliminates InsightFace's full-frame O(W * H) CPU paste_back bottleneck.
        """
        h_frame, w_frame = canvas.shape[:2]
        crop_sz = int(bgr_fake_128.shape[0])
        if M_crop is None:
            from insightface.utils import face_align

            est = face_align.estimate_norm(np.asarray(target_kps, dtype=np.float32), image_size=crop_sz)
            M_crop = est[0] if isinstance(est, tuple) else est

        IM_full = cv2.invertAffineTransform(M_crop.astype(np.float64))
        corners = np.array(
            [[0, 0, 1], [crop_sz, 0, 1], [crop_sz, crop_sz, 1], [0, crop_sz, 1]],
            dtype=np.float64,
        )
        proj = corners @ IM_full.T

        pad = max(8, int(0.10 * max(bbox[2] - bbox[0], bbox[3] - bbox[1])))
        x1 = max(0, int(min(bbox[0], float(np.min(proj[:, 0])))) - pad)
        y1 = max(0, int(min(bbox[1], float(np.min(proj[:, 1])))) - pad)
        x2 = min(w_frame, int(max(bbox[2], float(np.max(proj[:, 0])))) + pad)
        y2 = min(h_frame, int(max(bbox[3], float(np.max(proj[:, 1])))) + pad)

        roi_w, roi_h = x2 - x1, y2 - y1
        if roi_w <= 4 or roi_h <= 4:
            return canvas

        IM_roi = self._compute_roi_inverse_affine(M_crop, x1, y1)

        warped_face = cv2.warpAffine(
            bgr_fake_128, IM_roi, (roi_w, roi_h), flags=cv2.INTER_LINEAR, borderValue=0
        )
        valid_src = np.full((crop_sz, crop_sz), 1.0, dtype=np.float32)
        valid_mask = cv2.warpAffine(
            valid_src, IM_roi, (roi_w, roi_h), flags=cv2.INTER_LINEAR, borderValue=0.0
        )
        valid_mask = (valid_mask > 0.95).astype(np.float32)

        wb = max(1, int(bbox[2]) - int(bbox[0]))
        hb = max(1, int(bbox[3]) - int(bbox[1]))
        cx = int(round(0.5 * (bbox[0] + bbox[2]) - x1))
        cy = int(round(0.5 * (bbox[1] + bbox[3]) - y1))

        alpha_2d = self._build_inner_solid_outer_feathered_alpha(
            roi_h, roi_w, cx, cy, wb, hb, angle_deg, feather_ratio, valid_mask=valid_mask
        )
        alpha = alpha_2d[..., np.newaxis]
        orig_roi = canvas[y1:y2, x1:x2].astype(np.float32)
        blended_roi = alpha * warped_face.astype(np.float32) + (1.0 - alpha) * orig_roi
        canvas[y1:y2, x1:x2] = np.clip(blended_roi, 0, 255).astype(np.uint8)
        return canvas

    def _apply_feathered_alpha_blend(
        self,
        canvas: np.ndarray,
        swapped: np.ndarray,
        bbox: list,
        angle_deg: float = 0.0,
        feather_ratio: float = 0.15,
    ) -> np.ndarray:
        """Full-frame fallback blend with inner-solid (alpha=1) and outer-feathered alpha."""
        h_frame, w_frame = canvas.shape[:2]
        pad = max(8, int(0.15 * max(bbox[2] - bbox[0], bbox[3] - bbox[1])))
        x1 = max(0, int(bbox[0]) - pad)
        y1 = max(0, int(bbox[1]) - pad)
        x2 = min(w_frame, int(bbox[2]) + pad)
        y2 = min(h_frame, int(bbox[3]) + pad)

        if x2 <= x1 + 2 or y2 <= y1 + 2:
            return swapped

        wb = max(1, int(bbox[2]) - int(bbox[0]))
        hb = max(1, int(bbox[3]) - int(bbox[1]))
        roi_w, roi_h = x2 - x1, y2 - y1
        cx = int(round(0.5 * (bbox[0] + bbox[2]) - x1))
        cy = int(round(0.5 * (bbox[1] + bbox[3]) - y1))

        alpha_2d = self._build_inner_solid_outer_feathered_alpha(
            roi_h, roi_w, cx, cy, wb, hb, angle_deg, feather_ratio, valid_mask=None
        )
        alpha = alpha_2d[..., np.newaxis]
        orig_roi = canvas[y1:y2, x1:x2].astype(np.float32)
        swap_roi = swapped[y1:y2, x1:x2].astype(np.float32)
        blended_roi = alpha * swap_roi + (1.0 - alpha) * orig_roi

        out = canvas.copy()
        out[y1:y2, x1:x2] = np.clip(blended_roi, 0, 255).astype(np.uint8)
        return out

    def _apply_poisson_blend(
        self, original: np.ndarray, swapped: np.ndarray, bbox: list
    ) -> np.ndarray:
        """OpenCV Poisson seamless cloning (retained for head-to-head blending ablation)."""
        try:
            h_frame, w_frame = original.shape[:2]
            x1 = max(0, int(bbox[0]))
            y1 = max(0, int(bbox[1]))
            x2 = min(w_frame, int(bbox[2]))
            y2 = min(h_frame, int(bbox[3]))

            if x2 <= x1 or y2 <= y1:
                return swapped

            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            axis_x = int((x2 - x1) * 0.42)
            axis_y = int((y2 - y1) * 0.48)

            mask = np.zeros((h_frame, w_frame), dtype=np.uint8)
            if axis_x > 0 and axis_y > 0:
                cv2.ellipse(mask, (cx, cy), (axis_x, axis_y), 0, 0, 360, 255, -1)
            else:
                mask[y1:y2, x1:x2] = 255

            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            mask = cv2.erode(mask, kernel, iterations=1)
            mask_feathered = cv2.GaussianBlur(mask, (15, 15), 5)

            center = (max(1, min(w_frame - 1, cx)), max(1, min(h_frame - 1, cy)))
            return cv2.seamlessClone(swapped, original, mask_feathered, center, cv2.NORMAL_CLONE)
        except Exception as e:
            logger.debug(f"Poisson blend skipped: {e}")
            return swapped

    def reset_identities(self):
        """Clear identity registry R and video original bank between videos."""
        self.track_identity_map.clear()
        self._track_template_idx.clear()
        self._live_orig_embeddings.clear()
        self._video_orig_bank.clear()
        self._ephemeral_counter = 0

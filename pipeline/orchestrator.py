"""
Pipeline Orchestrator — Main Streaming Controller (Algorithm 1).

Coordinates:
  1. SCRFD-10GF face detection & Algorithm 2 greedy track lifecycle (V, H, expired)
  2. Bounded per-track synthetic identity registry R with eviction on track expiry
     and cosine collision screening against live tracks and original video subjects
  3. Per-track 14-channel One-Euro landmark/bbox filter + Head-Roll EMA
  4. Inswapper-128 ONNX replacement cropping from pristine I_t + ROI-only compositing
     with alpha = 1.0 strictly across the inner face region
  5. Algorithm 4 conservative fallback and independent second-detector verification
     (opaque masking of unmatched tracks in H, opaque masking of uncovered second-
     detector hits, full-frame opaque suppression on expiry or swap/landmark error)
  6. Bounded blocking ring-buffer video writer (B = 16 frames)
"""

import glob
import logging
import math
import os
import time
from typing import Dict, Optional

import cv2
import numpy as np
from tqdm import tqdm

from .detector import FaceDetector
from .generator import IdentityGenerator
from .io_handler import AsyncVideoWriter, extract_audio, mux_audio
from .landmark import LandmarkExtractor
from .safety_net import SafetyNet, TrackingLostError
from .stabilizer import TrackStabilizer
from .swapper import InswapperEngine

logger = logging.getLogger(__name__)

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class Orchestrator:
    """
    Production local-first video facial anonymization controller.
    """

    def __init__(
        self,
        providers: Optional[list] = None,
        blend_mode: str = "feather",
        feather_ratio: float = 0.15,
        ring_capacity: int = 16,
        strict_fail_closed: bool = True,
        enable_stabilizer: bool = True,
        enable_identity_registry: bool = True,
        enable_second_detector: bool = True,
        enable_unmatched_masking: bool = True,
        enable_expiry_suppression: bool = True,
        det_interval: Optional[int] = None,
        max_track_age: int = 10,
        fast_roi_paste: bool = True,
        remux_audio: bool = False,
    ):
        self.providers = providers or ["CPUExecutionProvider"]
        self.ring_capacity = int(ring_capacity)
        self.enable_stabilizer = bool(enable_stabilizer)
        self.enable_identity_registry = bool(enable_identity_registry)
        self.remux_audio = bool(remux_audio)

        if det_interval is None:
            det_interval = 1 if "CUDAExecutionProvider" in self.providers else 5

        self.detector = FaceDetector(
            detection_interval=det_interval,
            confidence_threshold=0.50,
            iou_threshold=0.10,
            centroid_threshold=0.85,
            max_track_age=max_track_age,
            providers=self.providers,
        )
        self.swapper = InswapperEngine(
            providers=self.providers,
            blend_mode=blend_mode,
            feather_ratio=feather_ratio,
            fast_roi_paste=fast_roi_paste,
        )
        self.stabilizer = TrackStabilizer(
            freq=30.0, min_cutoff=0.05, beta=0.08, d_cutoff=1.0, roll_gamma=0.25
        )
        self.landmark = LandmarkExtractor()
        self.generator = IdentityGenerator()
        self.safety = SafetyNet(
            enable_second_detector=enable_second_detector,
            enable_unmatched_masking=enable_unmatched_masking,
            enable_expiry_suppression=enable_expiry_suppression,
            strict_fail_closed=strict_fail_closed,
        )
        logger.info(
            f"Orchestrator ready (providers={self.providers}, s_det={det_interval}, "
            f"N_max={max_track_age}, blend={blend_mode}, B={ring_capacity}, "
            f"sec_det={self.safety.second_detector_name}, "
            f"unmatched_mask={enable_unmatched_masking}, registry={enable_identity_registry}, "
            f"stabilizer={enable_stabilizer})."
        )

    @staticmethod
    def _raw_roll_deg(kps: Optional[np.ndarray]) -> float:
        if kps is None or np.asarray(kps).shape != (5, 2):
            return 0.0
        dy = float(kps[1, 1] - kps[0, 1])
        dx = float(kps[1, 0] - kps[0, 0])
        return math.degrees(math.atan2(dy, dx))

    def process_job(
        self,
        job_id: str,
        input_path: str,
        workspace_dir: str,
        db=None,
        max_frames: Optional[int] = None,
        debug: bool = False,
        no_privacy_check: bool = False,
        source_path: Optional[str] = None,
        sanitize_input: bool = True,
        remux_audio: Optional[bool] = None,
        **kwargs,
    ) -> Dict:
        start_time = time.time()
        output_dir = os.path.join(workspace_dir, "output")
        os.makedirs(output_dir, exist_ok=True)

        temp_video = os.path.join(output_dir, "temp_silent.mp4")
        final_video = os.path.join(output_dir, "anonymized.mp4")
        audio_path = os.path.join(workspace_dir, "audio.aac")
        synth_path = os.path.join(workspace_dir, "synthetic_face.jpg")

        if db:
            db.set_status(job_id, "PROCESSING")

        writer = None
        cap = None
        do_remux = self.remux_audio if remux_audio is None else bool(remux_audio)

        try:
            # 1. Prepare base synthetic identity template (per-track R locks unique IDs)
            base_source_face = None
            if source_path and os.path.exists(source_path):
                user_src_img = cv2.imread(source_path)
                if user_src_img is not None:
                    base_source_face = self.swapper.prepare_source_face(user_src_img, job_id)

            if base_source_face is None:
                synth_image = self.generator.generate(job_id)
                cv2.imwrite(synth_path, synth_image)
                base_source_face = self.swapper.prepare_source_face(synth_image, job_id)
                if base_source_face is None:
                    base_source_face = self._load_fallback_source()
                    if base_source_face is None:
                        raise FileNotFoundError("No usable synthetic source face found.")

            # 2. Optional audio extraction (ONLY when voice privacy is out of threat model)
            has_audio = extract_audio(input_path, audio_path) if do_remux else False

            # 3. Open video stream
            cap = cv2.VideoCapture(input_path)
            if not cap.isOpened():
                raise FileNotFoundError(f"Cannot open video: {input_path}")

            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if max_frames is not None:
                total_frames = min(total_frames, max_frames)

            self.stabilizer.freq = fps
            self.stabilizer.reset()
            self.detector.reset()
            self.swapper.reset_identities()
            self.safety.reset()

            writer = AsyncVideoWriter(
                temp_video, fps, (width, height), ring_capacity=self.ring_capacity
            )

            # 4. Main streaming loop (Algorithms 1, 2, 3, 4)
            frame_count = 0
            swap_count = 0
            unmatched_mask_count = 0
            second_det_mask_count = 0
            suppressed_frame_count = 0
            expired_event_count = 0
            swap_error_count = 0
            max_live_registry = 0
            unique_tracks = set()

            pbar = tqdm(
                total=total_frames,
                desc=f"Anonymizing [{job_id[:8]}]",
                unit="frame",
                dynamic_ncols=True,
                disable=kwargs.get("quiet", False),
            )
            try:
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    if max_frames is not None and frame_count >= max_frames:
                        break

                    frame_count += 1
                    pbar.update(1)

                    original_frame = frame
                    out_frame = frame.copy()

                    # A. Algorithm 2: SCRFD detection + greedy tracking -> (V, H, expired, expired_ids)
                    matched_v, unmatched_h, expired, expired_ids = self.detector.step_tracks(
                        original_frame
                    )

                    # Evict expired tracks from BOTH identity registry R and stabilizer (O(1) bound)
                    if expired_ids:
                        self.swapper.evict_tracks(expired_ids)
                        expired_event_count += len(expired_ids)
                    self.stabilizer.prune(self.detector.tracks.keys())

                    swapped_boxes = []
                    swap_error = False

                    # B. Replace identity for each matched track in V (cropping strictly from pristine I_t)
                    for tid, track_data in matched_v.items():
                        unique_tracks.add(tid)
                        bbox = track_data["bbox"]
                        kps = track_data.get("kps")
                        face_obj = track_data.get("face_obj")

                        self.swapper.register_original_face(tid, face_obj)

                        track_source_face = self.swapper.get_or_lock_track_identity(
                            job_id=job_id,
                            track_id=tid,
                            base_source_face=base_source_face,
                            enable_registry=self.enable_identity_registry,
                        )
                        if len(self.swapper.track_identity_map) > max_live_registry:
                            max_live_registry = len(self.swapper.track_identity_map)

                        if self.enable_stabilizer:
                            stab_bbox, stab_kps, roll_deg = self.stabilizer.stabilize(tid, bbox, kps)
                        else:
                            stab_bbox, stab_kps, roll_deg = bbox, kps, self._raw_roll_deg(kps)

                        out_frame, ok = self.swapper.swap_face_checked(
                            canvas=out_frame,
                            target_face_obj=face_obj,
                            source_face_obj=track_source_face,
                            source_frame=original_frame,
                            blend=True,
                            stabilized_bbox=stab_bbox,
                            stabilized_kps=stab_kps,
                            roll_angle_deg=roll_deg,
                        )
                        if ok:
                            swapped_boxes.append(stab_bbox)
                            swap_count += 1
                        else:
                            swap_error = True
                            swap_error_count += 1

                    # C. Algorithm 4: Conservative fallback and independent second-detector verification
                    unmatched_boxes = [td["bbox"] for td in unmatched_h.values()]
                    out_frame, audit_info = self.safety.verify_and_fallback(
                        original_frame=original_frame,
                        composite_frame=out_frame,
                        matched_boxes=swapped_boxes,
                        unmatched_boxes=unmatched_boxes,
                        expired=expired,
                        swap_error=swap_error,
                        frame_idx=frame_count,
                    )
                    unmatched_mask_count += audit_info["unmatched_masks"]
                    second_det_mask_count += audit_info["second_detector_masks"]
                    if audit_info["frame_suppressed"]:
                        suppressed_frame_count += 1

                    # D. Bounded blocking ring-buffer write
                    writer.write(out_frame)
                    self._update_progress(db, job_id, frame_count, total_frames)

                    if HAS_TORCH and frame_count % 100 == 0 and torch.cuda.is_available():
                        torch.cuda.empty_cache()
            finally:
                pbar.close()

            # 5. Finalize
            cap.release()
            writer.release()

            if has_audio:
                mux_audio(temp_video, audio_path, final_video)
                if os.path.exists(temp_video) and os.path.exists(final_video):
                    os.remove(temp_video)
            else:
                os.replace(temp_video, final_video)

            if os.path.exists(audio_path):
                os.remove(audio_path)

            if sanitize_input and os.path.exists(input_path):
                try:
                    os.remove(input_path)
                except Exception as cleanup_err:
                    logger.warning(f"[{job_id}] Failed to sanitize input file: {cleanup_err}")

            elapsed = time.time() - start_time
            stats = {
                "job_id": job_id,
                "status": "COMPLETED",
                "total_frames": total_frames,
                "processed_frames": frame_count,
                "swapped_faces": swap_count,
                "unmatched_masks": unmatched_mask_count,
                "second_detector_masks": second_det_mask_count,
                "suppressed_frames": suppressed_frame_count,
                "expired_events": expired_event_count,
                "swap_error_events": swap_error_count,
                "unique_tracks": len(unique_tracks),
                "max_live_registry_size": max_live_registry,
                "processing_time_sec": round(elapsed, 2),
                "fps": round(frame_count / elapsed, 2) if elapsed > 0 else 0.0,
                "output_path": final_video,
            }

            if db:
                db.set_status(job_id, "COMPLETED", progress=100, output_path=final_video)

            return stats

        except TrackingLostError as e:
            logger.error(f"[{job_id}] Compliance Check Failed: {e}")
            if db:
                db.set_status(job_id, "FAILED_NEEDS_REVIEW", error_message=str(e))
            if cap is not None:
                cap.release()
            if writer is not None:
                writer.release()
            return {"job_id": job_id, "status": "FAILED_NEEDS_REVIEW", "error": str(e)}

        except Exception as e:
            logger.exception(f"[{job_id}] Unexpected error")
            if db:
                db.set_status(job_id, "FAILED", error_message=str(e))
            if cap is not None:
                cap.release()
            if writer is not None:
                writer.release()
            if os.path.exists(temp_video):
                os.remove(temp_video)
            return {"job_id": job_id, "status": "FAILED", "error": str(e)}

    def _update_progress(self, db, job_id: str, current: int, total: int):
        if db is None or total <= 0:
            return
        progress = int((current / total) * 100)
        if progress % 5 == 0:
            db.update_progress(job_id, progress)

    def _load_fallback_source(self):
        source_dir = os.path.join(os.path.dirname(__file__), "..", "assets", "source")
        if not os.path.exists(source_dir):
            return None
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            for path in sorted(glob.glob(os.path.join(source_dir, ext))):
                img = cv2.imread(path)
                if img is not None:
                    face = self.swapper.prepare_source_face(img)
                    if face is not None:
                        return face
        return None

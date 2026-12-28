"""
Async Bounded Ring-Buffer Video Writer & Audio Muxer (Algorithm 1, Stage 9)
Uses a fixed-capacity blocking queue (default B_ring = 16 frames) so Host RAM
frame buffering stays O(B_ring * W * H) = O(1) with respect to video length N.
"""

import logging
import os
import queue
import shutil
import subprocess
import threading
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class AsyncVideoWriter:
    """
    Thread-safe bounded ring-buffer video writer.
    Blocks producer via Queue(maxsize=ring_capacity) when disk I/O lags so Host RAM
    remains bounded at O(B_ring * W * H).
    """

    _SENTINEL = None

    def __init__(
        self,
        output_path: str,
        fps: float,
        frame_size: Tuple[int, int],
        ring_capacity: int = 16,
        batch_size: Optional[int] = None,  # kept for legacy signature compatibility
    ):
        self.output_path = output_path
        self.fps = float(fps) if fps and fps > 0 else 30.0
        self.frame_size = (int(frame_size[0]), int(frame_size[1]))
        self.ring_capacity = max(1, int(ring_capacity))

        self._queue: queue.Queue = queue.Queue(maxsize=self.ring_capacity)
        self._writer = None
        self._total_written = 0
        self._error: Optional[Exception] = None

        self._worker_thread = threading.Thread(
            target=self._writer_loop, daemon=True, name="BoundedVideoWriter"
        )
        self._worker_thread.start()

    def write(self, frame: np.ndarray):
        """Push frame into bounded blocking ring queue (O(B_ring * W * H) Host RAM)."""
        if self._error is not None:
            raise self._error
        self._queue.put(frame.copy(), block=True)

    def _open_writer(self):
        # Use mp4v first for universal Linux/Colab OpenCV compatibility without v4l2m2m errors
        for codec in ("mp4v", "avc1"):
            fourcc = cv2.VideoWriter_fourcc(*codec)
            w = cv2.VideoWriter(self.output_path, fourcc, self.fps, self.frame_size)
            if w.isOpened():
                self._writer = w
                logger.debug(f"AsyncVideoWriter opened with codec={codec}")
                return
            w.release()
        raise RuntimeError(f"Failed to open VideoWriter for {self.output_path}")

    def _writer_loop(self):
        try:
            while True:
                item = self._queue.get()
                if item is self._SENTINEL:
                    self._queue.task_done()
                    break
                if self._writer is None:
                    self._open_writer()
                self._writer.write(item)
                self._total_written += 1
                self._queue.task_done()
        except Exception as e:
            self._error = e
            logger.error(f"AsyncVideoWriter worker error: {e}")

    def release(self):
        """Flush bounded queue cleanly and close VideoWriter."""
        self._queue.put(self._SENTINEL, block=True)
        self._worker_thread.join(timeout=30)
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        logger.info(
            f"Bounded AsyncVideoWriter released: {self.output_path} "
            f"({self._total_written} frames written, B_ring={self.ring_capacity})"
        )

    @property
    def frames_written(self) -> int:
        return self._total_written


def has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def extract_audio(input_video: str, output_audio: str) -> bool:
    if not has_ffmpeg():
        logger.warning("ffmpeg not found in PATH. Audio will not be preserved.")
        return False
    if not os.path.exists(input_video):
        return False

    cmd = ["ffmpeg", "-y", "-i", input_video, "-vn", "-acodec", "copy", output_audio]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode == 0 and os.path.exists(output_audio):
            logger.info(f"Audio extracted: {output_audio}")
            return True
        return False
    except Exception as e:
        logger.warning(f"Audio extraction failed: {e}")
        return False


def mux_audio(video_path: str, audio_path: str, output_path: str) -> bool:
    if not has_ffmpeg() or not os.path.exists(audio_path):
        shutil.copy2(video_path, output_path)
        return False

    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-i", audio_path,
        "-c:v", "copy",
        "-c:a", "aac",
        "-shortest",
        output_path,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if result.returncode == 0 and os.path.exists(output_path):
            logger.info(f"Audio muxed successfully: {output_path}")
            return True
        shutil.copy2(video_path, output_path)
        return False
    except Exception as e:
        logger.error(f"Audio mux error: {e}")
        shutil.copy2(video_path, output_path)
        return False

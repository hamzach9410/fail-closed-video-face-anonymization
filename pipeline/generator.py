"""
Automatic Synthetic Identity Generator
Tier 1: StyleGAN2 (real photorealistic unique face per job UUID)
Tier 2: Perturbed base face (photorealistic, unique per seed)
Tier 3: Procedural fallback (last resort only)
"""

import os
import sys
import hashlib
import numpy as np
import cv2
import logging

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Register torch_utils.* aliases BEFORE any pickle/torch imports
# ------------------------------------------------------------------
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SG3_PATH = os.path.join(_PROJECT_ROOT, "src", "anonymization", "deep_privacy2")
if _SG3_PATH not in sys.path:
    sys.path.insert(0, _SG3_PATH)

try:
    import sg3_torch_utils as _sg3
    import sg3_torch_utils.ops as _sg3_ops
    import sg3_torch_utils.persistence as _sg3_persistence

    sys.modules.setdefault("torch_utils", _sg3)
    sys.modules.setdefault("torch_utils.ops", _sg3_ops)
    sys.modules.setdefault("torch_utils.persistence", _sg3_persistence)
    sys.modules.setdefault("torch_utils.misc", _sg3)
    sys.modules.setdefault("torch_utils.custom_ops", _sg3)

    logger.info("torch_utils aliases registered (sg3_torch_utils + persistence stub).")
except Exception as _e:
    logger.warning(f"torch_utils alias setup failed: {_e}")

# ------------------------------------------------------------------
# Torch
# ------------------------------------------------------------------
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    logger.warning("PyTorch not available. StyleGAN2 disabled.")


class IdentityGenerator:
    """
    Tier 1: StyleGAN2 GAN — real photorealistic unique face per job UUID.
    Tier 2: Perturbed base face — photorealistic, unique per seed.
    Tier 3: Procedural — last resort, never shown to user if Tier 2 works.
    """

    def __init__(self, model_path: str = "models/stylegan2_ffhq.pkl"):
        self.model_path = os.path.join(_PROJECT_ROOT, model_path)
        self.generator = None
        self.device = "cpu"

        if HAS_TORCH and torch.cuda.is_available():
            self.device = "cuda"

        self._try_load_stylegan()

    # ------------------------------------------------------------------
    # Tier 1: StyleGAN2 loader
    # ------------------------------------------------------------------
    def _try_load_stylegan(self):
        if not os.path.exists(self.model_path):
            logger.info(f"StyleGAN2 pkl not found at {self.model_path}. Using Tier 2.")
            return
        if not HAS_TORCH:
            return

        try:
            from sg3_torch_utils.persistence import _TorchUtilsUnpickler
            logger.info(f"Loading StyleGAN2 from {self.model_path}...")

            with open(self.model_path, "rb") as f:
                data = _TorchUtilsUnpickler(f).load()

            if isinstance(data, dict):
                self.generator = data.get("G_ema", data.get("G"))
            else:
                self.generator = data

            if self.generator is not None:
                self.generator = self.generator.to(self.device).eval()
                logger.info("StyleGAN2 loaded — Tier 1 photorealistic faces ACTIVE.")
            else:
                logger.warning("StyleGAN2 pkl had no generator key. Using Tier 2.")

        except Exception as e:
            logger.warning(f"StyleGAN2 load failed ({e}). Using Tier 2.")
            self.generator = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def generate(self, job_uuid: str) -> np.ndarray:
        """
        Returns a deterministic unique face image (BGR uint8) for the job UUID.
        Same UUID always produces the same face (reproducible).
        """
        seed = self._uuid_to_seed(job_uuid)

        # Tier 1: StyleGAN2
        if self.generator is not None and HAS_TORCH:
            face = self._generate_stylegan(seed)
            if face is not None:
                logger.info(f"[Tier 1] StyleGAN2 face generated (job={job_uuid[:8]}, seed={seed})")
                return face

        # Tier 2: Perturbed photorealistic base face
        face = self._generate_perturbed_base(seed, job_uuid)
        if face is not None:
            return face

        # Tier 3: Procedural (last resort)
        logger.warning(f"[Tier 3] Procedural fallback for job {job_uuid[:8]}")
        return self._generate_procedural_face(seed)

    # ------------------------------------------------------------------
    # Tier 1: StyleGAN2 inference
    # ------------------------------------------------------------------
    def _generate_stylegan(self, seed: int):
        try:
            torch.manual_seed(seed)
            z = torch.randn(1, self.generator.z_dim, device=self.device)
            with torch.no_grad():
                img = self.generator(z, None, truncation_psi=0.7)
            img = img[0].cpu().numpy()
            img = np.transpose(img, (1, 2, 0))
            img = ((img + 1) * 127.5).clip(0, 255).astype(np.uint8)
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            return img
        except Exception as e:
            logger.error(f"StyleGAN2 inference failed: {e}")
            return None

    # ------------------------------------------------------------------
    # Tier 2: Perturbed photorealistic base face
    # ------------------------------------------------------------------
    def _generate_perturbed_base(self, seed: int, job_uuid: str):
        """
        Loads a real photorealistic synthetic face image and applies
        deterministic HSV + noise perturbation. Each job UUID produces
        a visually distinct face while remaining photorealistic.
        """
        source_dir = os.path.join(_PROJECT_ROOT, "assets", "source")
        candidates = []
        for fname in sorted(os.listdir(source_dir)) if os.path.exists(source_dir) else []:
            if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                candidates.append(os.path.join(source_dir, fname))

        if not candidates:
            logger.warning("No base faces found in assets/source/. Falling back to Tier 3.")
            return None

        rng = np.random.RandomState(seed)
        base_path = candidates[seed % len(candidates)]
        img = cv2.imread(base_path)
        if img is None:
            return None

        img = cv2.resize(img, (512, 512)).astype(np.float32)

        # HSV perturbation — unique skin tone, brightness, saturation per job
        hsv = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + rng.uniform(-20, 20)) % 180      # hue
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * rng.uniform(0.7, 1.3), 0, 255)   # saturation
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * rng.uniform(0.75, 1.25), 0, 255) # brightness
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)

        # Subtle texture noise
        noise = rng.normal(0, 5.0, img.shape).astype(np.float32)
        img = np.clip(img + noise, 0, 255).astype(np.uint8)

        logger.info(f"[Tier 2] Perturbed photorealistic face (job={job_uuid[:8]}, seed={seed}, base={os.path.basename(base_path)})")
        return img

    # ------------------------------------------------------------------
    # Tier 3: Procedural fallback
    # ------------------------------------------------------------------
    def _generate_procedural_face(self, seed: int) -> np.ndarray:
        rng = np.random.RandomState(seed)
        canvas = np.ones((512, 512, 3), dtype=np.uint8) * 200
        skin = (int(rng.randint(80, 220)), int(rng.randint(60, 200)), int(rng.randint(60, 200)))
        cv2.ellipse(canvas, (256, 270), (int(150 + rng.randint(0, 60)), int(190 + rng.randint(0, 60))), 0, 0, 360, skin, -1)
        ec = (int(rng.randint(0, 150)), int(rng.randint(0, 150)), int(rng.randint(50, 255)))
        for ex in [190 + int(rng.randint(-10, 10)), 322 + int(rng.randint(-10, 10))]:
            ey = 230 + int(rng.randint(-10, 10))
            cv2.ellipse(canvas, (ex, ey), (27, 31), 0, 0, 360, (255, 255, 255), -1)
            cv2.ellipse(canvas, (ex, ey), (22, 26), 0, 0, 360, ec, -1)
            cv2.circle(canvas, (ex, ey), 8, (0, 0, 0), -1)
            cv2.circle(canvas, (ex + 3, ey - 4), 3, (255, 255, 255), -1)
        canvas = cv2.GaussianBlur(canvas, (5, 5), 1.5)
        return canvas

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _uuid_to_seed(job_uuid: str) -> int:
        return int(hashlib.md5(job_uuid.encode()).hexdigest()[:8], 16) % (2 ** 32)

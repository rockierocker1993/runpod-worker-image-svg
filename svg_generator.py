"""
OmniSVG Image-to-SVG generator.

Wraps the inference pipeline from https://github.com/OmniSVG/OmniSVG into a
reusable class that can be called from the RunPod serverless handler.

The OmniSVG project source (decoder.py, tokenizer.py, deepsvg/, config.yaml)
is expected to be available on disk at OMNISVG_REPO_PATH (default
/opt/OmniSVG). Model weights (pytorch_model.bin) are expected on disk at
OMNISVG_MODEL_PATH (typically a RunPod Network Volume), and the Qwen2.5-VL
backbone at QWEN_MODEL_PATH. Either can also be a HuggingFace repo id which
will be downloaded on first use.
"""
import gc
import io
import os
import sys
import logging
import tempfile
from typing import Optional

import numpy as np
import torch
import yaml
from PIL import Image

logger = logging.getLogger("runpod-svg")

# ---------------------------------------------------------------------------
# CUDA performance flags — set once at import time
# ---------------------------------------------------------------------------
_CUDA_AVAILABLE = torch.cuda.is_available()
if _CUDA_AVAILABLE:
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    logger.info(
        "CUDA device: %s | TF32: enabled | cuDNN benchmark: enabled",
        torch.cuda.get_device_name(0),
    )
else:
    logger.warning("No CUDA device found — running on CPU (very slow for OmniSVG)")

_DTYPE = (
    torch.bfloat16
    if _CUDA_AVAILABLE and torch.cuda.is_bf16_supported()
    else (torch.float16 if _CUDA_AVAILABLE else torch.float32)
)


class ImageToSVG:
    """OmniSVG image-to-SVG generator.

    Lazy-loads OmniSVG + Qwen-VL backbone on first call. The same instance can
    be reused across requests (singleton-friendly).
    """

    # Supported model sizes per OmniSVG config.yaml
    SUPPORTED_MODEL_SIZES = ("3B", "4B", "8B")

    DEFAULT_MODEL_SIZE = os.environ.get("OMNISVG_MODEL_SIZE", "4B")
    OMNISVG_REPO_PATH = os.environ.get("OMNISVG_REPO_PATH", "/opt/OmniSVG")
    OMNISVG_HOME = os.environ.get("OMNISVG_HOME", "/runpod-volume/omnisvg-models")

    # Optional explicit paths/repo ids (else resolved from OmniSVG config.yaml)
    OMNISVG_MODEL_PATH = os.environ.get("OMNISVG_MODEL_PATH")
    QWEN_MODEL_PATH = os.environ.get("QWEN_MODEL_PATH")

    # Default generation knobs (overridable per request)
    DEFAULT_NUM_CANDIDATES = int(os.environ.get("OMNISVG_NUM_CANDIDATES", "1"))
    DEFAULT_MAX_LENGTH = int(os.environ.get("OMNISVG_MAX_LENGTH", "1024"))
    DEFAULT_TEMPERATURE = float(os.environ.get("OMNISVG_TEMPERATURE", "0.3"))
    DEFAULT_TOP_P = float(os.environ.get("OMNISVG_TOP_P", "0.90"))
    DEFAULT_TOP_K = int(os.environ.get("OMNISVG_TOP_K", "50"))
    DEFAULT_REPETITION_PENALTY = float(os.environ.get("OMNISVG_REP_PENALTY", "1.05"))

    SYSTEM_PROMPT = (
        "You are an expert SVG code generator.\n"
        "Generate precise, valid SVG path commands that accurately represent "
        "the described scene or object.\n"
        "Focus on capturing key shapes, spatial relationships, and visual composition."
    )

    def __init__(self, model_size: Optional[str] = None):
        self.model_size = (model_size or self.DEFAULT_MODEL_SIZE).upper().replace("B", "B")
        if self.model_size not in self.SUPPORTED_MODEL_SIZES:
            raise ValueError(
                f"Unsupported model_size={self.model_size}. "
                f"Must be one of {self.SUPPORTED_MODEL_SIZES}"
            )
        self._loaded = False

        # Lazily-populated
        self._tokenizer = None
        self._processor = None
        self._sketch_decoder = None
        self._svg_tokenizer = None
        self._config: dict = {}

        # Sentinel ids resolved from config.yaml
        self._BOS = 196998
        self._EOS = 196999
        self._PAD = 151643
        self._BLACK_COLOR_TOKEN = 40012
        self._TARGET_IMAGE_SIZE = 448
        self._BACKGROUND_THRESHOLD = 240
        self._EDGE_SAMPLE_RATIO = 0.1
        self._COLOR_SIMILARITY_THRESHOLD = 30
        self._MIN_EDGE_SAMPLES = 10

        # Imported lazily from OmniSVG repo
        self._process_vision_info = None
        self._SketchDecoder = None
        self._SVGTokenizer = None

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def _ensure_repo_on_path(self) -> None:
        if not os.path.isdir(self.OMNISVG_REPO_PATH):
            raise FileNotFoundError(
                f"OmniSVG repo not found at {self.OMNISVG_REPO_PATH}. "
                "Set OMNISVG_REPO_PATH or clone https://github.com/OmniSVG/OmniSVG into the image."
            )
        if self.OMNISVG_REPO_PATH not in sys.path:
            sys.path.insert(0, self.OMNISVG_REPO_PATH)

    def _load(self) -> None:
        if self._loaded:
            return

        self._ensure_repo_on_path()

        # Imports that require OmniSVG repo on sys.path
        from decoder import SketchDecoder  # type: ignore
        from tokenizer import SVGTokenizer  # type: ignore
        from qwen_vl_utils import process_vision_info  # type: ignore
        from transformers import AutoTokenizer, AutoProcessor

        self._SketchDecoder = SketchDecoder
        self._SVGTokenizer = SVGTokenizer
        self._process_vision_info = process_vision_info

        config_path = os.path.join(self.OMNISVG_REPO_PATH, "config.yaml")
        with open(config_path, "r", encoding="utf-8") as f:
            self._config = yaml.safe_load(f) or {}

        # Resolve sentinel ids from config
        model_cfg = self._config.get("model", {})
        self._BOS = int(model_cfg.get("bos_token_id", self._BOS))
        self._EOS = int(model_cfg.get("eos_token_id", self._EOS))
        self._PAD = int(model_cfg.get("pad_token_id", self._PAD))

        image_cfg = self._config.get("image", {})
        self._TARGET_IMAGE_SIZE = int(image_cfg.get("target_size", 448))
        self._BACKGROUND_THRESHOLD = int(image_cfg.get("background_threshold", 240))
        self._EDGE_SAMPLE_RATIO = float(image_cfg.get("edge_sample_ratio", 0.1))
        self._COLOR_SIMILARITY_THRESHOLD = int(image_cfg.get("color_similarity_threshold", 30))
        self._MIN_EDGE_SAMPLES = int(image_cfg.get("min_edge_samples", 10))

        colors_cfg = self._config.get("colors", {})
        self._BLACK_COLOR_TOKEN = int(
            colors_cfg.get("black_color_token", colors_cfg.get("color_token_start", 40010) + 2)
        )

        # Resolve model + weights paths (local dir, .bin, or HF repo id)
        size_cfg = self._config.get("models", {}).get(self.model_size, {})
        hf_cfg = size_cfg.get("huggingface", {})

        qwen_path = self.QWEN_MODEL_PATH or os.path.join(self.OMNISVG_HOME, f"qwen-{self.model_size}")
        if not os.path.isdir(qwen_path):
            qwen_path = self.QWEN_MODEL_PATH or hf_cfg.get("qwen_model")

        weight_path = self.OMNISVG_MODEL_PATH or os.path.join(self.OMNISVG_HOME, f"OmniSVG1.1_{self.model_size}")
        if not (os.path.isdir(weight_path) or (os.path.isfile(weight_path) and weight_path.endswith(".bin"))):
            weight_path = self.OMNISVG_MODEL_PATH or hf_cfg.get("omnisvg_model")

        if not qwen_path:
            raise FileNotFoundError(
                "Could not resolve Qwen-VL model path. Set QWEN_MODEL_PATH or place model under OMNISVG_HOME."
            )
        if not weight_path:
            raise FileNotFoundError(
                "Could not resolve OmniSVG weights path. Set OMNISVG_MODEL_PATH or place pytorch_model.bin under OMNISVG_HOME."
            )

        logger.info(
            "Loading OmniSVG | size=%s | qwen=%s | weights=%s | dtype=%s",
            self.model_size, qwen_path, weight_path, _DTYPE,
        )

        # Tokenizer + processor
        self._tokenizer = AutoTokenizer.from_pretrained(
            qwen_path, padding_side="left", trust_remote_code=True
        )
        self._processor = AutoProcessor.from_pretrained(
            qwen_path, padding_side="left", trust_remote_code=True
        )
        self._processor.tokenizer.padding_side = "left"

        # SketchDecoder
        text_max_length = int(self._config.get("text", {}).get("max_length", 200))
        self._sketch_decoder = self._SketchDecoder(
            config_path=config_path,
            model_path=qwen_path,
            model_size=self.model_size,
            pix_len=2048,
            text_len=text_max_length,
            torch_dtype=_DTYPE,
        )

        # OmniSVG weights
        bin_path = self._resolve_bin_path(weight_path)
        state_dict = torch.load(bin_path, map_location="cpu")
        self._sketch_decoder.load_state_dict(state_dict)
        self._sketch_decoder = self._sketch_decoder.eval()

        # SVG tokenizer
        self._svg_tokenizer = self._SVGTokenizer(config_path, model_size=self.model_size)

        self._loaded = True
        logger.info("OmniSVG loaded successfully (model_size=%s)", self.model_size)

    def _resolve_bin_path(self, weight_path: str) -> str:
        """Return a local pytorch_model.bin path, downloading from HF if needed."""
        if os.path.isfile(weight_path) and weight_path.endswith(".bin"):
            return weight_path
        if os.path.isdir(weight_path):
            candidate = os.path.join(weight_path, "pytorch_model.bin")
            if os.path.isfile(candidate):
                return candidate
            raise FileNotFoundError(f"pytorch_model.bin not found in {weight_path}")

        # Treat as HuggingFace repo id
        from huggingface_hub import hf_hub_download

        logger.info("Downloading OmniSVG weights from HuggingFace: %s", weight_path)
        return hf_hub_download(repo_id=weight_path, filename="pytorch_model.bin", resume_download=True)

    # ------------------------------------------------------------------
    # Device helpers
    # ------------------------------------------------------------------
    def _input_device(self) -> torch.device:
        try:
            model = self._sketch_decoder.transformer
            if hasattr(model, "model") and hasattr(model.model, "embed_tokens"):
                return next(model.model.embed_tokens.parameters()).device
            if hasattr(model, "embed_tokens"):
                return next(model.embed_tokens.parameters()).device
            return next(model.parameters()).device
        except (StopIteration, AttributeError):
            return torch.device("cuda:0" if _CUDA_AVAILABLE else "cpu")

    # ------------------------------------------------------------------
    # Image preprocessing (ported from OmniSVG inference.py)
    # ------------------------------------------------------------------
    def _detect_and_replace_background(self, image: Image.Image) -> Image.Image:
        img_array = np.array(image)

        if image.mode == "RGBA":
            bg = Image.new("RGBA", image.size, (255, 255, 255, 255))
            return Image.alpha_composite(bg, image).convert("RGB")

        h, w = img_array.shape[:2]
        sample_count = max(self._MIN_EDGE_SAMPLES, int(min(h, w) * self._EDGE_SAMPLE_RATIO))

        edge_pixels = []
        step_w = max(1, w // sample_count)
        step_h = max(1, h // sample_count)
        for i in range(0, w, step_w):
            edge_pixels.append(img_array[0, i])
            edge_pixels.append(img_array[h - 1, i])
        for i in range(0, h, step_h):
            edge_pixels.append(img_array[i, 0])
            edge_pixels.append(img_array[i, w - 1])
        edge_pixels = np.array(edge_pixels)

        if len(edge_pixels) > 0:
            mean_edge = edge_pixels.mean(axis=0)
            if np.all(mean_edge > self._BACKGROUND_THRESHOLD):
                return image

        if len(img_array.shape) == 3 and img_array.shape[2] >= 3:
            from collections import Counter

            edge_colors = []
            for i in range(w):
                edge_colors.append(tuple(img_array[0, i, :3]))
                edge_colors.append(tuple(img_array[h - 1, i, :3]))
            for i in range(h):
                edge_colors.append(tuple(img_array[i, 0, :3]))
                edge_colors.append(tuple(img_array[i, w - 1, :3]))

            bg_color = Counter(edge_colors).most_common(1)[0][0]
            color_diff = np.sqrt(
                np.sum((img_array[:, :, :3].astype(float) - np.array(bg_color)) ** 2, axis=2)
            )
            bg_mask = color_diff < self._COLOR_SIMILARITY_THRESHOLD

            result = img_array.copy()
            if result.shape[2] == 4:
                result[bg_mask] = [255, 255, 255, 255]
            else:
                result[bg_mask] = [255, 255, 255]
            return Image.fromarray(result).convert("RGB")

        return image.convert("RGB")

    def _preprocess(self, image: Image.Image, replace_background: bool = True) -> Image.Image:
        if image.mode == "RGBA":
            bg = Image.new("RGBA", image.size, (255, 255, 255, 255))
            img = Image.alpha_composite(bg, image).convert("RGB")
        elif image.mode in ("LA", "PA"):
            img = image.convert("RGBA")
            bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
            img = Image.alpha_composite(bg, img).convert("RGB")
        elif image.mode != "RGB":
            img = image.convert("RGB")
        else:
            img = image

        if replace_background:
            img = self._detect_and_replace_background(img)

        return img.resize((self._TARGET_IMAGE_SIZE, self._TARGET_IMAGE_SIZE), Image.Resampling.LANCZOS)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def _prepare_inputs(self, image_path: str) -> dict:
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Generate SVG code that accurately represents this image:"},
                    {"type": "image", "image": image_path},
                ],
            },
        ]
        text_input = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, _ = self._process_vision_info(messages)
        return self._processor(
            text=[text_input],
            images=image_inputs,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )

    def _generate_candidates(
        self,
        inputs: dict,
        num_candidates: int,
        max_length: int,
        temperature: float,
        top_p: float,
        top_k: int,
        repetition_penalty: float,
    ) -> list[dict]:
        device = self._input_device()
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)

        model_inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if "pixel_values" in inputs:
            model_inputs["pixel_values"] = inputs["pixel_values"].to(device, dtype=_DTYPE)
        if "image_grid_thw" in inputs:
            model_inputs["image_grid_thw"] = inputs["image_grid_thw"].to(device)

        gen_cfg = {
            "do_sample": True,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": int(top_k),
            "repetition_penalty": repetition_penalty,
            "early_stopping": True,
            "no_repeat_ngram_size": 0,
            "eos_token_id": self._EOS,
            "pad_token_id": self._PAD,
            "bos_token_id": self._BOS,
        }

        # Generate a few extra candidates as a buffer for invalid ones
        actual_samples = num_candidates + 2

        candidates: list[dict] = []
        with torch.no_grad():
            results = self._sketch_decoder.transformer.generate(
                **model_inputs,
                max_new_tokens=max_length,
                num_return_sequences=actual_samples,
                use_cache=True,
                **gen_cfg,
            )

        input_len = input_ids.shape[1]
        generated_ids_batch = results[:, input_len:]

        for i in range(generated_ids_batch.shape[0]):
            try:
                current_ids_cpu = generated_ids_batch[i : i + 1].cpu()
                wrapped = torch.cat(
                    [
                        torch.full((1, 1), self._BOS, device="cpu"),
                        current_ids_cpu,
                        torch.full((1, 1), self._EOS, device="cpu"),
                    ],
                    dim=1,
                )

                generated_xy = self._svg_tokenizer.process_generated_tokens(wrapped)
                if len(generated_xy) == 0:
                    continue

                svg_tensors, color_tensors = self._svg_tokenizer.raster_svg(generated_xy)
                if not svg_tensors or not svg_tensors[0]:
                    continue

                num_paths = len(svg_tensors[0])
                while len(color_tensors) < num_paths:
                    color_tensors.append(self._BLACK_COLOR_TOKEN)

                svg = self._svg_tokenizer.apply_colors_to_svg(svg_tensors[0], color_tensors)
                svg_str = svg.to_str()

                if "width=" not in svg_str:
                    svg_str = svg_str.replace(
                        "<svg",
                        f'<svg width="{self._TARGET_IMAGE_SIZE}" height="{self._TARGET_IMAGE_SIZE}"',
                        1,
                    )

                if "<svg" not in svg_str or len(svg_str) < 20:
                    continue

                candidates.append({"svg": svg_str, "path_count": num_paths})
                if len(candidates) >= num_candidates:
                    break
            except Exception as exc:
                logger.warning("Candidate %s failed: %s", i, exc)
                continue

        return candidates

    def generate(
        self,
        image: Image.Image,
        num_candidates: Optional[int] = None,
        max_length: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        repetition_penalty: Optional[float] = None,
        replace_background: bool = True,
    ) -> dict:
        """Generate an SVG from a PIL image.

        Returns a dict with keys:
          - svg: best SVG string
          - candidates: list of all generated candidate dicts
          - path_count: number of paths in the best candidate
          - target_size: image size used for generation
          - model_size: OmniSVG model size used
        """
        self._load()

        n = num_candidates if num_candidates is not None else self.DEFAULT_NUM_CANDIDATES
        n = max(1, min(int(n), 8))

        processed = self._preprocess(image, replace_background=replace_background)

        # Qwen processor takes a path or PIL — using a temp file matches reference impl.
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_file:
                processed.save(tmp_file.name, format="PNG", quality=100)
                tmp_path = tmp_file.name

            inputs = self._prepare_inputs(tmp_path)
            candidates = self._generate_candidates(
                inputs,
                num_candidates=n,
                max_length=max_length or self.DEFAULT_MAX_LENGTH,
                temperature=temperature if temperature is not None else self.DEFAULT_TEMPERATURE,
                top_p=top_p if top_p is not None else self.DEFAULT_TOP_P,
                top_k=top_k if top_k is not None else self.DEFAULT_TOP_K,
                repetition_penalty=(
                    repetition_penalty
                    if repetition_penalty is not None
                    else self.DEFAULT_REPETITION_PENALTY
                ),
            )
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            gc.collect()
            if _CUDA_AVAILABLE:
                torch.cuda.empty_cache()

        if not candidates:
            raise RuntimeError("OmniSVG failed to generate any valid SVG candidates")

        best = candidates[0]
        return {
            "svg": best["svg"],
            "candidates": candidates,
            "path_count": best["path_count"],
            "target_size": self._TARGET_IMAGE_SIZE,
            "model_size": self.model_size,
        }

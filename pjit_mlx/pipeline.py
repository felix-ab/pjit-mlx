"""P-JiT 21K text-to-image in MLX: caption features (Qwen3.5-4B blocks 7/15/27), then the APG Euler sampler on the
x-prediction DiT. Loads either the released torch checkpoints (converted on the fly) or an exported MLX layout
(pjit_mlx.export), and frees the text encoder before the DiT is loaded so the two never share memory.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import mlx.core as mx
from PIL import Image

from . import dit
from .sampler import SamplerConfig, sample
from .text_encoder import TextEncoder

ASPECT_RATIOS = {"square": (1024, 1024), "tall": (1216, 864), "4:3": (864, 1152), "3:2": (832, 1248), "16:9": (720, 1280)}
REF_DIT, REF_QWEN = "Linum-AI/pjit-21k", "Qwen/Qwen3.5-4B"
LOW_MEMORY_CACHE = 256 * 1024**2
TIERS = {"bf16": "VisualInference/P-JiT-21K-MLX-bf16", "8bit": "VisualInference/P-JiT-21K-MLX-8bit"}


def _snapshot(repo: str, patterns=None) -> Path:
    from huggingface_hub import snapshot_download

    try:
        return Path(snapshot_download(repo, local_files_only=True, allow_patterns=patterns))
    except Exception:
        return Path(snapshot_download(repo, allow_patterns=patterns))


def footprint_gb() -> float | None:
    """This process's peak physical footprint so far, as macOS reports it (the meter Activity Monitor and jetsam use;
    it includes MLX's buffer cache and everything outside MLX, unlike mx.get_peak_memory())."""
    import ctypes
    import os

    try:
        buf = (ctypes.c_uint64 * 64)()
        if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 4, ctypes.cast(buf, ctypes.c_void_p)):
            return None
        return round(buf[2 + 28] / 1e9, 2)  # rusage_info_v4.ri_lifetime_max_phys_footprint, after the 16-byte uuid
    except OSError:
        return None


def tier_paths(tier: str) -> tuple[Path, Path]:
    """The dit/ and text_encoder/ directories of a published MLX tier, downloaded on first use."""
    root = _snapshot(TIERS[tier], ["config.json", "dit/*", "text_encoder/*"])
    # Older cached tiers predate the pipeline manifest. Keep them usable offline.
    manifest = root / "config.json"
    if manifest.is_file():
        spec = json.loads(manifest.read_text())
        if (spec.get("format"), spec.get("version"), spec.get("tier")) != ("pjit-mlx", 1, tier):
            raise ValueError(f"Unexpected P-JiT tier manifest for {tier}: {manifest}")
        for name in ("dit", "text_encoder"):
            component = spec["components"][name]
            keys = ("config", "weights", "embedding") if name == "text_encoder" else ("config", "weights")
            for key in keys:
                path = root / component[key]
                if path.parent != root / name or not path.is_file():
                    raise FileNotFoundError(f"Incomplete P-JiT {tier} snapshot: missing {name} {key}")
            config = json.loads((root / component["config"]).read_text())["pjit_mlx"]
            if config["quantization"] != component["quantization"]:
                raise ValueError(f"Wrong {name} quantization for tier {tier}")
            if name == "text_encoder" and config["layers"] != spec["text_layers"]:
                raise ValueError(f"Unexpected caption layers for tier {tier}")
    return root / "dit", root / "text_encoder"


def load_dit(path: str | Path | None = None, bits: int | None = None, group_size: int = 64) -> dit.PJiT:
    """An exported MLX DiT directory (config.json with a "pjit_mlx" block), or the reference checkpoint; bits
    quantizes the reference on the fly."""
    if path is None:
        path = _snapshot(REF_DIT, ["config.json", "model.safetensors"])
    path = Path(path)
    config = json.loads((path / "config.json").read_text())
    model = dit.PJiT(dit.Config.from_dict(config["architecture"]))
    exported = config.get("pjit_mlx")
    if exported:
        if exported.get("quantization"):
            from .quantize import quantize_dit

            quantize_dit(model, exported["quantization"], from_weights=False)
        weights = mx.load(str(path / "model.safetensors"))
    else:
        from .convert import load_reference

        weights = load_reference(str(path / "model.safetensors"))
    model.load_weights(list(weights.items()), strict=True)
    if bits and not exported:
        from .quantize import quantize_dit

        quantize_dit(model, {"bits": bits, "group_size": group_size})
    model.eval()
    mx.eval(model.parameters())
    return model


class Pipeline:
    def __init__(self, dit_path=None, text_encoder_path=None, dit_bits=None, te_bits=None, tier=None, low_memory=False):
        if tier:
            dit_path, text_encoder_path = tier_paths(tier)
        self.dit_path, self.te_path = dit_path, text_encoder_path
        self.dit_bits, self.te_bits = dit_bits, te_bits
        self.low_memory = low_memory  # block-by-block evaluation and a 0.25 GB MLX buffer cache while sampling
        self.model = None
        self._features = {}  # caption -> (1, L, 7680) bf16, so further seeds of a prompt skip the encoder

    def encode(self, captions: list[str]):
        todo = [c for c in dict.fromkeys(captions) if c not in self._features]
        if todo:
            if self.model is not None:  # never hold the encoder and the DiT at once (the DiT reloads in ~0.3 s)
                self.model = None
                gc.collect()
                mx.clear_cache()
            te = TextEncoder(self.te_path or _snapshot(REF_QWEN))
            if self.te_bits:
                from .quantize import quantize_text_encoder

                quantize_text_encoder(te.model, {"bits": self.te_bits})
            for c, f in zip(todo, te.encode_streaming(todo)):
                self._features[c] = f[None]
            del te
            gc.collect()
            mx.clear_cache()
        return [self._features[c] for c in captions]

    def generate(self, prompt: str, seed: int, aspect: str = "square", height: int | None = None,
                 width: int | None = None, progress=None, **sampler_kw):
        h, w = (height, width) if height else ASPECT_RATIOS[aspect]
        s = SamplerConfig(height=h, width=w, **sampler_kw)
        t0 = time.perf_counter()
        cond, uncond = self.encode([prompt, s.negative_prompt])
        t_text = time.perf_counter() - t0
        if self.model is None:
            self.model = load_dit(self.dit_path, self.dit_bits)
        t_load = time.perf_counter() - t0 - t_text
        self.model.low_memory = self.low_memory
        cache_limit = mx.set_cache_limit(LOW_MEMORY_CACHE) if self.low_memory else None
        try:
            img, info = sample(self.model, cond, uncond, seed, s, progress)
        finally:
            if cache_limit is not None:
                mx.set_cache_limit(cache_limit)
        info.update(text_s=round(t_text, 2), load_s=round(t_load, 2), tokens=int(cond.shape[1]),
                    mlx_peak_gb=round(mx.get_peak_memory() / 1e9, 2), footprint_gb=footprint_gb())
        return Image.fromarray(img), info

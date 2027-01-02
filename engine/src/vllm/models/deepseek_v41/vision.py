# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native CPU-offloaded DeepSeek-V4.1-Flash-1214 vision tower, aligner, and vLLM multimodal processor.

Architecture matches DeepSeek's official inference/vision.py and inference/image_processor.py:
- 32-layer ViT (dim=1024, heads=16, head_dim=64, inter=2816, patch=14, 2D RoPE theta=10000,
  RMSNorm eps=1e-6, SwiGLU MLP, full bidirectional attention).
- Final RMSNorm -> 3x3 right/bottom zero-padded spatial unfold (dim*9 = 9216) -> 2-layer GELU
  aligner (9216 -> 5120 -> 5120).
- Image token span layout:
    [IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]
  total n_llm_h * (n_llm_w + 1) + 2 tokens (up to max_image_tokens=1024), all carrying
  image_token_id=129264 in input_ids.

Memory & concurrency design for V100 MegaSpeed Honeypot V-4:
- Zero steady-state V100 VRAM usage for vision weights and encoder outputs:
  * Only TP rank 0 holds the ViT + aligner + delimiter weights in host RAM and executes the CPU ViT.
  * Rank 0 runs the CPU ViT on a dedicated single-worker thread pinned to free server physical cores
    (avoiding v41ram compute lanes, keeper core, and TP worker launch cores).
  * Encoded [span_tokens, 5120] FP16 span embeddings (<= 10 MiB/image) are broadcast across TP over
    the CPU Gloo process group (0 bytes GPU VRAM, never initializes unused PyTorch NCCL device_group)
    and cached in host RAM.
- All TP ranks load the 40 tiny F32 (384,) layers.*.ffn.gate.bias_vl vectors (60 KiB total VRAM).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from transformers import BatchFeature

from vllm import envs
from vllm.config.multimodal import BaseDummyOptions
from vllm.inputs import MultiModalDataDict
from vllm.logger import init_logger
from vllm.multimodal.inputs import (
    MultiModalFieldConfig,
    MultiModalKwargsItems,
)
from vllm.multimodal.parse import (
    ImageEmbeddingItems,
    ImageProcessorItems,
    ImageSize,
    MultiModalDataItems,
)
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
    PromptUpdate,
)
from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config

logger = init_logger(__name__)

IMAGE_PLACEHOLDER = "<｜deepseek_image｜>"
TEXT = -1
IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END = range(4)


@dataclass(frozen=True)
class V41VisionConfig:
    num_hidden_layers: int = 32
    hidden_size: int = 1024
    num_attention_heads: int = 16
    intermediate_size: int = 2816
    patch_size: int = 14
    rope_theta: float = 10000.0
    downsample_ratio: int = 3
    max_image_tokens: int = 1024
    min_pixels: int = 295936
    max_wh_ratio: int | None = None
    out_dim: int = 5120
    image_token_id: int = 129264
    rms_norm_eps: float = 1e-6

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def patch_values(self) -> int:
        return 3 * self.patch_size * self.patch_size

    @property
    def align_in(self) -> int:
        return self.hidden_size * self.downsample_ratio * self.downsample_ratio

    @classmethod
    def from_hf_config(cls, hf_config: Any) -> V41VisionConfig | None:
        vc = getattr(hf_config, "vision_config", None)
        if vc is None:
            return None
        get = vc.get if isinstance(vc, Mapping) else lambda k, d=None: getattr(vc, k, d)
        text_cfg = getattr(hf_config, "text_config", hf_config)
        out_dim = int(getattr(text_cfg, "hidden_size", 5120))
        image_token_id = int(getattr(hf_config, "image_token_id", 129264))
        cfg = cls(
            num_hidden_layers=int(get("num_hidden_layers", 32)),
            hidden_size=int(get("hidden_size", 1024)),
            num_attention_heads=int(get("num_attention_heads", 16)),
            intermediate_size=int(get("intermediate_size", 2816)),
            patch_size=int(get("patch_size", 14)),
            rope_theta=float(get("rope_theta", 10000.0)),
            downsample_ratio=int(get("downsample_ratio", 3)),
            max_image_tokens=int(get("max_image_tokens", 1024)),
            min_pixels=int(get("min_pixels", 295936)),
            max_wh_ratio=get("max_wh_ratio", None),
            out_dim=out_dim,
            image_token_id=image_token_id,
            rms_norm_eps=float(get("rms_norm_eps", 1e-6)),
        )
        if cfg.num_hidden_layers <= 0 or cfg.num_attention_heads <= 0:
            return None
        if cfg.hidden_size % cfg.num_attention_heads != 0 or cfg.head_dim % 4 != 0:
            raise ValueError(
                f"Invalid DeepSeek-V4.1 vision head geometry: hidden_size={cfg.hidden_size}, "
                f"num_attention_heads={cfg.num_attention_heads}"
            )
        return cfg


def vision_enabled(hf_config: Any = None) -> bool:
    """Whether VLLM_V41_VISION is configured (and compatible with hf_config if given)."""
    if not envs.VLLM_V41_VISION:
        return False
    if hf_config is not None and V41VisionConfig.from_hf_config(hf_config) is None:
        return False
    return True


# ---------------------------------------------------------------------------
# Image preprocessing (verbatim math from DeepSeek inference/image_processor.py)
# ---------------------------------------------------------------------------


def num_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
    return n_llm_h * (n_llm_w + 1) + 2


def llm_grid(
    best_height: int, best_width: int, patch_size: int, downsample_ratio: int
) -> tuple[int, int]:
    return (
        math.ceil((best_height // patch_size) / downsample_ratio),
        math.ceil((best_width // patch_size) / downsample_ratio),
    )


def solve_resize_ratio(
    height: float, width: float, patch_size: int, downsample_ratio: int, max_n_token: int
) -> tuple[int, int]:
    r = height / width
    max_w_float = math.sqrt((max_n_token - 2) / r + 0.25) - 0.5
    max_h_float = max_w_float * r
    cell = patch_size * downsample_ratio
    if max_w_float < 1.0:
        return (max_n_token - 2) // 2 * cell, cell
    if max_h_float < 1.0:
        return cell, (max_n_token - 3) * cell
    beta = min(
        math.floor(max_w_float) * cell / width,
        math.floor(max_h_float) * cell / height,
    )
    return (
        math.floor(height * beta / patch_size) * patch_size,
        math.floor(width * beta / patch_size) * patch_size,
    )


def safe_resize(
    height: float,
    width: float,
    best_height: int,
    best_width: int,
    patch_size: int,
    downsample_ratio: int,
    max_n_token: int,
) -> tuple[int, int, int, int]:
    n_llm_h, n_llm_w = llm_grid(best_height, best_width, patch_size, downsample_ratio)
    if num_image_tokens(n_llm_h, n_llm_w) > max_n_token:
        best_height, best_width = solve_resize_ratio(
            height, width, patch_size, downsample_ratio, max_n_token
        )
        n_llm_h, n_llm_w = llm_grid(
            best_height, best_width, patch_size, downsample_ratio
        )
        assert num_image_tokens(n_llm_h, n_llm_w) <= max_n_token
    return n_llm_h, n_llm_w, best_height, best_width


def plan_image_grid(width: int, height: int, cfg: V41VisionConfig) -> tuple[int, int, int, int]:
    p = cfg.patch_size
    w, h = width, height
    if cfg.max_wh_ratio is not None and w > h * cfg.max_wh_ratio:
        w = int(h * cfg.max_wh_ratio)
    if 0 < w * h < cfg.min_pixels:
        ratio = (cfg.min_pixels / (w * h)) ** 0.5
        w = int(w * ratio)
        h = int(h * ratio)
    best_width = math.ceil(w / p) * p
    best_height = math.ceil(h / p) * p
    return safe_resize(
        h, w, best_height, best_width, p, cfg.downsample_ratio, cfg.max_image_tokens
    )


def count_image_tokens(width: int, height: int, cfg: V41VisionConfig) -> int:
    n_llm_h, n_llm_w, _, _ = plan_image_grid(width, height, cfg)
    return num_image_tokens(n_llm_h, n_llm_w)


def preprocess_pil_image(
    image: Image.Image, cfg: V41VisionConfig
) -> tuple[torch.Tensor, int, int, int, int]:
    """Convert one PIL image to flattened BF16 ViT patches [n_vit_h * n_vit_w, 3*p*p]."""
    p = cfg.patch_size
    rgb = image.convert("RGB")
    n_llm_h, n_llm_w, best_height, best_width = plan_image_grid(rgb.width, rgb.height, cfg)
    n_vit_h, n_vit_w = best_height // p, best_width // p
    if cfg.max_wh_ratio is not None and rgb.width >= cfg.max_wh_ratio * rgb.height:
        rgb = rgb.resize((best_width, best_height))
    else:
        rgb = ImageOps.pad(rgb, (best_width, best_height), color=(127, 127, 127))
    x = torch.from_numpy(np.asarray(rgb, dtype=np.float32)).permute(2, 0, 1) / 255
    x = ((x - 0.5) / 0.5).to(torch.bfloat16)
    patches = (
        x.reshape(3, n_vit_h, p, n_vit_w, p)
        .permute(1, 3, 0, 2, 4)
        .reshape(n_vit_h * n_vit_w, 3 * p * p)
        .contiguous()
    )
    return patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w


def image_token_types(n_llm_h: int, n_llm_w: int) -> torch.Tensor:
    types = [IMAGE_START]
    types += ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h
    types.append(IMAGE_END)
    return torch.tensor(types, dtype=torch.int64)


# ---------------------------------------------------------------------------
# Vision Transformer & Aligner (verbatim math from DeepSeek inference/vision.py)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=32)
def get_vision_cos_sin(n_h: int, n_w: int, dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    hpos = torch.arange(n_h).unsqueeze(1).expand(n_h, n_w)
    wpos = torch.arange(n_w).unsqueeze(0).expand(n_h, n_w)
    freqs = torch.stack([hpos, wpos], dim=-1).reshape(-1, 2, 1).float() * inv_freq
    freqs = freqs.flatten(1)
    return freqs.cos().unsqueeze(1), freqs.sin().unsqueeze(1)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    dtype = x.dtype
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(dtype)


class VisionRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
        return (self.weight * xf).to(dtype)


class VisionPatchEmbed(nn.Module):
    def __init__(self, cfg: V41VisionConfig, dtype: torch.dtype):
        super().__init__()
        self.proj = nn.Linear(cfg.patch_values, cfg.hidden_size, bias=True, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.flatten(1))


class VisionAttention(nn.Module):
    def __init__(self, cfg: V41VisionConfig, dtype: torch.dtype):
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.head_dim = cfg.head_dim
        self.wqkv = nn.Linear(cfg.hidden_size, 3 * cfg.hidden_size, bias=True, dtype=dtype)
        self.wo = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=True, dtype=dtype)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        n = x.size(0)
        q, k, v = (
            t.view(n, self.n_heads, self.head_dim)
            for t in self.wqkv(x).chunk(3, dim=-1)
        )
        q = apply_rotary(q, cos, sin)
        k = apply_rotary(k, cos, sin)
        o = F.scaled_dot_product_attention(
            q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
        )
        return self.wo(o.transpose(0, 1).reshape(n, -1))


class VisionMLP(nn.Module):
    def __init__(self, cfg: V41VisionConfig, dtype: torch.dtype):
        super().__init__()
        self.w1 = nn.Linear(cfg.hidden_size, 2 * cfg.intermediate_size, bias=False, dtype=dtype)
        self.w2 = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w1(x).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * up)


class VisionBlock(nn.Module):
    def __init__(self, cfg: V41VisionConfig, dtype: torch.dtype):
        super().__init__()
        self.norm1 = VisionRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.attn = VisionAttention(cfg, dtype)
        self.norm2 = VisionRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = VisionMLP(cfg, dtype)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))


class DeepseekV41ViT(nn.Module):
    def __init__(self, cfg: V41VisionConfig, dtype: torch.dtype):
        super().__init__()
        self.rope_dim = cfg.head_dim // 2
        self.rope_theta = cfg.rope_theta
        self.patch_embed = VisionPatchEmbed(cfg, dtype)
        self.blocks = nn.ModuleList(
            [VisionBlock(cfg, dtype) for _ in range(cfg.num_hidden_layers)]
        )
        self.norm = VisionRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, patches: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        x = self.patch_embed(patches)
        cos, sin = get_vision_cos_sin(n_h, n_w, self.rope_dim, self.rope_theta)
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.norm(x)


class DeepseekV41Aligner(nn.Module):
    def __init__(self, cfg: V41VisionConfig, dtype: torch.dtype):
        super().__init__()
        self.downsample_ratio = cfg.downsample_ratio
        self.w1 = nn.Linear(cfg.align_in, cfg.out_dim, bias=True, dtype=dtype)
        self.w2 = nn.Linear(cfg.out_dim, cfg.out_dim, bias=True, dtype=dtype)

    def forward(self, x: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        r = self.downsample_ratio
        x = x.view(n_h, n_w, -1).permute(2, 0, 1)
        x = F.pad(x, (0, -n_w % r, 0, -n_h % r))
        x = F.unfold(x.unsqueeze(0), r, stride=r).squeeze(0).transpose(0, 1)
        return self.w2(F.gelu(self.w1(x)))


# ---------------------------------------------------------------------------
# Safetensors sidecar reader (with sha256 verification) & CPU affinity helpers
# ---------------------------------------------------------------------------


class _VisionFile:
    """Zero-copy raw reader for DeepSeek-V4.1-Flash-1214-vision.safetensors."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"VLLM_V41_VISION file not found: {self.path}")
        with self.path.open("rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.header: dict[str, Any] = json.loads(f.read(n))
        self.base = 8 + n
        self.meta: dict[str, str] = self.header.get("__metadata__", {})
        self.file_size = self.path.stat().st_size

    def read_tensor(
        self, name: str, expected_dtype: str, expected_shape: tuple[int, ...]
    ) -> torch.Tensor:
        info = self.header.get(name)
        if info is None:
            raise ValueError(f"VLLM_V41_VISION: missing tensor {name!r} in {self.path}")
        dtype_name = info["dtype"]
        shape = tuple(info["shape"])
        if dtype_name != expected_dtype or shape != expected_shape:
            raise ValueError(
                f"VLLM_V41_VISION: {name} is {(dtype_name, shape)}, expected {(expected_dtype, expected_shape)}"
            )
        begin, end = info["data_offsets"]
        if begin < 0 or end < begin or self.base + end > self.file_size:
            raise ValueError(f"VLLM_V41_VISION: invalid offsets for {name} in {self.path}")
        raw = np.memmap(self.path, dtype=np.uint8, mode="r", offset=self.base + begin, shape=(end - begin,))
        expected_sha = self.meta.get(f"sha256.{name}")
        if expected_sha is not None:
            got_sha = hashlib.sha256(raw).hexdigest()
            if got_sha != expected_sha:
                raise ValueError(
                    f"VLLM_V41_VISION: sha256 mismatch for {name} in {self.path}: "
                    f"got {got_sha}, expected {expected_sha}"
                )
        buf = bytearray(raw)
        if dtype_name == "BF16":
            t = torch.frombuffer(buf, dtype=torch.bfloat16).reshape(shape).clone()
        elif dtype_name == "F32":
            t = torch.frombuffer(buf, dtype=torch.float32).reshape(shape).clone()
        else:
            raise ValueError(f"VLLM_V41_VISION: unsupported dtype {dtype_name} for {name}")
        if not torch.isfinite(t).all():
            raise ValueError(f"VLLM_V41_VISION: nonfinite values in {name}")
        return t


def load_bias_vl(
    path: str | Path, layer_ids: Sequence[int], num_experts: int, device: torch.device
) -> dict[int, torch.Tensor]:
    """Load F32 layers.{i}.ffn.gate.bias_vl vectors onto `device` (60 KiB total for 40 layers)."""
    vf = _VisionFile(path)
    out: dict[int, torch.Tensor] = {}
    for layer in layer_ids:
        t = vf.read_tensor(f"layers.{layer}.ffn.gate.bias_vl", "F32", (num_experts,))
        out[layer] = t.to(device=device, dtype=torch.float32).contiguous()
    return out


def _parse_cpu_list(spec: str) -> set[int]:
    cpus: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        first, sep, last = part.partition("-")
        if sep:
            cpus.update(range(int(first), int(last) + 1))
        else:
            cpus.add(int(first))
    return cpus


def _cpu_supports_bf16_fma() -> bool:
    try:
        info = Path("/proc/cpuinfo").read_text(errors="ignore")
        return "avx512_bf16" in info or "amx_bf16" in info
    except OSError:
        return False


def _resolve_compute_dtype(spec: str) -> torch.dtype:
    if spec == "bf16":
        return torch.bfloat16
    if spec == "fp32":
        return torch.float32
    return torch.bfloat16 if _cpu_supports_bf16_fma() else torch.float32


def _resolve_vit_cpu_pool(tp_size: int) -> tuple[set[int] | None, int]:
    """Choose free physical CPUs (excluding v41ram lanes, keeper, and TP workers) + thread count."""
    explicit = envs.VLLM_V41_VISION_CPUS.strip()
    if explicit:
        pool = _parse_cpu_list(explicit)
        n_threads = envs.VLLM_V41_VISION_THREADS or max(1, min(len(pool), 24))
        return pool, n_threads

    if not hasattr(os, "sched_getaffinity"):
        n_threads = envs.VLLM_V41_VISION_THREADS or max(1, min(os.cpu_count() or 4, 16))
        return None, n_threads

    from vllm.v1.worker import v41_worker_core

    base_cpus = set(v41_worker_core._free) if v41_worker_core._free is not None else set(os.sched_getaffinity(0))
    if not base_cpus:
        return None, envs.VLLM_V41_VISION_THREADS or 1

    # Group allowed CPUs by physical core using Linux sysfs topology when available.
    topo = Path("/sys/devices/system/cpu")
    core_to_siblings: dict[int, set[int]] = {}
    for cpu in sorted(base_cpus):
        sib_path = topo / f"cpu{cpu}/topology/thread_siblings_list"
        if sib_path.is_file():
            sibs = _parse_cpu_list(sib_path.read_text()) & base_cpus
        else:
            sibs = {cpu}
        core_to_siblings[min(sibs)] = sibs

    phys_cores = sorted(core_to_siblings)
    # When VLLM_V41_WORKER_CORE is active, the first tp_size cores host pinned TP worker threads
    # and the last core's second sibling hosts the v41ram keeper thread (scripts/cores.py).
    if len(phys_cores) > tp_size + 2:
        free_cores = phys_cores[tp_size:-1]
    elif len(phys_cores) > tp_size:
        free_cores = phys_cores[tp_size:]
    else:
        free_cores = phys_cores

    # Pin to one hardware thread per free physical core (avoids SMT contention on AVX-512 FMA).
    pool = set(free_cores)
    default_threads = max(1, min(len(free_cores), 24))
    n_threads = envs.VLLM_V41_VISION_THREADS or default_threads
    return pool, n_threads


class DeepseekV41VisionTower:
    """Rank-0 CPU-offloaded DeepSeek-V4.1 ViT + Aligner + Delimiter span assembler.

    Ranks 1..tp_size-1 hold zero ViT weight bytes and receive the encoded [T, 5120] FP16
    span embeddings from rank 0 via a zero-VRAM CPU Gloo broadcast over ``tp.cpu_group``.
    """

    def __init__(
        self,
        cfg: V41VisionConfig,
        weight_path: str | Path,
        *,
        rank: int = 0,
        tp_size: int = 1,
    ):
        if cfg is None:
            raise ValueError("VLLM_V41_VISION: V41VisionConfig is required")
        self.cfg = cfg
        self.weight_path = Path(weight_path)
        self.rank = rank
        self.tp_size = tp_size
        self.compute_dtype = _resolve_compute_dtype(envs.VLLM_V41_VISION_DTYPE)
        self.vit: DeepseekV41ViT | None = None
        self.aligner: DeepseekV41Aligner | None = None
        self.image_start: torch.Tensor | None = None
        self.image_newline: torch.Tensor | None = None
        self.image_end: torch.Tensor | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._vit_cpus: set[int] | None = None
        self._vit_threads: int = 1

        if self.rank == 0:
            self._load_rank0_weights()

    def _load_rank0_weights(self) -> None:
        cfg = self.cfg
        dt = self.compute_dtype
        vf = _VisionFile(self.weight_path)

        vit = DeepseekV41ViT(cfg, dt)
        aligner = DeepseekV41Aligner(cfg, dt)

        def assign(param: nn.Parameter, name: str, shape: tuple[int, ...], target_dtype: torch.dtype) -> None:
            t = vf.read_tensor(name, "BF16", shape)
            param.data.copy_(t.to(dtype=target_dtype))

        assign(vit.patch_embed.proj.weight, "vision.patch_embed.proj.weight", (cfg.hidden_size, cfg.patch_values), dt)
        assign(vit.patch_embed.proj.bias, "vision.patch_embed.proj.bias", (cfg.hidden_size,), dt)
        assign(vit.norm.weight, "vision.norm.weight", (cfg.hidden_size,), torch.float32)

        for b, block in enumerate(vit.blocks):
            p = f"vision.blocks.{b}"
            assign(block.norm1.weight, f"{p}.norm1.weight", (cfg.hidden_size,), torch.float32)
            assign(block.attn.wqkv.weight, f"{p}.attn.wqkv.weight", (3 * cfg.hidden_size, cfg.hidden_size), dt)
            assign(block.attn.wqkv.bias, f"{p}.attn.wqkv.bias", (3 * cfg.hidden_size,), dt)
            assign(block.attn.wo.weight, f"{p}.attn.wo.weight", (cfg.hidden_size, cfg.hidden_size), dt)
            assign(block.attn.wo.bias, f"{p}.attn.wo.bias", (cfg.hidden_size,), dt)
            assign(block.norm2.weight, f"{p}.norm2.weight", (cfg.hidden_size,), torch.float32)
            assign(block.mlp.w1.weight, f"{p}.mlp.w1.weight", (2 * cfg.intermediate_size, cfg.hidden_size), dt)
            assign(block.mlp.w2.weight, f"{p}.mlp.w2.weight", (cfg.hidden_size, cfg.intermediate_size), dt)

        assign(aligner.w1.weight, "aligner.w1.weight", (cfg.out_dim, cfg.align_in), dt)
        assign(aligner.w1.bias, "aligner.w1.bias", (cfg.out_dim,), dt)
        assign(aligner.w2.weight, "aligner.w2.weight", (cfg.out_dim, cfg.out_dim), dt)
        assign(aligner.w2.bias, "aligner.w2.bias", (cfg.out_dim,), dt)

        vit.eval()
        aligner.eval()
        for m in (vit, aligner):
            for p in m.parameters():
                p.requires_grad_(False)

        self.vit = vit
        self.aligner = aligner
        self.image_start = vf.read_tensor("image_start", "BF16", (cfg.out_dim,)).to(torch.float16).contiguous()
        self.image_newline = vf.read_tensor("image_newline", "BF16", (cfg.out_dim,)).to(torch.float16).contiguous()
        self.image_end = vf.read_tensor("image_end", "BF16", (cfg.out_dim,)).to(torch.float16).contiguous()

        ram_mib = (
            sum(p.numel() * p.element_size() for p in vit.parameters())
            + sum(p.numel() * p.element_size() for p in aligner.parameters())
        ) / 2**20
        logger.info(
            "VLLM_V41_VISION loaded on TP rank 0 CPU: %d layers, dtype=%s, %.1f MiB RAM, 0 MiB VRAM (%s)",
            cfg.num_hidden_layers,
            dt,
            ram_mib,
            self.weight_path,
        )

    def _ensure_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            pool, n_threads = _resolve_vit_cpu_pool(self.tp_size)
            self._vit_cpus = pool
            self._vit_threads = n_threads

            def _init_thread() -> None:
                if pool is not None and hasattr(os, "sched_setaffinity"):
                    os.sched_setaffinity(0, pool)

            self._executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="v41-cpu-vit",
                initializer=_init_thread,
            )
            logger.info(
                "VLLM_V41_VISION CPU ViT pool initialized: %d threads on %s",
                n_threads,
                sorted(pool) if pool is not None else "default affinity",
            )
        return self._executor

    @torch.inference_mode()
    def _encode_single_cpu(self, patches: torch.Tensor, n_vit_h: int, n_vit_w: int) -> torch.Tensor:
        assert self.vit is not None and self.aligner is not None
        assert self.image_start is not None and self.image_newline is not None and self.image_end is not None
        cfg = self.cfg
        r = cfg.downsample_ratio
        n_llm_h = math.ceil(n_vit_h / r)
        n_llm_w = math.ceil(n_vit_w / r)

        prev_threads = torch.get_num_threads()
        if self._vit_threads > 0 and prev_threads != self._vit_threads:
            torch.set_num_threads(self._vit_threads)
        try:
            x = patches.to(device="cpu", dtype=self.compute_dtype)
            feats = self.vit(x, n_vit_h, n_vit_w)
            embeds = self.aligner(feats, n_vit_h, n_vit_w).to(torch.float16)
        finally:
            if torch.get_num_threads() != prev_threads:
                torch.set_num_threads(prev_threads)

        types = image_token_types(n_llm_h, n_llm_w)
        span = torch.empty((types.numel(), cfg.out_dim), dtype=torch.float16, device="cpu")
        span[types == IMAGE_START] = self.image_start
        span[types == IMAGE_END] = self.image_end
        span[types == IMAGE_NEW_LINE] = self.image_newline
        span[types == IMAGE] = embeds
        return span

    @torch.inference_mode()
    def encode_batch(
        self,
        pixel_values: torch.Tensor | Sequence[torch.Tensor],
        image_grid_hw: torch.Tensor | Sequence[torch.Tensor],
        *,
        broadcast_device: torch.device | None = None,
    ) -> list[torch.Tensor]:
        """Encode a batch of images on rank 0 CPU and broadcast FP16 spans to all TP ranks."""
        cfg = self.cfg
        r = cfg.downsample_ratio
        if isinstance(image_grid_hw, torch.Tensor):
            grid_tensor = image_grid_hw
        else:
            grid_tensor = torch.stack([torch.as_tensor(g) for g in image_grid_hw], dim=0)
        grids = grid_tensor.to(device="cpu", dtype=torch.int64).reshape(-1, 2).tolist()
        if not grids:
            return []

        patch_counts = [int(h) * int(w) for h, w in grids]
        span_counts = [
            num_image_tokens(math.ceil(int(h) / r), math.ceil(int(w) / r))
            for h, w in grids
        ]
        total_span_tokens = sum(span_counts)

        if isinstance(pixel_values, torch.Tensor):
            flat = pixel_values.reshape(-1, cfg.patch_values)
        else:
            flat = torch.cat([t.reshape(-1, cfg.patch_values) for t in pixel_values], dim=0)
        per_image_patches = list(flat.split(patch_counts, dim=0))

        if len(per_image_patches) != len(grids):
            raise ValueError(
                f"VLLM_V41_VISION: got {len(per_image_patches)} patch groups for {len(grids)} grids"
            )

        if self.tp_size == 1:
            ex = self._ensure_executor()
            return [
                ex.submit(self._encode_single_cpu, p, int(h), int(w)).result()
                for p, (h, w) in zip(per_image_patches, grids, strict=True)
            ]

        from vllm.distributed import get_tp_group

        del broadcast_device  # transport stays strictly on CPU (0 GPU VRAM, no NCCL init)
        tp = get_tp_group()
        if self.rank == 0:
            ex = self._ensure_executor()
            spans = [
                ex.submit(self._encode_single_cpu, p, int(h), int(w)).result()
                for p, (h, w) in zip(per_image_patches, grids, strict=True)
            ]
            cat_cpu = (
                torch.cat(spans, dim=0) if len(spans) > 1 else spans[0]
            ).to(device="cpu", dtype=torch.float16).contiguous()
        else:
            cat_cpu = torch.empty(
                (total_span_tokens, cfg.out_dim),
                dtype=torch.float16,
                device="cpu",
            )

        # Broadcast raw FP16 bytes over the already-initialized CPU Gloo group.
        # Avoids PyTorch NCCL device_group lazy init (~600 MiB VRAM) when the
        # card is packed to its expert/KV limit (~560 MiB headroom).
        torch.distributed.broadcast(
            cat_cpu.view(torch.uint8),
            src=tp.ranks[0],
            group=tp.cpu_group,
        )

        if len(span_counts) == 1:
            return [cat_cpu]
        return [t.contiguous() for t in cat_cpu.split(span_counts, dim=0)]


# ---------------------------------------------------------------------------
# vLLM Multimodal Registry integration (ProcessingInfo, DummyInputs, Processor)
# ---------------------------------------------------------------------------


class DeepseekV41ProcessingInfo(BaseProcessingInfo):
    def get_hf_config(self) -> DeepseekV41Config:
        return self.ctx.get_hf_config(DeepseekV41Config)

    def get_vision_config(self) -> V41VisionConfig | None:
        if not envs.VLLM_V41_VISION:
            return None
        return V41VisionConfig.from_hf_config(self.get_hf_config())

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        if self.get_vision_config() is None:
            return {}
        return {"image": None}

    def get_mm_max_tokens_per_item(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
    ) -> Mapping[str, int]:
        cfg = self.get_vision_config()
        if cfg is None:
            return {}
        return {"image": cfg.max_image_tokens}

    def get_image_size_with_most_features(self) -> ImageSize:
        # 30x33 LLM cells (42 px each) = 1260x1386 -> 30 * 34 + 2 = 1022 <= 1024 tokens
        return ImageSize(width=1386, height=1260)


class DeepseekV41DummyInputsBuilder(BaseDummyInputsBuilder[DeepseekV41ProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        num_images = mm_counts.get("image", 0)
        return IMAGE_PLACEHOLDER * num_images

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: Mapping[str, BaseDummyOptions],
    ) -> MultiModalDataDict:
        num_images = mm_counts.get("image", 0)
        if not num_images:
            return {}
        size = self.info.get_image_size_with_most_features()
        return {
            "image": self._get_dummy_images(
                width=size.width,
                height=size.height,
                num_images=num_images,
            )
        }


class DeepseekV41MultiModalProcessor(BaseMultiModalProcessor[DeepseekV41ProcessingInfo]):
    """Multimodal processor that preserves Prompt1214 control-token spans intact."""

    def _encode_prompt_1214_safe(
        self, prompt: str, tok_kwargs: Mapping[str, object]
    ) -> list[int]:
        tokenizer = self.info.get_tokenizer()
        # Never pass Prompt1214 through batched tokenizer.__call__ (which raises to protect spans).
        encode_kwargs: dict[str, Any] = {"add_special_tokens": False}
        for k in ("truncation", "max_length"):
            if k in tok_kwargs and tok_kwargs[k] is not None:
                encode_kwargs[k] = tok_kwargs[k]
        return list(tokenizer.encode(prompt, **encode_kwargs))

    def _apply_hf_processor_text_only(
        self,
        prompt_text: str,
        tokenization_kwargs: Mapping[str, object],
    ) -> list[int]:
        return self._encode_prompt_1214_safe(prompt_text, tokenization_kwargs)

    def _hf_processor_applies_updates(
        self,
        prompt_text: str,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        tokenization_kwargs: Mapping[str, object],
    ) -> bool:
        return False

    def _call_hf_processor(
        self,
        prompt: str,
        mm_data: Mapping[str, object],
        mm_kwargs: Mapping[str, object],
        tok_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        prompt_ids = self._encode_prompt_1214_safe(prompt, tok_kwargs)
        out: dict[str, Any] = {"input_ids": torch.tensor([prompt_ids], dtype=torch.long)}

        images = mm_data.get("images")
        if images is None:
            images = mm_data.get("image")
        if images:
            cfg = self.info.get_vision_config()
            if cfg is None:
                raise ValueError("Received image inputs but VLLM_V41_VISION is not enabled")
            if isinstance(images, Image.Image):
                images = [images]
            patch_list: list[torch.Tensor] = []
            grids: list[list[int]] = []
            num_patches: list[int] = []
            for img in images:  # type: ignore[union-attr]
                if not isinstance(img, Image.Image):
                    raise TypeError(f"Expected PIL.Image.Image, got {type(img).__name__}")
                patches, n_vit_h, n_vit_w, _, _ = preprocess_pil_image(img, cfg)
                patch_list.append(patches)
                grids.append([n_vit_h, n_vit_w])
                num_patches.append(n_vit_h * n_vit_w)
            out["pixel_values"] = torch.cat(patch_list, dim=0)
            out["image_grid_hw"] = torch.tensor(grids, dtype=torch.int64)
            out["num_patches"] = torch.tensor(num_patches, dtype=torch.int64)
        return BatchFeature(out)

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        num_patches = hf_inputs.get("num_patches", torch.empty(0, dtype=torch.int64))
        return dict(
            pixel_values=MultiModalFieldConfig.flat_from_sizes("image", num_patches),
            image_grid_hw=MultiModalFieldConfig.batched("image"),
        )

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        cfg = self.info.get_vision_config()
        if cfg is None:
            return []
        image_token_id = cfg.image_token_id

        def get_replacement(item_idx: int) -> list[int]:
            images = mm_items.get_items(
                "image", (ImageEmbeddingItems, ImageProcessorItems)
            )
            if isinstance(images, ImageEmbeddingItems):
                n_tokens = images.get_feature_size(item_idx)
            else:
                size = images.get_image_size(item_idx)
                n_tokens = count_image_tokens(size.width, size.height, cfg)
            return [image_token_id] * n_tokens

        return [
            PromptReplacement(
                modality="image",
                target=[image_token_id],
                replacement=get_replacement,
            )
        ]

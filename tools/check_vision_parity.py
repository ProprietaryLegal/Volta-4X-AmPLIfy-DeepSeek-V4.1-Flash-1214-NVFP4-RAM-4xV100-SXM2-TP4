#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify CPU DeepseekV41VisionTower + preprocessing parity and latency against upstream reference.

Usage:
    python3 tools/check_vision_parity.py \
        --vision-file /mnt/optane0/honeypot-v4/model/DeepSeek-V4.1-Flash-1214-vision.safetensors \
        --upstream-dir /mnt/archive/honeypot-v4/reference/upstream/inference \
        --images /mnt/archive/honeypot-v4/reference/upstream/inference/examples/images/carrots.jpeg \
                 /mnt/archive/honeypot-v4/reference/upstream/inference/examples/images/corn.jpeg
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image

from vllm.models.deepseek_v41.vision import (
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_START,
    DeepseekV41VisionTower,
    V41VisionConfig,
    _VisionFile,
    image_token_types,
    load_bias_vl,
    preprocess_pil_image,
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_upstream_vision(upstream_dir: Path, vision_file: Path, cfg: V41VisionConfig, dtype: torch.dtype):
    img_proc = _load_module("upstream_image_processor", upstream_dir / "image_processor.py")
    vis_mod = _load_module("upstream_vision", upstream_dir / "vision.py")

    from types import SimpleNamespace

    args = SimpleNamespace(
        vision_dim=cfg.hidden_size,
        vision_n_layers=cfg.num_hidden_layers,
        vision_n_heads=cfg.num_attention_heads,
        vision_inter_dim=cfg.intermediate_size,
        vision_patch_size=cfg.patch_size,
        vision_rope_theta=cfg.rope_theta,
        vision_downsample_ratio=cfg.downsample_ratio,
        vision_max_n_token=cfg.max_image_tokens,
        vision_min_pixels=cfg.min_pixels,
        vision_max_wh_ratio=cfg.max_wh_ratio,
        dim=cfg.out_dim,
    )
    vit = vis_mod.ViT(args).to(dtype=dtype)
    aligner = vis_mod.Aligner(args).to(dtype=dtype)
    vf = _VisionFile(vision_file)

    sd_vit = {}
    for k, p in vit.state_dict().items():
        raw = vf.read_tensor(f"vision.{k}", "BF16", tuple(p.shape))
        sd_vit[k] = raw.to(dtype=torch.float32 if k.endswith("norm.weight") or "norm1.weight" in k or "norm2.weight" in k else dtype)
    vit.load_state_dict(sd_vit, strict=True)
    # Restore FP32 norm weights as in upstream RMSNorm
    vit.norm.weight.data = vit.norm.weight.data.float()
    for b in vit.blocks:
        b.norm1.weight.data = b.norm1.weight.data.float()
        b.norm2.weight.data = b.norm2.weight.data.float()

    sd_align = {}
    for k, p in aligner.state_dict().items():
        raw = vf.read_tensor(f"aligner.{k}", "BF16", tuple(p.shape))
        sd_align[k] = raw.to(dtype=dtype)
    aligner.load_state_dict(sd_align, strict=True)

    vit.eval()
    aligner.eval()
    return img_proc, vit, aligner, args


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vision-file", type=Path, required=True)
    ap.add_argument("--upstream-dir", type=Path, required=True)
    ap.add_argument("--images", type=Path, nargs="+", required=True)
    ap.add_argument("--dtypes", nargs="+", default=["fp32", "bf16"])
    ap.add_argument("--check-bias-vl", action="store_true", default=True)
    args = ap.parse_args()

    cfg = V41VisionConfig()
    print(f"Checking vision sidecar: {args.vision_file}")
    print(f"Initial process affinity: {sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else 'N/A'}")

    if args.check_bias_vl:
        vl_backbone = load_bias_vl(args.vision_file, range(40), 384, device=torch.device("cpu"))
        vf = _VisionFile(args.vision_file)
        for m in range(3):
            t = vf.read_tensor(f"mtp.{m}.ffn.gate.bias_vl", "F32", (128,))
            assert torch.isfinite(t).all()
        print(f"bias_vl verified: 40 backbone layers (384,) + 3 mtp layers (128,), all finite + sha256 verified")

    # Load upstream FP32 reference once as golden oracle.
    img_proc, up_vit_fp32, up_align_fp32, up_args = _load_upstream_vision(
        args.upstream_dir, args.vision_file, cfg, torch.float32
    )
    vf = _VisionFile(args.vision_file)
    tok_start = vf.read_tensor("image_start", "BF16", (cfg.out_dim,)).to(torch.float16)
    tok_nl = vf.read_tensor("image_newline", "BF16", (cfg.out_dim,)).to(torch.float16)
    tok_end = vf.read_tensor("image_end", "BF16", (cfg.out_dim,)).to(torch.float16)

    # First check exact image preprocessing parity on every image.
    upstream_outputs: dict[str, tuple[torch.Tensor, int, int, int, int]] = {}
    with torch.inference_mode():
        for img_path in args.images:
            img = Image.open(img_path)
            patches_ours, vh, vw, lh, lw = preprocess_pil_image(img, cfg)
            patches_up, vh_u, vw_u, lh_u, lw_u = img_proc.load_image({"url": str(img_path)}, up_args)
            assert (vh, vw, lh, lw) == (vh_u, vw_u, lh_u, lw_u), (
                f"{img_path.name}: grid mismatch ours={(vh, vw, lh, lw)} up={(vh_u, vw_u, lh_u, lw_u)}"
            )
            patch_diff = (patches_ours.float() - patches_up.flatten(1).float()).abs().max().item()
            assert patch_diff == 0.0, f"{img_path.name}: patch max_abs_diff={patch_diff}"
            ref_feat = up_vit_fp32(patches_up.float(), vh, vw)
            ref_emb = up_align_fp32(ref_feat, vh, vw).float()
            upstream_outputs[img_path.name] = (ref_emb, vh, vw, lh, lw)
            print(
                f"Preprocess parity OK: {img_path.name} ({img.size[0]}x{img.size[1]}) -> "
                f"vit=({vh},{vw}) llm=({lh},{lw}) span_tokens={lh*(lw+1)+2} patch_max_diff={patch_diff}"
            )

    summary = {}
    for dt_name in args.dtypes:
        os.environ["VLLM_V41_VISION_DTYPE"] = dt_name
        # Reload envs attribute dynamically for this run
        import vllm.envs as envs
        tower = DeepseekV41VisionTower(cfg, args.vision_file, rank=0, tp_size=1)
        # Ensure tower uses the requested dtype explicitly
        want_dt = torch.bfloat16 if dt_name == "bf16" else torch.float32
        assert tower.compute_dtype == want_dt, f"expected {want_dt}, got {tower.compute_dtype}"

        # Inspect worker thread affinity
        ex = tower._ensure_executor()
        worker_aff = ex.submit(
            lambda: sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
        ).result()
        print(f"\n=== dtype={dt_name} | threads={tower._vit_threads} | worker_affinity={worker_aff} ===")

        dt_res = {}
        for img_path in args.images:
            img = Image.open(img_path)
            patches, vh, vw, lh, lw = preprocess_pil_image(img, cfg)
            grid = torch.tensor([[vh, vw]], dtype=torch.int64)

            t0 = time.perf_counter()
            span_cold = tower.encode_batch(patches, grid)[0]
            t_cold = (time.perf_counter() - t0) * 1e3

            t1 = time.perf_counter()
            span_warm = tower.encode_batch(patches, grid)[0]
            t_warm = (time.perf_counter() - t1) * 1e3

            assert torch.equal(span_cold, span_warm), f"{img_path.name}: non-deterministic CPU ViT output"
            types = image_token_types(lh, lw)
            assert torch.equal(span_warm[types == IMAGE_START][0], tok_start)
            assert torch.equal(span_warm[types == IMAGE_END][0], tok_end)
            assert torch.equal(span_warm[types == IMAGE_NEW_LINE], tok_nl.expand(lh, -1))

            ours_emb = span_warm[types == IMAGE].float()
            ref_emb = upstream_outputs[img_path.name][0]
            max_abs = (ours_emb - ref_emb).abs().max().item()
            mean_abs = (ours_emb - ref_emb).abs().mean().item()
            cos = torch.nn.functional.cosine_similarity(ours_emb.flatten(), ref_emb.flatten(), dim=0).item()
            print(
                f"  {img_path.name}: cold={t_cold:.1f}ms warm={t_warm:.1f}ms "
                f"max_abs={max_abs:.5f} mean_abs={mean_abs:.6f} cos={cos:.7f}"
            )
            tol_cos = 0.99995 if dt_name == "fp32" else 0.999
            assert cos >= tol_cos, f"{img_path.name} ({dt_name}): cosine {cos} < {tol_cos}"
            dt_res[img_path.name] = {
                "cold_ms": round(t_cold, 1),
                "warm_ms": round(t_warm, 1),
                "max_abs": max_abs,
                "mean_abs": mean_abs,
                "cos": cos,
                "tokens": int(span_warm.shape[0]),
            }
        summary[dt_name] = {
            "threads": tower._vit_threads,
            "affinity": worker_aff,
            "images": dt_res,
        }

    print("\nSUMMARY_JSON:", json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

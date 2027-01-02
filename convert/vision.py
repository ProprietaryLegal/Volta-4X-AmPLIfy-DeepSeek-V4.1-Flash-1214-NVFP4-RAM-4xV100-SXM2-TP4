#!/usr/bin/env python3
"""vision.py CHECKPOINT OUT: the 309 vision and VL-routing tensors of DeepSeek-V4.1-Flash-1214, copied byte for byte into one safetensors file.

Contents:
- 7 BF16 tensors from model-00001 (vision.patch_embed.proj, vision.norm, aligner.w1, aligner.w2)
- 256 BF16 tensors from model-00003..00034 (vision.blocks.0..31)
- 3 BF16 delimiter tensors from model-00002 (image_start, image_newline, image_end)
- 40 F32 backbone VL routing bias tensors from model-00003..00042 (layers.0..39.ffn.gate.bias_vl)
- 3 F32 drafter VL routing bias tensors from model-00044..00046 (mtp.0..2.ffn.gate.bias_vl)

Nothing is quantized or rounded. Every tensor is checked for exact dtype, shape, and finiteness; its sha256 stands in __metadata__.
"""
import hashlib
import json
import math
import os
import struct
import sys
from pathlib import Path

import numpy as np
from checkpoint import Checkpoint, sha256

LAYERS = 40
VISION_LAYERS = 32
MTP_LAYERS = 3
D_VIS = 1024
INTER_VIS = 2816
PATCH_IN = 3 * 14 * 14  # 588
ALIGN_IN = D_VIS * 3 * 3  # 9216
D_TEXT = 5120
EXPERTS = 384
DSPARK_EXPERTS = 128

DTYPE_BYTES = {"BF16": 2, "F32": 4}


def wanted() -> dict[str, tuple[str, tuple[int, ...]]]:
    """Expected dtype and shape of every tensor, in deterministic file order."""
    tensors: dict[str, tuple[str, tuple[int, ...]]] = {
        "vision.patch_embed.proj.weight": ("BF16", (D_VIS, PATCH_IN)),
        "vision.patch_embed.proj.bias": ("BF16", (D_VIS,)),
        "vision.norm.weight": ("BF16", (D_VIS,)),
        "aligner.w1.weight": ("BF16", (D_TEXT, ALIGN_IN)),
        "aligner.w1.bias": ("BF16", (D_TEXT,)),
        "aligner.w2.weight": ("BF16", (D_TEXT, D_TEXT)),
        "aligner.w2.bias": ("BF16", (D_TEXT,)),
        "image_start": ("BF16", (D_TEXT,)),
        "image_newline": ("BF16", (D_TEXT,)),
        "image_end": ("BF16", (D_TEXT,)),
    }
    for b in range(VISION_LAYERS):
        p = f"vision.blocks.{b}"
        tensors[f"{p}.norm1.weight"] = ("BF16", (D_VIS,))
        tensors[f"{p}.attn.wqkv.weight"] = ("BF16", (3 * D_VIS, D_VIS))
        tensors[f"{p}.attn.wqkv.bias"] = ("BF16", (3 * D_VIS,))
        tensors[f"{p}.attn.wo.weight"] = ("BF16", (D_VIS, D_VIS))
        tensors[f"{p}.attn.wo.bias"] = ("BF16", (D_VIS,))
        tensors[f"{p}.norm2.weight"] = ("BF16", (D_VIS,))
        tensors[f"{p}.mlp.w1.weight"] = ("BF16", (2 * INTER_VIS, D_VIS))
        tensors[f"{p}.mlp.w2.weight"] = ("BF16", (D_VIS, INTER_VIS))
    for layer in range(LAYERS):
        tensors[f"layers.{layer}.ffn.gate.bias_vl"] = ("F32", (EXPERTS,))
    for mtp in range(MTP_LAYERS):
        tensors[f"mtp.{mtp}.ffn.gate.bias_vl"] = ("F32", (DSPARK_EXPERTS,))
    return tensors


def check_finite(name: str, data: np.ndarray, dtype: str) -> None:
    if dtype == "F32":
        vals = data.view("<f4")
        if not np.isfinite(vals).all():
            sys.exit(f"vision.py: {name} has nonfinite F32 values")
    elif dtype == "BF16":
        bits = data.view("<u2")
        if ((bits & 0x7F80) == 0x7F80).any():
            sys.exit(f"vision.py: {name} has nonfinite BF16 values")
    else:
        sys.exit(f"vision.py: unsupported dtype {dtype} for {name}")


def head(digests: dict[str, str]) -> bytes:
    """Header padded to 4096 bytes; fixed length once digests are 64-hex placeholders."""
    said: dict[str, object] = {
        "__metadata__": {
            "format": "pt",
            **{f"sha256.{name}": digest for name, digest in digests.items()},
        }
    }
    at = 0
    for name, (dtype, shape) in wanted().items():
        size = math.prod(shape) * DTYPE_BYTES[dtype]
        said[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [at, at + size]}
        at += size
    text = json.dumps(said, separators=(",", ":")).encode()
    text += b" " * (-(8 + len(text)) % 4096)
    return struct.pack("<Q", len(text)) + text


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("usage: vision.py CHECKPOINT_DIR OUT.safetensors")
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    ck, part = Checkpoint(root), out.with_name(out.name + ".part")
    spec = wanted()
    digests = dict.fromkeys(spec, "0" * 64)
    header_placeholder = head(digests)
    with part.open("wb") as f:
        f.write(header_placeholder)
        for name, expected in spec.items():
            if name not in ck.index:
                sys.exit(f"vision.py: {name} is missing from model.safetensors.index.json")
            shard_path = root / ck.index[name]
            if not shard_path.is_file():
                sys.exit(f"vision.py: shard {shard_path} for {name} is missing")
            data, dtype, shape = ck.raw(name)
            if (dtype, shape) != expected:
                sys.exit(f"vision.py: {name} is {(dtype, shape)} in checkpoint, not {expected}")
            check_finite(name, data, dtype)
            digests[name] = hashlib.sha256(data).hexdigest()
            f.write(data)
        final_header = head(digests)
        if len(final_header) != len(header_placeholder):
            sys.exit("vision.py: header size changed unexpectedly")
        f.seek(0)
        f.write(final_header)
        f.flush()
        os.fsync(f.fileno())
    digest = sha256(part)
    part.rename(out)
    print(f"vision: {len(digests)} tensors, {out.stat().st_size} bytes, sha256={digest}")


if __name__ == "__main__":
    main()

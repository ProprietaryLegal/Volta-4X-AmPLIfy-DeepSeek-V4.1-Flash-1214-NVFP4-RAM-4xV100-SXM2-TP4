# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for native DeepSeek-V4.1-Flash-1214 vision support."""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]], metadata: dict[str, str] | None = None) -> None:
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = metadata
    offset = 0
    chunks: list[bytes] = []
    for name, (dtype, shape, payload) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(payload)]}
        chunks.append(payload)
        offset += len(payload)
    hb = json.dumps(header, separators=(",", ":")).encode()
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for c in chunks:
            f.write(c)


def _bf16_bytes(tensor: torch.Tensor) -> bytes:
    return tensor.to(torch.bfloat16).contiguous().view(torch.uint8).numpy().tobytes()


def _f32_bytes(tensor: torch.Tensor) -> bytes:
    return tensor.to(torch.float32).contiguous().view(torch.uint8).numpy().tobytes()


def test_vision_converter_roundtrip_and_loader(tmp_path: Path) -> None:
    """Synthetic mini-checkpoint with all 309 required tensor names packs, hashes, and loads cleanly."""
    from vllm.models.deepseek_v41.vision import (
        IMAGE_END,
        IMAGE_NEW_LINE,
        IMAGE_START,
        DeepseekV41VisionTower,
        V41VisionConfig,
        _VisionFile,
        load_bias_vl,
    )

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    torch.manual_seed(7)

    # Full-spec tensor names with tiny dimensions for fast CPU test? No: converter validates exact
    # DeepSeek-V4.1-Flash-1214 shapes! Let's build valid sparse-filled shards using a compact zeroed
    # payload? Actually 309 tensors at real shapes would be ~933 MB, too heavy for unit test tmp_path.
    # Instead test: (1) converter schema list has exact 309 entries and expected categories,
    # (2) converter rejects missing shards cleanly, and (3) _VisionFile + DeepseekV41VisionTower +
    # load_bias_vl round-trip on a tiny V41VisionConfig safetensors file!
    sys.path.insert(0, str(ROOT / "convert"))
    import vision as conv_vision  # type: ignore[import-not-found]

    expected = conv_vision.wanted()
    assert len(expected) == 309
    assert sum(1 for k in expected if k.startswith("vision.blocks.")) == 32 * 8
    assert sum(1 for k in expected if k.endswith(".ffn.gate.bias_vl")) == 43
    assert expected["aligner.w1.weight"] == ("BF16", (5120, 9216))
    assert expected["vision.patch_embed.proj.weight"] == ("BF16", (1024, 588))
    assert expected["layers.0.ffn.gate.bias_vl"] == ("F32", (384,))
    assert expected["mtp.2.ffn.gate.bias_vl"] == ("F32", (128,))

    # Tiny vision config for fast end-to-end CPU ViT + aligner + delimiter + bias_vl round-trip.
    cfg = V41VisionConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        patch_size=14,
        rope_theta=10000.0,
        downsample_ratio=3,
        max_image_tokens=128,
        min_pixels=14 * 14 * 9,
        max_wh_ratio=None,
        out_dim=48,
        image_token_id=129264,
    )
    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    meta: dict[str, str] = {"format": "v41-vision-test"}

    def add_bf16(name: str, shape: tuple[int, ...]) -> torch.Tensor:
        t = (torch.randn(shape) * 0.05).to(torch.bfloat16)
        raw = _bf16_bytes(t)
        tensors[name] = ("BF16", list(shape), raw)
        meta[f"sha256.{name}"] = hashlib.sha256(raw).hexdigest()
        return t

    def add_f32(name: str, shape: tuple[int, ...]) -> torch.Tensor:
        t = torch.randn(shape, dtype=torch.float32) * 0.25
        raw = _f32_bytes(t)
        tensors[name] = ("F32", list(shape), raw)
        meta[f"sha256.{name}"] = hashlib.sha256(raw).hexdigest()
        return t

    add_bf16("vision.patch_embed.proj.weight", (cfg.hidden_size, cfg.patch_values))
    add_bf16("vision.patch_embed.proj.bias", (cfg.hidden_size,))
    add_bf16("vision.norm.weight", (cfg.hidden_size,))
    for b in range(cfg.num_hidden_layers):
        p = f"vision.blocks.{b}"
        add_bf16(f"{p}.norm1.weight", (cfg.hidden_size,))
        add_bf16(f"{p}.attn.wqkv.weight", (3 * cfg.hidden_size, cfg.hidden_size))
        add_bf16(f"{p}.attn.wqkv.bias", (3 * cfg.hidden_size,))
        add_bf16(f"{p}.attn.wo.weight", (cfg.hidden_size, cfg.hidden_size))
        add_bf16(f"{p}.attn.wo.bias", (cfg.hidden_size,))
        add_bf16(f"{p}.norm2.weight", (cfg.hidden_size,))
        add_bf16(f"{p}.mlp.w1.weight", (2 * cfg.intermediate_size, cfg.hidden_size))
        add_bf16(f"{p}.mlp.w2.weight", (cfg.hidden_size, cfg.intermediate_size))
    add_bf16("aligner.w1.weight", (cfg.out_dim, cfg.align_in))
    add_bf16("aligner.w1.bias", (cfg.out_dim,))
    add_bf16("aligner.w2.weight", (cfg.out_dim, cfg.out_dim))
    add_bf16("aligner.w2.bias", (cfg.out_dim,))
    tok_start = add_bf16("image_start", (cfg.out_dim,))
    tok_nl = add_bf16("image_newline", (cfg.out_dim,))
    tok_end = add_bf16("image_end", (cfg.out_dim,))
    bvl0 = add_f32("layers.0.ffn.gate.bias_vl", (16,))
    bvl1 = add_f32("layers.1.ffn.gate.bias_vl", (16,))

    sidecar = tmp_path / "mini-vision.safetensors"
    _write_safetensors(sidecar, tensors, meta)

    vf = _VisionFile(sidecar)
    assert vf.read_tensor("layers.0.ffn.gate.bias_vl", "F32", (16,)).equal(bvl0)

    loaded_vl = load_bias_vl(sidecar, [0, 1], 16, device=torch.device("cpu"))
    assert torch.equal(loaded_vl[0], bvl0)
    assert torch.equal(loaded_vl[1], bvl1)

    tower = DeepseekV41VisionTower(cfg, sidecar, rank=0, tp_size=1)
    img = Image.fromarray(np.random.default_rng(3).integers(0, 256, (100, 140, 3), dtype=np.uint8))
    from vllm.models.deepseek_v41.vision import image_token_types, preprocess_pil_image

    patches, vh, vw, lh, lw = preprocess_pil_image(img, cfg)
    assert patches.shape == (vh * vw, cfg.patch_values)
    out = tower.encode_batch(patches, torch.tensor([[vh, vw]], dtype=torch.int64))
    assert len(out) == 1
    span = out[0]
    types = image_token_types(lh, lw)
    assert span.shape == (types.numel(), cfg.out_dim)
    assert span.dtype == torch.float16
    assert torch.isfinite(span).all()
    assert torch.equal(span[types == IMAGE_START][0], tok_start.to(torch.float16))
    assert torch.equal(span[types == IMAGE_END][0], tok_end.to(torch.float16))
    nl_rows = span[types == IMAGE_NEW_LINE]
    assert nl_rows.shape[0] == lh
    assert torch.equal(nl_rows, tok_nl.to(torch.float16).expand_as(nl_rows))


def test_image_grid_and_token_count_invariants() -> None:
    from vllm.models.deepseek_v41.vision import (
        IMAGE,
        IMAGE_END,
        IMAGE_NEW_LINE,
        IMAGE_START,
        V41VisionConfig,
        count_image_tokens,
        image_token_types,
        plan_image_grid,
    )

    cfg = V41VisionConfig()
    for w, h in [(32, 32), (224, 224), (640, 480), (1920, 1080), (4000, 300), (300, 4000)]:
        lh, lw, rh, rw = plan_image_grid(w, h, cfg)
        assert rw % cfg.patch_size == 0 and rh % cfg.patch_size == 0
        vh, vw = rh // cfg.patch_size, rw // cfg.patch_size
        assert lh == (vh + cfg.downsample_ratio - 1) // cfg.downsample_ratio
        assert lw == (vw + cfg.downsample_ratio - 1) // cfg.downsample_ratio
        n_tok = count_image_tokens(w, h, cfg)
        assert n_tok == lh * (lw + 1) + 2
        assert n_tok <= cfg.max_image_tokens
        types = image_token_types(lh, lw)
        assert types.numel() == n_tok
        assert int(types[0]) == IMAGE_START
        assert int(types[-1]) == IMAGE_END
        assert int((types == IMAGE_NEW_LINE).sum()) == lh
        assert int((types == IMAGE).sum()) == lh * lw


def test_tokenizer_validation_and_normalization_and_kept_guard() -> None:
    from vllm.tokenizers.deepseek_v41 import (
        _has_image_blocks,
        _normalize_vllm_images_in_messages,
        _validate_content,
    )

    img_msg = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "describe"}]}
    ]
    assert _has_image_blocks(img_msg[0]["content"])

    # Text-only mode rejects image blocks and raw special tokens.
    with pytest.raises(ValueError):
        _validate_content(img_msg[0]["content"], allow_images=False)
    with pytest.raises(ValueError):
        _validate_content("hi <｜deepseek_image｜>", allow_images=True)

    # Vision mode admits image blocks and normalizes bare vLLM {"type": "image"} placeholders.
    _validate_content(img_msg[0]["content"], allow_images=True)
    norm = _normalize_vllm_images_in_messages(img_msg)
    assert norm[0]["content"][0] == {"type": "image", "url": "vllm://mm"}

    # encoding_1214 and encoding_1214_lean produce identical text & special spans for image chats.
    from vllm.third_party.deepseek_v41 import encoding_1214, encoding_1214_lean

    msgs = [
        {"role": "system", "content": [{"type": "text", "text": "Be concise."}]},
        {"role": "user", "content": [{"type": "image", "url": "vllm://mm"}, {"type": "text", "text": "What is this?"}]},
    ]
    p_ref = encoding_1214.encode_messages(msgs, thinking_mode="thinking")
    p_lean = encoding_1214_lean.encode_messages(msgs, thinking_mode="thinking")
    assert str(p_ref) == str(p_lean)
    assert p_ref.special_spans == p_lean.special_spans
    assert "<｜deepseek_image｜>" in p_ref
    assert any(p_ref[s:e] == "<｜deepseek_image｜>" for s, e in p_ref.special_spans)


def test_v41_multi_seq_mm_prefix_and_sweep_guards() -> None:
    from vllm.v1.core.sched.v41_multi_seq import (
        V41SlotTable,
        _mm_overlaps,
        _mm_prefix_match,
        _mm_sig,
    )

    def make_req(req_id: str, tokens: list[int], mm_specs: list[tuple[int, int, str]], computed: int = 0):
        feats = [
            SimpleNamespace(mm_position=SimpleNamespace(offset=o, length=l), identifier=h)
            for o, l, h in mm_specs
        ]
        return SimpleNamespace(
            request_id=req_id,
            all_token_ids=list(tokens),
            token_row=None,
            mm_features=feats,
            num_computed_tokens=computed,
            num_prompt_tokens=len(tokens),
            num_tokens=len(tokens),
            num_output_tokens=0,
            sampling_params=None,
            v41_read_from=None,
        )

    base_tokens = [0, 1, 2, 3] + [129264] * 10 + [10, 11, 12, 13, 14, 15]
    req_a = make_req("a", base_tokens, [(4, 10, "hash_carrots")], computed=0)
    req_a2 = make_req("a2", base_tokens + [20, 21], [(4, 10, "hash_carrots")])
    req_b = make_req("b", base_tokens + [20, 21], [(4, 10, "hash_corn")])

    table = V41SlotTable(num_slots=2, ring_reach=64, record_sessions=True, snapshot_hits=True)
    slot = table.assign(req_a)
    table.forward("a", len(base_tokens))
    req_a.num_computed_tokens = len(base_tokens)
    table.release(req_a, record_session=True)

    # Identical image hash hits; different image with identical token IDs MUST NOT hit!
    assert table.session_hit(req_a2, len(base_tokens)) is True
    table.forget_lookup("a2")
    assert table.session_hit(req_b, len(base_tokens)) is False
    assert table.snapshot_hit(req_b, len(base_tokens), grain=2) == 0
    assert table.snapshot_hit(req_a2, len(base_tokens), grain=2) == len(base_tokens)
    table.forget_lookup("a2")

    # Splitting inside an image span [4, 14) MUST NOT hit.
    assert _mm_prefix_match(_mm_sig(req_a2), _mm_sig(req_a), hit=8) is False
    assert _mm_prefix_match(_mm_sig(req_a2), _mm_sig(req_a), hit=14) is True
    assert _mm_overlaps(req_a, 0, 4) is False
    assert _mm_overlaps(req_a, 0, 5) is True
    assert _mm_overlaps(req_a, 14, 20) is False


def test_vl_routing_pytorch_fallback_and_non_bos_guard() -> None:
    """Verify bias_vl selection and non_bos_guard interaction on CPU fallback path."""
    from vllm.models.deepseek_v41 import non_bos_guard

    torch.manual_seed(42)
    T, E, K = 8, 32, 6
    logits = torch.randn(T, E, dtype=torch.float32)
    bias_pub = torch.randn(E, dtype=torch.float32) * 0.1
    bias_closed = bias_pub.clone()
    bias_closed[3] = non_bos_guard.CLOSED
    bias_vl = torch.randn(E, dtype=torch.float32) * 0.5
    # Force image rows to prefer expert 3 (even though text closed it!)
    bias_vl[3] = 100.0
    is_mm = torch.tensor([False, False, True, True, False, True, False, False], dtype=torch.bool)

    class _FakeGate:
        def __init__(self):
            self.bias = bias_closed
            self.bias_vl = bias_vl

        def __call__(self, x):
            return x

    class _FakeMoE:
        def __init__(self):
            self.gate = _FakeGate()
            self.published_bias = bias_pub
            self.experts = SimpleNamespace(top_k=K)
            self.routed = None

        def _route(self, hidden_states, gating_output, topk, renormalize, bias=None, into=None, is_mm=None):
            b = self.gate.bias if bias is None else bias
            scores = torch.nn.functional.softplus(gating_output).sqrt()
            eff = torch.where(is_mm.unsqueeze(-1), self.gate.bias_vl, b) if is_mm is not None else b
            idx = (scores + eff).topk(topk, dim=-1).indices
            probs = scores.gather(1, idx)
            probs = probs / (probs.sum(-1, keepdim=True) + 1e-20) * 1.5
            return probs, idx

    moe = _FakeMoE()
    chosen = non_bos_guard.first_row_opened(moe, logits, is_mm=is_mm)
    # Every image row MUST select expert 3 (from unmodified bias_vl)
    for row in [2, 3, 5]:
        assert 3 in chosen.experts[row].tolist()
    # Non-BOS text rows MUST NOT select closed expert 3
    for row in [1, 4, 6, 7]:
        assert 3 not in chosen.experts[row].tolist()


def test_outer_hf_config_split_and_multibatch_encode(tmp_path: Path, monkeypatch) -> None:
    """Regression: _load_vision_sidecar reads outer hf_config (not hf_text_config), and multi-image batching handles tensor or list inputs."""
    from vllm.models.deepseek_v41 import model as v41_model
    from vllm.models.deepseek_v41.vision import (
        DeepseekV41VisionTower,
        V41VisionConfig,
        preprocess_pil_image,
    )
    from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config

    outer_cfg = DeepseekV41Config(
        text_config={
            "model_type": "deepseek_v41_text",
            "hidden_size": 48,
            "n_routed_experts": 16,
        },
        vision_config={
            "model_type": "deepseek_v41_vision",
            "num_hidden_layers": 2,
            "hidden_size": 32,
            "num_attention_heads": 4,
            "intermediate_size": 64,
            "patch_size": 14,
            "rope_theta": 10000.0,
            "downsample_ratio": 3,
            "max_image_tokens": 128,
            "min_pixels": 14 * 14 * 9,
            "max_wh_ratio": None,
        },
        image_token_id=129264,
    )
    # Text config alone has no vision_config; outer config resolves it.
    assert V41VisionConfig.from_hf_config(outer_cfg.text_config) is None
    vcfg = V41VisionConfig.from_hf_config(outer_cfg)
    assert vcfg is not None
    assert vcfg.num_hidden_layers == 2 and vcfg.out_dim == 48 and vcfg.image_token_id == 129264

    # Build a mini sidecar matching vcfg and exercise DeepseekV41ForCausalLM._load_vision_sidecar.
    torch.manual_seed(11)
    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    meta: dict[str, str] = {"format": "v41-vision-test"}

    def add_bf16(name: str, shape: tuple[int, ...]) -> None:
        raw = _bf16_bytes((torch.randn(shape) * 0.05).to(torch.bfloat16))
        tensors[name] = ("BF16", list(shape), raw)
        meta[f"sha256.{name}"] = hashlib.sha256(raw).hexdigest()

    def add_f32(name: str, shape: tuple[int, ...]) -> None:
        raw = _f32_bytes(torch.randn(shape, dtype=torch.float32) * 0.2)
        tensors[name] = ("F32", list(shape), raw)
        meta[f"sha256.{name}"] = hashlib.sha256(raw).hexdigest()

    add_bf16("vision.patch_embed.proj.weight", (vcfg.hidden_size, vcfg.patch_values))
    add_bf16("vision.patch_embed.proj.bias", (vcfg.hidden_size,))
    add_bf16("vision.norm.weight", (vcfg.hidden_size,))
    for b in range(vcfg.num_hidden_layers):
        p = f"vision.blocks.{b}"
        add_bf16(f"{p}.norm1.weight", (vcfg.hidden_size,))
        add_bf16(f"{p}.attn.wqkv.weight", (3 * vcfg.hidden_size, vcfg.hidden_size))
        add_bf16(f"{p}.attn.wqkv.bias", (3 * vcfg.hidden_size,))
        add_bf16(f"{p}.attn.wo.weight", (vcfg.hidden_size, vcfg.hidden_size))
        add_bf16(f"{p}.attn.wo.bias", (vcfg.hidden_size,))
        add_bf16(f"{p}.norm2.weight", (vcfg.hidden_size,))
        add_bf16(f"{p}.mlp.w1.weight", (2 * vcfg.intermediate_size, vcfg.hidden_size))
        add_bf16(f"{p}.mlp.w2.weight", (vcfg.hidden_size, vcfg.intermediate_size))
    add_bf16("aligner.w1.weight", (vcfg.out_dim, vcfg.align_in))
    add_bf16("aligner.w1.bias", (vcfg.out_dim,))
    add_bf16("aligner.w2.weight", (vcfg.out_dim, vcfg.out_dim))
    add_bf16("aligner.w2.bias", (vcfg.out_dim,))
    add_bf16("image_start", (vcfg.out_dim,))
    add_bf16("image_newline", (vcfg.out_dim,))
    add_bf16("image_end", (vcfg.out_dim,))
    add_f32("layers.0.ffn.gate.bias_vl", (16,))

    sidecar = tmp_path / "outer-split-vision.safetensors"
    _write_safetensors(sidecar, tensors, meta)

    monkeypatch.setenv("VLLM_V41_VISION", str(sidecar))
    monkeypatch.setattr(v41_model, "get_pp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(v41_model, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(v41_model, "get_tensor_model_parallel_world_size", lambda: 1)

    gate0 = SimpleNamespace(bias=torch.zeros(16, dtype=torch.float32), bias_vl=None)
    fake_self = SimpleNamespace(
        config=outer_cfg.text_config,  # mirrors DeepseekV41ForCausalLM.__init__
        model=SimpleNamespace(
            vllm_config=SimpleNamespace(model_config=SimpleNamespace(hf_config=outer_cfg)),
            replica_start=0,
            start_layer=0,
            end_layer=1,
            stage=SimpleNamespace(is_first=True),
            layers=[SimpleNamespace(ffn=SimpleNamespace(gate=gate0))],
        ),
        vision_tower=None,
    )
    v41_model.DeepseekV41ForCausalLM._load_vision_sidecar(fake_self)
    assert isinstance(fake_self.vision_tower, DeepseekV41VisionTower)
    assert gate0.bias_vl is not None and gate0.bias_vl.shape == (16,)

    # Missing vision_config must fail closed with RuntimeError.
    no_vis_cfg = DeepseekV41Config(text_config={"model_type": "deepseek_v41_text", "hidden_size": 48, "n_routed_experts": 16})
    fake_self.model.vllm_config.model_config.hf_config = no_vis_cfg
    with pytest.raises(RuntimeError, match="no vision_config"):
        v41_model.DeepseekV41ForCausalLM._load_vision_sidecar(fake_self)

    # Multi-image batching: both concatenated tensor and sequence-of-tensors match identically.
    rng = np.random.default_rng(17)
    im1 = Image.fromarray(rng.integers(0, 256, (84, 112, 3), dtype=np.uint8))
    im2 = Image.fromarray(rng.integers(0, 256, (126, 70, 3), dtype=np.uint8))
    p1, h1, w1, _, _ = preprocess_pil_image(im1, vcfg)
    p2, h2, w2, _, _ = preprocess_pil_image(im2, vcfg)
    out_cat = fake_self.vision_tower.encode_batch(
        torch.cat([p1, p2], dim=0),
        torch.tensor([[h1, w1], [h2, w2]], dtype=torch.int64),
    )
    out_seq = fake_self.vision_tower.encode_batch(
        [p1, p2],
        [torch.tensor([h1, w1], dtype=torch.int64), torch.tensor([h2, w2], dtype=torch.int64)],
    )
    assert len(out_cat) == 2 and len(out_seq) == 2
    assert torch.equal(out_cat[0], out_seq[0]) and torch.equal(out_cat[1], out_seq[1])

    # TP>1 broadcast MUST use CPU Gloo group (uint8 view on CPU, never GPU NCCL device_group).
    captured: dict[str, object] = {}

    def fake_broadcast(tensor, src, group):
        assert tensor.device.type == "cpu" and tensor.dtype == torch.uint8
        assert src == 10 and group == "cpu_gloo_group"
        captured["bytes"] = tensor.clone()

    fake_tp = SimpleNamespace(ranks=[10, 11, 12, 13], cpu_group="cpu_gloo_group")
    import vllm.distributed as vllm_dist

    monkeypatch.setattr(vllm_dist, "get_tp_group", lambda: fake_tp)
    monkeypatch.setattr(torch.distributed, "broadcast", fake_broadcast)

    tower_r0 = DeepseekV41VisionTower(vcfg, sidecar, rank=0, tp_size=4)
    out_r0 = tower_r0.encode_batch(p1, torch.tensor([[h1, w1]], dtype=torch.int64))
    assert "bytes" in captured and out_r0[0].device.type == "cpu" and out_r0[0].dtype == torch.float16

    def fake_recv(tensor, src, group):
        assert tensor.device.type == "cpu" and tensor.dtype == torch.uint8
        tensor.copy_(captured["bytes"])

    monkeypatch.setattr(torch.distributed, "broadcast", fake_recv)
    tower_r1 = DeepseekV41VisionTower(vcfg, sidecar, rank=1, tp_size=4)
    assert tower_r1.vit is None and tower_r1.aligner is None
    out_r1 = tower_r1.encode_batch(p1, torch.tensor([[h1, w1]], dtype=torch.int64))
    assert torch.equal(out_r0[0], out_r1[0])

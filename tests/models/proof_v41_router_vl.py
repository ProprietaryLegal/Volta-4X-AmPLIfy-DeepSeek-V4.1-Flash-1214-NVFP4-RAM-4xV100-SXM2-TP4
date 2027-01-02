#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SM70 kernel proof for V4.1 VL routing (`route_topk` with `bias_vl` + `is_mm`).

Follows LLM-README.md proof discipline:
  1. Compares `_route` and `_route_fast` (with `HAS_VL=True` and `HAS_VL=False`)
     against an independent FP32 PyTorch reference oracle matching DeepSeek-V4.1's
     exact top-k selection (`sqrt(softplus(logits)) + where(is_mm, bias_vl, bias)`,
     lowest-index tie-break, unbiased weights normalized and scaled by 1.5).
  2. Exercises row counts 1, 6 (with and without `live` bound!), 7, 17, 64, 266,
     1024, 4092, plus `into=` contiguous output buffers (`VLLM_V41_TURN_GATE_LEAN`).
  3. Verifies bitwise invariance of the text-only (`is_mm=None`) path against
     `is_mm=all_false`.
  4. Includes a deliberate negative control (`--corrupt`) that ignores `bias_vl`
     on image rows and MUST fail at a live element.
  5. Safe to run under `compute-sanitizer --tool memcheck --error-exitcode 17`.
"""

from __future__ import annotations

import argparse
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from vllm.model_executor.kernels.mhc.deepseek_v41_router import route_topk


def ref_route_topk(
    logits: torch.Tensor,
    bias: torch.Tensor,
    bias_vl: torch.Tensor | None,
    is_mm: torch.Tensor | None,
    top_k: int = 6,
    scale: float = 1.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent FP32 reference oracle with explicit lowest-index tie break."""
    g = logits.float().cpu()
    b_txt = bias.float().cpu()
    soft = torch.where(g > 20.0, g, torch.log1p(torch.exp(g.clamp(max=20.0))))
    score = torch.sqrt(soft)
    if is_mm is not None and bias_vl is not None:
        b = torch.where(is_mm.cpu().unsqueeze(-1), bias_vl.float().cpu(), b_txt)
    else:
        b = b_txt.unsqueeze(0).expand_as(score)
    key = score + b

    T, E = key.shape
    chosen = torch.empty((T, top_k), dtype=torch.int64)
    vals = torch.empty((T, top_k), dtype=torch.float32)
    work = key.clone()
    for j in range(top_k):
        best = work.max(dim=-1, keepdim=True).values
        # Lowest expert index on exact ties
        tie_mask = work == best
        idx = tie_mask.to(torch.int64).argmax(dim=-1)
        chosen[:, j] = idx
        vals[:, j] = score[torch.arange(T), idx]
        work[torch.arange(T), idx] = float("-inf")
    total = vals.sum(dim=-1, keepdim=True)
    probs = vals / (total + 1e-20) * scale
    return probs, chosen


def make_masks(tokens: int, device: torch.device) -> list[tuple[str, torch.Tensor]]:
    masks: list[tuple[str, torch.Tensor]] = [
        ("all_text", torch.zeros(tokens, dtype=torch.bool, device=device)),
        ("all_image", torch.ones(tokens, dtype=torch.bool, device=device)),
    ]
    if tokens >= 2:
        alt = (torch.arange(tokens, device=device) % 2) == 1
        masks.append(("alternating", alt))
        span = torch.zeros(tokens, dtype=torch.bool, device=device)
        lo = tokens // 4
        hi = max(lo + 1, (3 * tokens) // 4)
        span[lo:hi] = True
        masks.append(("mid_span", span))
        edges = torch.zeros(tokens, dtype=torch.bool, device=device)
        edges[0] = True
        edges[-1] = True
        masks.append(("edges", edges))
    return masks


def check_case(
    name: str,
    logits: torch.Tensor,
    bias: torch.Tensor,
    bias_vl: torch.Tensor,
    is_mm: torch.Tensor,
    *,
    fast: bool,
    use_into: bool = False,
    live=None,
    corrupt: bool = False,
) -> None:
    T = logits.shape[0]
    ref_probs, ref_ids = ref_route_topk(logits, bias, bias_vl, is_mm)
    passed_bias_vl = bias if corrupt else bias_vl

    into = None
    if use_into:
        id_dt = torch.int32 if fast else torch.int64
        into = (
            torch.full((T, 6), -999.0, dtype=torch.float32, device=logits.device),
            torch.full((T, 6), -999, dtype=id_dt, device=logits.device),
        )

    got_probs, got_ids = route_topk(
        logits,
        bias,
        top_k=6,
        scale=1.5,
        fast=fast,
        live=live,
        into=into,
        bias_vl=passed_bias_vl,
        is_mm=is_mm,
    )
    torch.cuda.synchronize()

    got_ids_cpu = got_ids.cpu().to(torch.int64)
    got_probs_cpu = got_probs.cpu()
    if not torch.equal(got_ids_cpu, ref_ids):
        diff_rows = (got_ids_cpu != ref_ids).any(dim=-1).nonzero(as_tuple=False).flatten()
        r0 = int(diff_rows[0])
        raise AssertionError(
            f"{name}: expert id mismatch on {len(diff_rows)}/{T} rows "
            f"(first row={r0}, is_mm={bool(is_mm[r0])}): "
            f"got={got_ids_cpu[r0].tolist()} ref={ref_ids[r0].tolist()}"
        )
    max_diff = (got_probs_cpu - ref_probs).abs().max().item()
    if max_diff > 1e-6:
        raise AssertionError(f"{name}: prob max_abs_diff={max_diff:.3e} > 1e-6")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corrupt", action="store_true", help="Negative control: ignore bias_vl (must fail)")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("CUDA device required for proof_v41_router_vl.py", file=sys.stderr)
        return 2

    device = torch.device("cuda", 0)
    torch.manual_seed(1214)

    # Bias vectors with strong divergence between text and vision routing, plus a closed BOS expert.
    bias = torch.randn(384, dtype=torch.float32, device=device) * 0.3
    bias[7] = -10000.0  # simulated non_bos_guard closed expert
    bias_vl = torch.randn(384, dtype=torch.float32, device=device) * 0.3
    bias_vl[7] = 1.25  # image rows MUST still be able to pick expert 7

    # Mock LiveRows (drafts=0 during prefill) to verify 6-row eager VL steps don't crash or ignore bias_vl.
    live = SimpleNamespace(
        input_ids=torch.zeros(6, dtype=torch.int32, device=device),
        drafts=torch.zeros(1, dtype=torch.int32, device=device),
        dead=-1,
    )

    counts = [1, 6, 7, 17, 64, 266, 1024, 4092]
    checked = 0
    for tokens in counts:
        logits = torch.randn(tokens, 384, dtype=torch.float32, device=device) * 1.5
        # Inject an exact tie on row 0 (between experts 10 and 20) to verify deterministic tie-break.
        logits[0, 10] = 2.0
        logits[0, 20] = 2.0
        bias_tie = bias.clone()
        bias_vl_tie = bias_vl.clone()
        bias_tie[10] = bias_tie[20] = 0.5
        bias_vl_tie[10] = bias_vl_tie[20] = 0.5

        for mask_name, is_mm in make_masks(tokens, device):
            for fast in (True, False):
                use_live = live if (tokens == 6 and fast) else None
                check_case(
                    f"T={tokens}/{mask_name}/fast={fast}",
                    logits,
                    bias_tie,
                    bias_vl_tie,
                    is_mm,
                    fast=fast,
                    use_into=fast and mask_name == "mid_span",
                    live=use_live,
                    corrupt=args.corrupt and bool(is_mm.any()),
                )
                checked += 1

        # Bitwise invariance check: text-only (is_mm=None) == all_false mask
        if not args.corrupt:
            all_false = torch.zeros(tokens, dtype=torch.bool, device=device)
            for fast in (True, False):
                p0, i0 = route_topk(logits, bias, top_k=6, scale=1.5, fast=fast)
                p1, i1 = route_topk(
                    logits, bias, top_k=6, scale=1.5, fast=fast, bias_vl=bias_vl, is_mm=all_false
                )
                torch.cuda.synchronize()
                assert torch.equal(i0, i1), f"T={tokens} fast={fast}: ids differed from text-only"
                assert torch.equal(p0, p1), f"T={tokens} fast={fast}: probs differed from text-only"
                checked += 1

    print(f"PASS: proof_v41_router_vl verified {checked} cases (corrupt={args.corrupt})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

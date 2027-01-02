# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 model state for Model Runner V2.

V4.1 keeps private per-sequence state on its first pipeline stage (the Engram
hash history and the ratio-2 compressor states). The V1 runner commits that
state after every forward; this model state does the same through the MRV2
hooks, so the model code is unchanged:

* ``prepare_attn`` passes the per-request prefill flag that ``V41CacheBuilder``
  copies into its shared device flag, and marks capture and dummy batches as
  dummy (the builder then writes False), as the V1 runner does.
* ``add_request`` rewinds a same-session prefix hit (``model.restore_prefix``,
  which also resets the PP stage-1 commit protocol) and resets that protocol
  for a request that starts at position 0.
* ``postprocess_state`` commits the sampled counts
  (``model.commit_speculative_state``). On a first stage that is not the last
  this is the "sampled counts arrived" path of ``pp_commit.StageCommit``
  (``take_sampled``); on the last stage of PP2 the model ignores it; with PP1
  it is the commit itself, and a prefill chunk selects its full length on the
  device.
* The runner calls ``pp_before_forward`` / ``pp_after_forward`` on a first
  stage that is not the last (``model_runner.py``).

With ``VLLM_V41_SNAPSHOT_HIT=1`` it also keeps one ``RingTrack`` per slot
(vllm/v1/core/sched/v41_multi_seq.py), fed with every request start and every
executed forward. It copies the slot's window rings to host memory right
after the forward that ends a request's prompt, and copies them back when a
request starts where only that snapshot holds the rows before it. A start
that neither the live rings nor the snapshot covers raises: the scheduler
ran the same arithmetic and must never have admitted it.

It also keeps the per-request inputs of V4.1 coupled drafts
(``VLLM_V41_COUPLED_DRAFTS``): the stream key on the device and a host copy of
the temperature, which the speculator reads without a sync.
"""

import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field
from functools import cached_property
from importlib import import_module
from typing import Any, Protocol, cast

import numpy as np
import torch
import torch.nn as nn

from vllm import envs
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_pp_group, get_tensor_model_parallel_rank
from vllm.distributed.ec_transfer import has_ec_transfer
from vllm.distributed.kv_transfer import has_kv_transfer_group
from vllm.logger import init_logger
from vllm.models.deepseek_v41 import card_limit, known_rows, last_rows, read_half, sweep
from vllm.models.deepseek_v41.non_bos_guard import BOS
from vllm.models.deepseek_v41.rings_beside import SWITCH as RINGS_BESIDE
from vllm.models.deepseek_v41.run_ahead import prompt_step, runs_ahead, wanted
from vllm.sampling_params import SamplingType
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.core.sched.v41_multi_seq import (
    SNAPSHOT_HIT_KNOB,
    RingPath,
    RingTrack,
    rounds_ahead,
    snapshot_hit_requested,
)
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.attn_utils import build_attn_metadata
from vllm.v1.worker.gpu.buffer_utils import async_copy_to_gpu
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.mm.encoder_runner import EncoderRunner
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.utils import AttentionGroup

logger = init_logger(__name__)

V41_MODEL_TYPE = "deepseek_v41_text"


class _SkipCounter(Protocol):
    def step(
        self, skipped: bool, req_ids: list[str], num_scheduled: list[int]
    ) -> list[str]: ...


class _SkipHelpers(Protocol):
    """The deployed V1 helper contract (BASECHECK verifies its source)."""

    KNOB: str
    skip_step: Callable[[Iterable[int], Iterable[int], Iterable[int], int], bool]
    SkipCounter: Callable[[], _SkipCounter]

    def static_block_reasons(
        self,
        *,
        pooling: bool,
        spec_method: str | None,
        kv_transfer: bool,
        ec_transfer: bool,
    ) -> list[str]: ...

    def step_block_reasons(
        self,
        *,
        prompt_logprobs: bool,
        routed_experts: bool,
    ) -> list[str]: ...


@dataclass
class _PrefillSkip:
    """One owner for the runtime binding, block reasons and V1 accounting."""

    rows: int
    bind: Callable[[bool], None]
    helpers: _SkipHelpers
    pooling: bool
    spec_method: str | None
    report: bool
    counter: _SkipCounter
    logged: set[str] = field(default_factory=set)

    @cached_property
    def static_reasons(self) -> list[str]:
        # KV transfer initializes after load_model. Like V1, query it at the
        # first runtime plan, not while constructing the model state.
        return self.helpers.static_block_reasons(
            pooling=self.pooling,
            spec_method=self.spec_method,
            kv_transfer=has_kv_transfer_group(),
            ec_transfer=has_ec_transfer(),
        )

    def plan(
        self,
        batch: InputBatch,
        prompt: list[int],
        *,
        prompt_logprobs: bool,
        routed_experts: bool,
        cut: last_rows.Cut | None = None,
    ) -> tuple[bool, last_rows.Cut | None]:
        """Whether the step stops behind the last KV source, and else what
        VLLM_V41_LAST_ROWS' ``cut`` leaves of the layers after it."""
        reasons = self.static_reasons or self.helpers.step_block_reasons(
            prompt_logprobs=prompt_logprobs, routed_experts=routed_experts
        )
        for reason in reasons:
            if reason not in self.logged:
                self.logged.add(reason)
                if self.report:
                    logger.info(
                        "%s: skip disabled (%s); logged once.",
                        self.helpers.KNOB,
                        reason,
                    )
        n = batch.num_reqs
        scheduled = batch.num_scheduled_tokens[:n].tolist()
        skip = not reasons and (
            (cut is not None and cut.skips)
            or self.helpers.skip_step(
                batch.num_computed_tokens_np[:n].tolist(), scheduled, prompt, self.rows
            )
        )
        if self.report:
            for line in self.counter.step(skip, batch.req_ids[:n], scheduled):
                logger.info("%s: %s", self.helpers.KNOB, line)
        return skip, None if skip or reasons else cut


def is_deepseek_v41(vllm_config: VllmConfig) -> bool:
    model_config = vllm_config.model_config
    text_config = getattr(model_config, "hf_text_config", None)
    return getattr(text_config, "model_type", None) == V41_MODEL_TYPE


def _language_model(model: nn.Module) -> nn.Module:
    get_language_model = getattr(model, "get_language_model", None)
    return get_language_model() if callable(get_language_model) else model


@dataclass
class V41AttnMetadata(ModelSpecificAttnMetadata):
    """The per-request prefill flag (CPU bool), read by V41CacheBuilder."""

    is_prefilling: torch.Tensor

    def get_extra_common_attn_kwargs(
        self,
        kv_cache_group_id: int,
        num_reqs: int,
    ) -> dict[str, Any]:
        return {"is_prefilling": self.is_prefilling[:num_reqs]}


class V41CpuEncoderRunner(EncoderRunner):
    """Zero-VRAM EncoderRunner for DeepSeek-V4.1 CPU-offloaded vision.

    Differs from ``EncoderRunner`` in two ways:
    1. Allocates NO permanent GPU ``inputs_embeds`` buffer (saves 40 MiB/card).
    2. Batches multimodal kwargs on CPU so ViT execution runs on rank-0 CPU and
       cached encoder outputs stay in host RAM as FP16 tensors.
    """

    def __init__(
        self,
        model: Any,
        max_num_tokens: int,
        hidden_size: int,
        encoder_cache: EncoderCache,
        dtype: torch.dtype,
        device: torch.device,
        max_batch_size: int = 0,
    ):
        self.model = model
        self.max_num_tokens = max_num_tokens
        self.hidden_size = hidden_size
        self.encoder_cache = encoder_cache
        self.dtype = dtype
        self.device = device
        self.max_batch_size = max_batch_size
        self.inputs_embeds = None  # type: ignore[assignment]

    @torch.inference_mode()
    def execute_mm_encoder(self, mm_kwargs):
        from vllm.multimodal.utils import group_and_batch_mm_kwargs
        from vllm.v1.worker.utils import sanity_check_mm_encoder_outputs

        encoder_outputs: list[torch.Tensor] = []
        for _modality, num_items, mm_kwargs_batch in group_and_batch_mm_kwargs(
            mm_kwargs,
            device=torch.device("cpu"),
            pin_memory=False,
            max_batch_size=self.max_batch_size,
        ):
            batch_outputs = self.model.embed_multimodal(**mm_kwargs_batch)
            sanity_check_mm_encoder_outputs(batch_outputs, expected_num_items=num_items)
            encoder_outputs.extend(batch_outputs)
        return encoder_outputs

    @torch.inference_mode()
    def get_inputs_embeds(
        self,
        input_ids: torch.Tensor,
        mm_embeds: list[torch.Tensor],
        is_mm_embed: torch.Tensor,
    ) -> torch.Tensor:
        return self.model.embed_input_ids(
            input_ids, multimodal_embeddings=mm_embeds, is_multimodal=is_mm_embed
        )


class DeepseekV41ModelState(DefaultModelState):
    v41_multi_seq: bool = False
    # VLLM_V41_MULTI_ROWS: (slot, row) pairs for the next multi-row commit;
    # set by the MULTI_SEQ adapter, consumed by postprocess_state.
    group_commit: tuple[tuple[int, int], ...] | None = None
    # This step's multi-request plan (group_step.StepPlan) or None; set by
    # the MULTI_SEQ adapter, read by the DSpark speculator.
    group_plan: Any = None
    # VLLM_V41_STORE / VLLM_V41_STORE_DUMP (store_worker.StoreWorker), set by
    # the MULTI_SEQ adapter at its first step; None with both off.
    v41_store_worker: Any = None
    # VLLM_V41_TWICE (think_twice_round.ThinkTwiceRounds), set by the MULTI_SEQ
    # adapter on the last stage; told where a request goes on from.
    twice: Any = None
    # VLLM_V41_SHADOW, once: the next sampled count goes here and not to the
    # model, because the round behind it is on the card already.
    late_commit: Callable[[torch.Tensor], None] | None = None
    # VLLM_V41_CARD_LIMIT_MIB (card_limit.Watch), set by the runner at the end of
    # warm-up; and the length of a prompt that ended in this step, until it is told.
    card_watch: card_limit.Watch | None = None
    _prompt_over: int | None = None

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ):
        # Pass encoder_cache=None to DefaultModelState so it never allocates a
        # permanent 40 MiB GPU inputs_embeds buffer; install V41CpuEncoderRunner
        # below when vision is enabled.
        super().__init__(vllm_config, model, None, device)
        if self.rope_state is not None:
            raise ValueError(
                "DeepSeek-V4.1 under Model Runner V2 expects 1D positions; got M-RoPE."
            )
        if encoder_cache is not None:
            if not envs.VLLM_V41_VISION:
                raise ValueError(
                    "DeepSeek-V4.1 received multimodal encoder_cache without VLLM_V41_VISION."
                )
            self.supports_mm_inputs = True
            self.encoder_cache = encoder_cache
            self.encoder_runner = V41CpuEncoderRunner(
                model=self.model,
                max_num_tokens=self.max_num_tokens,
                hidden_size=self.inputs_embeds_size,
                encoder_cache=encoder_cache,
                dtype=self.dtype,
                device=self.device,
                max_batch_size=getattr(
                    self.model_config.multimodal_config, "mm_encoder_batch_size", 0
                ),
            )
        if vllm_config.kernel_config.tp_prefill_overlap_min_tokens > 0:
            raise ValueError(
                "DeepSeek-V4.1 under Model Runner V2 does not support "
                "tp_prefill_overlap_min_tokens > 0: its cache builder admits "
                "one request and one geometry per forward. Set it to 0."
            )
        language_model = _language_model(model)
        inner = getattr(language_model, "model", None)
        self._commit = getattr(language_model, "commit_speculative_state", None)
        self._commit_group = getattr(language_model, "commit_group", None)
        self._restore_prefix = getattr(language_model, "restore_prefix", None)
        if self._commit is None or self._restore_prefix is None or inner is None:
            raise ValueError(
                "DeepSeek-V4.1 under Model Runner V2 needs the model's "
                "commit_speculative_state and restore_prefix hooks."
            )
        # None unless this is a first stage that is not the last.
        self._stage_commit = getattr(inner, "stage_commit", None)
        # VLLM_V41_SNAPSHOT_HIT: one RingTrack per slot (made at the first
        # request: the slots are created after this state), else None.
        self._v41_inner = inner
        store = getattr(getattr(inner, "_v41_shared", None), "store", None)
        self._paged_store = store if getattr(store, "paged", False) else None
        self._snapshot_hit = snapshot_hit_requested()
        self._ring_tracks: list[RingTrack] | None = None
        self._ring_copies = [0, 0]  # snapshots, restores
        self._rings_beside = envs.VLLM_V41_RINGS_BESIDE
        if self._rings_beside and not self._snapshot_hit:
            raise ValueError(f"{RINGS_BESIDE}=1 requires {SNAPSHOT_HIT_KNOB}=1")
        # A stage that hands on has nothing more to do for this step; the last one samples and drafts first.
        self._rings_wait_for_drafts = self._rings_beside and inner.stage.is_last
        if self._snapshot_hit:
            logger.info(
                "%s=1 active (worker): ring snapshot after the forward that ends "
                "a prompt, restore when a request starts at a snapshot; a start "
                "outside both the live rings and the snapshot raises.",
                SNAPSHOT_HIT_KNOB,
            )
        self._run_ahead = wanted()
        # VLLM_V41_NON_BOS_GUARD: the model's binding, else None; which slots' texts begin with BOS.
        self._opens_bind: Callable[[bool], None] | None = (
            language_model.opens_text_bind if envs.VLLM_V41_NON_BOS_GUARD else None
        )
        self._is_mm_bind: Callable[[torch.Tensor | None], None] | None = (
            getattr(language_model, "is_mm_bind", None)
            if self.supports_mm_inputs
            else None
        )
        self._v41_is_mm_next: torch.Tensor | None = None
        self._bos_first = np.zeros(self.max_num_reqs, dtype=np.bool_)
        self._last_rows = last_rows.rule()
        self._bind_last_rows: Callable[[last_rows.Cut | None], None] | None = None
        if self._last_rows is not None:
            # The model refused its own configuration at construction already.
            if not self._snapshot_hit or int(getattr(inner, "_v41_skip_rows", 0)) <= 0:
                raise ValueError(
                    f"{last_rows.KNOB} needs {SNAPSHOT_HIT_KNOB}=1 and VLLM_V41_PREFILL_SKIP_ROWS"
                )
            self._bind_last_rows = language_model.last_rows_bind
        self._prefill_skip: _PrefillSkip | None = None
        self._prompt_logprobs = np.zeros(self.max_num_reqs, dtype=np.bool_)
        rows = int(getattr(inner, "_v41_skip_rows", 0))
        if rows > 0:
            bind = getattr(language_model, "prefill_skip_bind", None)
            if not callable(bind):
                raise ValueError(
                    "DeepSeek-V4.1 MRV2 prefill skip needs prefill_skip_bind."
                )
            # This dependency belongs to the deployed V1/model skip feature.
            # Import only when enabled; the original port predates that file.
            helpers = cast(
                _SkipHelpers, import_module("vllm.models.deepseek_v41.prefill_skip")
            )
            spec = vllm_config.speculative_config
            report = (
                get_pp_group().is_last_rank and get_tensor_model_parallel_rank() == 0
            )
            self._prefill_skip = _PrefillSkip(
                rows=rows,
                bind=bind,
                helpers=helpers,
                pooling=self.model_config.runner_type == "pooling",
                spec_method=spec.method if spec is not None else None,
                report=report,
                counter=helpers.SkipCounter(),
            )
            if getattr(inner, "_v41_skip_eligible", False):
                logger.info(
                    "%s=%d MRV2 skip active: per-forward prefill_skip_bind; "
                    "V1 static/step guards and chunk boundaries apply.",
                    helpers.KNOB,
                    rows,
                )

        # Coupled-draft inputs, indexed by request state index.
        self.keys_np = np.zeros(self.max_num_reqs, dtype=np.int64)
        self.keys_gpu = torch.zeros(self.max_num_reqs, dtype=torch.int64, device=device)
        self._keys_dirty = False
        # Host copy for the drafter's all-greedy check (the sampler, which
        # has its own, exists only on the last PP rank).
        self.temperature_np = np.zeros(self.max_num_reqs, dtype=np.float32)
        self._engine_seed = getattr(self.model_config, "seed", None) or 0
        logger.info(
            "DeepSeek-V4.1 Model Runner V2 state active: prefill flag through "
            "V4.1 attention metadata, sampled-count commit in postprocess_state, "
            "prefix restore on add_request (PP stage-1 commit protocol: %s).",
            "on" if self._stage_commit is not None else "not this stage",
        )

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        if read_half.ON and self._v41_inner.read_half is not None:
            # A read is one request's, even where the next one goes on at the very row at which a cancelled read
            # stopped. Its borrowed pages go back before this request's pages grow.
            self._v41_inner.read_half.bind(None)
        params = new_req_data.sampling_params
        # Every stage sees new/resumed requests, unlike the last-stage sampler.
        # Replacing this slot also clears the prior request's logprob flag.
        self._prompt_logprobs[req_index] = (
            params is not None and params.prompt_logprobs is not None
        )
        if self._opens_bind is not None:
            assert new_req_data.prefill_token_ids is not None
            self._bos_first[req_index] = new_req_data.prefill_token_ids[0] == BOS
        worker = self.v41_store_worker
        if self._paged_store is not None:
            # The runner has bound this slot. A restore copies the entire
            # saved prompt, which can extend beyond its aligned cache hit.
            if new_req_data.prefill_token_ids is None:
                raise ValueError("V4.1 KV pages require MRV2 prefill tokens")
            length = len(new_req_data.prefill_token_ids)
            op = new_req_data.v41_store_restore
            if op is not None:
                from vllm.v1.core.sched.v41_store import RestoreOp

                if not isinstance(op, RestoreOp):
                    raise TypeError("V4.1 KV pages require a RestoreOp")
                length = max(length, op.prompt_end)
            self._paged_store.start_request(length)
        live = False  # the request goes on from what the slot's rings hold now
        if self._snapshot_hit:
            if worker is None or not self._store_start(worker, new_req_data.req_id):
                live = self._ring_start(new_req_data.num_computed_tokens)
        if self.twice is not None:
            self.twice.starts(live)
        if new_req_data.num_computed_tokens > 0:
            # A same-session prefix hit (or a resumed request): rewind the
            # private state to the cached position. prefill_token_ids holds
            # the prompt plus any outputs of a resumed request.
            assert new_req_data.prefill_token_ids is not None
            self._restore_prefix(
                new_req_data.num_computed_tokens,
                new_req_data.prefill_token_ids,
                mm_features=new_req_data.mm_features,
            )
            if worker is not None:
                # VLLM_V41_STORE_DUMP: the start event, before the first forward.
                slot = self._ring_slots().current
                worker.started(
                    slot, self._ring_tracks[slot], new_req_data.req_id,
                    new_req_data.num_computed_tokens,
                )
        elif self._stage_commit is not None:
            # A forward armed for the previous request is dropped: this one
            # starts at position 0, which resets the device protocol.
            self._stage_commit.reset()

        params = new_req_data.sampling_params
        if params is None:
            self.temperature_np[req_index] = 0.0
            return
        from vllm.v1.spec_decode import coupled_draw

        # The V1 runner's key (_fill_coupled_keys): the request seed when
        # given, else the engine seed and the request id.
        self.keys_np[req_index] = coupled_draw.request_key(
            params.seed, new_req_data.req_id, self._engine_seed
        )
        self._keys_dirty = True
        # V1 stores 0 for any greedy request (temperature below the epsilon).
        greedy = params.sampling_type == SamplingType.GREEDY
        self.temperature_np[req_index] = 0.0 if greedy else params.temperature

    # -- VLLM_V41_SNAPSHOT_HIT ---------------------------------------------
    def _ring_slots(self) -> Any:
        slots = getattr(self._v41_inner, "v41_slots", None)
        if slots is None:
            raise RuntimeError(
                f"{SNAPSHOT_HIT_KNOB}=1: the model has no slots (VLLM_V41_MULTI_SEQ)"
            )
        if self._ring_tracks is None:
            # The scheduler's value: both read VLLM_V41_PREFILL_SKIP_ROWS
            # through prefill_skip.skip_rows() (model.py: _v41_skip_rows).
            rows = int(getattr(self._v41_inner, "_v41_skip_rows", 0))
            self._ring_tracks = [
                RingTrack(rows, self._last_rows, rounds_ahead(), known_rows.most()) for _ in range(slots.num_slots)
            ]
        return slots

    def _ring_start(self, at: int) -> bool:
        """A request starts at ``at`` in the bound slot (the runner bound the
        step's slot before add_requests). RingTrack.start raises when neither
        the live rings nor the snapshot hold the rows before ``at``. Returns
        whether the live rings do."""
        slots = self._ring_slots()
        assert self._ring_tracks is not None
        slot = slots.current
        track = self._ring_tracks[slot]
        path = track.start(at)
        if path is not RingPath.RESTORE:
            return path is RingPath.LIVE
        began = time.perf_counter()
        slots.restore_rings(slot)
        self._ring_copies[1] += 1
        if self._ring_copies[1] == 1:
            logger.info(
                "%s first restore: slot %d at %d snapshot_end %d copy_ms %.3f",
                SNAPSHOT_HIT_KNOB,
                slot,
                at,
                track.snap_end,
                (time.perf_counter() - began) * 1e3,
            )
        return False

    def _store_start(self, worker: Any, req_id: str) -> bool:
        """VLLM_V41_STORE: every start joins the slot's pending save copies;
        a store hit starts the ring track at H and restores the slot (the
        runner bound it before add_requests). True: restored."""
        slots = self._ring_slots()
        assert self._ring_tracks is not None
        slot = slots.current
        return worker.start(slot, self._ring_tracks[slot], req_id)

    def ring_touched(self, upto: int) -> None:
        """VLLM_V41_SHADOW: the bound slot's rings are written up to a position, by
        a round that may not count."""
        slots = self._ring_slots()
        assert self._ring_tracks is not None
        self._ring_tracks[slots.current].touched(upto)

    def before_round_ahead(self, upto: int) -> None:
        """VLLM_V41_ROUND_AHEAD: a round of the bound slot runs before its step and
        writes below ``upto``. Its place in the rings is counted by ``RingTrack``."""
        if self._paged_store is not None:
            self._paged_store.pages.ensure(upto)
        if self._rings_beside:
            self._ring_slots().before_forward()

    def _ring_forward(self, input_batch: InputBatch, req_states: RequestState) -> None:
        """After one executed forward: move the bound slot's ring positions,
        and copy its rings to host memory if the forward ended the prompt."""
        slots = self._ring_slots()
        assert self._ring_tracks is not None
        if input_batch.num_reqs != 1:
            raise RuntimeError(
                f"{SNAPSHOT_HIT_KNOB}=1: {input_batch.num_reqs} requests in one forward"
            )
        slot = slots.current
        index = int(input_batch.idx_mapping_np[0])
        start = int(input_batch.num_computed_tokens_np[0])
        prompt_len = int(req_states.prompt_len.np[index])
        ended = self._ring_tracks[slot].step(
            start, int(input_batch.num_scheduled_tokens[0]), prompt_len
        )
        worker = self.v41_store_worker
        if not ended:
            if worker is not None:
                worker.after_forward(slot, input_batch.req_ids[0], False, prompt_len, start)
            return
        self._prompt_over = prompt_len
        first = not slots.has_ring_snapshot(slot) and not self._rings_beside
        if first and self.device.type == "cuda":
            # Time the copy alone: let the forward's kernels finish first.
            torch.cuda.synchronize(self.device)
        began = time.perf_counter()
        slots.snapshot_rings(slot)
        if self._rings_beside and not self._rings_wait_for_drafts:
            self.rings_depart()
        self._ring_copies[0] += 1
        if first:
            logger.info(
                "%s first snapshot: slot %d end %d rings %d host_bytes %d copy_ms %.3f",
                SNAPSHOT_HIT_KNOB,
                slot,
                self._ring_tracks[slot].snap_end,
                len(slots.rings(slot)),
                slots.ring_host_bytes(),
                (time.perf_counter() - began) * 1e3,
            )
        if worker is not None:
            # VLLM_V41_STORE: the step's SaveOp (or SkipSaveOp) after the
            # snapshot; VLLM_V41_STORE_DUMP: the save event.
            worker.after_forward(slot, input_batch.req_ids[0], True, prompt_len, self._ring_tracks[slot].begins)

    def rings_depart(self) -> None:
        """VLLM_V41_RINGS_BESIDE: nobody waits for this stage any more, the rings of a prompt that ended may go."""
        if self._rings_beside:
            self._ring_slots().beside.depart()

    def step_over(self) -> None:
        """All that others wait for has left: what a prompt that ended in this step made the card hold."""
        if self._prompt_over is None:
            return
        rows, self._prompt_over = self._prompt_over, None
        if self.card_watch is not None:
            self.card_watch.after_prompt(rows)

    @contextmanager
    def prefill_skip_context(
        self,
        input_batch: InputBatch,
        req_states: RequestState,
        cudagraph_mode: CUDAGraphMode,
        *,
        for_capture: bool = False,
        for_shadow: bool = False,
    ) -> Iterator[None]:
        """Around one forward: the prefill-skip binding, then (after a forward
        that returned) VLLM_V41_SNAPSHOT_HIT's ring positions and snapshot.
        ``for_shadow`` (VLLM_V41_SHADOW): a round ahead of its step, whose
        positions count only when the step takes it (``_ring_forward``)."""
        if read_half.ON and not for_capture and not input_batch.is_dummy_batch:
            self._bind_read(input_batch, req_states)
        if sweep.ON and not for_capture and not input_batch.is_dummy_batch:
            self._bind_sweep(input_batch, req_states)
        if (
            self._paged_store is not None
            and not for_capture
            and not input_batch.is_dummy_batch
        ):
            if input_batch.num_reqs != 1:
                raise ValueError("V4.1 KV pages require one request per forward")
            # This CPU upper bound includes all scheduled speculative rows.
            # Grow before either eager execution or a full CUDA graph replay.
            self._paged_store.pages.ensure(int(input_batch.seq_lens_cpu_upper_bound[0]))
        if self._rings_beside and not for_capture:
            self._ring_slots().before_forward()
        with (
            self._prefill_skip_bound(
                input_batch, req_states, cudagraph_mode, for_capture=for_capture
            ),
            self._ahead_step(input_batch, cudagraph_mode, for_capture),
            self._opening(input_batch, req_states, cudagraph_mode, for_capture),
            self._mm_mask_bound(input_batch, cudagraph_mode, for_capture),
        ):
            yield
        if not self._snapshot_hit or input_batch.is_dummy_batch or for_capture or for_shadow:
            return
        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return
        self._ring_forward(input_batch, req_states)

    def _bind_read(self, input_batch: InputBatch, req_states: RequestState) -> None:
        """VLLM_V41_READ_HALF: whether this forward is several chunks of a lone read. Any other ends the
        read, and its borrowed pages go back before a chat's own pages may grow into them."""
        rows, side = int(input_batch.num_scheduled_tokens[0]), self._v41_inner.read_half
        if not read_half.is_step(rows):
            if side is not None:
                side.bind(None)
            return
        if side is None or input_batch.num_reqs != 1:
            raise RuntimeError(
                f"{read_half.KNOB}: a step of {rows} rows for {input_batch.num_reqs} requests "
                f"({'no' if side is None else 'both'} boards ready)"
            )
        side.bind(read_half.Step(
            self._v41_inner.v41_slots.current,
            int(input_batch.num_computed_tokens_np[0]),
            int(req_states.prompt_len.np[int(input_batch.idx_mapping_np[0])]),
            rows,
        ))

    def _bind_sweep(self, input_batch: InputBatch, req_states: RequestState) -> None:
        """VLLM_V41_RAM_SWEEP: whether this forward is several chunks of a prompt."""
        rows, run = int(input_batch.num_scheduled_tokens[0]), self._v41_inner.sweep
        wide = sweep.is_step(rows)
        if run is None or wide and input_batch.num_reqs != 1:
            raise RuntimeError(f"{sweep.KNOB}: a step of {rows} rows for {input_batch.num_reqs} requests, and {run} to run it")
        if not wide:
            return run.bind(None)
        slots = self._ring_slots()
        assert self._ring_tracks is not None
        start, prompt = int(input_batch.num_computed_tokens_np[0]), int(req_states.prompt_len.np[int(input_batch.idx_mapping_np[0])])
        run.bind(sweep.Step(slots.current, start, prompt, rows, self._ring_tracks[slots.current].cuts(start, rows, prompt)))

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        # CUDA graphs stay pure input_ids (0 VRAM overhead, unchanged decode graphs).
        return {}

    def has_mm_tokens(self, scheduler_output: Any, req_states: RequestState) -> bool:
        """Whether this step schedules encoder work or overlaps any image span."""
        if not self.supports_mm_inputs:
            return False
        if scheduler_output.scheduled_encoder_inputs:
            return True
        for req_id, num_sched in scheduler_output.num_scheduled_tokens.items():
            feats = self.encoder_cache.mm_features.get(req_id)
            if not feats:
                continue
            idx = req_states.req_id_to_index[req_id]
            start = int(req_states.num_computed_tokens_np[idx])
            prefill_len = int(req_states.prefill_len.np[idx])
            if start >= prefill_len:
                continue
            end = min(start + int(num_sched), prefill_len)
            for feat in feats:
                pos = feat.mm_position
                if pos.offset < end and pos.offset + pos.length > start:
                    return True
        return False

    def get_mm_embeddings(
        self,
        scheduled_encoder_inputs: dict[str, list[int]],
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> torch.Tensor | None:
        self._v41_is_mm_next = None
        if not self.supports_mm_inputs or input_batch.is_dummy_batch:
            return None
        mm_hashes, mm_kwargs = self.encoder_runner.prepare_mm_inputs(
            scheduled_encoder_inputs
        )
        if mm_kwargs:
            encoder_outputs = self.encoder_runner.execute_mm_encoder(mm_kwargs)
            self.encoder_cache.encoder_outputs.update(
                zip(mm_hashes, encoder_outputs, strict=True)
            )
        prefill_lens = req_states.prefill_len.np[input_batch.idx_mapping_np]
        computed_prefill_lens = req_states.num_computed_prefill_tokens[
            input_batch.idx_mapping_np
        ]
        if not (computed_prefill_lens < prefill_lens).any():
            return None
        mm_embeds, is_mm_embed = self.encoder_runner.gather_mm_embeddings(
            input_batch.req_ids,
            input_batch.num_tokens,
            input_batch.num_scheduled_tokens,
            input_batch.query_start_loc_np,
            prefill_lens,
            computed_prefill_lens,
        )
        if not mm_embeds:
            return None
        if input_batch.num_tokens != input_batch.num_tokens_after_padding:
            raise RuntimeError(
                f"VLLM_V41_VISION: multimodal step padded from {input_batch.num_tokens} "
                f"to {input_batch.num_tokens_after_padding} tokens"
            )
        self._v41_is_mm_next = is_mm_embed.to(device=self.device, non_blocking=False)
        input_ids_unpadded = input_batch.input_ids[: input_batch.num_tokens]
        return self.encoder_runner.get_inputs_embeds(
            input_ids_unpadded, mm_embeds, is_mm_embed
        )

    @contextmanager
    def _mm_mask_bound(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        for_capture: bool,
    ) -> Iterator[None]:
        mask, self._v41_is_mm_next = self._v41_is_mm_next, None
        if self._is_mm_bind is None or for_capture or input_batch.is_dummy_batch:
            yield
            return
        if mask is not None and cudagraph_mode != CUDAGraphMode.NONE:
            raise RuntimeError("VLLM_V41_VISION: multimodal tokens cannot run in a CUDA graph")
        self._is_mm_bind(mask)
        try:
            yield
        finally:
            self._is_mm_bind(None)

    def opens_text(self, indices: list[int], req_states: RequestState) -> bool:
        """VLLM_V41_NON_BOS_GUARD: whether row 0 of a step of these requests is the
        begin-of-text token at position 0. Such a step takes no captured graph."""
        if self._opens_bind is None:
            return False
        opens = [
            bool(self._bos_first[i]) and int(req_states.num_computed_tokens_np[i]) == 0
            for i in indices
        ]
        if any(opens) and len(opens) != 1:
            raise RuntimeError(
                f"VLLM_V41_NON_BOS_GUARD: a text begins in a step of {len(opens)} requests"
            )
        return any(opens)

    @contextmanager
    def _opening(
        self,
        input_batch: InputBatch,
        req_states: RequestState,
        cudagraph_mode: CUDAGraphMode,
        for_capture: bool,
    ) -> Iterator[None]:
        """Bound for every step, so that a step run between the layers of a text's first
        chunk (VLLM_V41_READ_SLICES) is not taken for that chunk."""
        if self._opens_bind is None or for_capture or input_batch.is_dummy_batch:
            yield
            return
        indices = input_batch.idx_mapping_np[: input_batch.num_reqs].tolist()
        opens = self.opens_text(indices, req_states)
        if opens and cudagraph_mode != CUDAGraphMode.NONE:
            raise RuntimeError("VLLM_V41_NON_BOS_GUARD: a text begins in a captured graph")
        self._opens_bind(opens)
        try:
            yield
        finally:
            self._opens_bind(False)

    def _ahead_step(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        for_capture: bool,
    ) -> AbstractContextManager[None]:
        """VLLM_V41_PP_RUN_AHEAD, VLLM_V41_RAM_RUN_AHEAD: one request's short prompt step names its end."""
        if (
            not self._run_ahead
            or for_capture
            or input_batch.is_dummy_batch
            or cudagraph_mode != CUDAGraphMode.NONE
            or input_batch.num_reqs != 1
        ):
            return nullcontext()
        rows = int(input_batch.num_scheduled_tokens[0])
        start = int(input_batch.num_computed_tokens_np[0])
        if start >= int(input_batch.prefill_len_np[0]) or not runs_ahead(rows):
            return nullcontext()
        return prompt_step(rows, start + rows)

    @contextmanager
    def _prefill_skip_bound(
        self,
        input_batch: InputBatch,
        req_states: RequestState,
        cudagraph_mode: CUDAGraphMode,
        *,
        for_capture: bool = False,
    ) -> Iterator[None]:
        """UNBOUND -> bound for one runtime forward -> UNBOUND, even on error.

        Capture/profile and rows=0 never call the binding. FULL decode replays
        are bound False. A skip must execute eagerly: capturing the Python
        layer switch would bake an incomplete forward into future replays.
        """
        state = self._prefill_skip
        if state is None or input_batch.is_dummy_batch or for_capture:
            yield
            return
        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            yield
            return
        indices = input_batch.idx_mapping_np[: input_batch.num_reqs]
        active_indices = list(req_states.req_id_to_index.values())
        if self.v41_multi_seq:
            active_indices = indices.tolist()
        skip, cut = state.plan(
            input_batch,
            req_states.prompt_len.np[indices].tolist(),
            prompt_logprobs=bool(self._prompt_logprobs[active_indices].any()),
            routed_experts=self.model_config.enable_return_routed_experts,
            cut=self._last_rows_cut(input_batch, req_states),
        )
        if (skip or cut is not None) and cudagraph_mode != CUDAGraphMode.NONE:
            raise ValueError("DeepSeek-V4.1 MRV2 skip requires eager prefill.")
        side = self._v41_inner.read_half if read_half.ON else None
        if side is not None and side.bound is not None and not skip:
            raise RuntimeError(f"{read_half.KNOB}: {side.bound} does not stop behind the last KV source")
        # VLLM_V41_PROMPT_TAIL: this step's place, for both stages alike.
        tail = self._v41_inner.tail_side
        if tail is not None:
            if input_batch.num_reqs != 1:
                raise ValueError("VLLM_V41_PROMPT_TAIL needs one request a step")
            tail.bind(
                self._v41_inner.v41_slots.current,
                int(input_batch.num_computed_tokens_np[0]),
                int(input_batch.num_scheduled_tokens[0]),
                int(req_states.prompt_len.np[indices[0]]),
                skip,
            )
        try:
            state.bind(skip)
            if cut is not None and self._bind_last_rows is not None:
                self._bind_last_rows(cut)
            yield
        finally:
            state.bind(False)
            if self._bind_last_rows is not None:
                self._bind_last_rows(None)
            if tail is not None:
                tail.unbind()

    def _last_rows_cut(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> last_rows.Cut | None:
        """VLLM_V41_LAST_ROWS: this forward's cut, by the bound slot's ring record."""
        if self._last_rows is None or sweep.is_step(int(input_batch.num_scheduled_tokens[0])):
            return None  # of several chunks each has its own (_bind_sweep)
        if input_batch.num_reqs != 1:
            raise ValueError(f"{last_rows.KNOB} needs one request a step")
        slots = self._ring_slots()
        assert self._ring_tracks is not None
        return last_rows.plan(
            self._last_rows,
            int(input_batch.num_computed_tokens_np[0]),
            int(input_batch.num_scheduled_tokens[0]),
            int(req_states.prompt_len.np[int(input_batch.idx_mapping_np[0])]),
            self._ring_tracks[slots.current].lo,
        )

    def apply_staged_writes(self) -> None:
        super().apply_staged_writes()
        if self._keys_dirty:
            async_copy_to_gpu(self.keys_np, out=self.keys_gpu)
            self._keys_dirty = False

    def postprocess_state(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor | int,
        num_computed_tokens: torch.Tensor | None = None,
    ) -> None:
        if isinstance(num_sampled, int):
            # A non-last stage with no sampled counts for this step (prefill
            # chunks or finishing rows). A prefill forward committed itself in
            # pp_after_forward; an armed decode forward stays armed and is
            # committed by pp_before_forward or dropped with its request.
            return
        rows, self.group_commit = self.group_commit, None
        if idx_mapping.shape[0] != 1:
            # VLLM_V41_MULTI_ROWS: several requests' counts; the MULTI_SEQ
            # adapter names each committing row's slot (v41_multi_seq.py).
            if rows is None:
                raise ValueError(
                    "DeepSeek-V4.1 commits the private state of one request per "
                    f"step; got {idx_mapping.shape[0]} rows without a group "
                    "commit (VLLM_V41_MULTI_SEQ + VLLM_V41_MULTI_ROWS)."
                )
            self._commit_group(rows, num_sampled)
            return
        if rows is not None:
            raise ValueError(f"DeepSeek-V4.1 group commit {rows} for one request")
        late, self.late_commit = self.late_commit, None
        (self._commit if late is None else late)(num_sampled[:1])

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_id: int = 0,
    ) -> dict[str, Any]:
        if cudagraph_mode == CUDAGraphMode.FULL:
            num_reqs = input_batch.num_reqs_after_padding
            num_tokens = input_batch.num_tokens_after_padding
        else:
            num_reqs = input_batch.num_reqs
            num_tokens = input_batch.num_tokens
        is_prefilling = torch.zeros(num_reqs, dtype=torch.bool, device="cpu")
        is_prefilling[: input_batch.num_reqs] = torch.from_numpy(
            input_batch.is_prefilling_np[: input_batch.num_reqs]
        )
        query_start_loc_cpu = torch.from_numpy(input_batch.query_start_loc_np)
        max_query_len = input_batch.num_scheduled_tokens.max().item()
        seq_lens_cpu_upper_bound = input_batch.seq_lens_cpu_upper_bound
        if for_capture:
            max_seq_len = input_batch.capture_context_len or self.max_model_len
        else:
            max_seq_len = int(seq_lens_cpu_upper_bound[:num_reqs].max().item())
        return build_attn_metadata(
            attn_groups=attn_groups,
            num_reqs=num_reqs,
            num_tokens=num_tokens,
            query_start_loc_gpu=input_batch.query_start_loc,
            query_start_loc_cpu=query_start_loc_cpu,
            max_query_len=max_query_len,
            seq_lens=input_batch.seq_lens,
            max_seq_len=max_seq_len,
            block_tables=block_tables,
            slot_mappings=slot_mappings,
            kv_cache_config=kv_cache_config,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            dcp_local_seq_lens=input_batch.dcp_local_seq_lens,
            positions=input_batch.positions,
            model_specific_attn_metadata=V41AttnMetadata(is_prefilling),
            for_cudagraph_capture=for_capture,
            prefix_anchor_lens=input_batch.prefix_anchor_lens,
            is_dummy_batch=input_batch.is_dummy_batch or for_capture,
            ubatch_id=ubatch_id,
        )

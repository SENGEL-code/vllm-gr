# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""V2 Scoring Multi-Group Cascade Attention, Ephemeral Suffix (Zero-KV-Write),
and Last-Layer Readout Token Pruning.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from types import MethodType
from typing import Any

import numpy as np
import torch
from vllm.config.compilation import CompilationMode, CUDAGraphMode

_FA_PATCH_MARKER = "_gr_scoring_ephemeral_fa_patched"
_LAST_LAYER_NORM_MARKER = "_gr_scoring_last_layer_pruner"


@dataclass
class _EphemeralAttnPlan:
    mode: str  # "unprefixed" | "cascade"
    num_tokens: int
    max_q: int
    # Cascade fields (populated when mode == "cascade")
    cu_prefix_q: torch.Tensor | None = None
    prefix_kv_lens: torch.Tensor | None = None
    leader_rows_gpu: torch.Tensor | None = None
    max_prefix_q: int = 0
    max_prefix_kv: int = 0
    max_prefix_blocks: int = 0
    token_perm: torch.Tensor | None = None
    token_unperm: torch.Tensor | None = None
    pre_out_buf: torch.Tensor | None = None
    suf_out_buf: torch.Tensor | None = None
    _cached_prefix_block_table: torch.Tensor | None = None

    def get_prefix_block_table(self, block_table: torch.Tensor) -> torch.Tensor:
        if self._cached_prefix_block_table is None:
            assert self.leader_rows_gpu is not None
            self._cached_prefix_block_table = block_table.index_select(0, self.leader_rows_gpu)[
                :, : self.max_prefix_blocks
            ].contiguous()
        return self._cached_prefix_block_table


class _ActiveScoringPassState:
    def __init__(self) -> None:
        self.dispatch: Any = None
        self.runner: Any = None
        self.ephemeral_plan: _EphemeralAttnPlan | None = None
        self.prune_indices: torch.Tensor | None = None
        self.prune_applied: bool = False

    def reset(self) -> None:
        self.dispatch = None
        self.runner = None
        self.ephemeral_plan = None
        self.prune_indices = None
        self.prune_applied = False


_STATE = _ActiveScoringPassState()


def install_scoring_flash_attn_hooks() -> None:
    """Install idempotent Ephemeral Suffix + Cascade hooks on FlashAttentionImpl."""
    from vllm.utils.torch_utils import canonicalize_singleton_dim_strides
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends import flash_attn as fa_mod

    fa_cls = fa_mod.FlashAttentionImpl
    if getattr(fa_cls, _FA_PATCH_MARKER, False):
        return

    orig_kv_update = fa_cls.do_kv_cache_update
    orig_forward = fa_cls.forward
    flash_attn_varlen_func = fa_mod.flash_attn_varlen_func
    merge_attn_states = fa_mod.merge_attn_states

    @wraps(orig_kv_update)
    def patched_do_kv_cache_update(
        self: Any,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        if _STATE.ephemeral_plan is not None:
            # Ephemeral scoring suffix tokens are never decoded or published;
            # skip writing K/V to paged HBM cache across all layers.
            return
        return orig_kv_update(self, layer, key, value, kv_cache, slot_mapping)

    @wraps(orig_forward)
    def patched_forward(
        self: Any,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: Any,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        plan = _STATE.ephemeral_plan
        if (
            plan is None
            or attn_metadata is None
            or output_scale is not None
            or output_block_scale is not None
            or self.attn_type not in (AttentionType.DECODER,)
            or self.dcp_world_size > 1
            or self.alibi_slopes is not None
            or (self.sliding_window is not None and self.sliding_window != (-1, -1))
            or getattr(attn_metadata, "mm_prefix_query_range_tensor", None) is not None
            or getattr(attn_metadata, "rswa_prefix_lens", None) is not None
        ):
            return orig_forward(
                self,
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale=output_scale,
                output_block_scale=output_block_scale,
            )

        T = plan.num_tokens
        q = query[:T]
        k = key[:T]
        v = value[:T]
        out = output[:T]
        cu_q = attn_metadata.query_start_loc
        fa_ver = self.vllm_flash_attn_version

        if plan.mode == "unprefixed":
            flash_attn_varlen_func(
                q=q,
                k=k,
                v=v,
                out=out,
                cu_seqlens_q=cu_q,
                cu_seqlens_k=cu_q,
                max_seqlen_q=plan.max_q,
                max_seqlen_k=plan.max_q,
                softmax_scale=self.scale,
                causal=True,
                window_size=[-1, -1],
                softcap=self.logits_soft_cap,
                fa_version=fa_ver,
                s_aux=self.sinks,
            )
            return output

        # Multi-Group Cascade Attention + Contiguous Ephemeral Suffix Attention:
        # Stage 1: Read each shared prefix KV from HBM once per unique prefix group.
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        key_cache = canonicalize_singleton_dim_strides(key_cache)
        value_cache = canonicalize_singleton_dim_strides(value_cache)

        q_pre = q.index_select(0, plan.token_perm) if plan.token_perm is not None else q
        prefix_bt = plan.get_prefix_block_table(attn_metadata.block_table)
        assert plan.pre_out_buf is not None and plan.suf_out_buf is not None

        pre_out_raw, pre_lse_raw = flash_attn_varlen_func(
            q=q_pre,
            k=key_cache,
            v=value_cache,
            out=plan.pre_out_buf[:T],
            cu_seqlens_q=plan.cu_prefix_q,
            seqused_k=plan.prefix_kv_lens,
            max_seqlen_q=plan.max_prefix_q,
            max_seqlen_k=plan.max_prefix_kv,
            softmax_scale=self.scale,
            causal=False,
            window_size=[-1, -1],
            block_table=prefix_bt,
            softcap=self.logits_soft_cap,
            return_softmax_lse=True,
            fa_version=fa_ver,
            s_aux=self.sinks,
        )
        if plan.token_unperm is not None:
            pre_out = pre_out_raw.index_select(0, plan.token_unperm)
            pre_lse = pre_lse_raw.index_select(1, plan.token_unperm).contiguous()
        else:
            pre_out, pre_lse = pre_out_raw, pre_lse_raw

        # Stage 2: Causal suffix self-attention directly on live contiguous K, V.
        suf_out, suf_lse = flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            out=plan.suf_out_buf[:T],
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_q,
            max_seqlen_q=plan.max_q,
            max_seqlen_k=plan.max_q,
            softmax_scale=self.scale,
            causal=True,
            window_size=[-1, -1],
            softcap=self.logits_soft_cap,
            return_softmax_lse=True,
            fa_version=fa_ver,
        )

        merge_attn_states(out, pre_out, pre_lse, suf_out, suf_lse)
        return output

    fa_cls.do_kv_cache_update = patched_do_kv_cache_update
    fa_cls.forward = patched_forward
    setattr(fa_cls, _FA_PATCH_MARKER, True)


def _ensure_last_layer_pruner_installed(runner: Any) -> bool:
    model = getattr(runner, "model", None)
    inner = getattr(model, "model", None)
    layers = getattr(inner, "layers", None)
    if not layers or len(layers) == 0:
        return False
    last_layer = layers[-1]
    post_norm = getattr(last_layer, "post_attention_layernorm", None)
    if post_norm is None:
        return False
    if getattr(post_norm, _LAST_LAYER_NORM_MARKER, False):
        return True

    orig_forward = post_norm.forward

    def pruned_post_norm_forward(_self: Any, hidden_states: torch.Tensor, residual: Any = None):
        idx = _STATE.prune_indices
        if idx is not None and hidden_states.shape[0] > idx.shape[0]:
            hidden_states = hidden_states[idx]
            if residual is not None:
                residual = residual[idx]
            _STATE.prune_applied = True
        if residual is None:
            return orig_forward(hidden_states)
        return orig_forward(hidden_states, residual)

    post_norm.forward = MethodType(pruned_post_norm_forward, post_norm)
    setattr(post_norm, _LAST_LAYER_NORM_MARKER, True)
    return True


def _get_attn_scratch_buffers(
    runner: Any, num_tokens: int, num_q_heads: int, head_size: int, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    cap = getattr(runner, "_gr_ephemeral_buf_cap", 0)
    pre_buf = getattr(runner, "_gr_ephemeral_pre_buf", None)
    suf_buf = getattr(runner, "_gr_ephemeral_suf_buf", None)
    if (
        pre_buf is None
        or suf_buf is None
        or cap < num_tokens
        or pre_buf.dtype != dtype
        or pre_buf.shape[1:] != (num_q_heads, head_size)
    ):
        alloc_tokens = max(num_tokens, 512)
        pre_buf = torch.empty(
            (alloc_tokens, num_q_heads, head_size), dtype=dtype, device=runner.device
        )
        suf_buf = torch.empty(
            (alloc_tokens, num_q_heads, head_size), dtype=dtype, device=runner.device
        )
        runner._gr_ephemeral_buf_cap = alloc_tokens
        runner._gr_ephemeral_pre_buf = pre_buf
        runner._gr_ephemeral_suf_buf = suf_buf
    return pre_buf, suf_buf


def bind_scoring_output_batch(runner: Any, batch: Any, batch_desc: Any) -> None:
    """Populate per-step Ephemeral Cascade plan and Last-Layer Pruning indices."""
    dispatch = _STATE.dispatch
    if dispatch is None or _STATE.runner is not runner:
        return

    B = int(batch.num_reqs)
    if B <= 0:
        return

    # 1. Arm Last-Layer Readout Pruning when running uncompiled / non-CG forward.
    comp_cfg = runner.vllm_config.compilation_config
    cg_mode = getattr(batch_desc, "cg_mode", CUDAGraphMode.NONE)
    if (
        comp_cfg.mode == CompilationMode.NONE
        and cg_mode == CUDAGraphMode.NONE
        and getattr(runner, "_gr_scoring_backbone", None) is None
        and not getattr(runner, "use_pp", False)
        and not getattr(runner, "use_aux_hidden_state_outputs", False)
        and int(batch.num_tokens_after_padding) == int(batch.num_tokens)
        and int(batch.num_tokens) > B
        and _ensure_last_layer_pruner_installed(runner)
    ):
        _STATE.prune_indices = batch.logits_indices[:B]

    # 2. Build Ephemeral Suffix + Multi-Group Cascade Attention plan if armed.
    boundaries: dict[str, int] | None = getattr(dispatch, "ephemeral_boundaries", None)
    if not boundaries:
        return

    install_scoring_flash_attn_hooks()
    req_ids = batch.req_ids[:B]
    if any(rid not in boundaries for rid in req_ids):
        return

    cu_q_np = batch.query_start_loc_np[: B + 1]
    num_tokens = int(cu_q_np[B])
    max_q = (
        int(batch.max_query_len) if batch.max_query_len is not None else int(np.diff(cu_q_np).max())
    )
    p_lens = [boundaries[rid] for rid in req_ids]

    if max(p_lens) == 0:
        _STATE.ephemeral_plan = _EphemeralAttnPlan(
            mode="unprefixed",
            num_tokens=num_tokens,
            max_q=max_q,
        )
        return

    if min(p_lens) <= 0:
        return

    block_size = runner.vllm_config.cache_config.block_size
    group_keys: dict[str, Any] = getattr(dispatch, "prefix_group_keys", None) or {}

    # Group rows sharing the exact same prefix key.
    groups_map: dict[Any, list[int]] = {}
    ordered_keys: list[Any] = []
    prev_key = object()
    runs = 0
    for r, rid in enumerate(req_ids):
        gk = group_keys.get(rid, rid)
        if gk != prev_key:
            runs += 1
            prev_key = gk
        bucket = groups_map.get(gk)
        if bucket is None:
            bucket = []
            groups_map[gk] = bucket
            ordered_keys.append(gk)
        bucket.append(r)

    G = len(ordered_keys)
    is_contiguous = runs == G
    device = runner.device

    cu_prefix_q_np = np.empty(G + 1, dtype=np.int32)
    cu_prefix_q_np[0] = 0
    prefix_kv_np = np.empty(G, dtype=np.int32)
    leader_rows_np = np.empty(G, dtype=np.int64)
    max_prefix_q = 0
    max_prefix_kv = 0

    token_perm_gpu = None
    token_unperm_gpu = None
    perm_slices: list[np.ndarray] | None = None if is_contiguous else []

    cursor = 0
    for g, gk in enumerate(ordered_keys):
        rows = groups_map[gk]
        r0 = rows[0]
        p_len = p_lens[r0]
        q_sum = 0
        for r in rows:
            s0 = int(cu_q_np[r])
            s1 = int(cu_q_np[r + 1])
            q_sum += s1 - s0
            if perm_slices is not None:
                perm_slices.append(np.arange(s0, s1, dtype=np.int64))
        cursor += q_sum
        cu_prefix_q_np[g + 1] = cursor
        prefix_kv_np[g] = p_len
        leader_rows_np[g] = r0
        max_prefix_q = max(max_prefix_q, q_sum)
        max_prefix_kv = max(max_prefix_kv, p_len)

    def _dma(attr: str, arr: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        n = int(arr.shape[0])
        if device.type != "cuda":
            return torch.from_numpy(np.array(arr, copy=True)).to(device=device, dtype=dtype)
        ring = getattr(runner, attr, None)
        if ring is None or ring[0] < n or ring[2][0].device != device:
            alloc = max(n, 256)
            cpus = [
                torch.empty(alloc, dtype=dtype, device="cpu", pin_memory=True) for _ in range(4)
            ]
            gpus = [torch.empty(alloc, dtype=dtype, device=device) for _ in range(4)]
            ring = [alloc, cpus, gpus, 0]
            setattr(runner, attr, ring)
        slot = ring[3] & 3
        ring[3] += 1
        c_buf, g_buf = ring[1][slot], ring[2][slot]
        if n:
            c_buf.numpy()[:n] = arr
            g_buf[:n].copy_(c_buf[:n], non_blocking=True)
        return g_buf[:n]

    if perm_slices is not None:
        perm_np = np.concatenate(perm_slices)
        unperm_np = np.argsort(perm_np, kind="stable").astype(np.int64, copy=False)
        token_perm_gpu = _dma("_gr_ephem_perm_ring", perm_np, torch.int64)
        token_unperm_gpu = _dma("_gr_ephem_unperm_ring", unperm_np, torch.int64)

    mc = runner.model_config
    tp = runner.parallel_config.tensor_parallel_size
    num_q_heads = (
        mc.get_num_attention_heads(runner.parallel_config)
        if hasattr(mc, "get_num_attention_heads")
        else mc.hf_text_config.num_attention_heads // tp
    )
    head_size = mc.get_head_size()
    pre_buf, suf_buf = _get_attn_scratch_buffers(
        runner, num_tokens, num_q_heads, head_size, mc.dtype
    )

    _STATE.ephemeral_plan = _EphemeralAttnPlan(
        mode="cascade",
        num_tokens=num_tokens,
        max_q=max_q,
        cu_prefix_q=_dma("_gr_ephem_cu_q_ring", cu_prefix_q_np, torch.int32),
        prefix_kv_lens=_dma("_gr_ephem_kv_ring", prefix_kv_np, torch.int32),
        leader_rows_gpu=_dma("_gr_ephem_leaders_ring", leader_rows_np, torch.int64),
        max_prefix_q=max_prefix_q,
        max_prefix_kv=max_prefix_kv,
        max_prefix_blocks=max_prefix_kv // block_size,
        token_perm=token_perm_gpu,
        token_unperm=token_unperm_gpu,
        pre_out_buf=pre_buf,
        suf_out_buf=suf_buf,
    )


@contextmanager
def scoring_output_pass_context(runner: Any, dispatch: Any) -> Iterator[None]:
    runner._gr_last_forward_pruned = False
    _STATE.reset()
    _STATE.runner = runner
    _STATE.dispatch = dispatch
    try:
        yield
    finally:
        runner._gr_last_forward_pruned = _STATE.prune_applied
        _STATE.reset()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Capture the V2 scoring backbone as one graph per packed forward."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterator
from contextlib import contextmanager
from copy import copy
from dataclasses import fields, is_dataclass
from typing import Any
from unittest.mock import patch

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from vllm_gr.logger import init_logger
from vllm_gr.v1.scoring.gdn_kvbd import SCORING_KVBD_ATTR

logger = init_logger(__name__)


class _LayoutChanged(ValueError):
    pass


_DATACLASS_FIELDS_CACHE: dict[type, tuple[str, ...]] = {}


def _dataclass_field_names(cls: type) -> tuple[str, ...]:
    cached = _DATACLASS_FIELDS_CACHE.get(cls)
    if cached is None:
        cached = tuple(field.name for field in fields(cls))
        _DATACLASS_FIELDS_CACHE[cls] = cached
    return cached


def _replay_copies(target, source, copies, visited, host_updates):
    pair = (id(target), id(source))
    if pair in visited:
        return
    visited.add(pair)
    if type(target) is not type(source):
        raise _LayoutChanged

    if isinstance(target, torch.Tensor):
        if (target.shape, target.stride(), target.dtype, target.device) != (
            source.shape,
            source.stride(),
            source.dtype,
            source.device,
        ):
            raise _LayoutChanged
        if target.data_ptr() != source.data_ptr():
            if target.device.type == "cpu":
                if not torch.equal(target, source):
                    raise _LayoutChanged
            else:
                copies.append((target, source))
        return

    members: Iterator[tuple[Any, Any]]
    if is_dataclass(target):
        names = _dataclass_field_names(type(target))
        # V2 Ascend attaches this field after the upstream builder returns.
        if hasattr(target, "non_spec_prefill_metadata"):
            names = (*names, "non_spec_prefill_metadata")
        members = (
            (getattr(target, name), getattr(source, name))
            for name in names
            if name not in host_updates
        )
    elif isinstance(target, dict):
        if target.keys() != source.keys():
            raise _LayoutChanged
        members = ((value, source[key]) for key, value in target.items())
    elif isinstance(target, (tuple, list)):
        if len(target) != len(source):
            raise _LayoutChanged
        members = zip(target, source, strict=True)
    else:
        if target != source:
            raise _LayoutChanged
        return

    for left, right in members:
        _replay_copies(left, right, copies, visited, host_updates)


def _bound_attention_metadata(
    metadata,
    bucket: int,
    max_model_len: int,
    workspaces: dict[tuple[str, int, int, str], torch.Tensor],
):
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    by_object = {}
    for layer, original in metadata.items():
        identity = id(original)
        if identity in by_object:
            continue
        bound = copy(original)
        if isinstance(bound, GDNAttentionMetadata):
            if bound.num_decodes or bound.num_spec_decodes or bound.nums_dict is None:
                raise _LayoutChanged
            rows = bound.non_spec_query_start_loc.numel() - 1
            real_rows = bound.num_prefills
            bound.prefill_state_indices[real_rows:].zero_()
            bound.prefill_has_initial_state[real_rows:].zero_()
            bound.num_prefills = rows
            bound.num_actual_tokens = bound.num_prefill_tokens = bucket
            bound.nums_dict = {}
            from vllm.v1.attention.backends.utils import PAD_SLOT_ID

            for chunk, plan in original.nums_dict.items():
                programs = min(bucket, (bucket + chunk - 1) // chunk + rows - 1)
                used = plan["tot"]
                if used > programs:
                    raise _LayoutChanged
                static_plan = {
                    "tot": programs,
                    "nums": None,
                    "mlist": None,
                    "mlist_len": 0,
                    "offsetlist": None,
                }
                for name in ("batch_ptr", "token_chunk_offset_ptr"):
                    key = (layer, bucket, rows, f"{name}:{chunk}")
                    source = plan[name]
                    target = workspaces.get(key)
                    if target is None:
                        target = source.new_empty(programs)
                        workspaces[key] = target
                    target[:used].copy_(source[:used])
                    target[used:].fill_(PAD_SLOT_ID)
                    static_plan[name] = target
                    setattr(bound, name, target)
                bound.nums_dict[chunk] = static_plan
            from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE

            indices = bound.chunk_indices
            capacity = (bucket + FLA_CHUNK_SIZE - 1) // FLA_CHUNK_SIZE + rows - 1
            used = indices.shape[0]
            if used > capacity:
                raise _LayoutChanged
            key = (layer, bucket, rows, "chunk_indices")
            buf = workspaces.get(key)
            if buf is None:
                buf = indices.new_empty((capacity, 2))
                workspaces[key] = buf
            buf[:used].copy_(indices)
            # Unused programs target a tile beyond the end of sequence zero.
            buf[used:, 0].zero_()
            buf[used:, 1].fill_(capacity)
            bound.chunk_indices = buf
        elif hasattr(bound, "max_query_len") and not getattr(bound, "use_cascade", False):
            bound.max_query_len = bucket
            bound.max_seq_len = max_model_len
            bound.num_actual_tokens = bucket
            if hasattr(bound, "max_num_splits"):
                # FlashAttention's automatic split selection is shape-dependent.
                bound.max_num_splits = 1
                bound.scheduler_metadata = None
        else:
            raise _LayoutChanged
        by_object[identity] = bound
    return {layer: by_object[id(original)] for layer, original in metadata.items()}


class _CudaBackboneGraph:
    host_updates: frozenset[str] = frozenset()

    def __init__(self, forward, inputs, *, pool) -> None:
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=pool):
            self.output = forward(**inputs)

    def replay(self, metadata) -> None:
        self.graph.replay()


class ScoringBackboneGraphs:
    def __init__(
        self,
        runner,
        buckets: tuple[int, ...],
        exact_tokens: bool,
        *,
        row_buckets: tuple[int, ...] | None = None,
    ) -> None:
        self.buckets = tuple(size for size in buckets if size <= runner.max_num_tokens)
        self.max_model_len = runner.vllm_config.model_config.max_model_len
        self.kvbd = getattr(runner, SCORING_KVBD_ATTR, None)
        self.model = runner.model
        self.cache_config = runner.kv_cache_config
        self.exact_tokens = exact_tokens
        self.graphs: dict[int | tuple[int, int], tuple[tuple[Any, ...], _CudaBackboneGraph]] = {}
        self.replays = 0
        self.eager = 0
        self.layout_fallbacks = 0
        self._warmed_graph_kernels = False
        self._metadata_buffers: dict[tuple[str, int, int, str], torch.Tensor] = {}
        self._write_plan_buffers: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.row_capacity = runner.max_num_reqs
        self.row_buckets: tuple[int, ...] = ()
        text_config = getattr(runner.vllm_config.model_config, "hf_text_config", None)
        if (
            row_buckets
            and self.kvbd is None
            and getattr(self.cache_config, "gdn_working_blocks", None) is not None
            and getattr(text_config, "model_type", None) == "qwen3_5_text"
        ):
            self.row_buckets = row_buckets

        # V2 runs a single backbone at a time on its compute stream.
        # Keep graph outputs alive and share the pool for temporaries.
        self.capture_options = {"pool": torch.get_device_module(runner.device).graph_pool_handle()}
        self.capture = _CudaBackboneGraph

    def _bucket(self, num_tokens: int) -> int | None:
        index = bisect_left(self.buckets, num_tokens)
        if index == len(self.buckets):
            return None
        bucket = self.buckets[index]
        if self.exact_tokens and bucket != num_tokens:
            return None
        return bucket

    def _padded_rows(self, bucket: int, num_reqs: int) -> int:
        # The scheduler has already admitted these requests. Keep the original
        # capacity as the last bucket, including for small token budgets.
        limit = min(bucket, self.row_capacity)
        if self.row_buckets and num_reqs > 0:
            index = bisect_left(self.row_buckets, num_reqs)
            if index < len(self.row_buckets):
                return min(limit, self.row_buckets[index])
        return limit

    @contextmanager
    def dispatch(self, runner) -> Iterator[None]:
        manager = runner.cudagraph_manager
        native_dispatch = manager.dispatch
        model = runner.model
        native_forward = model.forward
        native_prepare_attn = runner.model_state.prepare_attn
        kvbd = self.kvbd
        bucket = None
        rows = 0
        real_tokens = 0

        def dispatch(num_reqs, num_tokens, uniform_token_count, **kwargs):
            nonlocal bucket, rows, real_tokens
            descriptor = native_dispatch(num_reqs, num_tokens, uniform_token_count, **kwargs)
            real_tokens = num_tokens
            bucket = self._bucket(num_tokens) if num_tokens else None
            if bucket is None:
                if num_tokens and not self.exact_tokens:
                    raise RuntimeError(
                        f"No Full Scoring graph bucket for {num_tokens} scheduled tokens"
                    )
                return descriptor
            rows = self._padded_rows(bucket, num_reqs)
            return BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE,
                num_tokens=bucket,
                num_reqs=rows,
                num_active_loras=descriptor.num_active_loras,
            )

        def prepare_attn(input_batch, mode, *args, **kwargs):
            if bucket is None:
                return native_prepare_attn(input_batch, mode, *args, **kwargs)

            from vllm.v1.attention.backends import gdn_attn

            def scoring_prefills(*_args, **_kwargs):
                # One-token queries can use GDN's native prefill kernel. Keep
                # prefill offsets in packed row order, including those queries.
                return 0, input_batch.num_reqs, 0, real_tokens

            with patch.object(gdn_attn, "split_decodes_and_prefills", scoring_prefills):
                return native_prepare_attn(input_batch, CUDAGraphMode.FULL, *args, **kwargs)

        def forward(**inputs):
            if bucket is not None and real_tokens < bucket:
                for name in ("input_ids", "positions"):
                    inputs[name][..., real_tokens:].zero_()
            if bucket is None:
                self.eager += 1
                return native_forward(**inputs)

            context = get_forward_context()
            original_metadata = context.attn_metadata
            try:
                metadata = _bound_attention_metadata(
                    original_metadata, bucket, self.max_model_len, self._metadata_buffers
                )
                live: tuple[Any, ...] = (inputs, metadata, context.slot_mapping)
                write_plan = None
                if kvbd is not None:
                    write_plan = self._write_plan_buffers.get(bucket)
                    if write_plan is None:
                        device = inputs["input_ids"].device
                        write_plan = tuple(
                            torch.zeros(bucket, dtype=torch.int64, device=device) for _ in range(2)
                        )
                        self._write_plan_buffers[bucket] = write_plan
                    src_buf, dst_buf = write_plan
                    written = 0
                    if kvbd.write_plan is not None:
                        src_idx, dst_idx, _ = kvbd.write_plan
                        written = src_idx.numel()
                        src_buf[:written].copy_(src_idx)
                        dst_buf[:written].copy_(dst_idx)
                    src_buf[written:].zero_()
                    dst_buf[written:].zero_()
                    live = (*live, write_plan)
                # Keep the original token-only keys for full-capacity graphs.
                key: int | tuple[int, int] = bucket
                if rows < min(bucket, self.row_capacity):
                    key = (bucket, rows)
                entry = self.graphs.get(key)
                if entry is not None:
                    captured, graph = entry
                    copies: list[tuple[torch.Tensor, torch.Tensor]] = []
                    _replay_copies(captured, live, copies, set(), graph.host_updates)
                    for target, source in copies:
                        target.copy_(source, non_blocking=True)
            except _LayoutChanged as exc:
                self.layout_fallbacks += 1
                if not self.exact_tokens:
                    raise RuntimeError(
                        f"Full Scoring metadata changed for token bucket {bucket}"
                    ) from exc
                self.eager += 1
                return native_forward(**inputs)

            if not self._warmed_graph_kernels:
                # Run the same kernel topology once before capturing it.
                self._warmed_graph_kernels = True
                self.eager += 1
                context.attn_metadata = metadata
                if kvbd is not None:
                    kvbd.graph_write_plan = write_plan
                try:
                    return native_forward(**inputs)
                finally:
                    context.attn_metadata = original_metadata
                    if kvbd is not None:
                        kvbd.graph_write_plan = None

            if entry is None:
                context.attn_metadata = metadata
                if kvbd is not None:
                    kvbd.graph_write_plan = write_plan
                try:
                    graph = self.capture(native_forward, inputs, **self.capture_options)
                    if kvbd is not None:
                        kvbd.check_writes()
                finally:
                    context.attn_metadata = original_metadata
                    if kvbd is not None:
                        kvbd.graph_write_plan = None
                self.graphs[key] = (live, graph)
                logger.info("Captured scoring backbone graph for %d tokens, %d rows", bucket, rows)
            graph.replay(metadata)
            if kvbd is not None:
                # The graph replays the masked write without running Python hooks.
                kvbd.written_layers = len(kvbd.layers)
            self.replays += 1
            return graph.output

        with (
            patch.object(manager, "dispatch", dispatch),
            patch.object(model, "forward", forward),
            patch.object(runner.model_state, "prepare_attn", prepare_attn),
        ):
            yield


def can_capture_scoring_backbone(runner) -> bool:
    config = runner.vllm_config
    parallel = config.parallel_config
    if not (
        runner.device.type == "cuda"
        and not getattr(runner, "is_encoder_decoder", False)
        and not config.model_config.enforce_eager
        and config.lora_config is None
        and config.kv_transfer_config is None
        and config.speculative_config is None
        and parallel.world_size == parallel.data_parallel_size == 1
        and parallel.decode_context_parallel_size == parallel.prefill_context_parallel_size == 1
    ):
        return False

    # Supported paged Attention and GDN builders keep their kernel plans
    # replayable with bucket-sized queries and padding rows.
    backends = {group.backend.get_name() for groups in runner.attn_groups for group in groups}
    if not backends or not backends <= {"FLASH_ATTN", "GDN_ATTN"}:
        return False
    if "GDN_ATTN" not in backends:
        return True
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        _resolve_gdn_prefill_backend,
    )

    _, backend = _resolve_gdn_prefill_backend(config)
    return backend == "triton"

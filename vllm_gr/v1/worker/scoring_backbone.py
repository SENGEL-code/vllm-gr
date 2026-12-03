# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Capture the V2 scoring backbone as one graph per packed forward."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from copy import copy
from dataclasses import fields, is_dataclass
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
    *,
    cuda: bool,
    single_token_rows: bool,
    query_cap: int | None = None,
    pad_gdn_chunks: bool = False,
    chunk_buffers: dict[tuple[torch.device, torch.dtype, int], torch.Tensor] | None = None,
):
    effective_query_cap = bucket if query_cap is None else query_cap
    by_object = {}
    gdn_layout = []
    for layer, original in metadata.items():
        identity = id(original)
        if identity not in by_object:
            bound = copy(original)
            if hasattr(bound, "max_query_len"):
                # Attention reads real row lengths from device buffers or
                # Ascend's updatable graph tasks. Cap max_query_len to a 128-tile
                # ceiling on Dense CUDA so FA2 does not launch empty M-tiles.
                bound.max_query_len = 1 if single_token_rows else effective_query_cap
                if hasattr(bound, "max_seq_len"):
                    bound.max_seq_len = max_model_len
                if cuda:
                    bound.num_actual_tokens = bucket
            if cuda and getattr(bound, "nums_dict", None) is not None:
                bound.num_actual_tokens = bucket
                bound.num_prefill_tokens = bucket - bound.num_decode_tokens
                rows = bound.non_spec_query_start_loc.numel() - 1
                bound.nums_dict = {}
                for chunk, plan in original.nums_dict.items():
                    # The causal-conv builder fills unused programs with PAD_SLOT_ID.
                    programs = min(bucket, (bucket + chunk - 1) // chunk + rows - 1)
                    if programs > plan["batch_ptr"].numel():
                        raise _LayoutChanged
                    bound.nums_dict[chunk] = {
                        **plan,
                        "tot": programs,
                        "nums": None,
                        "mlist": None,
                        "mlist_len": 0,
                        "offsetlist": None,
                    }
                indices = bound.chunk_indices
                if isinstance(indices, torch.Tensor):
                    if pad_gdn_chunks:
                        from vllm.third_party.flash_linear_attention.ops.utils import (
                            FLA_CHUNK_SIZE,
                        )

                        capacity = (bucket + FLA_CHUNK_SIZE - 1) // FLA_CHUNK_SIZE + rows - 1
                        missing = capacity - indices.shape[0]
                        if missing < 0:
                            raise _LayoutChanged
                        if missing:
                            # Extra FLA programs target an empty tile beyond
                            # the first sequence. Reuse a persistent buffer to
                            # avoid per-step H2D staging and cat allocations.
                            buf_key = (indices.device, indices.dtype, capacity)
                            buf = chunk_buffers.get(buf_key) if chunk_buffers is not None else None
                            if buf is None:
                                buf = torch.empty(
                                    (capacity, 2), dtype=indices.dtype, device=indices.device
                                )
                                if chunk_buffers is not None:
                                    chunk_buffers[buf_key] = buf
                            used = indices.shape[0]
                            buf[:used].copy_(indices)
                            buf[used:, 0].zero_()
                            buf[used:, 1].fill_(capacity)
                            bound.chunk_indices = buf
                    gdn_layout.append((bound.num_decodes, bound.chunk_indices.shape[0]))
            by_object[identity] = bound
    normalized = {layer: by_object[id(original)] for layer, original in metadata.items()}
    return normalized, tuple(gdn_layout)


class _CudaBackboneGraph:
    host_updates: frozenset[str] = frozenset()

    def __init__(self, forward, inputs, *, pool) -> None:
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=pool):
            self.output = forward(**inputs)

    def replay(self, metadata) -> None:
        self.graph.replay()


class ScoringBackboneGraphs:
    def __init__(self, runner, buckets: tuple[int, ...], exact_tokens: bool) -> None:
        self.buckets = tuple(size for size in buckets if size <= runner.max_num_tokens)
        self.max_model_len = runner.vllm_config.model_config.max_model_len
        self.device = runner.device.type
        self.kvbd = getattr(runner, SCORING_KVBD_ATTR, None)
        self.exact_tokens = exact_tokens
        self.graphs = {}
        self.replays = 0
        self.eager = 0
        self._chunk_buffers: dict[tuple[torch.device, torch.dtype, int], torch.Tensor] = {}
        self._write_plan_buffers: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.is_hybrid = bool(getattr(runner.vllm_config.model_config, "is_hybrid", False))
        self.row_capacity = None
        if self.device == "cuda":
            if not self.is_hybrid:
                self.row_capacity = runner.max_num_reqs
            else:
                from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
                    _resolve_gdn_prefill_backend,
                )

                _, backend = _resolve_gdn_prefill_backend(runner.vllm_config)
                if backend == "triton":
                    self.row_capacity = runner.max_num_reqs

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

    @contextmanager
    def dispatch(self, runner) -> Iterator[None]:
        manager = runner.cudagraph_manager
        native_dispatch = manager.dispatch
        model = runner.model
        native_forward = model.forward
        native_prepare_attn = runner.model_state.prepare_attn
        kvbd = self.kvbd
        bucket = None
        query_cap = None
        shape = None
        real_tokens = 0
        single_token_rows = False
        padded_rows = False

        def dispatch(num_reqs, num_tokens, uniform_token_count, **kwargs):
            nonlocal bucket, query_cap, real_tokens, shape, single_token_rows, padded_rows
            descriptor = native_dispatch(num_reqs, num_tokens, uniform_token_count, **kwargs)
            real_tokens = num_tokens
            bucket = self._bucket(num_tokens)
            query_cap = bucket
            padded_rows = False
            if bucket is None:
                return descriptor
            max_q = kwargs.get("max_query_len")
            single_token_rows = max_q == 1
            if single_token_rows:
                # A cached one-token suffix uses the recurrent decode kernel.
                # Keep one real token per row and capture its exact shape.
                bucket = num_tokens
                query_cap = 1
            else:
                if self.row_capacity is not None:
                    if not self.is_hybrid and num_reqs > 0:
                        num_reqs = min(self.row_capacity, 1 << (num_reqs - 1).bit_length())
                    else:
                        num_reqs = self.row_capacity
                    padded_rows = True
                if self.device == "cuda" and not self.is_hybrid and max_q:
                    # FA2 uses kBlockM=64 for head_dim=128; 64-token alignment
                    # avoids launching empty M-tiles while bounding graph count.
                    query_cap = min(bucket, ((int(max_q) + 63) // 64) * 64)
            shape = (bucket, num_reqs)
            return BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE,
                num_tokens=bucket,
                num_reqs=num_reqs,
                num_active_loras=descriptor.num_active_loras,
            )

        def prepare_attn(input_batch, mode, *args, **kwargs):
            # Use V2's zero-length rows and padded block table for metadata.
            # The runner still delegates actual graph ownership to Scoring.
            if padded_rows:
                mode = CUDAGraphMode.FULL
            return native_prepare_attn(input_batch, mode, *args, **kwargs)

        def forward(**inputs):
            if not self.replays and not self.eager:
                # The first real pass can initialize backend kernels and workspaces.
                self.eager += 1
                return native_forward(**inputs)
            if bucket is None:
                self.eager += 1
                return native_forward(**inputs)

            context = get_forward_context()
            original_metadata = context.attn_metadata
            try:
                metadata, gdn_layout = _bound_attention_metadata(
                    original_metadata,
                    bucket,
                    self.max_model_len,
                    cuda=self.device == "cuda",
                    single_token_rows=single_token_rows,
                    query_cap=query_cap,
                    pad_gdn_chunks=padded_rows,
                    chunk_buffers=self._chunk_buffers,
                )
            except _LayoutChanged:
                self.eager += 1
                return native_forward(**inputs)
            if real_tokens != bucket:
                for name in ("input_ids", "positions"):
                    inputs[name][..., real_tokens:].zero_()

            live = (inputs, metadata, context.slot_mapping)
            key = (*shape, *gdn_layout)
            if single_token_rows:
                key = (*key, "single_token_rows")
            elif query_cap is not None and query_cap != bucket:
                key = (*key, ("q", query_cap))
            write_plan = kvbd.write_plan if kvbd is not None else None
            if kvbd is not None:
                if write_plan is not None and not self.exact_tokens:
                    src_idx, dst_idx, first = write_plan
                    written = src_idx.numel()
                    if written < bucket:
                        # Pad prefix writes to the bucket using reserved null
                        # page 0 so varying prefix lengths share one graph.
                        pair = self._write_plan_buffers.get(bucket)
                        if pair is None or pair[0].device != src_idx.device:
                            pair = (
                                torch.empty(bucket, dtype=src_idx.dtype, device=src_idx.device),
                                torch.empty(bucket, dtype=dst_idx.dtype, device=dst_idx.device),
                            )
                            self._write_plan_buffers[bucket] = pair
                        src_buf, dst_buf = pair
                        src_buf[:written].copy_(src_idx)
                        src_buf[written:].fill_(src_idx[0])
                        dst_buf[:written].copy_(dst_idx)
                        dst_buf[written:].zero_()
                        write_plan = (src_buf, dst_buf, first)
                        kvbd.write_plan = write_plan
                # Prefix graphs capture writes using their own index tensors.
                # Each replay refreshes the indices for its actual KV pages.
                live = (*live, write_plan)
                layout = None if write_plan is None else (write_plan[0].numel(), write_plan[2])
                key = (*key, layout)
            entry = self.graphs.get(key)
            if entry is None:
                context.attn_metadata = metadata
                try:
                    graph = self.capture(native_forward, inputs, **self.capture_options)
                finally:
                    context.attn_metadata = original_metadata
                if write_plan is not None:
                    kvbd.check_writes()
                self.graphs[key] = (live, graph)
                logger.info("Captured scoring backbone graph %s", key)
            else:
                captured, graph = entry
                copies = []
                try:
                    _replay_copies(captured, live, copies, set(), graph.host_updates)
                except _LayoutChanged:
                    self.eager += 1
                    return native_forward(**inputs)
                for target, source in copies:
                    target.copy_(source, non_blocking=True)
            graph.replay(metadata)
            if write_plan is not None:
                # Capture checked every layer's write hook. Device replay
                # executes those writes without reentering the Python hooks.
                kvbd.written_layers = len(kvbd.layers)
            self.replays += 1
            return graph.output

        row_metadata = (
            patch.object(runner.model_state, "prepare_attn", prepare_attn)
            if self.row_capacity is not None
            else nullcontext()
        )
        with (
            patch.object(manager, "dispatch", dispatch),
            patch.object(model, "forward", forward),
            row_metadata,
        ):
            yield


def can_capture_scoring_backbone(runner) -> bool:
    config = runner.vllm_config
    parallel = config.parallel_config
    is_hybrid = (
        bool(getattr(config.model_config, "is_hybrid", False))
        or config.model_config.hf_text_config.model_type == "qwen3_5"
    )
    # Full backbone capture targets Hybrid/GDN models with recurrent launch storms;
    # Dense models avoid token-bucket padding and stream-captured cuBLAS slowdowns.
    return (
        is_hybrid
        and not getattr(runner, "is_encoder_decoder", False)
        and not config.model_config.enforce_eager
        and config.lora_config is None
        and config.kv_transfer_config is None
        and config.speculative_config is None
        and parallel.world_size == parallel.data_parallel_size == 1
        and runner.device.type == "cuda"
    )

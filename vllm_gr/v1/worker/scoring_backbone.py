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
        names = [field.name for field in fields(target)]
        # V2 Ascend attaches this field after the upstream builder returns.
        if hasattr(target, "non_spec_prefill_metadata"):
            names.append("non_spec_prefill_metadata")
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
    pad_gdn_chunks: bool = False,
):
    by_object = {}
    gdn_layout = []
    for layer, original in metadata.items():
        identity = id(original)
        if identity not in by_object:
            bound = copy(original)
            if hasattr(bound, "max_query_len"):
                # Attention reads real row lengths from device buffers or
                # Ascend's updatable graph tasks.
                bound.max_query_len = 1 if single_token_rows else bucket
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
                        "offsetlist": None,
                        "mlist_len": 0,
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
                            # the first sequence. The variable-length kernels
                            # mask token loads and stores outside that row.
                            extra = indices.new_tensor([0, capacity]).expand(missing, -1)
                            bound.chunk_indices = torch.cat((indices, extra))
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
        self.row_capacity = None
        if self.device == "cuda":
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
        shape = None
        real_tokens = 0
        single_token_rows = False
        padded_rows = False

        def dispatch(num_reqs, num_tokens, uniform_token_count, **kwargs):
            nonlocal bucket, real_tokens, shape, single_token_rows, padded_rows
            descriptor = native_dispatch(num_reqs, num_tokens, uniform_token_count, **kwargs)
            real_tokens = num_tokens
            bucket = self._bucket(num_tokens)
            padded_rows = False
            if bucket is None:
                return descriptor
            single_token_rows = kwargs.get("max_query_len") == 1
            if single_token_rows:
                # A cached one-token suffix uses the recurrent decode kernel.
                # Keep one real token per row and capture its exact shape.
                bucket = num_tokens
            elif self.row_capacity is not None:
                num_reqs = self.row_capacity
                padded_rows = True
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
                    pad_gdn_chunks=padded_rows,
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
            write_plan = kvbd.write_plan if kvbd is not None else None
            if kvbd is not None:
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
    # The captured backbone has no encoder, adapter, distributed or cache connector work.
    return (
        config.model_config.hf_config.model_type == "qwen3_5"
        and getattr(config.model_config.multimodal_config, "language_model_only", False)
        and not config.model_config.enforce_eager
        and config.lora_config is None
        and config.kv_transfer_config is None
        and config.speculative_config is None
        and parallel.world_size == parallel.data_parallel_size == 1
        and runner.device.type == "cuda"
    )

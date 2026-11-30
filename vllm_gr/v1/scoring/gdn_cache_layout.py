# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Plan and bind independent device allocations for paged KV and GDN state."""

from dataclasses import dataclass, field, replace
from functools import wraps
from typing import Any

from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    MambaSpec,
    compute_layout_strides,
)

from vllm_gr.config import GRConfig
from vllm_gr.v1.scoring.gdn_kvbd import KVBDLayout

_LAYOUT_HOOK = "_gr_scoring_gdn_layout"


@dataclass(kw_only=True)
class ScoringGDNCacheConfig(KVCacheConfig):
    gdn_num_blocks: int
    gdn_working_blocks: int
    kvbd_layout: KVBDLayout | None = None
    kvbd_storage: Any = field(default=None, init=False, repr=False)


def _state_slots(config):
    return GRConfig.from_vllm_config(config).deployment.scoring_gdn_slots


def _cache_groups(specs):
    attention = []
    state = []
    for name, spec in specs.items():
        if type(spec) is FullAttentionSpec:
            attention.append((name, spec))
        elif isinstance(spec, MambaSpec) and spec.mamba_type is MambaAttentionBackendEnum.GDN_ATTN:
            if spec.page_size_bytes != spec.state_content_size_bytes:
                raise ValueError("Independent GDN slots must use the unpadded state size")
            state.append((name, spec))
        else:
            raise ValueError("Independent GDN cache requires Full Attention and GDN layers")
    if not attention or not state:
        raise ValueError("Independent GDN cache requires Full Attention and GDN layers")

    groups = []
    for layers in (attention, state):
        names, specs = zip(*layers, strict=True)
        spec = specs[0]
        if any(candidate != spec for candidate in specs):
            raise ValueError("Independent GDN cache requires homogeneous layers in each pool")
        groups.append(KVCacheGroupSpec(list(names), spec))
    if groups[0].kv_cache_spec.block_size != groups[1].kv_cache_spec.block_size:
        raise ValueError("Native scoring checkpoints must align to an Attention KV page")
    return groups


def _pool_page_bytes(group):
    return len(group.layer_names) * group.kv_cache_spec.page_size_bytes


def _make_config(
    config, groups, attention_blocks, gdn_blocks, gdn_working_blocks, kvbd_layout=None
):
    layout = config.cache_config.get_resolved_kv_cache_layout()
    tensors = []
    for group, count in zip(groups, (attention_blocks, gdn_working_blocks), strict=True):
        layer_stride, block_stride, *_ = compute_layout_strides(
            group.kv_cache_spec, count, len(group.layer_names), layout
        )
        tensors.append(
            KVCacheTensor(
                size=count * _pool_page_bytes(group),
                layers=group.layer_names,
                layer_stride=layer_stride,
                block_stride=block_stride,
            )
        )
    return ScoringGDNCacheConfig(
        num_blocks=attention_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=groups,
        prefix_cache_retention_interval=config.cache_config.prefix_cache_retention_interval,
        gdn_num_blocks=gdn_blocks,
        gdn_working_blocks=gdn_working_blocks,
        kvbd_layout=kvbd_layout,
    )


def _plan_cache(config, worker_specs, available_memory, slots):
    if slots < 3:
        raise ValueError("Independent GDN cache requires at least three usable state slots")
    # Both pools reserve index zero. In KVBD mode logical checkpoint IDs and
    # request-local physical state indices have separate capacities.
    gdn_blocks = slots + 1
    use_kvbd = GRConfig.from_vllm_config(config).deployment.scoring_gdn_cache_mode == "kvbd"
    worker_groups = [_cache_groups(specs) for specs in worker_specs]
    working_blocks = config.scheduler_config.max_num_seqs + 1 if use_kvbd else gdn_blocks
    layouts = [
        KVBDLayout.from_gdn_group(gdn, config) if use_kvbd else None for _, gdn in worker_groups
    ]
    page_counts = []
    for (attention, gdn), layout, memory in zip(
        worker_groups, layouts, available_memory, strict=True
    ):
        fixed_bytes = working_blocks * _pool_page_bytes(gdn)
        page_bytes = _pool_page_bytes(attention)
        if layout is not None:
            fixed_bytes += gdn_blocks * layout.conv_bytes_per_checkpoint
            # KVBD uses its own backing storage. Reserve enough for every
            # Attention page to become part of a published prefix.
            page_bytes += attention.kv_cache_spec.block_size * layout.bytes_per_token
        page_counts.append((memory - fixed_bytes) // page_bytes)
    attention_blocks = min(page_counts)
    override = config.cache_config.num_gpu_blocks_override
    if override is not None:
        if override > attention_blocks:
            raise ValueError("Requested Attention KV pages exceed the budget after reserving GDN")
        attention_blocks = override
    token_capacity = (attention_blocks - 1) * config.cache_config.block_size
    max_len = config.model_config.max_model_len
    if token_capacity <= 0:
        raise ValueError("GPU cache budget cannot fit the requested GDN slots and Attention KV")
    if token_capacity < max_len:
        if config.model_config.original_max_model_len != -1:
            raise ValueError(
                f"Attention KV fits {token_capacity} tokens after reserving GDN, "
                f"but max_model_len is {max_len}"
            )
        config.model_config.max_model_len = token_capacity
    return [
        _make_config(config, groups, attention_blocks, gdn_blocks, working_blocks, layout)
        for groups, layout in zip(worker_groups, layouts, strict=True)
    ]


def install_gdn_cache_planner():
    from vllm.v1.core import kv_cache_utils
    from vllm.v1.engine import core

    original = core.get_kv_cache_configs
    if getattr(original, _LAYOUT_HOOK, False):
        return

    @wraps(original)
    def get_kv_cache_configs(vllm_config, kv_cache_specs, available_memory):
        slots = _state_slots(vllm_config)
        if slots is None:
            return original(vllm_config, kv_cache_specs, available_memory)
        return _plan_cache(vllm_config, kv_cache_specs, available_memory, slots)

    setattr(get_kv_cache_configs, _LAYOUT_HOOK, True)
    core.get_kv_cache_configs = get_kv_cache_configs

    native_concurrency = kv_cache_utils.get_max_concurrency_for_kv_cache_config

    @wraps(native_concurrency)
    def max_concurrency(vllm_config, kv_cache_config):
        if not isinstance(kv_cache_config, ScoringGDNCacheConfig):
            return native_concurrency(vllm_config, kv_cache_config)
        attention, state = kv_cache_config.kv_cache_groups
        max_len = vllm_config.model_config.max_model_len
        attention_pages = cdiv(max_len, attention.kv_cache_spec.block_size)
        state_spec = state.kv_cache_spec
        state_slots = cdiv(
            state_spec.max_memory_usage_bytes(vllm_config), state_spec.page_size_bytes
        )
        return min(
            (kv_cache_config.num_blocks - 1) / attention_pages,
            (kv_cache_config.gdn_num_blocks - 1) / state_slots,
        )

    kv_cache_utils.get_max_concurrency_for_kv_cache_config = max_concurrency


def _install_alignment_hook(platform):
    original = platform._align_hybrid_block_size
    if getattr(original, _LAYOUT_HOOK, False):
        return

    @classmethod
    @wraps(original.__func__)
    def align(cls, config, backend):
        if _state_slots(config) is None:
            return original.__func__(cls, config, backend)
        cache = config.cache_config
        if cache.mamba_cache_mode != "align":
            raise ValueError("Independent GDN cache requires mamba_cache_mode=align")
        # Retain the size chosen by the Attention backend. The GDN block size
        # is a logical checkpoint interval, not the physical state slot size.
        cache.mamba_block_size = cache.block_size
        cache.mamba_page_size_padded = None

    setattr(align.__func__, _LAYOUT_HOOK, True)
    platform._align_hybrid_block_size = align


def install_gdn_cache_worker_layout():
    from vllm.platforms import current_platform

    _install_alignment_hook(type(current_platform))
    from vllm.v1.worker.gpu import attn_utils, cudagraph_utils

    native_allocate = attn_utils.allocate_kv_cache
    if getattr(native_allocate, _LAYOUT_HOOK, False):
        return

    @wraps(native_allocate)
    def allocate(config, device, layout, kernel_block_sizes=None):
        if not isinstance(config, ScoringGDNCacheConfig):
            return native_allocate(config, device, layout, kernel_block_sizes)
        attention, state = config.kv_cache_tensors
        counts = (config.num_blocks, config.gdn_working_blocks)
        caches = {}
        for index, (tensor, count) in enumerate(zip((attention, state), counts, strict=True)):
            if index == 1 and config.kvbd_layout is not None:
                from vllm_gr.v1.worker.gdn_kvbd_storage import KVBDStorage

                storage = KVBDStorage(config, device)
                config.kvbd_storage = storage
            pool = replace(config, num_blocks=count, kv_cache_tensors=[tensor])
            caches.update(native_allocate(pool, device, layout, kernel_block_sizes))

        return caches

    native_profile = cudagraph_utils._init_minimal_kv_cache_for_profiling

    @wraps(native_profile)
    def init_minimal(runner):
        if _state_slots(runner.vllm_config) is None:
            return native_profile(runner)
        groups = _cache_groups(runner.get_kv_cache_spec())
        count = 1 + min(runner.max_num_reqs, runner.compilation_config.max_cudagraph_capture_size)
        config = _make_config(runner.vllm_config, groups, count, count, count)
        runner.initialize_kv_cache(config, is_profiling=True)
        runner.cache_config.num_gpu_blocks = config.num_blocks

    setattr(allocate, _LAYOUT_HOOK, True)
    attn_utils.allocate_kv_cache = allocate
    cudagraph_utils._init_minimal_kv_cache_for_profiling = init_minimal

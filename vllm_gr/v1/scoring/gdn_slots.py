# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Bind GDN state-slot ownership to its independent device allocation."""

from collections.abc import Sequence
from functools import wraps
from types import MethodType
from typing import TYPE_CHECKING

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import FullAttentionSpec

from vllm_gr.config import GRConfig
from vllm_gr.v1.scoring.gdn_cache_layout import ScoringGDNCacheConfig

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.scheduler import Scheduler

_GDN_SLOT_HOOK = "_gr_scoring_gdn_slots_hook"


def _blocks_to_allocate(
    coordinator: HybridKVCacheCoordinator,
    request_id: str,
    num_tokens: int,
    new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
    num_encoder_tokens: int,
    total_computed_tokens: int,
    num_local_computed_tokens: int,
    num_tokens_main_model: int,
    apply_admission_cap: bool = False,
) -> int:
    attention_required = 0
    state_required = 0
    for manager, blocks in zip(coordinator.single_type_managers, new_computed_blocks):
        count = manager.get_num_blocks_to_allocate(
            request_id,
            num_tokens,
            blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap=apply_admission_cap,
        )
        if isinstance(manager, MambaManager):
            state_required += count
        else:
            attention_required += count

    # The native admission check compares against the attention pool. Fail
    # that check before it touches cache hits if the state pool is exhausted.
    if state_required > coordinator.scoring_gdn_pool.get_num_free_blocks():
        return coordinator.block_pool.num_gpu_blocks + 1
    return attention_required


def partition_gdn_slots(cache: "KVCacheManager", num_slots: int) -> BlockPool:
    coordinator = cache.coordinator
    if not isinstance(coordinator, HybridKVCacheCoordinator):
        raise ValueError("gr.scoring_gdn_slots requires a Hybrid prefix cache")

    managers = coordinator.single_type_managers
    state_managers = [manager for manager in managers if isinstance(manager, MambaManager)]
    if not state_managers or any(
        not isinstance(manager, MambaManager)
        and not isinstance(manager.kv_cache_spec, FullAttentionSpec)
        for manager in managers
    ):
        raise ValueError("gr.scoring_gdn_slots requires Full Attention and GDN cache groups")
    if any(manager.mamba_cache_mode != "align" for manager in state_managers):
        raise ValueError("gr.scoring_gdn_slots requires mamba_cache_mode=align")

    attention = coordinator.block_pool
    # IDs are local to their own physical allocations. ID 0 remains the
    # sentinel in both pools.
    state = BlockPool(num_slots + 1, attention.enable_caching, attention.hash_block_size)
    for manager in state_managers:
        manager.block_pool = state
        manager._null_block = state.null_block

    coordinator.verify_and_split_kv_cache_groups()
    coordinator.scoring_gdn_pool = state
    coordinator.get_num_blocks_to_allocate = MethodType(_blocks_to_allocate, coordinator)

    native_reset = coordinator.reset_prefix_cache

    def reset_prefix_cache():
        # Native reset checks each pool while clearing it. Check both before
        # either reset mutates its hash index.
        if any(
            pool.get_num_free_blocks() != pool.num_gpu_blocks - 1 for pool in (attention, state)
        ):
            return False
        return native_reset()

    coordinator.reset_prefix_cache = reset_prefix_cache
    return state


def install_gdn_slot_pool(scheduler_cls: type["Scheduler"]) -> None:
    original = scheduler_cls.__init__
    if getattr(original, _GDN_SLOT_HOOK, False):
        return

    @wraps(original)
    def initialize(self, *args, **kwargs):
        config = kwargs.get("vllm_config", args[0] if args else None)
        gr = GRConfig.from_vllm_config(config)
        slots = gr.deployment.scoring_gdn_slots
        original(self, *args, **kwargs)
        if slots is None:
            return

        if (
            config.device_config.device_type != "cuda"
            or not config.use_v2_model_runner
            or config.kv_transfer_config is not None
            or config.speculative_config is not None
            or gr.beam_max_width is not None
            or self.enable_kv_cache_events
        ):
            raise ValueError(
                "gr.scoring_gdn_slots requires CUDA V2 with Beam, speculative "
                "decoding, KV transfer and KV cache events disabled"
            )
        kv_cache_config = self.kv_cache_manager.coordinator.kv_cache_config
        if (
            not isinstance(kv_cache_config, ScoringGDNCacheConfig)
            or kv_cache_config.gdn_num_blocks != slots + 1
        ):
            raise RuntimeError("GDN slot pool and device allocation capacities must agree")
        partition_gdn_slots(self.kv_cache_manager, slots)
        if kv_cache_config.kvbd_layout is not None:
            coordinator = self.kv_cache_manager.coordinator
            page_tokens = coordinator.scheduler_block_size
            if page_tokens != kv_cache_config.kv_cache_groups[0].kv_cache_spec.block_size:
                raise ValueError("GDN KVBD requires one Attention KV page per scheduler block")
            threshold = self.scheduler_config.long_prefill_token_threshold
            if self.max_num_scheduled_tokens < page_tokens or 0 < threshold < page_tokens:
                raise ValueError("GDN KVBD requires a prefill chunk budget of at least one KV page")
            coordinator.scoring_gdn_kvbd = True

    setattr(initialize, _GDN_SLOT_HOOK, True)
    scheduler_cls.__init__ = initialize


def gdn_slot_pool_installed(scheduler_cls: type["Scheduler"]) -> bool:
    return bool(getattr(scheduler_cls.__init__, _GDN_SLOT_HOOK, False))

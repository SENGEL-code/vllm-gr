# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Apply the scoring prefix cap to the native vLLM cache manager."""

from functools import wraps

from .protocol import SCORING_ARGS_KEY, parse_scoring_args

_SCORING_CACHE_HOOK = "_gr_scoring_cache_hook"


def scoring_boundary(request) -> int | None:
    extra_args = getattr(getattr(request, "sampling_params", None), "extra_args", None)
    if not extra_args or SCORING_ARGS_KEY not in extra_args:
        return None
    args = parse_scoring_args(extra_args, request.num_prompt_tokens)
    return None if args is None else args[0]


def aligned_scoring_boundary(request, block_size: int) -> int | None:
    boundary = scoring_boundary(request)
    if boundary is None:
        return None
    # The last input token supplies the scoring readout.
    boundary = min(boundary, request.num_prompt_tokens - 1)
    return boundary - boundary % block_size


def _cap_write(original):
    @wraps(original)
    def cache_blocks(self, request, num_computed_tokens):
        boundary = aligned_scoring_boundary(request, self.scheduler_block_size)
        if boundary is not None:
            # Publish only complete shared blocks. The full prompt still has
            # private KV and running GDN state for its own forward.
            num_computed_tokens = min(num_computed_tokens, boundary)

        return original(self, request, num_computed_tokens)

    setattr(cache_blocks, _SCORING_CACHE_HOOK, True)
    return cache_blocks


def _cap_lookup(original):
    @wraps(original)
    def get_computed_blocks(self, request):
        coordinator = self.coordinator
        limit = aligned_scoring_boundary(request, coordinator.scheduler_block_size)
        if limit is None:
            return original(self, request)
        if not self.prefix_cache_lookup_enabled(request):
            return self.empty_kv_cache_blocks, 0, 0

        if limit <= 0:
            return self.empty_kv_cache_blocks, 0, 0

        # The coordinator owns the common hit boundary across attention KV and
        # recurrent state. A KV-only match is insufficient for Hybrid replay.
        blocks, hit, uncached = coordinator.find_longest_cache_hit(request.block_hashes, limit)
        if (
            hit
            and self.enable_kv_cache_events
            and getattr(request, "kv_cache_report_mode", None) == "full"
        ):
            coordinator.emit_cached_block_events(request, blocks)

        shared_prefix_boundary = hit + uncached if uncached else 0
        return self.create_kv_cache_blocks(blocks), hit, shared_prefix_boundary

    setattr(get_computed_blocks, _SCORING_CACHE_HOOK, True)
    return get_computed_blocks


def _keep_scoring_checkpoint(original):
    @wraps(original)
    def replay_boundaries(self, request):
        boundaries = original(self, request)
        boundary = aligned_scoring_boundary(request, self.scheduler_block_size)
        if boundary:
            # Sparse Hybrid retention otherwise keeps only the native prompt
            # replay point, which may be beyond this request's publication cap.
            return (*boundaries, boundary)
        return boundaries

    setattr(replay_boundaries, _SCORING_CACHE_HOOK, True)
    return replay_boundaries


def _split_at_boundary(original):
    @wraps(original)
    def split(
        self,
        request,
        num_new_tokens,
        num_new_local_computed_tokens=0,
        num_external_computed_tokens=0,
    ):
        size = self.kv_cache_manager.coordinator.scheduler_block_size
        boundary = aligned_scoring_boundary(request, size)
        if boundary is not None:
            start = (
                request.num_computed_tokens
                + num_new_local_computed_tokens
                + num_external_computed_tokens
            )
            if start < boundary and (
                getattr(self, "has_mamba_layers", False)
                or getattr(self, "_scoring_force_prefix_split", True)
            ):
                # The native align-mode state kernel materializes a checkpoint
                # at the end of the chunk before the suffix mutates its state.
                num_new_tokens = min(num_new_tokens, boundary - start)
            if not self.has_mamba_layers or self.cache_config.mamba_cache_mode != "align":
                return num_new_tokens
            if (
                start >= boundary
                and start % self.cache_config.block_size == 0
                and (start + num_new_tokens == request.num_prompt_tokens)
            ):
                # No suffix checkpoint will be published. From an aligned
                # state, V2 can compute the whole final chunk in one forward.
                return num_new_tokens

        return original(
            self,
            request,
            num_new_tokens,
            num_new_local_computed_tokens,
            num_external_computed_tokens,
        )

    setattr(split, _SCORING_CACHE_HOOK, True)
    return split


def _ephemeral_count_blocks(original):
    @wraps(original)
    def get_num_blocks_to_allocate(
        self,
        request_id,
        num_tokens,
        new_computed_blocks,
        total_computed_tokens,
        num_local_computed_tokens,
        num_tokens_main_model,
        apply_admission_cap=False,
    ):
        ephemeral = getattr(self, "_scoring_ephemeral_boundaries", None)
        if ephemeral is not None and request_id in ephemeral:
            cap = ephemeral[request_id]
            num_tokens = min(num_tokens, cap)
            num_tokens_main_model = min(num_tokens_main_model, cap)
        return original(
            self,
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap=apply_admission_cap,
        )

    setattr(get_num_blocks_to_allocate, _SCORING_CACHE_HOOK, True)
    return get_num_blocks_to_allocate


def _ephemeral_alloc_blocks(original):
    @wraps(original)
    def allocate_new_blocks(self, request_id, num_tokens, num_tokens_main_model):
        ephemeral = getattr(self, "_scoring_ephemeral_boundaries", None)
        if ephemeral is None or request_id not in ephemeral:
            return original(self, request_id, num_tokens, num_tokens_main_model)

        cap = ephemeral[request_id]
        allocated = original(
            self,
            request_id,
            min(num_tokens, cap),
            min(num_tokens_main_model, cap),
        )
        req_blocks = self.req_to_blocks[request_id]
        num_required = (num_tokens + self.block_size - 1) // self.block_size
        missing = num_required - len(req_blocks)
        if missing <= 0:
            return allocated

        null_blk = self._null_block
        null_blk.ref_cnt += missing
        pad_blocks = [null_blk] * missing
        req_blocks.extend(pad_blocks)
        if getattr(self, "_record_new_block_ids", False):
            self.new_block_ids.extend([null_blk.block_id] * missing)
        return allocated + pad_blocks

    setattr(allocate_new_blocks, _SCORING_CACHE_HOOK, True)
    return allocate_new_blocks


def install_scoring_cache_policy(scheduler_cls) -> None:
    from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator, KVCacheCoordinator
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

    for cls in (KVCacheCoordinator, HybridKVCacheCoordinator):
        if not getattr(cls.cache_blocks, _SCORING_CACHE_HOOK, False):
            cls.cache_blocks = _cap_write(cls.cache_blocks)
    if not getattr(KVCacheCoordinator.get_replay_boundaries, _SCORING_CACHE_HOOK, False):
        KVCacheCoordinator.get_replay_boundaries = _keep_scoring_checkpoint(
            KVCacheCoordinator.get_replay_boundaries
        )
    if not getattr(KVCacheManager.get_computed_blocks, _SCORING_CACHE_HOOK, False):
        KVCacheManager.get_computed_blocks = _cap_lookup(KVCacheManager.get_computed_blocks)
    if not getattr(FullAttentionManager.get_num_blocks_to_allocate, _SCORING_CACHE_HOOK, False):
        FullAttentionManager.get_num_blocks_to_allocate = _ephemeral_count_blocks(
            FullAttentionManager.get_num_blocks_to_allocate
        )
    if not getattr(FullAttentionManager.allocate_new_blocks, _SCORING_CACHE_HOOK, False):
        FullAttentionManager.allocate_new_blocks = _ephemeral_alloc_blocks(
            FullAttentionManager.allocate_new_blocks
        )
    if not getattr(scheduler_cls._mamba_block_aligned_split, _SCORING_CACHE_HOOK, False):
        scheduler_cls._mamba_block_aligned_split = _split_at_boundary(
            scheduler_cls._mamba_block_aligned_split
        )


def scoring_cache_policy_installed(scheduler_cls) -> bool:
    from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator, KVCacheCoordinator
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    return all(
        getattr(method, _SCORING_CACHE_HOOK, False)
        for method in (
            KVCacheManager.get_computed_blocks,
            KVCacheCoordinator.cache_blocks,
            KVCacheCoordinator.get_replay_boundaries,
            HybridKVCacheCoordinator.cache_blocks,
            scheduler_cls._mamba_block_aligned_split,
        )
    )

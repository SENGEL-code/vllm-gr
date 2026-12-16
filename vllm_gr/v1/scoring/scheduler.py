# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Pack one Native Scoring forward through the vLLM scheduler."""

import os
from collections import Counter, deque
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from itertools import chain, islice
from time import time
from typing import TYPE_CHECKING, Any, Literal

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheSpecKind

from vllm_gr.config import GRConfig

from .cache_policy import aligned_scoring_boundary, scoring_boundary
from .gdn_kvbd import attach_kvbd_rows
from .graph_policy import scoring_graph_token_cap
from .protocol import SCORING_GROUP_KEY

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import Request

SCORING_DISPATCH_ATTR = "_gr_scoring_dispatch"
_MISS_WAIT_SECONDS = 0.250
_CASCADE_MIN_SAVED_TOKENS = 4096
_Lane = Literal["hit", "miss"]


@dataclass(frozen=True)
class ScoringDispatch:
    ephemeral_boundaries: dict[str, int] | None = None
    prefix_group_keys: dict[str, Any] | None = None


@dataclass(frozen=True)
class _Row:
    request: "Request"
    boundary: int
    computed: int
    blocks: "KVCacheBlocks | None" = None
    shared_prefix_boundary: int = 0

    @property
    def is_hit(self) -> bool:
        return self.boundary > 0 and self.computed == self.boundary


def _iter_queue_rows(scheduler: "Scheduler", requests, scan_limit: int):
    cache = scheduler.kv_cache_manager
    size = cache.coordinator.scheduler_block_size
    can_memo = bool(getattr(cache, "enable_caching", False)) and not bool(
        getattr(cache, "enable_kv_cache_events", False)
    )
    hash_block_size = (
        getattr(getattr(cache, "block_pool", None), "hash_block_size", size) if can_memo else size
    )
    step_memo: dict[tuple[Any, int], tuple[Any, int, int]] | None = {} if can_memo else None
    for request in islice(requests, scan_limit):
        boundary = aligned_scoring_boundary(request, size)
        if boundary is None:
            raise RuntimeError("Native scoring requires a scoring-only engine batch")
        memo_key = None
        if (
            step_memo is not None
            and boundary > 0
            and not getattr(request, "skip_reading_prefix_cache", False)
        ):
            hashes = request.block_hashes
            idx = boundary // hash_block_size - 1
            if 0 <= idx < len(hashes):
                memo_key = (hashes[idx], boundary)
        cached_res = (
            step_memo.get(memo_key) if (step_memo is not None and memo_key is not None) else None
        )
        if cached_res is not None:
            blocks, hit, shared_prefix_boundary = cached_res
        else:
            blocks, hit, shared_prefix_boundary = cache.get_computed_blocks(request)
            if step_memo is not None and memo_key is not None:
                step_memo[memo_key] = (blocks, hit, shared_prefix_boundary)
        yield _Row(request, boundary, hit, blocks, shared_prefix_boundary)


def _queue_rows(scheduler: "Scheduler", requests, scan_limit: int) -> list[_Row]:
    return list(_iter_queue_rows(scheduler, requests, scan_limit))


def _prefix_key(scheduler: "Scheduler", row: _Row):
    block_size = scheduler.kv_cache_manager.block_pool.hash_block_size
    hashes = row.request.block_hashes
    index = row.boundary // block_size - 1
    if index < 0 or index >= len(hashes):
        return None
    return hashes[index]


def _can_share_prefix_in_forward(scheduler: "Scheduler") -> bool:
    """Use native admission when each layer writes paged KV before attention."""
    cache = scheduler.kv_cache_manager
    config = scheduler.vllm_config
    managers = cache.coordinator.single_type_managers
    if len(managers) != 1 or type(managers[0]) is not FullAttentionManager:
        return False
    spec = managers[0].kv_cache_spec
    if (
        getattr(scheduler, "has_mamba_layers", True)
        or config.model_config.is_hybrid
        or config.model_config.use_mla
        or spec.sliding_window is not None
        or not cache.enable_caching
        or config.kv_transfer_config is not None
        or config.speculative_config is not None
        or config.parallel_config.decode_context_parallel_size != 1
        or config.parallel_config.prefill_context_parallel_size != 1
    ):
        return False

    attention = config.attention_config
    backend = (attention.backend_per_kind or {}).get(
        KVCacheSpecKind.FULL_ATTENTION, attention.backend
    )
    if backend is None:
        from vllm.config import set_current_vllm_config
        from vllm.v1.attention.selector import get_attn_backend

        model = config.model_config
        with set_current_vllm_config(config):
            implementation = get_attn_backend(
                spec.head_size,
                model.dtype,
                config.cache_config.cache_dtype,
                num_heads=model.get_num_attention_heads(config.parallel_config),
            )
        return implementation.get_name() == "FLASH_ATTN"
    return backend == AttentionBackendEnum.FLASH_ATTN


def _step_tokens(scheduler: "Scheduler", row: _Row, budget: int) -> int:
    request = row.request
    remaining = request.num_prompt_tokens - row.computed
    limit = scheduler.scheduler_config.long_prefill_token_threshold or remaining
    tokens = min(remaining, budget, limit)
    if not getattr(scheduler, "need_mamba_block_aligned_split", True):
        return tokens
    new_local = row.computed if row.blocks is not None else 0
    return scheduler._mamba_block_aligned_split(request, tokens, new_local)


class _StepCapacity:
    """Account for both pools using the same block managers as native admission."""

    def __init__(self, cache):
        self.cache = cache
        self.managers = tuple(getattr(cache.coordinator, "single_type_managers", ()))
        self.available = {
            manager.block_pool: manager.block_pool.get_num_free_blocks()
            for manager in self.managers
        }
        self.shared = set()
        if self.managers:
            # Mamba tracks same-step cache publications. The planner must see
            # the same starting state as the native schedule call below.
            cache.new_step_starts()

    def reserve(self, row: _Row, tokens: int) -> bool:
        if not self.managers:
            return True
        computed = row.computed
        end = computed + tokens
        request_id = row.request.request_id
        groups = (
            row.blocks.blocks if row.blocks is not None else self.cache.empty_kv_cache_blocks.blocks
        )
        costs: dict[Any, int] = {}
        shared = set()
        for manager, blocks in zip(self.managers, groups, strict=True):
            pool = manager.block_pool
            had_entry = request_id in manager.req_to_blocks
            try:
                cost = manager.get_num_blocks_to_allocate(
                    request_id, end, blocks, computed, computed, end, apply_admission_cap=True
                )
            finally:
                # Align-mode estimation can create an empty defaultdict entry.
                if not had_entry:
                    manager.req_to_blocks.pop(request_id, None)
            for block in blocks:
                if block.is_null or block.ref_cnt != 0:
                    continue
                key = (pool, block.block_id)
                if key in self.shared or key in shared:
                    cost -= 1
                shared.add(key)
            costs[pool] = costs.get(pool, 0) + max(0, cost)
        if any(count > self.available[pool] for pool, count in costs.items()):
            return False
        for pool, count in costs.items():
            self.available[pool] -= count
        self.shared.update(shared)
        return True


def _should_reserve_cold_prefixes(
    scheduler: "Scheduler",
    groups: dict[_Lane, list[_Row]],
    budget: int,
    row_limit: int,
) -> bool:
    """Predict a two-step finish for one complete, opt-in Hybrid scoring batch."""
    hits, misses = groups["hit"], groups["miss"]
    if not hits or not misses:
        return False
    group = hits[0].request.sampling_params.extra_args.get(SCORING_GROUP_KEY)
    size = len(hits) + len(misses)
    config = scheduler.scheduler_config
    if (
        not isinstance(group, list)
        or len(group) != 2
        or group[1] != size
        or size > row_limit
        or size != len(scheduler.waiting)
        or scheduler.skipped_waiting
        or config.async_scheduling
        or not config.enable_chunked_prefill
        or config.long_prefill_token_threshold
        or not scheduler.kv_cache_manager.enable_caching
        or not scheduler.has_mamba_layers
        or scheduler.cache_config.mamba_cache_mode != "align"
    ):
        return False

    for row in chain(hits, misses):
        req = row.request
        if (
            req.sampling_params.extra_args.get(SCORING_GROUP_KEY) != group
            or req.num_computed_tokens
            or getattr(req, "num_preemptions", 0)
            or getattr(req, "skip_reading_prefix_cache", False)
            or row.shared_prefix_boundary
        ):
            return False

    # Count each checkpoint once, but every sibling needs its own readout.
    producers = set()
    prefix_tokens = second_step = 0
    for row in misses:
        if row.computed or not row.boundary:
            return False
        key = _prefix_key(scheduler, row)
        if key is None:
            return False
        if key not in producers:
            producers.add(key)
            prefix_tokens += row.boundary
            if prefix_tokens > budget or _step_tokens(scheduler, row, budget) != row.boundary:
                return False
        second_step += row.request.num_prompt_tokens - row.boundary

    # Mirror the packer's skip-and-continue rule for short hits in both orders.
    # Summing all hits would mispredict a baseline that skips a large suffix.
    baseline_left = budget
    reserved_left = budget - prefix_tokens
    for row in hits:
        suffix = row.request.num_prompt_tokens - row.computed
        if suffix > budget:
            return False
        if suffix <= baseline_left:
            baseline_left -= suffix
        if suffix <= reserved_left:
            reserved_left -= suffix
        else:
            second_step += suffix
    return baseline_left < prefix_tokens and second_step <= budget


def _pack_waiting(
    scheduler: "Scheduler",
    running: list[_Row],
    groups: dict[_Lane, list[_Row]],
    budget: int,
    row_limit: int,
    aged: list[_Row],
    *,
    reserve_cold_prefixes: bool = False,
) -> list[tuple[_Row, int]]:
    """Charge current chunks and defer siblings until a preceding step can publish."""
    cache = scheduler.kv_cache_manager
    seen = set()
    capacity = _StepCapacity(cache)
    for row in running:
        tokens = _step_tokens(scheduler, row, budget)
        if tokens and not capacity.reserve(row, tokens):
            # Allow native preemption to make progress on the running batch.
            return []
        budget -= tokens
        if cache.enable_caching and row.computed < row.boundary:
            seen.add(_prefix_key(scheduler, row))
        if budget == 0:
            return []

    misses = groups["miss"]
    aged_ids = {row.request.request_id for row in aged}
    has_hits = bool(groups["hit"])
    block_sz = cache.coordinator.scheduler_block_size
    aged_cap = (
        (max(block_sz, budget // 4) if len(aged) == 1 else max(6 * block_sz, budget // 2))
        if (aged and has_hits and scheduler.scheduler_config.enable_chunked_prefill)
        else budget
    )
    aged_used = 0
    deferred_aged: list[_Row] = []
    selected: list[tuple[_Row, int]] = []
    first_fit = None
    order = (
        chain(misses, groups["hit"])
        if reserve_cold_prefixes
        else chain(
            aged,
            groups["hit"],
            deferred_aged,
            (r for r in misses if r.request.request_id not in aged_ids),
        )
    )
    for row in order:
        if len(selected) == row_limit or budget == 0:
            break
        is_early_aged = has_hits and row.request.request_id in aged_ids and row not in deferred_aged
        if is_early_aged and aged_used >= aged_cap:
            deferred_aged.append(row)
            continue
        key = (
            _prefix_key(scheduler, row)
            if cache.enable_caching and row.computed < row.boundary
            else None
        )
        if key is not None and key in seen:
            continue
        remaining = row.request.num_prompt_tokens - row.computed
        if not scheduler.scheduler_config.enable_chunked_prefill and remaining > budget:
            continue
        row_budget = budget
        if is_early_aged and scheduler.scheduler_config.enable_chunked_prefill:
            # Old misses share a bounded slice before hits, leaving the rest
            # of the bucket available to latency-sensitive hits and siblings.
            first_cap = max(block_sz, budget // 4) if row is aged[0] else aged_cap - aged_used
            row_budget = min(budget, aged_cap - aged_used, first_cap)
        tokens = _step_tokens(scheduler, row, row_budget)
        if tokens == 0:
            continue
        # Keep short hits intact when they can run in a future step. Misses
        # and long hits can use the remaining budget for a valid chunk.
        if row.is_hit and tokens < remaining <= scheduler.max_num_scheduled_tokens and selected:
            continue
        if first_fit is None:
            first_fit = (row, tokens)
        if not capacity.reserve(row, tokens):
            continue
        selected.append((row, tokens))
        budget -= tokens
        if is_early_aged:
            aged_used += tokens
        if key is not None:
            seen.add(key)
    # Native admission may trim or recycle blocks that our preflight counts.
    # Give it one unpinned-by-other-rows candidate if preflight could not fit any.
    if not selected and not running and first_fit is not None:
        return [first_fit]
    return selected


def _plan_fifo(
    scheduler: "Scheduler",
    running: list[_Row],
    waiting: list[_Row],
    budget: int,
    aged_before: float,
) -> tuple[list[_Row], list[_Row], dict[str, int]]:
    """Estimate an admissible FIFO prefix before pinning any cached blocks."""
    capacity = _StepCapacity(scheduler.kv_cache_manager)
    for row in running:
        tokens = _step_tokens(scheduler, row, budget)
        if tokens and not capacity.reserve(row, tokens):
            return waiting, [], {}
        budget -= tokens
    limits = {}
    if waiting and budget and scheduler.scheduler_config.enable_chunked_prefill:
        head = waiting[0]
        # A young cold Doc that cannot fit may leave room for short hits.
        if (
            head.computed < head.boundary
            and head.boundary - head.computed > budget
            and head.request.arrival_time > aged_before
        ):
            head_budget = min(_step_tokens(scheduler, head, budget), max(1, budget // 2))
            reserved = budget - head_budget
            followers = []
            for row in waiting[1:]:
                remaining = row.request.num_prompt_tokens - row.computed
                if row.is_hit and remaining <= reserved:
                    followers.append(row)
                    reserved -= remaining
            if followers:
                limits[head.request.request_id] = head_budget
                moved = {row.request.request_id for row in followers}
                remaining_rows = (r for r in waiting[1:] if r.request.request_id not in moved)
                waiting = [head, *followers, *remaining_rows]
    cache = scheduler.kv_cache_manager
    block_sz = cache.coordinator.scheduler_block_size
    fast_capacity = (
        len(capacity.managers) == 1
        and type(capacity.managers[0]) is FullAttentionManager
        and capacity.available[capacity.managers[0].block_pool]
        >= (budget + block_sz - 1) // block_sz + len(waiting)
    )
    published = set()
    if cache.enable_caching:
        for row in running:
            if row.boundary > 0 and row.computed < row.boundary:
                t = _step_tokens(scheduler, row, budget + row.request.num_prompt_tokens)
                if row.computed + t >= row.boundary:
                    key = _prefix_key(scheduler, row)
                    if key is not None:
                        published.add(key)
    planned = []
    for row in waiting:
        if budget == 0:
            break
        key = _prefix_key(scheduler, row) if cache.enable_caching and row.boundary > 0 else None
        same_step_hit = key is not None and key in published and row.computed < row.boundary
        eff_computed = row.boundary if same_step_hit else row.computed
        eff_row = (
            _Row(row.request, row.boundary, eff_computed, row.blocks, row.shared_prefix_boundary)
            if same_step_hit
            else row
        )
        remaining = row.request.num_prompt_tokens - eff_computed
        if remaining > budget and not scheduler.scheduler_config.enable_chunked_prefill:
            break
        tokens = _step_tokens(
            scheduler, eff_row, min(budget, limits.get(row.request.request_id, budget))
        )
        if not tokens:
            break
        if not fast_capacity and not capacity.reserve(eff_row, tokens):
            break
        planned.append(row)
        budget -= tokens
        if key is not None and eff_computed + tokens >= row.boundary:
            published.add(key)
    return waiting, planned, limits


class _OrderedWaiting:
    """Present ranked candidates without moving hidden requests in native queues."""

    def __init__(self, queue, selected=(), owners=None):
        self.queue = queue
        self.selected = deque(selected)
        self.owners = owners

    def __bool__(self):
        return bool(self.selected)

    def __len__(self):
        return len(self.selected)

    def __iter__(self):
        return iter(self.selected)

    def peek_request(self):
        return self.selected[0]

    def pop_request(self):
        request = self.selected.popleft()
        owner = self.owners[request.request_id]
        if owner.peek_request() is request:
            owner.pop_request()
        else:
            owner.remove_request(request)
        return request

    def __getattr__(self, name):
        return getattr(self.queue, name)


@contextmanager
def _visible_waiting(scheduler: "Scheduler", rows: list[_Row], owners):
    waiting, skipped = scheduler.waiting, scheduler.skipped_waiting
    scheduler.waiting = _OrderedWaiting(waiting, (row.request for row in rows), owners)
    scheduler.skipped_waiting = _OrderedWaiting(skipped)
    try:
        yield
    finally:
        scheduler.waiting, scheduler.skipped_waiting = waiting, skipped


def _ephemeral_suffix_plan(
    scheduler: "Scheduler",
    wave_rows: list[_Row],
) -> tuple[dict[str, int] | None, dict[str, Any] | None]:
    if not wave_rows:
        return None, None
    vllm_cfg = getattr(scheduler, "vllm_config", None)
    if vllm_cfg is None or getattr(scheduler, "has_mamba_layers", True):
        return None, None
    if (
        vllm_cfg.device_config.device_type != "cuda"
        or getattr(vllm_cfg.model_config, "is_hybrid", False)
        or getattr(vllm_cfg.cache_config, "cache_dtype", "auto") != "auto"
        or vllm_cfg.parallel_config.decode_context_parallel_size != 1
        or vllm_cfg.parallel_config.prefill_context_parallel_size != 1
        or os.environ.get("VLLM_USE_BREAKABLE_CUDAGRAPH") == "1"
    ):
        return None, None

    compilation = vllm_cfg.compilation_config
    if compilation.cudagraph_mode == CUDAGraphMode.PIECEWISE:
        # Attention and the KV write both consult the execution-local plan.
        if not {"vllm::unified_attention_with_output", "vllm::unified_kv_cache_update"}.issubset(
            compilation.splitting_ops or ()
        ):
            return None, None
    elif compilation.cudagraph_mode != CUDAGraphMode.NONE:
        return None, None

    settings = GRConfig.from_vllm_config(vllm_cfg).deployment
    if (
        settings.scoring_token_buckets is not None
        and settings.scoring_graph_mode == "full"
        and not vllm_cfg.model_config.enforce_eager
    ):
        return None, None

    cache = scheduler.kv_cache_manager
    managers = getattr(cache.coordinator, "single_type_managers", ())
    if (
        len(managers) != 1
        or type(managers[0]).__name__ != "FullAttentionManager"
        or getattr(managers[0].kv_cache_spec, "sliding_window", None) is not None
    ):
        return None, None

    running_set = set(getattr(scheduler, "running", ()))
    total_suffix = 0
    max_suffix = 0
    max_boundary = 0
    min_boundary = wave_rows[0].boundary
    for r in wave_rows:
        eff_computed = r.request.num_computed_tokens if r.request in running_set else r.computed
        if eff_computed != r.boundary:
            return None, None
        suf = r.request.num_prompt_tokens - r.boundary
        if suf <= 0:
            return None, None
        total_suffix += suf
        max_suffix = max(max_suffix, suf)
        max_boundary = max(max_boundary, r.boundary)
        min_boundary = min(min_boundary, r.boundary)

    if total_suffix > scheduler.max_num_scheduled_tokens:
        return None, None
    long_thresh = (
        getattr(getattr(scheduler, "scheduler_config", None), "long_prefill_token_threshold", 0)
        or 0
    )
    if 0 < long_thresh < max_suffix:
        return None, None

    if max_boundary == 0:
        return {r.request.request_id: 0 for r in wave_rows}, None

    if min_boundary <= 0 or not cache.enable_caching:
        return None, None

    group_keys = {r.request.request_id: _prefix_key(scheduler, r) for r in wave_rows}
    if any(k is None for k in group_keys.values()):
        return None, None
    seen = set()
    saved_tokens = 0
    for row in wave_rows:
        key = group_keys[row.request.request_id]
        if key in seen:
            saved_tokens += row.boundary
        seen.add(key)
    if saved_tokens < _CASCADE_MIN_SAVED_TOKENS:
        return None, None

    boundaries = {r.request.request_id: r.boundary for r in wave_rows}
    return boundaries, group_keys


def _pin_hits(
    stack: ExitStack,
    scheduler: "Scheduler",
    rows: list[_Row],
) -> None:
    managers = scheduler.kv_cache_manager.coordinator.single_type_managers
    seen_chains = set()
    for row in rows:
        if row.blocks is None:
            continue
        for manager, group in zip(managers, row.blocks.blocks):
            if not group:
                continue
            last_blk = group[-1]
            chain_id = (id(manager), last_blk.block_id, len(group))
            if not last_blk.is_null and chain_id in seen_chains:
                continue
            blocks = [block for block in group if not block.is_null]
            if blocks:
                seen_chains.add(chain_id)
                manager.block_pool.touch(blocks)
                stack.callback(manager.block_pool.free_blocks, blocks)


def schedule_scoring(
    scheduler: "Scheduler",
    native_schedule: Callable[..., SchedulerOutput],
    throttle_prefills: bool,
) -> SchedulerOutput:
    if not getattr(scheduler, "use_v2_model_runner", False):
        return native_schedule(scheduler, throttle_prefills=throttle_prefills)

    running = scheduler.running
    queue = scheduler.skipped_waiting or scheduler.waiting
    head = running[0] if running else (queue.peek_request() if queue else None)
    cache = getattr(scheduler, "kv_cache_manager", None)
    coordinator = getattr(cache, "coordinator", None)
    use_kvbd = getattr(coordinator, "scoring_gdn_kvbd", False)
    if head is None or scoring_boundary(head) is None:
        if head is not None and use_kvbd:
            raise ValueError("GDN KVBD requires a scoring-only engine batch")
        return native_schedule(scheduler, throttle_prefills=throttle_prefills)
    if (
        scheduler.vllm_config.device_config.device_type != "cuda"
        or cache is None
        or coordinator is None
    ):
        return native_schedule(scheduler, throttle_prefills=throttle_prefills)

    in_flight = getattr(scheduler, "_scoring_in_flight", 0)
    if in_flight >= (2 if scheduler.scheduler_config.async_scheduling else 1):
        return SchedulerOutput.make_empty()

    continuing = []
    terminal = []
    for request in running:
        boundary = aligned_scoring_boundary(request, coordinator.scheduler_block_size)
        if boundary is None:
            raise RuntimeError("Native scoring requires a scoring-only engine batch")
        if request.num_computed_tokens < request.num_prompt_tokens:
            continuing.append(_Row(request, boundary, request.num_computed_tokens))
        else:
            terminal.append(request)

    max_rows = scheduler.max_num_running_reqs
    row_limit = max(0, max_rows - len(running))
    if in_flight and not continuing and (not queue or not row_limit):
        scheduler._scoring_async_stalled = True
        return SchedulerOutput.make_empty()

    owners = {}
    dense_fifo = _can_share_prefix_in_forward(scheduler)
    scan_limit = (row_limit if dense_fifo else max_rows * 4) if row_limit else 0

    def candidates():
        for source in (scheduler.skipped_waiting, scheduler.waiting):
            for request in islice(source, scan_limit):
                owners[request.request_id] = source
                yield request

    requests = candidates()
    if dense_fifo and scheduler.skipped_waiting:
        requests = iter(sorted(requests, key=lambda r: r.arrival_time))
    native_budget = scheduler.max_num_scheduled_tokens
    graph_cap = scoring_graph_token_cap(scheduler.vllm_config)
    if dense_fifo:
        # Lazily scan only enough FIFO requests to cover the step token budget
        # (plus followers if the head is an oversized cold Doc > budget).
        est_budget = min(native_budget, graph_cap) if graph_cap is not None else native_budget
        for r in continuing:
            est_budget -= min(est_budget, r.request.num_prompt_tokens - r.computed)
        ordered = []
        rem_scan = max(0, est_budget)
        oversized_head = False
        seen_pub = set()
        for row in _iter_queue_rows(scheduler, requests, scan_limit):
            ordered.append(row)
            if (
                len(ordered) == 1
                and row.computed < row.boundary
                and row.boundary - row.computed > rem_scan
            ):
                oversized_head = True
            if oversized_head:
                continue
            key = _prefix_key(scheduler, row) if cache.enable_caching and row.boundary > 0 else None
            eff_c = row.boundary if (key is not None and key in seen_pub) else row.computed
            need = max(1, row.request.num_prompt_tokens - eff_c)
            if key is not None and eff_c + min(need, rem_scan) >= row.boundary:
                seen_pub.add(key)
            if rem_scan <= 0:
                break
            rem_scan -= min(need, rem_scan)
    else:
        ordered = _queue_rows(scheduler, requests, scan_limit)
    groups: dict[_Lane, list[_Row]] = {"hit": [], "miss": []}
    for row in ordered:
        groups["hit" if row.is_hit else "miss"].append(row)
    aged_before = time() - _MISS_WAIT_SECONDS
    oldest_hit_arrival = (
        min(row.request.arrival_time for row in groups["hit"]) if groups["hit"] else float("inf")
    )
    aged = [
        row
        for row in groups["miss"]
        if row.request.arrival_time <= aged_before and row.request.arrival_time < oldest_hit_arrival
    ]
    aged.sort(key=lambda row: row.request.arrival_time)
    unsplit_misses: set[str] = set()
    if (
        not dense_fifo
        and not getattr(scheduler, "has_mamba_layers", True)
        and not getattr(scheduler.vllm_config.model_config, "is_hybrid", False)
    ):
        miss_keys = {
            row.request.request_id: _prefix_key(scheduler, row)
            for row in groups["miss"]
            if row.computed < row.boundary
        }
        followers = (
            Counter(key for key in miss_keys.values() if key is not None)
            if cache.enable_caching
            else Counter()
        )
        unsplit_misses.update(
            request_id for request_id, key in miss_keys.items() if followers[key] <= 1
        )
        unsplit_misses.update(
            row.request.request_id
            for row in continuing
            if (scan_limit or not queue)
            and row.computed < row.boundary
            and not followers[_prefix_key(scheduler, row)]
        )
    budget = min(native_budget, graph_cap) if graph_cap is not None else native_budget
    first_rows = continuing or (ordered if dense_fifo else aged or groups["hit"] or groups["miss"])
    aligned_split = scheduler.need_mamba_block_aligned_split
    native_lookup = scheduler._get_local_prefix_cache_hit
    native_split = scheduler._mamba_block_aligned_split
    scheduler._scoring_unsplit_misses = unsplit_misses
    scheduler.need_mamba_block_aligned_split = not dense_fifo
    try:
        if (
            first_rows
            and budget < native_budget
            and scheduler.vllm_config.compilation_config.cudagraph_mode == CUDAGraphMode.PIECEWISE
        ):
            first = first_rows[0]
            bucket_tokens = _step_tokens(scheduler, first, budget)
            native_tokens = _step_tokens(scheduler, first, native_budget)
            if bucket_tokens == 0 or (first.computed >= first.boundary and native_tokens > budget):
                budget = native_budget

        scheduler.max_num_scheduled_tokens = budget
        if dense_fifo:
            selected, admitted, limits = _plan_fifo(
                scheduler, continuing, ordered[:row_limit], budget, aged_before
            )
            pin_rows = [row for row in admitted if row.is_hit]
            # First-seen cold producers can also reuse their preflight lookup;
            # only same-step followers need native_lookup to see the newly
            # published Doc blocks from earlier in the same schedule pass.
            seen_cold_keys = {
                _prefix_key(scheduler, r)
                for r in continuing
                if cache.enable_caching and r.boundary > 0 and r.computed < r.boundary
            }
            snapshot_rows = []
            for row in admitted:
                if row.is_hit or not cache.enable_caching or row.boundary <= 0:
                    snapshot_rows.append(row)
                    continue
                key = _prefix_key(scheduler, row)
                if key is None or key not in seen_cold_keys:
                    snapshot_rows.append(row)
                    if key is not None:
                        seen_cold_keys.add(key)
            ephemeral, prefix_keys = _ephemeral_suffix_plan(scheduler, continuing + admitted)
            if ephemeral or (
                len(admitted) < len(selected)
                and len(coordinator.single_type_managers) == 1
                and coordinator.single_type_managers[0].block_pool.get_num_free_blocks()
                >= (budget + coordinator.scheduler_block_size - 1)
                // coordinator.scheduler_block_size
                + len(admitted)
            ):
                selected = admitted
        else:
            reserve = (
                not running
                and not in_flight
                and not aged
                and not throttle_prefills
                and not use_kvbd
                and _should_reserve_cold_prefixes(scheduler, groups, budget, row_limit)
            )
            planned = _pack_waiting(
                scheduler,
                continuing,
                groups,
                budget,
                row_limit,
                aged,
                reserve_cold_prefixes=reserve,
            )
            selected = [row for row, _ in planned]
            limits = {row.request.request_id: tokens for row, tokens in planned}
            pin_rows = selected
            snapshot_rows = selected
            ephemeral, prefix_keys = _ephemeral_suffix_plan(scheduler, continuing + selected)
        lookups = {row.request.request_id: row for row in snapshot_rows}

        def lookup(request):
            row = lookups.get(request.request_id)
            if row is None:
                return native_lookup(request)
            return row.blocks, row.computed, row.shared_prefix_boundary, False

        def split(request, num_new_tokens, *args, **kwargs):
            tokens = min(num_new_tokens, limits.get(request.request_id, num_new_tokens))
            return tokens if dense_fifo else native_split(request, tokens, *args, **kwargs)

        scheduler._get_local_prefix_cache_hit = lookup
        if limits or not dense_fifo:
            scheduler.need_mamba_block_aligned_split = True
            scheduler._mamba_block_aligned_split = split
        scheduler.max_num_running_reqs = max_rows - len(terminal)
        scheduler.running = [row.request for row in continuing]
        attn_manager = coordinator.single_type_managers[0] if ephemeral else None
        if attn_manager is not None:
            attn_manager._scoring_ephemeral_boundaries = ephemeral
        try:
            with ExitStack() as pins, _visible_waiting(scheduler, selected, owners):
                _pin_hits(pins, scheduler, pin_rows)
                output = native_schedule(scheduler, throttle_prefills=throttle_prefills)
        finally:
            if attn_manager is not None:
                attn_manager._scoring_ephemeral_boundaries = None
    finally:
        scheduler._get_local_prefix_cache_hit = native_lookup
        scheduler._mamba_block_aligned_split = native_split
        scheduler.max_num_scheduled_tokens = native_budget
        scheduler.max_num_running_reqs = max_rows
        scheduler.need_mamba_block_aligned_split = aligned_split
        del scheduler._scoring_unsplit_misses
        if terminal:
            scheduler.running = terminal + scheduler.running

    if not output.total_num_scheduled_tokens:
        if in_flight:
            scheduler._scoring_async_stalled = True
        return output

    if use_kvbd:
        attach_kvbd_rows(cache, scheduler.requests, output)
    issued = output.num_scheduled_tokens
    scheduler._scoring_in_flight = in_flight + 1
    scheduler._scoring_async_stalled = False
    uses = getattr(scheduler, "_scoring_step_uses", None)
    if uses is None:
        scheduler._scoring_step_uses = uses = {}
    for request_id in issued:
        uses[request_id] = uses.get(request_id, 0) + 1
    setattr(output, SCORING_DISPATCH_ATTR, ScoringDispatch(ephemeral, prefix_keys))
    return output


def complete_scoring_step(scheduler: "Scheduler", output: SchedulerOutput) -> None:
    """Release aborted blocks after the last submitted reader or writer retires."""
    scheduler._scoring_in_flight -= 1
    scheduler._scoring_async_stalled = False
    uses = scheduler._scoring_step_uses
    retired = getattr(scheduler, "_scoring_retired_blocks", {})
    for request_id in output.num_scheduled_tokens:
        uses[request_id] -= 1
        if uses[request_id] == 0:
            del uses[request_id]
            for pool, blocks in retired.pop(request_id, ()):
                pool.free_blocks(reversed(blocks))

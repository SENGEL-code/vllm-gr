# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Dispatch scoring prefill stages through the native scheduler."""

import os
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from itertools import chain
from typing import TYPE_CHECKING, Any, Literal

from vllm.config.compilation import CUDAGraphMode
from vllm.utils.math_utils import cdiv
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput

from .cache_policy import aligned_scoring_boundary, scoring_boundary
from .gdn_kvbd import attach_kvbd_rows
from .graph_policy import scoring_graph_token_cap

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import Request

SCORING_DISPATCH_ATTR = "_gr_scoring_dispatch"
_HIT_BURST = 3
_Lane = Literal["hit", "miss"]


@dataclass(frozen=True)
class ScoringDispatch:
    lane: _Lane
    prefix: SchedulerOutput | None = None
    ephemeral_boundaries: dict[str, int] | None = None
    prefix_group_keys: dict[str, Any] | None = None


@dataclass(frozen=True)
class _Row:
    request: "Request"
    boundary: int
    computed: int
    blocks: "KVCacheBlocks | None" = None
    shared_prefix_boundary: int = 0


def select_lane(has_hits: bool, has_misses: bool, hit_streak: int) -> _Lane:
    if has_hits and (not has_misses or hit_streak < _HIT_BURST):
        return "hit"
    return "miss"


def _queue_rows(
    scheduler: "Scheduler",
    requests,
    *,
    row_limit: int | None = None,
    hit_streak: int = 0,
) -> dict[_Lane, list[_Row]]:
    cache = scheduler.kv_cache_manager
    size = cache.coordinator.scheduler_block_size
    rows: dict[_Lane, list[_Row]] = {"hit": [], "miss": []}
    if row_limit is None:
        row_limit = scheduler.max_num_running_reqs
    if row_limit <= 0:
        return rows
    scan_limit = max(row_limit * 4, scheduler.max_num_running_reqs)
    hit_burst_open = hit_streak < _HIT_BURST
    can_memo = bool(getattr(cache, "enable_caching", False)) and not bool(
        getattr(cache, "enable_kv_cache_events", False)
    )
    hash_block_size = (
        getattr(getattr(cache, "block_pool", None), "hash_block_size", size) if can_memo else size
    )
    step_memo: dict[tuple[Any, int], tuple[Any, int, int]] | None = {} if can_memo else None
    for request in requests:
        boundary = aligned_scoring_boundary(request, size)
        if boundary is None:
            raise RuntimeError("Native scoring requires a scoring-only engine batch")
        memo_key = None
        if step_memo is not None and boundary > 0:
            hashes = request.block_hashes
            idx = boundary // hash_block_size - 1
            if 0 <= idx < len(hashes):
                memo_key = (hashes[idx], boundary)
        cached_res = step_memo.get(memo_key) if (step_memo is not None and memo_key is not None) else None
        if cached_res is not None:
            blocks, hit, shared_prefix_boundary = cached_res
        else:
            blocks, hit, shared_prefix_boundary = cache.get_computed_blocks(request)
            if step_memo is not None and memo_key is not None:
                step_memo[memo_key] = (blocks, hit, shared_prefix_boundary)
        lane = "hit" if boundary > 0 and hit == boundary else "miss"
        cap = scan_limit if lane == "miss" and cache.enable_caching else row_limit
        if len(rows[lane]) < cap:
            rows[lane].append(_Row(request, boundary, hit, blocks, shared_prefix_boundary))
        if len(rows["hit"]) >= row_limit and (hit_burst_open or len(rows["miss"]) >= scan_limit):
            break
    return rows


def _prefix_key(scheduler: "Scheduler", row: _Row):
    block_size = scheduler.kv_cache_manager.block_pool.hash_block_size
    hashes = row.request.block_hashes
    index = row.boundary // block_size - 1
    if index < 0 or index >= len(hashes):
        return None
    return hashes[index]


def _make_wave(
    scheduler: "Scheduler",
    rows: list[_Row],
    *,
    graph_cap: int | None = None,
    row_limit: int | None = None,
    has_unfinished_running: bool | None = None,
):
    leaders = []
    followers = []
    suffixes = []
    seen = set()
    prefix_tokens = 0
    suffix_tokens = 0
    cap = scheduler.max_num_scheduled_tokens
    graph_cap = min(graph_cap, cap) if graph_cap is not None else cap
    prefix_cap = suffix_cap = graph_cap
    max_rows = scheduler.max_num_running_reqs if row_limit is None else row_limit
    cache = scheduler.kv_cache_manager
    coordinator = cache.coordinator
    gdn_pool = getattr(coordinator, "scoring_gdn_pool", None)
    unfinished = (
        bool(getattr(scheduler, "running", False))
        if has_unfinished_running is None
        else has_unfinished_running
    )
    check_capacity = gdn_pool is not None and not unfinished
    if check_capacity:
        pages_left = cache.block_pool.get_num_free_blocks()
        slots_left = gdn_pool.get_num_free_blocks()

    admitted = 0
    for row in rows:
        if admitted >= max_rows:
            break
        prefix = max(0, row.boundary - row.computed)
        suffix = row.request.num_prompt_tokens - max(row.boundary, row.computed)
        key = _prefix_key(scheduler, row) if prefix and cache.enable_caching else None
        follows = key is not None and key in seen
        additional_prefix = 0 if follows else prefix
        if admitted == 0:
            # Prefer graph-sized batches for each pass. An oversized row
            # still gets the native token budget for eager or chunked prefill.
            if additional_prefix > graph_cap:
                prefix_cap = cap
            if suffix > graph_cap:
                suffix_cap = cap
        if admitted > 0 and (
            prefix_tokens + additional_prefix > prefix_cap or suffix_tokens + suffix > suffix_cap
        ):
            if seen and not follows and suffix_tokens < suffix_cap:
                # Skip a new prefix that overflows prefix_cap while continuing to
                # pack waiting followers of already-admitted prefixes.
                continue
            break

        if check_capacity:
            # Reserve for both passes before mutating native allocation state.
            # Charge uncached attention pages. Align-mode GDN can keep a source,
            # a checkpoint and a private destination live simultaneously.
            pages = slots = 0
            uncached_tokens = max(0, row.request.num_prompt_tokens - row.computed)
            for manager in coordinator.single_type_managers:
                if manager.block_pool is gdn_pool:
                    blocks = cdiv(row.request.num_prompt_tokens, manager.block_size)
                    slots += min(blocks, 3)
                else:
                    pages += cdiv(uncached_tokens, manager.block_size)
            if admitted > 0 and (pages > pages_left or slots > slots_left):
                break
            pages_left -= pages
            slots_left -= slots

        if follows:
            followers.append(row)
        elif prefix:
            leaders.append(row)
            if key is not None:
                seen.add(key)
        else:
            suffixes.append(row)
        admitted += 1
        prefix_tokens += additional_prefix
        suffix_tokens += suffix
    return leaders, followers, suffixes


@contextmanager
def _visible_waiting(scheduler: "Scheduler", request_ids: tuple[str, ...]):
    from vllm_gr.v1.core.sched.beam_async_scheduler import _AdmissionQueue

    waiting, skipped = scheduler.waiting, scheduler.skipped_waiting
    scheduler.waiting = _AdmissionQueue(waiting, request_ids)
    scheduler.skipped_waiting = _AdmissionQueue(skipped, request_ids)
    try:
        yield
    finally:
        scheduler.waiting, scheduler.skipped_waiting = waiting, skipped


def _ephemeral_suffix_plan(
    scheduler: "Scheduler",
    wave_rows: list[_Row],
    *,
    force_suffix_split: bool,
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
        or vllm_cfg.compilation_config.cudagraph_mode != CUDAGraphMode.NONE
        or os.environ.get("VLLM_USE_BREAKABLE_CUDAGRAPH") == "1"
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

    if not force_suffix_split and max_boundary > 0:
        return None, None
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
    unique_groups = len(set(group_keys.values()))
    min_req_boundary = 64 if (unique_groups == 1 and len(wave_rows) >= 8) else 128
    if len(wave_rows) < unique_groups * 2 or max_boundary < min_req_boundary:
        return None, None

    boundaries = {r.request.request_id: r.boundary for r in wave_rows}
    return boundaries, group_keys


def _pin_hits(
    stack: ExitStack,
    scheduler: "Scheduler",
    rows: list[_Row],
    seen_chains: set[tuple[int, int]] | None = None,
) -> None:
    managers = scheduler.kv_cache_manager.coordinator.single_type_managers
    if seen_chains is None:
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

    async_enabled = bool(
        getattr(getattr(scheduler, "scheduler_config", None), "async_scheduling", False)
    )
    max_in_flight = 2 if async_enabled else 1
    in_flight = int(getattr(scheduler, "_scoring_in_flight", 0))
    if in_flight >= max_in_flight:
        return SchedulerOutput.make_empty()

    running = scheduler.running
    unfinished_running = [
        req for req in running if req.num_computed_tokens < req.num_prompt_tokens
    ]
    in_flight_done = [
        req for req in running if req.num_computed_tokens >= req.num_prompt_tokens
    ]
    if unfinished_running and in_flight > 0:
        scheduler._scoring_async_stalled = True
        return SchedulerOutput.make_empty()

    had_unfinished = bool(unfinished_running)
    queue = scheduler.skipped_waiting or scheduler.waiting
    head = (
        unfinished_running[0]
        if unfinished_running
        else (queue.peek_request() if queue else (in_flight_done[0] if in_flight_done else None))
    )
    cache = getattr(scheduler, "kv_cache_manager", None)
    coordinator = getattr(cache, "coordinator", None)
    use_kvbd = getattr(coordinator, "scoring_gdn_kvbd", False)
    if head is None or scoring_boundary(head) is None:
        if head is not None and use_kvbd:
            raise ValueError("GDN KVBD requires a scoring-only engine batch")
        return native_schedule(scheduler, throttle_prefills=throttle_prefills)

    avail_reqs = scheduler.max_num_running_reqs - len(in_flight_done)
    if not unfinished_running and (not queue or avail_reqs <= 0):
        if in_flight > 0:
            scheduler._scoring_async_stalled = True
        return SchedulerOutput.make_empty()

    in_flight_rows = [_Row(req, 0, req.num_prompt_tokens) for req in in_flight_done]

    def schedule(
        rows: list[_Row],
        excluded_running: list[_Row] | None = None,
        *,
        force_prefix_split: bool = True,
    ) -> SchedulerOutput:
        ids = tuple(row.request.request_id for row in rows)
        cached_lookups = {row.request.request_id: row for row in rows if row.blocks is not None}
        native_lookup = scheduler._get_local_prefix_cache_hit

        def lookup(request):
            row = cached_lookups.get(request.request_id)
            if row is None:
                return native_lookup(request)
            return row.blocks, row.computed, row.shared_prefix_boundary, False

        original_running = scheduler.running
        all_excluded = (excluded_running or []) + in_flight_rows
        if all_excluded:
            excluded = {row.request for row in all_excluded}
            scheduler.running = [req for req in original_running if req not in excluded]
        aligned_split = scheduler.need_mamba_block_aligned_split
        prior_force_split = getattr(scheduler, "_scoring_force_prefix_split", True)
        try:
            # The boundary also applies to Dense models. Reuse the native
            # token clipping call site even when no recurrent state exists.
            scheduler.need_mamba_block_aligned_split = True
            scheduler._scoring_force_prefix_split = force_prefix_split
            # The planner holds the selected rows' cache blocks through
            # admission. Reuse that lookup in the native scheduling pass.
            scheduler._get_local_prefix_cache_hit = lookup
            with _visible_waiting(scheduler, ids):
                output = native_schedule(scheduler, throttle_prefills=throttle_prefills)
            if use_kvbd:
                assert cache is not None
                attach_kvbd_rows(cache, scheduler.requests, output)
            return output
        finally:
            scheduler._get_local_prefix_cache_hit = native_lookup
            scheduler.need_mamba_block_aligned_split = aligned_split
            scheduler._scoring_force_prefix_split = prior_force_split
            if all_excluded:
                original_set = set(original_running)
                remaining = set(scheduler.running)
                restored = [
                    req for req in original_running if req in excluded or req in remaining
                ]
                restored.extend(req for req in scheduler.running if req not in original_set)
                scheduler.running = restored

    if unfinished_running:
        # A prompt larger than a forward budget can keep an unfinished chunk.
        # Drain that cohort before admitting the next batch.
        lane = scheduler._scoring_running_lane
        groups = {"hit": [], "miss": []}
        block_size = scheduler.kv_cache_manager.coordinator.scheduler_block_size
        groups[lane] = [
            _Row(req, aligned_scoring_boundary(req, block_size), req.num_computed_tokens)
            for req in unfinished_running
        ]
    else:
        streak = getattr(scheduler, "_scoring_hit_streak", 0)
        groups = _queue_rows(
            scheduler,
            chain(scheduler.skipped_waiting, scheduler.waiting),
            row_limit=avail_reqs,
            hit_streak=streak,
        )
        lane = select_lane(bool(groups["hit"]), bool(groups["miss"]), streak)

    graph_cap = scoring_graph_token_cap(scheduler.vllm_config)
    leaders, followers, suffixes = _make_wave(
        scheduler,
        groups[lane],
        graph_cap=graph_cap,
        row_limit=None if unfinished_running else avail_reqs,
        has_unfinished_running=had_unfinished,
    )
    force_suffix_split = True
    if (
        leaders
        and not followers
        and getattr(scheduler, "has_mamba_layers", True) is False
    ):
        cap = scheduler.max_num_scheduled_tokens
        single_pass_cap = min(graph_cap, cap) if graph_cap is not None else cap
        combined_tokens = sum(
            max(0, r.request.num_prompt_tokens - r.computed) for r in leaders + suffixes
        )
        if combined_tokens <= single_pass_cap:
            # Dense KV is append-only per token: without intra-wave followers,
            # computing the full prompt in one pass publishes the exact same
            # capped prefix blocks while saving an entire forward launch.
            suffixes = leaders + suffixes
            leaders = []
            force_suffix_split = False

    prefix = None
    pinned_chains: set[tuple[int, int]] = set()
    with ExitStack() as pins:
        # Earlier admissions in the same batch may otherwise evict a later
        # row's cache hit and silently change the execution lane.
        _pin_hits(pins, scheduler, leaders + suffixes, pinned_chains)
        if leaders:
            prefix = schedule(
                leaders,
                suffixes if had_unfinished else None,
                force_prefix_split=True,
            )
            if not prefix.total_num_scheduled_tokens:
                if in_flight > 0:
                    scheduler._scoring_async_stalled = True
                return prefix

        ready = {
            _prefix_key(scheduler, row)
            for row in leaders
            if row.request.num_computed_tokens >= row.boundary
        }
        if prefix is not None and any(
            row.request.num_computed_tokens < row.boundary for row in leaders
        ):
            # Keep the running state of an oversized prefix and resume it in
            # the next frame. Its suffix waits until the checkpoint is ready.
            output = prefix
            prefix = None
            ephemeral_boundaries = None
            prefix_group_keys = None
        else:
            ready_followers = []
            follower_memo: dict[Any, tuple[Any, int, int]] | None = (
                {}
                if not getattr(scheduler.kv_cache_manager, "enable_kv_cache_events", False)
                else None
            )
            for row in followers:
                pkey = _prefix_key(scheduler, row)
                if pkey not in ready:
                    continue
                m_key = (pkey, row.boundary)
                m_val = follower_memo.get(m_key) if follower_memo is not None else None
                if m_val is not None:
                    blocks, hit, junction = m_val
                else:
                    blocks, hit, junction = scheduler.kv_cache_manager.get_computed_blocks(
                        row.request
                    )
                    if follower_memo is not None:
                        follower_memo[m_key] = (blocks, hit, junction)
                if hit == row.boundary:
                    ready_followers.append(
                        replace(row, computed=hit, blocks=blocks, shared_prefix_boundary=junction)
                    )
            _pin_hits(pins, scheduler, ready_followers, pinned_chains)
            all_suffix_rows = leaders + suffixes + ready_followers
            ephemeral_boundaries, prefix_group_keys = _ephemeral_suffix_plan(
                scheduler,
                all_suffix_rows,
                force_suffix_split=force_suffix_split,
            )
            attn_mgr = (
                scheduler.kv_cache_manager.coordinator.single_type_managers[0]
                if ephemeral_boundaries is not None
                else None
            )
            if attn_mgr is not None:
                attn_mgr._scoring_ephemeral_boundaries = ephemeral_boundaries
            try:
                # Running producers advance into the suffix through the native
                # running list. Only waiting suffix rows and followers can join.
                output = schedule(
                    suffixes + ready_followers,
                    force_prefix_split=force_suffix_split,
                )
            finally:
                if attn_mgr is not None:
                    attn_mgr._scoring_ephemeral_boundaries = None
            if prefix is not None and not output.total_num_scheduled_tokens:
                # Empty native passes can carry control messages. Prefix
                # progress still has to be acknowledged exactly once.
                output = prefix
                prefix = None
                ephemeral_boundaries = None
                prefix_group_keys = None

    if output.total_num_scheduled_tokens:
        scheduler._scoring_in_flight = in_flight + 1
        scheduler._scoring_async_stalled = False
        scheduler._scoring_running_lane = lane
        if not had_unfinished:
            # Count dispatched hit batches even while the miss queue is empty.
            # A cold request arriving after three hits can take the next turn.
            scheduler._scoring_hit_streak = min(streak + 1, _HIT_BURST) if lane == "hit" else 0
        setattr(
            output,
            SCORING_DISPATCH_ATTR,
            ScoringDispatch(lane, prefix, ephemeral_boundaries, prefix_group_keys),
        )
    elif in_flight > 0:
        scheduler._scoring_async_stalled = True
    return output


def prefix_receipt(prefix: SchedulerOutput) -> ModelRunnerOutput:
    """Account for a completed prefix without sampling or copying outputs to the CPU."""
    request_ids = list(prefix.num_scheduled_tokens)
    # Use the native empty output shape, with one row for every completed prefix.
    return replace(
        EMPTY_MODEL_RUNNER_OUTPUT,
        req_ids=request_ids,
        req_id_to_index={request_id: i for i, request_id in enumerate(request_ids)},
    )

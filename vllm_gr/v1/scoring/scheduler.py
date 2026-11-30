# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Dispatch scoring prefill stages through the native scheduler."""

from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from itertools import chain
from typing import TYPE_CHECKING, Literal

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


def _queue_rows(scheduler: "Scheduler", requests) -> dict[_Lane, list[_Row]]:
    cache = scheduler.kv_cache_manager
    size = cache.coordinator.scheduler_block_size
    rows: dict[_Lane, list[_Row]] = {"hit": [], "miss": []}
    row_limit = scheduler.max_num_running_reqs
    for request in requests:
        boundary = aligned_scoring_boundary(request, size)
        if boundary is None:
            raise RuntimeError("Native scoring requires a scoring-only engine batch")
        blocks, hit, shared_prefix_boundary = cache.get_computed_blocks(request)
        lane = "hit" if boundary > 0 and hit == boundary else "miss"
        if len(rows[lane]) < row_limit:
            rows[lane].append(_Row(request, boundary, hit, blocks, shared_prefix_boundary))
        if len(rows["hit"]) == len(rows["miss"]) == row_limit:
            break
    return rows


def _prefix_key(scheduler: "Scheduler", row: _Row):
    block_size = scheduler.kv_cache_manager.block_pool.hash_block_size
    hashes = row.request.block_hashes
    index = row.boundary // block_size - 1
    if index < 0 or index >= len(hashes):
        return None
    return hashes[index]


def _make_wave(scheduler: "Scheduler", rows: list[_Row], *, graph_cap: int | None = None):
    leaders = []
    followers = []
    suffixes = []
    seen = set()
    prefix_tokens = 0
    suffix_tokens = 0
    cap = scheduler.max_num_scheduled_tokens
    graph_cap = min(graph_cap, cap) if graph_cap is not None else cap
    prefix_cap = suffix_cap = graph_cap
    cache = scheduler.kv_cache_manager
    coordinator = cache.coordinator
    gdn_pool = getattr(coordinator, "scoring_gdn_pool", None)
    check_capacity = gdn_pool is not None and not scheduler.running
    if check_capacity:
        pages_left = cache.block_pool.get_num_free_blocks()
        slots_left = gdn_pool.get_num_free_blocks()

    for index, row in enumerate(rows):
        prefix = max(0, row.boundary - row.computed)
        suffix = row.request.num_prompt_tokens - max(row.boundary, row.computed)
        key = _prefix_key(scheduler, row) if prefix and cache.enable_caching else None
        follows = key is not None and key in seen
        additional_prefix = 0 if follows else prefix
        if index == 0:
            # Prefer graph-sized batches for each pass. An oversized row
            # still gets the native token budget for eager or chunked prefill.
            if additional_prefix > graph_cap:
                prefix_cap = cap
            if suffix > graph_cap:
                suffix_cap = cap
        if index >= scheduler.max_num_running_reqs or (
            index > 0
            and (
                prefix_tokens + additional_prefix > prefix_cap
                or suffix_tokens + suffix > suffix_cap
            )
        ):
            break

        if check_capacity:
            # Reserve for both passes before mutating native allocation state.
            # Charge whole attention pages. Align-mode GDN can keep a source,
            # a checkpoint and a private destination live simultaneously.
            pages = slots = 0
            for manager in coordinator.single_type_managers:
                blocks = cdiv(row.request.num_prompt_tokens, manager.block_size)
                if manager.block_pool is gdn_pool:
                    slots += min(blocks, 3)
                else:
                    pages += blocks
            if index > 0 and (pages > pages_left or slots > slots_left):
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


def _pin_hits(stack: ExitStack, scheduler: "Scheduler", rows: list[_Row]) -> None:
    managers = scheduler.kv_cache_manager.coordinator.single_type_managers
    for row in rows:
        if row.blocks is None:
            continue
        for manager, group in zip(managers, row.blocks.blocks):
            blocks = [block for block in group if not block.is_null]
            if blocks:
                manager.block_pool.touch(blocks)
                stack.callback(manager.block_pool.free_blocks, blocks)


def schedule_scoring(
    scheduler: "Scheduler",
    native_schedule: Callable[..., SchedulerOutput],
    throttle_prefills: bool,
) -> SchedulerOutput:
    if not getattr(scheduler, "use_v2_model_runner", False):
        return native_schedule(scheduler, throttle_prefills=throttle_prefills)
    if getattr(scheduler, "_scoring_dispatch_pending", False):
        # The native scheduler indexes planned cache writes optimistically.
        # Only a follower in the same dispatch may read them before receipt.
        return SchedulerOutput.make_empty()

    running = scheduler.running
    had_running = bool(running)
    queue = scheduler.skipped_waiting or scheduler.waiting
    head = running[0] if running else queue.peek_request() if queue else None
    cache = getattr(scheduler, "kv_cache_manager", None)
    coordinator = getattr(cache, "coordinator", None)
    use_kvbd = getattr(coordinator, "scoring_gdn_kvbd", False)
    if head is None or scoring_boundary(head) is None:
        if head is not None and use_kvbd:
            raise ValueError("GDN KVBD requires a scoring-only engine batch")
        return native_schedule(scheduler, throttle_prefills=throttle_prefills)

    def schedule(rows: list[_Row], excluded_running: list[_Row] | None = None) -> SchedulerOutput:
        ids = tuple(row.request.request_id for row in rows)
        cached_lookups = {row.request.request_id: row for row in rows if row.blocks is not None}
        native_lookup = scheduler._get_local_prefix_cache_hit

        def lookup(request):
            row = cached_lookups.get(request.request_id)
            if row is None:
                return native_lookup(request)
            return row.blocks, row.computed, row.shared_prefix_boundary, False

        original_running = scheduler.running
        if excluded_running:
            excluded = {row.request for row in excluded_running}
            scheduler.running = [req for req in original_running if req not in excluded]
        aligned_split = scheduler.need_mamba_block_aligned_split
        try:
            # The boundary also applies to Dense models. Reuse the native
            # token clipping call site even when no recurrent state exists.
            scheduler.need_mamba_block_aligned_split = True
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
            if excluded_running:
                remaining = set(scheduler.running)
                scheduler.running = [
                    req for req in original_running if req in excluded or req in remaining
                ]

    if running:
        # A prompt larger than a forward budget can keep an unfinished chunk.
        # Drain that cohort before admitting the next batch.
        lane = scheduler._scoring_running_lane
        groups = {"hit": [], "miss": []}
        block_size = scheduler.kv_cache_manager.coordinator.scheduler_block_size
        groups[lane] = [
            _Row(req, aligned_scoring_boundary(req, block_size), req.num_computed_tokens)
            for req in running
        ]
    else:
        groups = _queue_rows(scheduler, chain(scheduler.skipped_waiting, scheduler.waiting))
        streak = getattr(scheduler, "_scoring_hit_streak", 0)
        lane = select_lane(bool(groups["hit"]), bool(groups["miss"]), streak)

    graph_cap = scoring_graph_token_cap(scheduler.vllm_config)
    leaders, followers, suffixes = _make_wave(scheduler, groups[lane], graph_cap=graph_cap)
    prefix = None
    with ExitStack() as pins:
        # Earlier admissions in the same batch may otherwise evict a later
        # row's cache hit and silently change the execution lane.
        _pin_hits(pins, scheduler, leaders + suffixes)
        if leaders:
            prefix = schedule(leaders, suffixes if had_running else None)
            if not prefix.total_num_scheduled_tokens:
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
        else:
            ready_followers = []
            for row in followers:
                if _prefix_key(scheduler, row) not in ready:
                    continue
                blocks, hit, junction = scheduler.kv_cache_manager.get_computed_blocks(row.request)
                if hit == row.boundary:
                    ready_followers.append(
                        replace(row, computed=hit, blocks=blocks, shared_prefix_boundary=junction)
                    )
            _pin_hits(pins, scheduler, ready_followers)
            # Running producers advance into the suffix through the native
            # running list. Only waiting suffix rows and followers can join.
            output = schedule(suffixes + ready_followers)
            if prefix is not None and not output.total_num_scheduled_tokens:
                # Empty native passes can carry control messages. Prefix
                # progress still has to be acknowledged exactly once.
                output = prefix
                prefix = None

    if output.total_num_scheduled_tokens:
        scheduler._scoring_dispatch_pending = True
        scheduler._scoring_running_lane = lane
        if not had_running:
            # Count dispatched hit batches even while the miss queue is empty.
            # A cold request arriving after three hits can take the next turn.
            scheduler._scoring_hit_streak = min(streak + 1, _HIT_BURST) if lane == "hit" else 0
        setattr(output, SCORING_DISPATCH_ATTR, ScoringDispatch(lane, prefix))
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

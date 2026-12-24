# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Bounded-retention full-vocabulary Beam Top-K.

The legacy path keeps ``top_k`` candidates in every vocabulary tile (173 tiles
x 256 = 44,288 candidates per row) and merges them back down to ``top_k``.  This
module keeps ``keep`` candidates per tile plus the ``keep + 1``-th best key (the
"marginal"): if every tile's marginal is worse than the merged ``top_k``-th key,
no dropped candidate can enter the global Top-K.  Packed keys are a strict total
order, so the check is exact, and a failing row is rebuilt by re-scanning only
its flagged tiles.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
import triton
import triton.language as tl

from vllm_gr.config.models import DEFAULT_DEPLOYMENT
from vllm_gr.logger import init_logger
from vllm_gr.ops.cuda.topk_sort_key import pack_score_index, unpack_score

# Triton JIT functions intentionally use its untyped DSL values.
# mypy: disable-error-code="misc,no-untyped-def"

LOCAL_TILE_SIZE = 1024
# Per-tile retention cap.  A tile holds 1024 logits and contributes ~top_k /
# tiles candidates to the global Top-K, so a small cap keeps the local
# write-back and the merge traffic proportional to the read instead of to
# ``tiles * top_k``.  Lowering it trades local ``tl.topk`` work for a higher
# chance of the (exact) repair pass, so it stays tunable per deployment.
LOCAL_KEEP_MAX = DEFAULT_DEPLOYMENT.topk_keep
# Width of one chunk in the first merge stage.  The stage is a plain
# "sort this chunk, keep its best top_k" pass, so the chunk count (not the tile
# count) bounds the second stage.
MERGE_CHUNK = 1024

_MAX_I64 = tl.constexpr(0x7FFFFFFFFFFFFFFF)
# Sentinel emitted by pack_score_index(..., valid=False): sort_key(-inf)=0x7F800000
# in the high 32 bits and 0xFFFFFFFF in the low 32 bits. Every valid lane has a
# strictly smaller packed key (finite or -inf with flat < 2**31 < 0xFFFFFFFF).
_INVALID_PACKED_KEY = tl.constexpr(0x7F800000FFFFFFFF)
# Upper bound on per-tile retention width for the peeled-min path in
# _local_keys_kernel; wider keeps fall back to the bitonic tl.topk network.
_PEEL_KEEP_MAX = 8
# Segment width (elements) for interleaved vocabulary tiling on monolithic
# full-vocabulary scans when repair is active (keep < top_k, tiles >= 16).
# Matching LOCAL_KEEP_MAX (=8, 16B = 128-bit vector load in bf16/fp16) ensures
# any contiguous hot Semantic ID cluster up to tiles * 8 tokens puts at most
# keep=8 elements into any single tile (0% repair rate), while the tile-major
# launch grid keeps adjacent tiles of the same row resident together in L2.
_INTERLEAVE_SEG = 8
_INTERLEAVE_MIN_TILES = 16
# Hardware ceiling on CUDA gridDim.y; fall back to row-major grid above this.
_MAX_GRID_DIM_Y = 65535

# The small and wide FlashInfer policies have independent row budgets.
FLASH_MAX_ROWS = 256
FLASH_WIDE_MIN_ROWS = 1024
FLASH_WIDE_MAX_ROWS = 2048
FLASH_WIDE_MAX_BYTES = 768 * 2**20
# FlashInfer's index tie-break runs only in FilteredTopK, which caps K.
FLASH_MAX_TOP_K = 2048
# FilteredTopK needs 128 KiB of dynamic shared memory per SM
# (FILTERED_TOPK_SMEM_DYNAMIC in FlashInfer's topk.cuh).
FLASH_MIN_SHARED_MEMORY_PER_SM = 128 * 1024

logger = init_logger(__name__)


@dataclass(frozen=True, slots=True)
class MCarryTopKScratch:
    """Persistent storage for the bounded-retention Top-K pipeline."""

    local_keys: torch.Tensor
    local_marginal: torch.Tensor
    partial_max: torch.Tensor
    partial_sum: torch.Tensor
    merge_keys: torch.Tensor
    final_keys: torch.Tensor
    repair_flag: torch.Tensor
    repair_running: torch.Tensor
    tile_flag: torch.Tensor
    vocab_size: int
    top_k: int
    keep: int
    keep_limit: int = LOCAL_KEEP_MAX
    select: str = DEFAULT_DEPLOYMENT.topk_select
    # The full-vocabulary Flash modes use a worker-owned buffer reserved
    # before KV-cache sizing. Flash on a disposable slice needs no buffer.
    flash_logits: torch.Tensor | None = field(default=None, compare=False)


@triton.jit
def _compute_denominator(tile_maxes, tile_sums):
    """Reduce per-tile max/sum statistics into logsumexp denominator."""
    global_max = tl.max(tile_maxes, axis=0)
    has_mass = global_max != -float("inf")
    safe_max = tl.where(has_mass, global_max, 0.0)
    denominator = safe_max + tl.log(tl.sum(tile_sums * tl.exp(tile_maxes - safe_max), axis=0))
    return has_mass, denominator


@triton.jit
def _local_keys_kernel(
    logits,
    temperatures,
    local_keys,
    local_marginal,
    partial_max,
    partial_sum,
    vocab_size,
    logits_stride,
    temperature_count,
    keep_stride,
    partial_stride,
    keep_width,
    tile_flag,
    tile_flag_stride,
    tile_offset,
    slice_size,
    tile_count,
    prior_cutoff,
    running_stride,
    BLOCK: tl.constexpr,
    KEEP_BLOCK: tl.constexpr,
    NEED_MARGINAL: tl.constexpr,
    I32_SELECT: tl.constexpr,
    LANE_BITS: tl.constexpr,
    PEEL_KEEP: tl.constexpr = 0,
    INTERLEAVE_SEG: tl.constexpr = 0,
    TILE_MAJOR: tl.constexpr = True,
    PRUNE: tl.constexpr = False,
    BF16_KEYS: tl.constexpr = False,
):
    """Logsumexp statistics plus the retained keys of one vocabulary tile."""

    if TILE_MAJOR:
        tile = tile_offset + tl.program_id(0)
        row = tl.program_id(1)
    else:
        row = tl.program_id(0)
        tile = tile_offset + tl.program_id(1)
    offsets = tl.arange(0, BLOCK)
    if INTERLEAVE_SEG > 0:
        flat = ((offsets // INTERLEAVE_SEG) * tile_count + tile) * INTERLEAVE_SEG + (
            offsets % INTERLEAVE_SEG
        )
    else:
        flat = tile * BLOCK + offsets
    # ``logits`` may be one vocabulary slice of the full row, so addressing is
    # relative to the slice while the packed key keeps the global index.
    local = flat - tile_offset * BLOCK
    valid = (flat < vocab_size) & (local < slice_size)
    # Streaming load: evicting logits first preserves L2 residency for
    # partial_max/sum, local_keys, and active KV cache across rows.
    values = tl.load(
        logits + row * logits_stride + local,
        mask=valid,
        other=-float("inf"),
        eviction_policy="evict_first",
    )
    values = values.to(tl.float32)
    temperature_index = tl.where(temperature_count == 1, 0, row)
    temperature = tl.load(temperatures + temperature_index)
    temperature = tl.where(temperature == 0.0, 1.0, temperature)
    values = values / temperature
    # Non-finite logits cannot produce valid Beam candidates or probability mass.
    values = tl.where((values > -float("inf")) & (values < float("inf")), values, -float("inf"))
    # The normalization statistics stay beside the candidates so the final stage
    # never rescans the full vocabulary.
    tile_max = tl.max(values, axis=0)
    shifted = values - tl.where(tile_max == -float("inf"), 0.0, tile_max)
    tile_sum = tl.sum(tl.exp(shifted), axis=0)
    tl.store(partial_max + row * partial_stride + tile, tile_max)
    tl.store(partial_sum + row * partial_stride + tile, tile_sum)

    retained = tl.arange(0, KEEP_BLOCK)
    # The running kth score can only increase. Keep normalization statistics
    # for every tile and let equal scores participate in token-ID tie breaking.
    if PRUNE:
        lower_bound = unpack_score(tl.load(prior_cutoff + row * running_stride))
        if tile_max < lower_bound:
            tl.store(
                local_keys + row * keep_stride + tile * keep_width + retained,
                tl.full((KEEP_BLOCK,), _MAX_I64, tl.int64),
                mask=retained < keep_width,
            )
            tl.store(local_marginal + row * partial_stride + tile, _MAX_I64)
            tl.store(tile_flag + row * tile_flag_stride + tile, 0)
            return

    packed = pack_score_index(values, flat, valid)
    if KEEP_BLOCK == 1:
        # Smallest packed key wins: highest score, then lowest token index.
        head = tl.min(packed, axis=0)
        tl.store(local_keys + row * keep_stride + tile * keep_width, head)
        marginal = tl.full((1,), _MAX_I64, tl.int64)
        tl.store(tile_flag + row * tile_flag_stride + tile, 0)
    elif BF16_KEYS:
        # Unscaled BF16 leaves the low 16 FP32 mantissa bits zero. The
        # sortable key either inverts all those bits or leaves them all zero.
        # Replace them with the tile lane (monotone in token ID even with
        # interleaving), then restore the exact i64 key only for winners.
        local_key = ((packed >> 32).to(tl.int32) & -65536) | offsets
        if PEEL_KEEP > 0:
            ranked = tl.full((KEEP_BLOCK,), 0, tl.int32)
            current = local_key
            for i in tl.static_range(PEEL_KEEP + 1):
                best = tl.min(current, axis=0)
                ranked = tl.where(retained == i, best, ranked)
                current = tl.where(current == best, 2147483647, current)
        else:
            ranked = ~tl.topk(~local_key, KEEP_BLOCK)
        lanes = ranked & 65535
        if INTERLEAVE_SEG > 0:
            chosen = ((lanes // INTERLEAVE_SEG) * tile_count + tile) * INTERLEAVE_SEG + (
                lanes % INTERLEAVE_SEG
            )
        else:
            chosen = tile * BLOCK + lanes
        high = tl.where(ranked < 0, ranked | 65535, ranked & -65536)
        exact = (high.to(tl.int64) << 32) | chosen.to(tl.int64)
        # Padding always trails valid lanes of the same score.
        in_bounds = (chosen < vocab_size) & (chosen - tile_offset * BLOCK < slice_size)
        exact = tl.where(in_bounds, exact, _INVALID_PACKED_KEY)
        tl.store(
            local_keys + row * keep_stride + tile * keep_width + retained,
            exact,
            mask=retained < keep_width,
        )
        marginal = tl.min(tl.where(retained == keep_width, exact, _MAX_I64), axis=0)
        tl.store(tile_flag + row * tile_flag_stride + tile, 0)
    elif I32_SELECT:
        sort_key = ((packed >> 32) & 0x00000000FFFFFFFF).to(tl.int32)
        # 21 score bits above 10 lane bits keeps the surrogate non-negative.
        # The packed key is a *signed* int64: a sort key >= 2**31 wraps into the
        # negative half, which is what places every positive score ahead of
        # every negative one.  XOR the prefix sign bit to reproduce that order.
        unsigned_key = sort_key.to(tl.int64) & 0x00000000FFFFFFFF
        prefix = (unsigned_key >> (LANE_BITS + 1)) ^ 0x100000
        surrogate = ((prefix << LANE_BITS) | offsets).to(tl.int32)
        ranked = ~tl.topk(~surrogate, KEEP_BLOCK)
        lanes = ranked & ((1 << LANE_BITS) - 1)
        if INTERLEAVE_SEG > 0:
            selected_flat = ((lanes // INTERLEAVE_SEG) * tile_count + tile) * INTERLEAVE_SEG + (
                lanes % INTERLEAVE_SEG
            )
        else:
            selected_flat = tile * BLOCK + lanes
        selected_local = selected_flat - tile_offset * BLOCK
        selected_valid = (
            (selected_flat < vocab_size) & (selected_local < slice_size) & (selected_local >= 0)
        )
        selected_values = tl.load(
            logits + row * logits_stride + selected_local,
            mask=selected_valid,
            other=-float("inf"),
        ).to(tl.float32)
        selected_values = selected_values / temperature
        selected_values = tl.where(
            (selected_values > -float("inf")) & (selected_values < float("inf")),
            selected_values,
            -float("inf"),
        )
        exact = pack_score_index(selected_values, selected_flat, selected_valid)
        tl.store(
            local_keys + row * keep_stride + tile * keep_width + retained,
            exact,
            mask=retained < keep_width,
        )
        marginal = tl.min(tl.where(retained == keep_width, exact, _MAX_I64), axis=0)
        max_i32: tl.constexpr = 2147483647
        last_in = tl.min(tl.where(retained == keep_width - 1, ranked >> LANE_BITS, max_i32), axis=0)
        first_out = tl.min(tl.where(retained == keep_width, ranked >> LANE_BITS, max_i32), axis=0)
        # Equal truncated prefixes across the cutoff mean the surrogate cannot
        # prove an order: let the exact repair pass own this tile.
        tl.store(
            tile_flag + row * tile_flag_stride + tile,
            (last_in == first_out).to(tl.int8),
        )
    elif PEEL_KEEP > 0:
        # For small retention caps (e.g. keep=8 on BLOCK=1024), peeling
        # PEEL_KEEP (+1 marginal) scalar min reductions avoids Triton's full
        # 1024-wide int64 bitonic Top-K network and its heavy register pressure.
        # Every valid lane carries a distinct global token index in its low 32
        # bits and is strictly smaller than _INVALID_PACKED_KEY, so masking
        # ``(cur == best) & (best < _INVALID_PACKED_KEY)`` removes strictly one
        # valid lane per step and matches full Top-K bit-for-bit even on partial
        # or all-invalid tiles.
        cur = packed
        key_base = local_keys + row * keep_stride + tile * keep_width
        for idx in tl.static_range(PEEL_KEEP):
            best = tl.min(cur, axis=0)
            tl.store(key_base + idx, best)
            cur = tl.where((cur == best) & (best < _INVALID_PACKED_KEY), _MAX_I64, cur)
        if NEED_MARGINAL:
            marginal = tl.min(cur, axis=0)
        else:
            marginal = tl.full((), _MAX_I64, tl.int64)
        tl.store(tile_flag + row * tile_flag_stride + tile, 0)
    else:
        # Complementing reverses the signed order, so a descending Top-K of the
        # complement is an ascending Top-K of the original packed keys.
        ranked = ~tl.topk(~packed, KEEP_BLOCK)
        tl.store(
            local_keys + row * keep_stride + tile * keep_width + retained,
            ranked,
            mask=retained < keep_width,
        )
        marginal = tl.min(tl.where(retained == keep_width, ranked, _MAX_I64), axis=0)
        tl.store(tile_flag + row * tile_flag_stride + tile, 0)
    if NEED_MARGINAL:
        # Slot ``keep_width`` holds the (keep + 1)-th best key of this tile.
        tl.store(local_marginal + row * partial_stride + tile, marginal)
    else:
        tl.store(local_marginal + row * partial_stride + tile, _MAX_I64)


@triton.jit
def _merge_chunk_kernel(
    input_keys,
    output_keys,
    candidate_count,
    in_stride,
    out_stride,
    BLOCK: tl.constexpr,
    SELECT_BLOCK: tl.constexpr,
    STORE_BLOCK: tl.constexpr,
):
    """Keep the best ``STORE_BLOCK`` keys of one chunk of candidates."""

    row = tl.program_id(0)
    chunk = tl.program_id(1)
    offsets = tl.arange(0, BLOCK)
    source = chunk * BLOCK + offsets
    valid = source < candidate_count
    key = tl.load(input_keys + row * in_stride + source, mask=valid, other=_MAX_I64)
    if STORE_BLOCK == 1:
        tl.store(output_keys + row * out_stride + chunk, tl.min(key, axis=0))
    else:
        ranked = ~tl.topk(~key, SELECT_BLOCK)
        selected = tl.arange(0, SELECT_BLOCK)
        # ``SELECT_BLOCK`` is only the width of the bitonic network (the next
        # power of two), so the slot stride and the store mask follow
        # ``STORE_BLOCK``: a non-power-of-two ``top_k`` would otherwise write
        # past its slot into the next chunk, the next row or the allocation.
        tl.store(
            output_keys + row * out_stride + chunk * STORE_BLOCK + selected,
            ranked,
            mask=selected < STORE_BLOCK,
        )


@triton.jit
def _finalize_kernel(
    keys,
    final_keys,
    partial_max,
    partial_sum,
    local_marginal,
    output_ids,
    output_logprobs,
    output_valid,
    output_counts,
    repair_flag,
    tile_flag,
    tile_count,
    # One ``tile_count`` array serves both the statistics and the marginals.
    partial_stride,
    tile_flag_stride,
    key_stride,
    output_stride,
    top_k,
    NEED_VERIFY: tl.constexpr,
    SCAN_BLOCK: tl.constexpr,
    OUTPUT_BLOCK: tl.constexpr,
    MERGE_BLOCK: tl.constexpr,
):
    """Fuse final key selection, normalization, and exact repair detection."""
    row = tl.program_id(0)
    tile_offsets = tl.arange(0, SCAN_BLOCK)
    tile_valid = tile_offsets < tile_count
    tile_maxes = tl.load(
        partial_max + row * partial_stride + tile_offsets,
        mask=tile_valid,
        other=-float("inf"),
    )
    tile_sums = tl.load(
        partial_sum + row * partial_stride + tile_offsets,
        mask=tile_valid,
        other=0.0,
    )
    has_mass, denominator = _compute_denominator(tile_maxes, tile_sums)

    ranks = tl.arange(0, OUTPUT_BLOCK)
    selected = ranks < top_k
    offsets = tl.arange(0, MERGE_BLOCK)
    candidates = tl.load(keys + row * key_stride + offsets, offsets < key_stride, other=_MAX_I64)
    if OUTPUT_BLOCK == 1:
        key = tl.min(candidates, axis=0, keep_dims=True)
    else:
        key = ~tl.topk(~candidates, OUTPUT_BLOCK)
    # Exact repair and sliced callers consume these keys after this launch.
    tl.store(final_keys + row * top_k + ranks, key, selected)
    tokens = (key & 0x00000000FFFFFFFF).to(tl.int32)
    scores = unpack_score(key)
    valid = selected & has_mass & (tokens >= 0) & (scores > -float("inf")) & (scores < float("inf"))
    output_offset = row * output_stride + ranks
    tl.store(output_ids + output_offset, tokens, mask=selected)
    tl.store(
        output_logprobs + output_offset,
        tl.where(valid, scores - denominator, -float("inf")),
        mask=selected,
    )
    tl.store(output_valid + output_offset, valid, mask=selected)
    tl.store(output_counts + row, tl.sum(valid.to(tl.int32), axis=0))

    if NEED_VERIFY:
        marginals = tl.load(
            local_marginal + row * partial_stride + tile_offsets,
            mask=tile_valid,
            other=_MAX_I64,
        )
        theta = tl.min(tl.where(ranks == top_k - 1, key, _MAX_I64), axis=0)
        # A tile is unsafe only if it could contribute more than ``keep`` keys
        # to the global Top-K.  Keys are unique, so the comparison is exact.
        unsafe = tile_valid & (marginals < theta)
        previous = tl.load(
            tile_flag + row * tile_flag_stride + tile_offsets,
            mask=tile_valid,
            other=0,
        )
        flags = unsafe | (previous != 0)
        tl.store(
            tile_flag + row * tile_flag_stride + tile_offsets,
            flags.to(tl.int8),
            mask=tile_valid,
        )
        tl.store(repair_flag + row, (tl.sum(flags.to(tl.int32), axis=0) > 0).to(tl.int32))


@triton.jit
def _repair_row_kernel(
    logits,
    temperatures,
    repair_flag,
    final_keys,
    tile_flag,
    partial_max,
    partial_sum,
    output_ids,
    output_logprobs,
    output_valid,
    output_counts,
    vocab_size,
    logits_stride,
    temperature_count,
    key_stride,
    tile_flag_stride,
    tile_count,
    partial_stride,
    output_stride,
    top_k,
    BLOCK: tl.constexpr,
    TOPK_BLOCK: tl.constexpr,
    SCAN_BLOCK: tl.constexpr,
    OUTPUT_BLOCK: tl.constexpr,
    INTERLEAVE_SEG: tl.constexpr = 0,
):
    """Recompute the exact Top-K for flagged rows, folding tile by tile."""

    row = tl.program_id(0)
    if tl.load(repair_flag + row) != 0:
        lanes = tl.arange(0, TOPK_BLOCK)
        # The retained Top-K already covers every non-flagged tile, and only a
        # flagged tile can hold a candidate that the marginal check rejected.
        running = tl.load(
            final_keys + row * key_stride + lanes,
            mask=lanes < top_k,
            other=_MAX_I64,
        )
        # Retained entries that belong to a flagged tile are superseded by that
        # tile's full Top-K below; dropping them first keeps the union disjoint
        # (packed keys are unique, so duplicates would steal output slots).
        running_tokens = (running & 0x00000000FFFFFFFF).to(tl.int32)
        if INTERLEAVE_SEG > 0:
            key_tile = (running_tokens // INTERLEAVE_SEG) % tile_count
        else:
            key_tile = running_tokens // BLOCK
        key_tile = tl.where(
            (running_tokens >= 0) & (key_tile >= 0) & (key_tile < tile_count), key_tile, 0
        )
        superseded = (
            tl.load(
                tile_flag + row * tile_flag_stride + key_tile,
                mask=(lanes < top_k) & (running_tokens >= 0),
                other=0,
            )
            != 0
        )
        running = tl.where(superseded, _MAX_I64, running)
        temperature_index = tl.where(temperature_count == 1, 0, row)
        temperature = tl.load(temperatures + temperature_index)
        temperature = tl.where(temperature == 0.0, 1.0, temperature)
        # Load all flags in parallel and visit only the tiles needing repair.
        tile_offsets = tl.arange(0, SCAN_BLOCK)
        tile_valid = tile_offsets < tile_count
        flagged = (
            tl.load(tile_flag + row * tile_flag_stride + tile_offsets, mask=tile_valid, other=0)
            != 0
        )
        tile = tl.min(tl.where(flagged, tile_offsets, tile_count), axis=0)
        while tile < tile_count:
            offsets = tl.arange(0, BLOCK)
            if INTERLEAVE_SEG > 0:
                flat = ((offsets // INTERLEAVE_SEG) * tile_count + tile) * INTERLEAVE_SEG + (
                    offsets % INTERLEAVE_SEG
                )
            else:
                flat = tile * BLOCK + offsets
            valid = flat < vocab_size
            values = tl.load(
                logits + row * logits_stride + flat, mask=valid, other=-float("inf")
            ).to(tl.float32)
            values = values / temperature
            values = tl.where(
                (values > -float("inf")) & (values < float("inf")), values, -float("inf")
            )
            packed = pack_score_index(values, flat, valid)
            if TOPK_BLOCK == 1:
                # The i32 cutoff can require exact repair even for K=1.
                # Avoid Triton's scalar reshape in tl.topk(..., 1).
                tile_top = tl.min(packed, axis=0, keep_dims=True)
                running = tl.minimum(running, tile_top)
            else:
                # The final Top-K accepts unordered keys. When every key
                # in this tile survives local selection, merge them as-is.
                tile_top = packed if TOPK_BLOCK == BLOCK else ~tl.topk(~packed, TOPK_BLOCK)
                both = tl.cat(running, tile_top, can_reorder=True)
                running = ~tl.topk(~both, TOPK_BLOCK)
            tile = tl.min(
                tl.where(flagged & (tile_offsets > tile), tile_offsets, tile_count), axis=0
            )
        key = running
        tile_maxes = tl.load(
            partial_max + row * partial_stride + tile_offsets,
            mask=tile_valid,
            other=-float("inf"),
        )
        tile_sums = tl.load(
            partial_sum + row * partial_stride + tile_offsets,
            mask=tile_valid,
            other=0.0,
        )
        has_mass, denominator = _compute_denominator(tile_maxes, tile_sums)

        ranks = tl.arange(0, OUTPUT_BLOCK)
        selected = ranks < top_k
        tokens = (key & 0x00000000FFFFFFFF).to(tl.int32)
        scores = unpack_score(key)
        valid_out = (
            selected & has_mass & (tokens >= 0) & (scores > -float("inf")) & (scores < float("inf"))
        )
        output_offset = row * output_stride + ranks
        tl.store(output_ids + output_offset, tokens, mask=selected)
        tl.store(
            output_logprobs + output_offset,
            tl.where(valid_out, scores - denominator, -float("inf")),
            mask=selected,
        )
        tl.store(output_valid + output_offset, valid_out, mask=selected)
        tl.store(output_counts + row, tl.sum(valid_out.to(tl.int32), axis=0))


@triton.jit
def _repair_fold_kernel(
    logits,
    temperatures,
    repair_flag,
    final_keys,
    running,
    tile_flag,
    vocab_size,
    logits_stride,
    temperature_count,
    key_stride,
    running_stride,
    tile_flag_stride,
    tile_offset,
    slice_size,
    slice_tiles,
    tile_count,
    top_k,
    BLOCK: tl.constexpr,
    TOPK_BLOCK: tl.constexpr,
    FIRST: tl.constexpr,
):
    """Refold the flagged tiles of one vocabulary slice into the running set."""

    row = tl.program_id(0)
    if tl.load(repair_flag + row) != 0:
        lanes = tl.arange(0, TOPK_BLOCK)
        if FIRST:
            # Start from the merged Top-K with every entry owned by a flagged
            # tile removed; those tiles are refolded from exact keys below.
            key = tl.load(final_keys + row * key_stride + lanes, mask=lanes < top_k, other=_MAX_I64)
            key_tile = ((key & 0x00000000FFFFFFFF) // BLOCK).to(tl.int32)
            key_tile = tl.where((key_tile >= 0) & (key_tile < tile_count), key_tile, 0)
            superseded = (
                tl.load(
                    tile_flag + row * tile_flag_stride + key_tile,
                    mask=lanes < top_k,
                    other=0,
                )
                != 0
            )
            current = tl.where(superseded, _MAX_I64, key)
        else:
            current = tl.load(
                running + row * running_stride + lanes, mask=lanes < top_k, other=_MAX_I64
            )
        temperature_index = tl.where(temperature_count == 1, 0, row)
        temperature = tl.load(temperatures + temperature_index)
        temperature = tl.where(temperature == 0.0, 1.0, temperature)
        for step in range(0, slice_tiles):
            tile = tile_offset + step
            if tl.load(tile_flag + row * tile_flag_stride + tile) != 0:
                offsets = tl.arange(0, BLOCK)
                global_flat = tile * BLOCK + offsets
                local = global_flat - tile_offset * BLOCK
                valid = (global_flat < vocab_size) & (local < slice_size)
                values = tl.load(
                    logits + row * logits_stride + local,
                    mask=valid,
                    other=-float("inf"),
                ).to(tl.float32)
                values = values / temperature
                values = tl.where(
                    (values > -float("inf")) & (values < float("inf")),
                    values,
                    -float("inf"),
                )
                packed = pack_score_index(values, global_flat, valid)
                tile_top = ~tl.topk(~packed, TOPK_BLOCK)
                both = tl.cat(current, tile_top, can_reorder=True)
                current = ~tl.topk(~both, TOPK_BLOCK)
        tl.store(running + row * running_stride + lanes, current, mask=lanes < top_k)


@triton.jit
def _stream_slice_kernel(
    logits,
    temperatures,
    local_keys,
    local_marginal,
    tile_flag,
    running,
    repair_flag,
    logits_stride,
    temperature_count,
    candidate_stride,
    tile_stride,
    running_stride,
    vocab_size,
    tile_offset,
    slice_size,
    top_k,
    KEEP: tl.constexpr,
    SLICE_TILES: tl.constexpr,
    CANDIDATE_BLOCK: tl.constexpr,
    TILE_BLOCK: tl.constexpr,
    TOPK_BLOCK: tl.constexpr,
    FIRST: tl.constexpr,
    BLOCK: tl.constexpr,
    PRUNE: tl.constexpr,
):
    """Merge and repair a slice before its logits buffer is reused."""

    row = tl.program_id(0)
    lanes = tl.arange(0, TOPK_BLOCK)
    offsets = tl.arange(0, CANDIDATE_BLOCK)
    retained = tl.load(
        local_keys + row * candidate_stride + tile_offset * KEEP + offsets,
        mask=offsets < SLICE_TILES * KEEP,
        other=_MAX_I64,
    )
    if PRUNE and not FIRST:
        # An empty slice cannot improve the running keys. The previous
        # merge already marked this row complete.
        if tl.min(retained, axis=0) == _MAX_I64:
            return
    if FIRST:
        combined = retained
    else:
        previous = tl.load(
            running + row * running_stride + offsets, mask=offsets < top_k, other=_MAX_I64
        )
        combined = tl.cat(previous, retained, can_reorder=True)
    if TOPK_BLOCK == 1:
        current = tl.min(combined, axis=0, keep_dims=True)
    else:
        current = ~tl.topk(~combined, TOPK_BLOCK)
    cutoff = tl.max(tl.where(lanes < top_k, current, -9223372036854775808), axis=0)

    # The retained keys are a subset of the true candidates, so their cutoff
    # is a lower bound on the final score cutoff. Any tile whose marginal is
    # worse can be discarded permanently, including in later slices.
    tiles = tl.arange(0, TILE_BLOCK)
    marginal = tl.load(
        local_marginal + row * tile_stride + tile_offset + tiles,
        mask=tiles < SLICE_TILES,
        other=_MAX_I64,
    )
    ambiguous = tl.load(
        tile_flag + row * tile_stride + tile_offset + tiles,
        mask=tiles < SLICE_TILES,
        other=0,
    )
    flagged = (tiles < SLICE_TILES) & ((marginal < cutoff) | (ambiguous != 0))
    tl.store(
        tile_flag + row * tile_stride + tile_offset + tiles,
        flagged.to(tl.int8),
        mask=tiles < SLICE_TILES,
    )
    if PRUNE:
        if tl.max(flagged.to(tl.int32), axis=0) == 0:
            tl.store(running + row * running_stride + lanes, current, mask=lanes < top_k)
            tl.store(repair_flag + row, 1)
            return
    key_tile = ((current & 0x00000000FFFFFFFF) // BLOCK).to(tl.int32) - tile_offset
    in_slice = (key_tile >= 0) & (key_tile < SLICE_TILES)
    superseded = in_slice & tl.gather(
        flagged, tl.minimum(tl.maximum(key_tile, 0), TILE_BLOCK - 1), 0
    )
    current = tl.where(superseded | (lanes >= top_k), _MAX_I64, current)

    temperature_index = tl.where(temperature_count == 1, 0, row)
    temperature = tl.load(temperatures + temperature_index)
    temperature = tl.where(temperature == 0.0, 1.0, temperature)
    # Only this row's flagged tiles are read again, while this slice's GEMM
    # result is still available. No host decision or projection rerun is needed.
    # Visit flagged tiles in order without a global write/read round trip for
    # every tile. Keep tile_flag populated for diagnostics and replay checks.
    step = tl.min(tl.where(flagged, tiles, SLICE_TILES), axis=0)
    while step < SLICE_TILES:
        tile = tile_offset + step
        positions = tl.arange(0, BLOCK)
        flat = tile * BLOCK + positions
        local = step * BLOCK + positions
        valid = (flat < vocab_size) & (local < slice_size)
        values = (
            tl.load(logits + row * logits_stride + local, mask=valid, other=-float("inf")).to(
                tl.float32
            )
            / temperature
        )
        values = tl.where((values > -float("inf")) & (values < float("inf")), values, -float("inf"))
        packed = pack_score_index(values, flat, valid)
        if TOPK_BLOCK == 1:
            tile_top = tl.min(packed, axis=0, keep_dims=True)
        else:
            tile_top = ~tl.topk(~packed, TOPK_BLOCK)
        repaired = tl.cat(current, tile_top, can_reorder=True)
        if TOPK_BLOCK == 1:
            current = tl.min(repaired, axis=0, keep_dims=True)
        else:
            current = ~tl.topk(~repaired, TOPK_BLOCK)
        step = tl.min(tl.where(flagged & (tiles > step), tiles, SLICE_TILES), axis=0)
    tl.store(running + row * running_stride + lanes, current, mask=lanes < top_k)
    # Every streaming row is complete, even when none of its tiles needed repair.
    tl.store(repair_flag + row, 1)


@triton.jit
def _repair_emit_kernel(
    running,
    repair_flag,
    partial_max,
    partial_sum,
    output_ids,
    output_logprobs,
    output_valid,
    output_counts,
    running_stride,
    partial_stride,
    tile_count,
    output_stride,
    top_k,
    SCAN_BLOCK: tl.constexpr,
    OUTPUT_BLOCK: tl.constexpr,
):
    """Emit the rows rebuilt by the vocabulary-sliced repair pass."""

    row = tl.program_id(0)
    if tl.load(repair_flag + row) != 0:
        ranks = tl.arange(0, OUTPUT_BLOCK)
        selected = ranks < top_k
        key = tl.load(running + row * running_stride + ranks, mask=selected, other=_MAX_I64)
        tile_offsets = tl.arange(0, SCAN_BLOCK)
        tile_valid = tile_offsets < tile_count
        tile_maxes = tl.load(
            partial_max + row * partial_stride + tile_offsets,
            mask=tile_valid,
            other=-float("inf"),
        )
        tile_sums = tl.load(
            partial_sum + row * partial_stride + tile_offsets,
            mask=tile_valid,
            other=0.0,
        )
        has_mass, denominator = _compute_denominator(tile_maxes, tile_sums)
        tokens = (key & 0x00000000FFFFFFFF).to(tl.int32)
        scores = unpack_score(key)
        valid = (
            selected & has_mass & (tokens >= 0) & (scores > -float("inf")) & (scores < float("inf"))
        )
        output_offset = row * output_stride + ranks
        tl.store(output_ids + output_offset, tokens, mask=selected)
        tl.store(
            output_logprobs + output_offset,
            tl.where(valid, scores - denominator, -float("inf")),
            mask=selected,
        )
        tl.store(output_valid + output_offset, valid, mask=selected)
        tl.store(output_counts + row, tl.sum(valid.to(tl.int32), axis=0))


def mcap_topk_tiling(
    vocab_size: int, top_k: int, keep_limit: int = LOCAL_KEEP_MAX
) -> tuple[int, int, int, int]:
    """Return ``(tiles, keep, candidates, chunk_count)``; one shared definition."""

    if vocab_size <= 0 or top_k <= 0:
        raise ValueError("vocab_size and top_k must be positive")
    tiles = (vocab_size + LOCAL_TILE_SIZE - 1) // LOCAL_TILE_SIZE
    # A row must be able to retain at least ``top_k`` candidates in total, so a
    # vocabulary with only a few tiles widens the per-tile cap instead of
    # silently dropping winners.
    keep = min(top_k, max(keep_limit, -(-top_k // tiles)))
    candidates = tiles * keep
    chunk_count = (candidates + MERGE_CHUNK - 1) // MERGE_CHUNK
    return tiles, keep, candidates, chunk_count


def merge_chunk_width(top_k: int) -> int:
    """Keys one merge chunk keeps; also the stride between chunks."""

    if top_k <= 0:
        raise ValueError("top_k must be positive")
    # A chunk holds at most ``MERGE_CHUNK`` candidates, so keeping more than that
    # per chunk is impossible and would leave uninitialised slots behind.
    return min(top_k, MERGE_CHUNK)


def allocate_mcap_topk_scratch(
    batch_size: int,
    vocab_size: int,
    top_k: int,
    device: torch.device,
    *,
    keep_limit: int = LOCAL_KEEP_MAX,
    select: str = DEFAULT_DEPLOYMENT.topk_select,
    flash_logits: torch.Tensor | None = None,
) -> MCarryTopKScratch:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    tiles, keep, candidates, chunk_count = mcap_topk_tiling(vocab_size, top_k, keep_limit)
    return MCarryTopKScratch(
        local_keys=torch.empty((batch_size, candidates), dtype=torch.int64, device=device),
        local_marginal=torch.empty((batch_size, tiles), dtype=torch.int64, device=device),
        partial_max=torch.empty((batch_size, tiles), dtype=torch.float32, device=device),
        partial_sum=torch.empty((batch_size, tiles), dtype=torch.float32, device=device),
        merge_keys=torch.empty(
            (batch_size, chunk_count * merge_chunk_width(top_k)),
            dtype=torch.int64,
            device=device,
        ),
        final_keys=torch.empty((batch_size, top_k), dtype=torch.int64, device=device),
        repair_flag=torch.zeros((batch_size,), dtype=torch.int32, device=device),
        repair_running=torch.empty(
            (batch_size, 2 * triton.next_power_of_2(top_k)), dtype=torch.int64, device=device
        ),
        tile_flag=torch.zeros((batch_size, tiles), dtype=torch.int8, device=device),
        vocab_size=vocab_size,
        top_k=top_k,
        keep=keep,
        keep_limit=keep_limit,
        select=select,
        flash_logits=flash_logits if select in ("flash", "flash_wide") else None,
    )


def _shared_memory_per_sm(device_index: int) -> int | None:
    """Return the device's shared memory per SM in bytes, or None if unknown."""

    try:
        value = int(torch.cuda.get_device_properties(device_index).shared_memory_per_multiprocessor)
    except Exception:
        return None
    return value if value > 0 else None


@functools.cache
def _flash_topk_kernel(device_index: int):
    """Return FlashInfer ``(top_k, TopKTieBreak)`` if usable on this device, else None.

    Index tie-breaking requires FilteredTopK, which needs 128 KiB of shared
    memory per SM. Devices below that (for example L20) fail at launch, so the
    capability is checked once per device and unsupported devices use i64.
    The device property is read first: FlashInfer's own capability query builds
    and loads its JIT module before it looks at shared memory, which can take
    minutes on a cold cache and is wasted on a device that cannot run Flash.
    """

    shared_memory = _shared_memory_per_sm(device_index)
    if shared_memory is not None and shared_memory < FLASH_MIN_SHARED_MEMORY_PER_SM:
        logger.warning(
            "FlashInfer Top-K is unavailable: %s has %d KiB shared memory per SM, below "
            "the %d KiB FilteredTopK needs; using i64",
            torch.cuda.get_device_name(device_index),
            shared_memory // 1024,
            FLASH_MIN_SHARED_MEMORY_PER_SM // 1024,
        )
        return None
    try:
        from flashinfer import TopKTieBreak
        from flashinfer import top_k as flash_top_k
        from flashinfer.topk import can_implement_filtered_topk

        with torch.accelerator.device_index(device_index):
            supported = bool(can_implement_filtered_topk())
    except Exception as exc:  # missing package, API drift or JIT build failure
        logger.warning(
            "FlashInfer Top-K is unavailable (%s: %s); using i64",
            type(exc).__name__,
            exc,
        )
        return None
    if not supported:
        logger.warning(
            "FlashInfer Top-K is unavailable: %s lacks the shared memory required by "
            "FilteredTopK; using i64",
            torch.cuda.get_device_name(device_index),
        )
        return None
    return flash_top_k, TopKTieBreak.SMALL


def _device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.accelerator.current_device_index()


def flash_logits_rows(beam_width: int, max_batch: int) -> int:
    """Size the shared Flash input for the largest eligible regular batch.

    The regular selector can serve both Prefill and Decode.
    """
    if beam_width <= 0 or max_batch <= 0:
        return 0
    prefill = min(FLASH_MAX_ROWS, max_batch)
    decode = min(FLASH_MAX_ROWS // beam_width, max_batch) * beam_width
    return max(prefill, decode)


def flash_wide_logits_rows(
    vocab_size: int,
    batch_sizes: Sequence[int],
    decode_widths: Sequence[int],
) -> int:
    """Size the wide Flash input for reachable Decode shapes.

    Each Decode call needs ``batch * input_width`` rows. Only shapes inside
    the wide selector's row range and byte budget can use the buffer, so
    reserve the largest such shape, or nothing when none qualifies.
    """
    if vocab_size <= 0:
        return 0
    max_rows = min(FLASH_WIDE_MAX_ROWS, FLASH_WIDE_MAX_BYTES // (2 * vocab_size))
    if max_rows < FLASH_WIDE_MIN_ROWS:
        return 0
    rows = 0
    for batch in batch_sizes:
        if batch <= 0:
            continue
        for width in decode_widths:
            if width <= 0:
                continue
            total = batch * width
            if FLASH_WIDE_MIN_ROWS <= total <= max_rows:
                rows = max(rows, total)
    return rows


def allocate_flash_logits(
    rows: int, vocab_size: int, dtype: torch.dtype, device: torch.device
) -> torch.Tensor | None:
    """Allocate the worker-shared Flash input, or None when Flash cannot run here.

    Call this while the worker loads the model and count the result as model
    memory, so KV-cache sizing already sees it. Nothing is allocated for a
    device without FilteredTopK support or a batch geometry that never
    qualifies; those calls use the i64 pipeline.
    """

    if rows <= 0 or _flash_topk_kernel(_device_index(device)) is None:
        return None
    return torch.empty((rows, vocab_size), dtype=dtype, device=device)


@functools.cache
def _warn_unusable_flash_logits(shape: tuple[int, ...], dtype: torch.dtype) -> None:
    logger.warning(
        "FlashInfer Top-K: reserved logits buffer %s %s does not match the logits; using i64",
        shape,
        dtype,
    )


@triton.jit
def _flash_stats_kernel(
    logits,
    temperatures,
    sanitized,
    partial_max,
    partial_sum,
    vocab_size,
    logits_stride,
    sanitized_stride,
    temperature_count,
    partial_stride,
    BLOCK: tl.constexpr,
    TILE_MAJOR: tl.constexpr = False,
):
    # Wide Decode can project directly into sanitized. Each element is read
    # and written by exactly one CTA. Adjacent CTAs cover one row for locality.
    row = tl.program_id(1 if TILE_MAJOR else 0)
    tile = tl.program_id(0 if TILE_MAJOR else 1)
    offsets = tl.arange(0, BLOCK)
    flat = tile * BLOCK + offsets
    valid = flat < vocab_size
    values = tl.load(
        logits + row * logits_stride + flat,
        mask=valid,
        other=-float("inf"),
        eviction_policy="evict_first",
    )
    values = values.to(tl.float32)
    temperature_index = tl.where(temperature_count == 1, 0, row)
    temperature = tl.load(temperatures + temperature_index)
    temperature = tl.where(temperature == 0.0, 1.0, temperature)
    # Keep the ranking keys in their original dtype. Requantizing x/T
    # before selection can collapse distinct logits at the Kth boundary.
    raw = values
    values = values / temperature
    finite = (values > -float("inf")) & (values < float("inf"))
    values = tl.where(finite, values, -float("inf"))
    raw = tl.where(finite, raw, -float("inf"))
    # pack_score_index treats -0.0 and +0.0 as equal (smaller token ID wins);
    # FlashInfer's radix keys order +0.0 above -0.0, so store a single zero.
    values = tl.where(values == 0.0, 0.0, values)
    tl.store(
        sanitized + row * sanitized_stride + flat, tl.where(values == 0.0, 0.0, raw), mask=valid
    )
    tile_max = tl.max(values, axis=0)
    shifted = values - tl.where(tile_max == -float("inf"), 0.0, tile_max)
    tile_sum = tl.sum(tl.exp(shifted), axis=0)
    tl.store(partial_max + row * partial_stride + tile, tile_max)
    tl.store(partial_sum + row * partial_stride + tile, tile_sum)


@triton.jit
def _scale_flash_scores(scores, temperatures, temperature_count, row):
    temperature = tl.load(temperatures + tl.where(temperature_count == 1, 0, row))
    return scores / tl.where(temperature == 0.0, 1.0, temperature)


@triton.jit
def _flash_finalize_kernel(
    values,
    indices,
    temperatures,
    temperature_count,
    partial_max,
    partial_sum,
    output_ids,
    output_logprobs,
    output_valid,
    output_counts,
    partial_stride,
    value_stride,
    index_stride,
    token_stride,
    logprob_stride,
    valid_stride,
    top_k,
    tile_count,
    SCAN_BLOCK: tl.constexpr,
    OUTPUT_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tile_offsets = tl.arange(0, SCAN_BLOCK)
    tile_valid = tile_offsets < tile_count
    tile_maxes = tl.load(
        partial_max + row * partial_stride + tile_offsets,
        mask=tile_valid,
        other=-float("inf"),
    )
    tile_sums = tl.load(
        partial_sum + row * partial_stride + tile_offsets,
        mask=tile_valid,
        other=0.0,
    )
    has_mass, denominator = _compute_denominator(tile_maxes, tile_sums)

    ranks = tl.arange(0, OUTPUT_BLOCK)
    selected = ranks < top_k
    # FlashInfer returns compact rows, but the outputs may carry row padding, so
    # every tensor is addressed with its own row stride.
    scores = tl.load(values + row * value_stride + ranks, mask=selected, other=-float("inf")).to(
        tl.float32
    )
    scores = _scale_flash_scores(scores, temperatures, temperature_count, row)
    tokens = tl.load(indices + row * index_stride + ranks, mask=selected, other=-1).to(tl.int32)
    valid = selected & has_mass & (scores > -float("inf")) & (scores < float("inf"))
    tl.store(output_ids + row * token_stride + ranks, tokens, mask=selected)
    tl.store(
        output_logprobs + row * logprob_stride + ranks,
        tl.where(valid, scores - denominator, -float("inf")),
        mask=selected,
    )
    tl.store(output_valid + row * valid_stride + ranks, valid, mask=selected)
    tl.store(output_counts + row, tl.sum(valid.to(tl.int32), axis=0))


def _flash_select(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: int,
    scratch: MCarryTopKScratch,
    sanitized: torch.Tensor,
    *,
    tile_major: bool,
    tile_offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Use the same normalization slots and tie break for full and sliced logits."""
    flash = _flash_topk_kernel(_device_index(logits.device))
    if flash is None:
        return None
    flash_top_k, tie_break = flash
    rows, width = logits.shape
    tiles = -(-width // LOCAL_TILE_SIZE)
    grid = (tiles, rows) if tile_major else (rows, tiles)
    maxima, sums = scratch.partial_max, scratch.partial_sum
    if tile_offset:
        maxima, sums = maxima[:, tile_offset:], sums[:, tile_offset:]
    _flash_stats_kernel[grid](
        logits,
        temperatures,
        sanitized,
        maxima,
        sums,
        width,
        logits.stride(0),
        sanitized.stride(0),
        temperatures.numel(),
        maxima.stride(0),
        BLOCK=LOCAL_TILE_SIZE,
        TILE_MAJOR=tile_major,
        num_warps=4,
    )
    values, indices = flash_top_k(
        sanitized, top_k, sorted=True, deterministic=True, tie_break=tie_break
    )
    return values, indices


def _flash_topk_out(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: int,
    scratch: MCarryTopKScratch,
    out_token_ids: torch.Tensor,
    out_logprobs: torch.Tensor,
    out_valid_mask: torch.Tensor,
    out_valid_counts: torch.Tensor,
    temperature_supported: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    rows, vocab_size = int(logits.shape[0]), int(logits.shape[1])
    shared = scratch.flash_logits
    wide = scratch.select == "flash_wide"
    if (
        shared is None
        or (wide and not FLASH_WIDE_MIN_ROWS <= rows <= FLASH_WIDE_MAX_ROWS)
        or not temperature_supported
        or (rows == 1 and top_k < 1024)
        or vocab_size < top_k
        or top_k > FLASH_MAX_TOP_K
        or rows > shared.shape[0]
    ):
        return None
    if (
        shared.shape[1] != vocab_size
        or shared.dtype != logits.dtype
        or shared.device != logits.device
    ):
        _warn_unusable_flash_logits(tuple(shared.shape), shared.dtype)
        return None
    selected = _flash_select(logits, temperatures, top_k, scratch, shared[:rows], tile_major=wide)
    if selected is None:
        return None
    values, indices = selected
    tiles = -(-vocab_size // LOCAL_TILE_SIZE)
    _flash_finalize_kernel[(rows,)](
        values,
        indices,
        temperatures,
        temperatures.numel(),
        scratch.partial_max,
        scratch.partial_sum,
        out_token_ids,
        out_logprobs,
        out_valid_mask,
        out_valid_counts,
        tiles,
        values.stride(0),
        indices.stride(0),
        out_token_ids.stride(0),
        out_logprobs.stride(0),
        out_valid_mask.stride(0),
        top_k,
        tiles,
        SCAN_BLOCK=triton.next_power_of_2(tiles),
        OUTPUT_BLOCK=triton.next_power_of_2(top_k),
        num_warps=4,
    )
    return out_token_ids, out_logprobs, out_valid_mask, out_valid_counts


def unconstrained_topk_mcap_out(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: int,
    scratch: MCarryTopKScratch,
    out_token_ids: torch.Tensor,
    out_logprobs: torch.Tensor,
    out_valid_mask: torch.Tensor,
    out_valid_counts: torch.Tensor,
    *,
    unit_temperature: bool = False,
    allow_scaled_flash: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Write full-vocabulary Top-K/logprobs with one logits scan.

    ``unit_temperature`` must describe this call: every temperature is 0 or 1.
    This enables lossless compact BF16 keys or the unscaled FlashInfer path.
    A graph captured with this promise requires unit temperatures on replay.
    For wide BF16/FP16 only, allow_scaled_flash also permits temperatures
    between zero and one. The caller checks this without a GPU sync.
    """

    if (
        logits.ndim != 2
        or not logits.is_cuda
        or logits.stride(1) != 1
        or logits.stride(0) < logits.shape[1]
    ):
        raise ValueError("logits must be a CUDA matrix with contiguous vocabulary rows")
    rows, vocab_size = int(logits.shape[0]), int(logits.shape[1])
    if (
        temperatures.device != logits.device
        or temperatures.dtype != torch.float32
        or temperatures.ndim != 1
        or not temperatures.is_contiguous()
        or temperatures.numel() not in (1, rows)
    ):
        raise ValueError(
            "temperatures must be contiguous CUDA float32 with one value or one per row"
        )
    if vocab_size != scratch.vocab_size or top_k != scratch.top_k:
        raise ValueError("bounded Top-K scratch shape does not match logits")
    if rows > scratch.local_keys.shape[0]:
        raise ValueError("bounded Top-K scratch has insufficient rows")
    expected = (rows, top_k)
    for name, tensor, dtype in (
        ("out_token_ids", out_token_ids, torch.int32),
        ("out_logprobs", out_logprobs, torch.float32),
        ("out_valid_mask", out_valid_mask, torch.bool),
    ):
        if (
            tensor.device != logits.device
            or tensor.dtype != dtype
            or tuple(tensor.shape) != expected
        ):
            raise ValueError(f"{name} must be {dtype} CUDA tensor with shape {expected}")
    if (
        out_valid_counts.device != logits.device
        or out_valid_counts.dtype != torch.int32
        or tuple(out_valid_counts.shape) != (rows,)
    ):
        raise ValueError("out_valid_counts must be a CUDA int32 tensor")

    if scratch.select in ("flash", "flash_wide"):
        flash_result = _flash_topk_out(
            logits,
            temperatures,
            top_k,
            scratch,
            out_token_ids,
            out_logprobs,
            out_valid_mask,
            out_valid_counts,
            unit_temperature
            or (
                allow_scaled_flash
                and scratch.select == "flash_wide"
                and logits.dtype in (torch.bfloat16, torch.float16)
            ),
        )
        if flash_result is not None:
            return flash_result

    tiles, keep, _, _ = mcap_topk_tiling(vocab_size, top_k, scratch.keep_limit)
    interleave_seg = _resolved_interleave_seg(tiles, keep, top_k)
    _launch_local_slice(
        rows,
        logits,
        temperatures,
        top_k,
        scratch,
        tile_offset=0,
        slice_size=vocab_size,
        interleave_seg=interleave_seg,
        unit_temperature=unit_temperature,
    )
    return finish(
        rows,
        top_k,
        scratch,
        out_token_ids,
        out_logprobs,
        out_valid_mask,
        out_valid_counts,
        repair_logits=logits,
        temperatures=temperatures,
        _interleave_seg=interleave_seg,
    )


def _resolved_interleave_seg(tiles: int, keep: int, top_k: int) -> int:
    if _INTERLEAVE_SEG > 0 and keep < top_k and tiles >= _INTERLEAVE_MIN_TILES:
        return _INTERLEAVE_SEG
    return 0


def _local_slice_plan(
    vocab_size: int, top_k: int, scratch: MCarryTopKScratch
) -> tuple[int, int, int, int, bool, bool, int]:
    tiles, keep, candidates, chunk_count = mcap_topk_tiling(vocab_size, top_k, scratch.keep_limit)
    if keep != scratch.keep:
        raise ValueError("bounded Top-K scratch retention width does not match its tiling")
    need_marginal = keep < top_k
    i32_select = scratch.select == "i32"
    # The i32 surrogate ranks a truncated key, so it must also retain the value
    # just below the cutoff to notice a collision there.  That extra slot is
    # needed even when ``keep == top_k``, where exact i64 selection is already
    # complete and no marginal is stored.
    keep_block = triton.next_power_of_2(
        keep + 1 if need_marginal or (i32_select and keep > 1) else keep
    )
    # An ambiguous i32 cutoff can only be resolved by the exact repair pass, so
    # verification runs even when the marginal check is not needed.
    # NOTE: the i32 surrogate ranks a truncated key, so ``_finalize_kernel``
    # only detects a collision at the cutoff (``last_in == first_out``).  A pair
    # of same-prefix keys that both fall into the dropped set can make the
    # reported marginal the second-best dropped key.  Default i64 selection is a
    # strict total order and is unaffected; the monolithic path shares this edge.
    verify = need_marginal or (i32_select and keep_block > 1)
    return tiles, keep, candidates, chunk_count, need_marginal, verify, keep_block


def _use_bf16_keys(
    logits: torch.Tensor, scratch: MCarryTopKScratch, unit_temperature: bool
) -> bool:
    return (
        unit_temperature
        and logits.dtype == torch.bfloat16
        and scratch.select == "i64"
        and scratch.keep == 8
        and scratch.top_k in (128, 256)
    )


def _launch_local_slice(
    rows: int,
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: int,
    scratch: MCarryTopKScratch,
    *,
    tile_offset: int,
    slice_size: int,
    interleave_seg: int = 0,
    prune: bool = False,
    unit_temperature: bool = False,
    first_slice: bool = False,
) -> int:
    if interleave_seg > 0 and (
        tile_offset != 0
        or slice_size != scratch.vocab_size
        or LOCAL_TILE_SIZE % interleave_seg != 0
    ):
        raise ValueError(
            "interleaved tiling requires a full-vocabulary scan (tile_offset=0, "
            "slice_size=vocab_size) with LOCAL_TILE_SIZE divisible by interleave_seg"
        )
    tiles, keep, candidates, _, need_marginal, _, keep_block = _local_slice_plan(
        scratch.vocab_size, top_k, scratch
    )
    mode = scratch.select
    slice_tiles = -(-slice_size // LOCAL_TILE_SIZE)
    bf16_keys = _use_bf16_keys(logits, scratch, unit_temperature)
    if first_slice and bf16_keys and tile_offset == 0:
        # The first slice has no running candidates. For example, 25 tiles
        # with keep=8 cannot establish a cutoff for k=256, forcing a full
        # rescan. Borrow unused local-key slots in this row. Only the running
        # winners and normalization statistics survive a stream step.
        wider = 15 if top_k == 128 else 31
        if slice_tiles * wider <= candidates:
            keep = wider
            keep_block = triton.next_power_of_2(keep + 1)
    i32_select = mode == "i32"
    peel_keep = keep if (not i32_select and 1 <= keep <= _PEEL_KEEP_MAX) else 0
    # Tile-major grid keeps adjacent tiles of a row resident together in L2,
    # while falling back to row-major if ``rows`` exceeds CUDA's gridDim.y limit.
    tile_major = rows <= _MAX_GRID_DIM_Y
    grid = (slice_tiles, rows) if tile_major else (rows, slice_tiles)
    _local_keys_kernel[grid](
        logits,
        temperatures,
        scratch.local_keys,
        scratch.local_marginal,
        scratch.partial_max,
        scratch.partial_sum,
        scratch.vocab_size,
        logits.stride(0),
        temperatures.numel(),
        candidates,
        tiles,
        keep,
        scratch.tile_flag,
        tiles,
        tile_offset,
        slice_size,
        tiles,
        scratch.repair_running[:, top_k - 1] if prune else None,
        scratch.repair_running.stride(0),
        BLOCK=LOCAL_TILE_SIZE,
        KEEP_BLOCK=keep_block,
        NEED_MARGINAL=need_marginal,
        I32_SELECT=i32_select,
        LANE_BITS=(LOCAL_TILE_SIZE - 1).bit_length(),
        PEEL_KEEP=peel_keep,
        INTERLEAVE_SEG=interleave_seg,
        TILE_MAJOR=tile_major,
        PRUNE=prune,
        BF16_KEYS=bf16_keys,
        # 4 warps balances register occupancy for both the bitonic and peeled
        # paths on BLOCK=1024 tiles.
        num_warps=4,
    )
    return keep


def local_slice(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: int,
    scratch: MCarryTopKScratch,
    rows: int,
    *,
    tile_offset: int = 0,
    prune: bool = False,
) -> None:
    """Scan one contiguous vocabulary slice into the persistent scratch."""

    _scan_slice(logits, temperatures, top_k, scratch, rows, tile_offset=tile_offset, prune=prune)


def _scan_slice(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: int,
    scratch: MCarryTopKScratch,
    rows: int,
    *,
    tile_offset: int,
    prune: bool,
    unit_temperature: bool = False,
    first_slice: bool = False,
) -> int:
    slice_size = int(logits.shape[1])
    if (
        logits.ndim != 2
        or not logits.is_cuda
        or logits.stride(1) != 1
        or logits.stride(0) < slice_size
        or slice_size <= 0
    ):
        raise ValueError("logits slice must be a CUDA matrix with contiguous vocabulary rows")
    if rows <= 0 or rows > scratch.local_keys.shape[0] or logits.shape[0] < rows:
        raise ValueError("logits slice has insufficient rows for the scratch")
    if not 0 <= tile_offset * LOCAL_TILE_SIZE < scratch.vocab_size:
        raise ValueError("tile_offset is outside the configured vocabulary")
    if top_k != scratch.top_k:
        raise ValueError("bounded Top-K scratch shape does not match the requested width")
    return _launch_local_slice(
        rows,
        logits,
        temperatures,
        top_k,
        scratch,
        tile_offset=tile_offset,
        slice_size=slice_size,
        prune=prune,
        unit_temperature=unit_temperature,
        first_slice=first_slice,
    )


def finish(
    rows: int,
    top_k: int,
    scratch: MCarryTopKScratch,
    out_token_ids: torch.Tensor,
    out_logprobs: torch.Tensor,
    out_valid_mask: torch.Tensor,
    out_valid_counts: torch.Tensor,
    *,
    repair_logits: torch.Tensor | None = None,
    temperatures: torch.Tensor | None = None,
    allow_unrepaired: bool = False,
    _interleave_seg: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Merge the scanned slices and emit the candidates.

    ``repair_logits`` is needed when ``keep < top_k``.  A sliced caller that has
    already dropped the logits must run ``repair_plan``/``repair_fold`` itself
    and pass ``allow_unrepaired=True``; otherwise the emitted Top-K can be
    inexact.
    """

    if top_k != scratch.top_k:
        raise ValueError("bounded Top-K scratch shape does not match the requested width")
    tiles, _, candidates, chunk_count, _, verify, _ = _local_slice_plan(
        scratch.vocab_size, top_k, scratch
    )
    # A chunk keeps ``chunk_width`` keys and that width is also its slot stride,
    # so ``merge_keys`` has exactly ``chunk_count * chunk_width`` columns.
    chunk_width = merge_chunk_width(top_k)
    chunk_stride = chunk_count * chunk_width
    if chunk_count > 1:
        _merge_chunk_kernel[(rows, chunk_count)](
            scratch.local_keys,
            scratch.merge_keys,
            candidates,
            candidates,
            chunk_stride,
            BLOCK=MERGE_CHUNK,
            SELECT_BLOCK=triton.next_power_of_2(chunk_width),
            STORE_BLOCK=chunk_width,
            num_warps=8,
        )
        final_input = scratch.merge_keys
        final_stride = chunk_stride
    else:
        # No inter-CTA reduction is needed for a single candidate chunk.
        final_input = scratch.local_keys
        final_stride = candidates
    _finalize_kernel[(rows,)](
        final_input,
        scratch.final_keys,
        scratch.partial_max,
        scratch.partial_sum,
        scratch.local_marginal,
        out_token_ids,
        out_logprobs,
        out_valid_mask,
        out_valid_counts,
        scratch.repair_flag,
        scratch.tile_flag,
        tiles,
        tiles,
        tiles,
        final_stride,
        out_token_ids.stride(0),
        top_k,
        NEED_VERIFY=verify,
        SCAN_BLOCK=triton.next_power_of_2(tiles),
        OUTPUT_BLOCK=triton.next_power_of_2(top_k),
        MERGE_BLOCK=triton.next_power_of_2(max(final_stride, top_k)),
        num_warps=8,
    )
    if verify and repair_logits is None and not allow_unrepaired:
        raise ValueError(
            "exact Top-K repair is required; pass repair_logits, or "
            "allow_unrepaired=True after repair_plan/repair_fold/repair_emit"
        )
    if verify and repair_logits is not None:
        if temperatures is None:
            raise ValueError("temperatures are required when repair is enabled")
        # Rare path: rows whose retained set missed global winners (or whose i32
        # cutoff collided) are rebuilt by folding the row tile by tile.
        topk_block = triton.next_power_of_2(top_k)
        _repair_row_kernel[(rows,)](
            repair_logits,
            temperatures,
            scratch.repair_flag,
            scratch.final_keys,
            scratch.tile_flag,
            scratch.partial_max,
            scratch.partial_sum,
            out_token_ids,
            out_logprobs,
            out_valid_mask,
            out_valid_counts,
            scratch.vocab_size,
            repair_logits.stride(0),
            temperatures.numel(),
            top_k,
            tiles,
            tiles,
            tiles,
            out_token_ids.stride(0),
            top_k,
            BLOCK=LOCAL_TILE_SIZE,
            TOPK_BLOCK=topk_block,
            SCAN_BLOCK=triton.next_power_of_2(tiles),
            OUTPUT_BLOCK=topk_block,
            INTERLEAVE_SEG=_interleave_seg,
            num_warps=4,
        )
    return out_token_ids, out_logprobs, out_valid_mask, out_valid_counts


@triton.jit
def _seed_flash_slice_kernel(
    values,
    indices,
    temperatures,
    temperature_count,
    running,
    repair_flag,
    value_stride,
    index_stride,
    running_stride,
    start,
    K: tl.constexpr,
):
    """Initialize the running set from the first exact slice Top-K."""
    row = tl.program_id(0)
    ranks = tl.arange(0, K)
    scores = tl.load(values + row * value_stride + ranks).to(tl.float32)
    scores = _scale_flash_scores(scores, temperatures, temperature_count, row)
    tokens = tl.load(indices + row * index_stride + ranks).to(tl.int32) + start
    # Nonfinite scores were normalized to -inf. Their IDs still break ties
    # with other -inf scores in the same order as the i64 selector.
    current = pack_score_index(scores, tokens, ranks < K)
    tl.store(running + row * running_stride + ranks, current)
    tl.store(repair_flag + row, 1)


_FLASH_SLICE_TOP_K = (128, 256)


def _flash_slice_rows_supported(rows: int) -> bool:
    return FLASH_MAX_ROWS < rows <= _MAX_GRID_DIM_Y


def warmup_flash_sliced(
    device: torch.device, sliced_rows: Sequence[int], *, candidate_width: int, beam_width: int
) -> None:
    """Probe once at load even though sliced Decode needs no full logits buffer."""
    # Scalar K is fixed. Only per-parent overrides can range up to the retained width.
    eligible = candidate_width in _FLASH_SLICE_TOP_K or beam_width >= min(_FLASH_SLICE_TOP_K)
    if eligible and any(map(_flash_slice_rows_supported, sliced_rows)):
        _flash_topk_kernel(_device_index(device))


def _try_flash_slice(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: int,
    scratch: MCarryTopKScratch,
    rows: int,
    tile_offset: int,
) -> bool:
    """Consume a disposable projection slice. The caller checks temperatures."""
    width = logits.shape[1]
    start = tile_offset * LOCAL_TILE_SIZE
    if (
        not _flash_slice_rows_supported(rows)
        or top_k not in _FLASH_SLICE_TOP_K
        or scratch.top_k != top_k
        or width < top_k
        or start < 0
        or start + width > scratch.vocab_size
        or logits.shape[0] != rows
        or rows > scratch.repair_running.shape[0]
        or logits.dtype not in (torch.bfloat16, torch.float16)
        or not logits.is_cuda
        or not logits.is_contiguous()
    ):
        return False
    selected = _flash_select(
        logits, temperatures, top_k, scratch, logits, tile_major=True, tile_offset=tile_offset
    )
    if selected is None:
        return False
    values, indices = selected
    _seed_flash_slice_kernel[(rows,)](
        values,
        indices,
        temperatures,
        temperatures.numel(),
        scratch.repair_running,
        scratch.repair_flag,
        values.stride(0),
        indices.stride(0),
        scratch.repair_running.stride(0),
        start,
        K=top_k,
        num_warps=4,
    )
    return True


def stream_slice(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: int,
    scratch: MCarryTopKScratch,
    rows: int,
    *,
    tile_offset: int,
    first: bool | None = None,
    allow_inplace_flash: bool = False,
    unit_temperature: bool = False,
) -> None:
    """Scan, merge and exactly repair one slice without host synchronization.

    Pass ``first`` explicitly for non-ascending scans. Use ``repair_emit``
    after the final slice. The logits can be overwritten as soon as this call
    returns. The running Top-K and normalization statistics live in scratch.
    Set ``unit_temperature`` only for temperatures of zero or one on every replay.
    Only enable in-place Flash on disposable logits with temperatures in [0, 1].
    """

    if first is None:
        first = tile_offset == 0
    sliced_flash = scratch.select == "flash_sliced"
    if (
        first
        and allow_inplace_flash
        and sliced_flash
        and _try_flash_slice(logits, temperatures, top_k, scratch, rows, tile_offset)
    ):
        return
    prune = sliced_flash or _use_bf16_keys(logits, scratch, unit_temperature)
    keep = _scan_slice(
        logits,
        temperatures,
        top_k,
        scratch,
        rows,
        tile_offset=tile_offset,
        prune=prune and not first,
        unit_temperature=unit_temperature,
        first_slice=first,
    )
    slice_size = int(logits.shape[1])
    slice_tiles = -(-slice_size // LOCAL_TILE_SIZE)
    topk_block = triton.next_power_of_2(top_k)
    # Later slices concatenate two equally padded blocks for tl.cat.
    candidate_block = triton.next_power_of_2(max(topk_block, slice_tiles * keep))
    _stream_slice_kernel[(rows,)](
        logits,
        temperatures,
        scratch.local_keys,
        scratch.local_marginal,
        scratch.tile_flag,
        scratch.repair_running,
        scratch.repair_flag,
        logits.stride(0),
        temperatures.numel(),
        scratch.local_keys.stride(0),
        scratch.local_marginal.stride(0),
        scratch.repair_running.stride(0),
        scratch.vocab_size,
        tile_offset,
        slice_size,
        top_k,
        KEEP=keep,
        SLICE_TILES=slice_tiles,
        CANDIDATE_BLOCK=candidate_block,
        TILE_BLOCK=triton.next_power_of_2(slice_tiles),
        TOPK_BLOCK=topk_block,
        FIRST=first,
        BLOCK=LOCAL_TILE_SIZE,
        PRUNE=prune,
        num_warps=4,
    )


def repair_plan(rows: int, scratch: MCarryTopKScratch, slice_tiles: int) -> list[int]:
    """Host-side: vocabulary slices that still hold a flagged tile."""

    if slice_tiles <= 0:
        raise ValueError("slice_tiles must be positive")
    flagged = scratch.tile_flag[:rows].any(dim=0)
    if not bool(flagged.any().item()):
        return []
    tiles = torch.nonzero(flagged, as_tuple=False).flatten()
    return torch.unique(tiles // slice_tiles).tolist()


def repair_fold(
    rows: int,
    top_k: int,
    scratch: MCarryTopKScratch,
    logits_slice: torch.Tensor,
    temperatures: torch.Tensor,
    *,
    tile_offset: int,
    first: bool,
) -> None:
    """Refold the flagged tiles of one re-scanned slice into the running set."""

    slice_size = int(logits_slice.shape[1])
    tiles, _, _, _, _, _, _ = _local_slice_plan(scratch.vocab_size, top_k, scratch)
    topk_block = triton.next_power_of_2(top_k)
    _repair_fold_kernel[(rows,)](
        logits_slice,
        temperatures,
        scratch.repair_flag,
        scratch.final_keys,
        scratch.repair_running,
        scratch.tile_flag,
        scratch.vocab_size,
        logits_slice.stride(0),
        temperatures.numel(),
        top_k,
        2 * topk_block,
        tiles,
        tile_offset,
        slice_size,
        -(-slice_size // LOCAL_TILE_SIZE),
        tiles,
        top_k,
        BLOCK=LOCAL_TILE_SIZE,
        TOPK_BLOCK=topk_block,
        FIRST=first,
        num_warps=4,
    )


def repair_emit(
    rows: int,
    top_k: int,
    scratch: MCarryTopKScratch,
    out_token_ids: torch.Tensor,
    out_logprobs: torch.Tensor,
    out_valid_mask: torch.Tensor,
    out_valid_counts: torch.Tensor,
) -> None:
    """Emit every row the sliced repair pass rebuilt."""

    tiles, _, _, _, _, _, _ = _local_slice_plan(scratch.vocab_size, top_k, scratch)
    topk_block = triton.next_power_of_2(top_k)
    _repair_emit_kernel[(rows,)](
        scratch.repair_running,
        scratch.repair_flag,
        scratch.partial_max,
        scratch.partial_sum,
        out_token_ids,
        out_logprobs,
        out_valid_mask,
        out_valid_counts,
        2 * topk_block,
        tiles,
        tiles,
        out_token_ids.stride(0),
        top_k,
        SCAN_BLOCK=triton.next_power_of_2(tiles),
        OUTPUT_BLOCK=triton.next_power_of_2(top_k),
        num_warps=4,
    )


def slice_histogram(
    tokens: torch.Tensor, valid: torch.Tensor, cols: int, num_slices: int
) -> torch.Tensor:
    """Count valid candidates without a host read to size the histogram."""
    bins = (tokens.flatten() // cols).clamp_(0, num_slices - 1)
    hist = torch.zeros(num_slices, device=tokens.device, dtype=torch.int32)
    return hist.scatter_add_(0, bins.long(), valid.flatten().int())


__all__ = [
    "MCarryTopKScratch",
    "allocate_flash_logits",
    "allocate_mcap_topk_scratch",
    "finish",
    "flash_logits_rows",
    "flash_wide_logits_rows",
    "local_slice",
    "mcap_topk_tiling",
    "merge_chunk_width",
    "repair_emit",
    "repair_fold",
    "repair_plan",
    "slice_histogram",
    "stream_slice",
    "unconstrained_topk_mcap_out",
]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Exact request-level Beam Top-K using a multi-block radix threshold."""

from dataclasses import dataclass, fields

import torch
import triton
import triton.language as tl

from vllm_gr.ops.cuda.beam_selection import _require_cuda_tensor
from vllm_gr.ops.cuda.topk_sort_key import pack_score_index, unpack_score

TILE_SIZE = 2048
BIN_COUNT = 256
MAX_TILES_PER_CHUNK = 128
BINS_PER_GROUP = 8


@dataclass(frozen=True, slots=True)
class BeamRadixScratch:
    keys: torch.Tensor
    histograms: torch.Tensor
    cutoff: torch.Tensor
    rank: torch.Tensor
    better_offsets: torch.Tensor
    equal_offsets: torch.Tensor
    better_count: torch.Tensor
    selected_count: torch.Tensor
    winners: torch.Tensor
    scores: torch.Tensor
    indices: torch.Tensor

    def validate(
        self, device: torch.device, batch_size: int, count: int, tiles: int, selection_width: int
    ) -> None:
        capacity = self.scores.size(0) if self.scores.ndim == 2 else 0
        if capacity < batch_size:
            raise ValueError("Radix scratch must have an output row for every request")
        rows = (capacity,)
        tile_shape = (capacity, tiles)
        output_shape = (capacity, selection_width)
        for name, tensor, dtype, shape in (
            ("keys", self.keys, torch.uint32, (capacity, count)),
            ("histograms", self.histograms, torch.int32, (capacity, tiles, BIN_COUNT)),
            ("cutoff", self.cutoff, torch.uint32, rows),
            ("rank", self.rank, torch.int32, rows),
            ("better_offsets", self.better_offsets, torch.int32, tile_shape),
            ("equal_offsets", self.equal_offsets, torch.int32, tile_shape),
            ("better_count", self.better_count, torch.int32, rows),
            ("selected_count", self.selected_count, torch.int32, rows),
            ("winners", self.winners, torch.int64, output_shape),
            ("scores", self.scores, torch.float32, output_shape),
            ("indices", self.indices, torch.int32, output_shape),
        ):
            _require_cuda_tensor(name, tensor, device=device, dtype=dtype, shape=shape)

    def device_tensors(self) -> tuple[torch.Tensor, ...]:
        return tuple(getattr(self, field.name) for field in fields(self))


@triton.jit
def _candidate_keys(
    Parents,
    Locals,
    Valid,
    flat,
    request,
    BEAM_WIDTH: tl.constexpr,
    CANDIDATE_WIDTH: tl.constexpr,
    NUM_CANDIDATES: tl.constexpr,
    HAS_MASK: tl.constexpr,
    EXCLUDE_MASKED: tl.constexpr,
):
    in_range = flat < NUM_CANDIDATES
    valid = in_range
    if HAS_MASK:
        valid = valid & tl.load(Valid + request * NUM_CANDIDATES + flat, in_range, other=False)
    row = request * BEAM_WIDTH + flat // CANDIDATE_WIDTH
    parent = tl.load(Parents + row, valid, other=-float("inf"))
    local = tl.load(Locals + request * NUM_CANDIDATES + flat, valid, other=-float("inf"))
    packed = pack_score_index(parent + local, flat, in_range)
    # Bias the signed score word to ascending unsigned order. This preserves
    # the existing score canonicalization and leaves UINT32_MAX for padding.
    key = (packed >> 32).to(tl.uint32) ^ 0x80000000
    live = valid if EXCLUDE_MASKED else in_range
    return tl.where(live, key, 0xFFFFFFFF)


@triton.jit
def _radix_histogram(
    Parents,
    Locals,
    Valid,
    Keys,
    Histograms,
    Cutoff,
    BEAM_WIDTH: tl.constexpr,
    CANDIDATE_WIDTH: tl.constexpr,
    NUM_CANDIDATES: tl.constexpr,
    NUM_TILES: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    BIN_COUNT: tl.constexpr,
    SHIFT: tl.constexpr,
    HAS_MASK: tl.constexpr,
    EXCLUDE_MASKED: tl.constexpr,
):
    request, tile = tl.program_id(0), tl.program_id(1)
    flat = tile * TILE_SIZE + tl.arange(0, TILE_SIZE)
    offsets = request * NUM_CANDIDATES + flat
    if SHIFT == 24:
        keys = _candidate_keys(
            Parents,
            Locals,
            Valid,
            flat,
            request,
            BEAM_WIDTH,
            CANDIDATE_WIDTH,
            NUM_CANDIDATES,
            HAS_MASK,
            EXCLUDE_MASKED,
        )
        tl.store(Keys + offsets, keys, flat < NUM_CANDIDATES)
        eligible = (flat < NUM_CANDIDATES) & (keys != 0xFFFFFFFF)
    else:
        keys = tl.load(Keys + offsets, flat < NUM_CANDIDATES, other=0xFFFFFFFF)
        cutoff = tl.load(Cutoff + request)
        eligible = (keys != 0xFFFFFFFF) & ((keys >> (SHIFT + 8)) == (cutoff >> (SHIFT + 8)))
    digit = ((keys >> SHIFT) & (BIN_COUNT - 1)).to(tl.int32)
    hist = tl.histogram(digit, BIN_COUNT, mask=eligible)
    index = (request * NUM_TILES + tile) * BIN_COUNT + tl.arange(0, BIN_COUNT)
    tl.store(Histograms + index, hist)


@triton.jit
def _reduce_histogram_bins(
    Histograms,
    NUM_TILES: tl.constexpr,
    TILES_PER_CHUNK: tl.constexpr,
    BIN_COUNT: tl.constexpr,
    BINS_PER_GROUP: tl.constexpr,
):
    request = tl.program_id(0)
    digit = tl.program_id(1) * BINS_PER_GROUP + tl.arange(0, BINS_PER_GROUP)
    tile = tl.arange(0, TILES_PER_CHUNK)
    offsets = (request * NUM_TILES + tile[:, None]) * BIN_COUNT + digit[None, :]
    histogram = tl.sum(tl.load(Histograms + offsets, tile[:, None] < NUM_TILES, other=0), axis=0)
    for start in tl.range(TILES_PER_CHUNK, NUM_TILES, TILES_PER_CHUNK, loop_unroll_factor=1):
        chunk = tl.load(
            Histograms + offsets + start * BIN_COUNT,
            start + tile[:, None] < NUM_TILES,
            other=0,
        )
        histogram += tl.sum(chunk, axis=0)
    # Each program reads and writes disjoint bins. The first tile can hold the
    # reduced counts and the next radix pass will overwrite all histogram tiles.
    tl.store(Histograms + request * NUM_TILES * BIN_COUNT + digit, histogram)


@triton.jit
def _radix_choose(
    Histograms,
    Cutoff,
    Rank,
    NUM_TILES: tl.constexpr,
    BLOCK_TILES: tl.constexpr,
    BIN_COUNT: tl.constexpr,
    SHIFT: tl.constexpr,
    SELECTION_WIDTH: tl.constexpr,
):
    request = tl.program_id(0)
    tile = tl.arange(0, BLOCK_TILES)
    digit = tl.arange(0, BIN_COUNT)
    offsets = (request * NUM_TILES + tile[:, None]) * BIN_COUNT + digit[None, :]
    counts = tl.load(Histograms + offsets, tile[:, None] < NUM_TILES, other=0)
    histogram = tl.sum(counts, axis=0)
    previous = tl.cumsum(histogram) - histogram
    total = tl.sum(histogram, axis=0)
    if SHIFT == 24:
        rank = SELECTION_WIDTH - 1
        cutoff = tl.full((), 0, tl.uint32)
    else:
        rank = tl.load(Rank + request)
        cutoff = tl.load(Cutoff + request)
    chosen = tl.min(tl.where(previous + histogram > rank, digit, BIN_COUNT), axis=0)
    dropped = tl.sum(tl.where(digit == chosen, previous, 0), axis=0)
    next_cutoff = cutoff | (chosen.to(tl.uint32) << SHIFT)
    # If fewer than SELECTION_WIDTH candidates are valid, retain every valid key.
    tl.store(Cutoff + request, tl.where(rank < total, next_cutoff, 0xFFFFFFFF))
    tl.store(Rank + request, rank - dropped)


@triton.jit
def _count_winners(
    Keys,
    Cutoff,
    Better,
    Equal,
    NUM_CANDIDATES: tl.constexpr,
    NUM_TILES: tl.constexpr,
    TILE_SIZE: tl.constexpr,
):
    request, tile = tl.program_id(0), tl.program_id(1)
    flat = tile * TILE_SIZE + tl.arange(0, TILE_SIZE)
    key = tl.load(Keys + request * NUM_CANDIDATES + flat, flat < NUM_CANDIDATES, other=0xFFFFFFFF)
    cutoff = tl.load(Cutoff + request)
    slot = request * NUM_TILES + tile
    tl.store(Better + slot, tl.sum((key < cutoff).to(tl.int32), axis=0))
    tl.store(Equal + slot, tl.sum(((key == cutoff) & (key != 0xFFFFFFFF)).to(tl.int32), axis=0))


@triton.jit
def _scan_winners(
    Better,
    Equal,
    BetterCount,
    SelectedCount,
    NUM_TILES: tl.constexpr,
    BLOCK_TILES: tl.constexpr,
    SELECTION_WIDTH: tl.constexpr,
):
    request = tl.program_id(0)
    tile = tl.arange(0, BLOCK_TILES)
    offsets = request * NUM_TILES + tile
    better = tl.load(Better + offsets, tile < NUM_TILES, other=0)
    equal = tl.load(Equal + offsets, tile < NUM_TILES, other=0)
    tl.store(Better + offsets, tl.cumsum(better) - better, tile < NUM_TILES)
    tl.store(Equal + offsets, tl.cumsum(equal) - equal, tile < NUM_TILES)
    better_count = tl.sum(better, axis=0)
    tl.store(BetterCount + request, better_count)
    tl.store(
        SelectedCount + request, tl.minimum(better_count + tl.sum(equal, axis=0), SELECTION_WIDTH)
    )


@triton.jit
def _gather_winners(
    Keys,
    Cutoff,
    Better,
    Equal,
    BetterCount,
    Winners,
    NUM_CANDIDATES: tl.constexpr,
    NUM_TILES: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    SELECTION_WIDTH: tl.constexpr,
):
    request, tile = tl.program_id(0), tl.program_id(1)
    flat = tile * TILE_SIZE + tl.arange(0, TILE_SIZE)
    key = tl.load(Keys + request * NUM_CANDIDATES + flat, flat < NUM_CANDIDATES, other=0xFFFFFFFF)
    cutoff = tl.load(Cutoff + request)
    better = key < cutoff
    equal = (key == cutoff) & (key != 0xFFFFFFFF)
    slot = request * NUM_TILES + tile
    better_slot = tl.load(Better + slot) + tl.cumsum(better.to(tl.int32)) - 1
    # Visit cutoff ties in flat index order, across tiles and within each tile.
    equal_slot = (
        tl.load(BetterCount + request) + tl.load(Equal + slot) + tl.cumsum(equal.to(tl.int32)) - 1
    )
    output = tl.where(better, better_slot, equal_slot)
    packed = ((key ^ 0x80000000).to(tl.int64) << 32) | flat.to(tl.int64)
    tl.store(
        Winners + request * SELECTION_WIDTH + output,
        packed,
        (better | equal) & (output < SELECTION_WIDTH),
    )


@triton.jit
def _sort_winners(
    Winners,
    SelectedCount,
    Scores,
    Indices,
    SELECTION_WIDTH: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
):
    request = tl.program_id(0)
    rank = tl.arange(0, BLOCK_WIDTH)
    offset = request * SELECTION_WIDTH + rank
    count = tl.load(SelectedCount + request)
    padding = tl.full((), 0x7F800000FFFFFFFF, tl.int64)
    packed = tl.load(Winners + offset, rank < count, other=padding)
    ordered = tl.sort(packed, descending=False)
    tl.store(Scores + offset, unpack_score(ordered), rank < SELECTION_WIDTH)
    tl.store(Indices + offset, ordered.to(tl.int32), rank < SELECTION_WIDTH)


def allocate_beam_radix_scratch(
    batch_size: int,
    beam_width: int,
    candidate_width: int,
    selection_width: int,
    device: torch.device,
) -> BeamRadixScratch:
    """Allocate stable workspace for this request geometry."""
    count = beam_width * candidate_width
    tiles = triton.cdiv(count, TILE_SIZE)

    def int_buffer(*shape: int) -> torch.Tensor:
        return torch.empty(shape, device=device, dtype=torch.int32)

    return BeamRadixScratch(
        keys=torch.empty((batch_size, count), device=device, dtype=torch.uint32),
        histograms=int_buffer(batch_size, tiles, BIN_COUNT),
        cutoff=torch.empty((batch_size,), device=device, dtype=torch.uint32),
        rank=int_buffer(batch_size),
        better_offsets=int_buffer(batch_size, tiles),
        equal_offsets=int_buffer(batch_size, tiles),
        better_count=int_buffer(batch_size),
        selected_count=int_buffer(batch_size),
        winners=torch.empty((batch_size, selection_width), device=device, dtype=torch.int64),
        scores=torch.empty((batch_size, selection_width), device=device, dtype=torch.float32),
        indices=int_buffer(batch_size, selection_width),
    )


def beam_radix_topk_out(
    cumulative_logprobs: torch.Tensor,
    top_logprobs: torch.Tensor,
    candidate_valid_mask: torch.Tensor | None,
    batch_size: int,
    beam_width: int,
    candidate_width: int,
    selection_width: int,
    scratch: BeamRadixScratch,
    *,
    mask_invalid_indices: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Select from contiguous FP32 parent and local scores, in request-major order.

    Write sorted FP32 scores and request-local int32 indices into matching
    caller-owned scratch, padded with ``(-inf, -1)`` if selection is short.
    """
    count = beam_width * candidate_width
    tiles = triton.cdiv(count, TILE_SIZE)
    if min(batch_size, beam_width, candidate_width, selection_width) <= 0:
        raise ValueError("Radix batch size and widths must be positive")
    device = cumulative_logprobs.device
    if device.type != "cuda":
        raise ValueError("Radix Top-K requires CUDA inputs")
    for name, tensor, dtype, size in (
        ("cumulative_logprobs", cumulative_logprobs, torch.float32, batch_size * beam_width),
        ("top_logprobs", top_logprobs, torch.float32, batch_size * count),
        ("candidate_valid_mask", candidate_valid_mask, torch.bool, batch_size * count),
    ):
        if tensor is not None and (
            tensor.device != device
            or tensor.dtype != dtype
            or tensor.numel() != size
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"{name} must contain {size} contiguous {dtype} elements on {device}")
    scratch.validate(device, batch_size, count, tiles, selection_width)
    tile_count = triton.next_power_of_2(tiles)
    reduce_histograms = tiles > MAX_TILES_PER_CHUNK
    choose_tile_block = 1 if reduce_histograms else tile_count
    grid = (batch_size, tiles)
    rows = (batch_size,)
    for shift in (24, 16, 8, 0):
        _radix_histogram[grid](
            cumulative_logprobs,
            top_logprobs,
            candidate_valid_mask,
            scratch.keys,
            scratch.histograms,
            scratch.cutoff,
            beam_width,
            candidate_width,
            count,
            tiles,
            TILE_SIZE,
            BIN_COUNT,
            shift,
            candidate_valid_mask is not None,
            mask_invalid_indices,
            num_warps=8,
        )
        if reduce_histograms:
            _reduce_histogram_bins[(batch_size, BIN_COUNT // BINS_PER_GROUP)](
                scratch.histograms,
                tiles,
                MAX_TILES_PER_CHUNK,
                BIN_COUNT,
                BINS_PER_GROUP,
                num_warps=4,
            )
        _radix_choose[rows](
            scratch.histograms,
            scratch.cutoff,
            scratch.rank,
            tiles,
            choose_tile_block,
            BIN_COUNT,
            shift,
            selection_width,
            num_warps=4 if reduce_histograms else 8,
        )
    _count_winners[grid](
        scratch.keys,
        scratch.cutoff,
        scratch.better_offsets,
        scratch.equal_offsets,
        count,
        tiles,
        TILE_SIZE,
        num_warps=8,
    )
    _scan_winners[rows](
        scratch.better_offsets,
        scratch.equal_offsets,
        scratch.better_count,
        scratch.selected_count,
        tiles,
        tile_count,
        selection_width,
    )
    _gather_winners[grid](
        scratch.keys,
        scratch.cutoff,
        scratch.better_offsets,
        scratch.equal_offsets,
        scratch.better_count,
        scratch.winners,
        count,
        tiles,
        TILE_SIZE,
        selection_width,
        num_warps=8,
    )
    _sort_winners[rows](
        scratch.winners,
        scratch.selected_count,
        scratch.scores,
        scratch.indices,
        selection_width,
        triton.next_power_of_2(selection_width),
        num_warps=8,
    )
    return scratch.scores, scratch.indices, selection_width

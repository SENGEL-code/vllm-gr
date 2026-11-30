# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""GDN replay layout and scheduler-to-worker metadata."""

from dataclasses import dataclass
from math import prod

import torch
from vllm.utils.math_utils import cdiv

from .cache_policy import aligned_scoring_boundary

SCORING_KVBD_ATTR = "_gr_scoring_kvbd"


@dataclass(frozen=True)
class KVBDLayout:
    num_layers: int
    key_shape: tuple[int, int]
    value_shape: tuple[int, int]
    conv_shape: tuple[int, ...]
    data_dtype: torch.dtype
    conv_dtype_bytes: int

    @classmethod
    def from_gdn_group(cls, group, config):
        spec = group.kv_cache_spec
        heads_v, dim_v, dim_k = spec.shapes[1]
        text_config = config.model_config.hf_text_config
        tp = config.parallel_config.tensor_parallel_size
        heads_k = text_config.linear_num_key_heads // tp
        return cls(
            len(group.layer_names),
            (heads_k, dim_k),
            (heads_v, dim_v),
            spec.shapes[0],
            config.model_config.dtype,
            spec.dtypes[0].itemsize,
        )

    @property
    def bytes_per_token(self) -> int:
        heads_v = self.value_shape[0]
        return self.num_layers * (
            self.data_dtype.itemsize * (prod(self.key_shape) + prod(self.value_shape)) + 8 * heads_v
        )

    @property
    def conv_bytes_per_checkpoint(self) -> int:
        return self.num_layers * prod(self.conv_shape) * self.conv_dtype_bytes


@dataclass(frozen=True)
class KVBDRow:
    req_id: str
    start: int
    write_tokens: int
    attention_pages: tuple[int, ...]
    restore_slot: int = 0
    save_slot: int = 0


def attach_kvbd_rows(cache, requests, output):
    """Describe payload reads and writes while the step's tables still own them."""
    size = cache.coordinator.scheduler_block_size
    new_rows = {row.req_id: row.num_computed_tokens for row in output.scheduled_new_reqs}
    cached = output.scheduled_cached_reqs
    starts = dict(zip(cached.req_ids, cached.num_computed_tokens, strict=True))
    starts.update(new_rows)

    rows = {}
    for req_id, tokens in output.num_scheduled_tokens.items():
        start = starts[req_id]
        end = start + tokens
        cap = aligned_scoring_boundary(requests[req_id], size)
        assert cap is not None
        write_tokens = max(0, min(end, cap) - start)
        restore = req_id in new_rows and start > 0
        if not restore and not write_tokens:
            continue

        attention, state = cache.get_blocks(req_id).get_block_ids()
        restore_slot = state[start // size - 1] if restore else 0
        if restore and restore_slot == 0:
            raise RuntimeError("Scoring KVBD hit has no convolution checkpoint")
        save_slot = state[end // size - 1] if end <= cap and end % size == 0 else 0
        required_pages = cdiv(start + write_tokens, size)
        pages = tuple(attention[:required_pages])
        if len(pages) != required_pages or 0 in pages:
            raise RuntimeError("Scoring KVBD row has an incomplete Attention page table")
        rows[req_id] = KVBDRow(req_id, start, write_tokens, pages, restore_slot, save_slot)
    if rows:
        setattr(output, SCORING_KVBD_ATTR, rows)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Keep replay inputs in the cache and materialize request-local GDN state."""

from functools import partial, wraps

import numpy as np
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.triton_utils import tl, triton

from vllm_gr.v1.scoring.gdn_kvbd import SCORING_KVBD_ATTR


@triton.jit
def _store_live_kvbd_rows(
    dst,
    values,
    sources,
    destinations,
    width: tl.constexpr,
    head_dim: tl.constexpr,
    token_stride: tl.constexpr,
    head_stride: tl.constexpr,
    dim_stride: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    dest = tl.load(destinations + row)
    if dest > 0:
        source = tl.load(sources + row)
        cols = tl.program_id(1) * block + tl.arange(0, block)
        offsets = (
            source * token_stride
            + (cols // head_dim) * head_stride
            + (cols % head_dim) * dim_stride
        )
        data = tl.load(values + offsets, mask=cols < width, other=0)
        tl.store(dst + dest * width + cols, data, mask=cols < width)


def replay_gdn_state(k, v, beta, decay):
    """Reuse FLA's checkpoint stages with the independent layers as a batch."""
    from vllm.third_party.flash_linear_attention.ops.chunk_delta_h import (
        chunk_gated_delta_rule_fwd_h,
    )
    from vllm.third_party.flash_linear_attention.ops.chunk_scaled_dot_kkt import (
        chunk_scaled_dot_kkt_fwd,
    )
    from vllm.third_party.flash_linear_attention.ops.cumsum import chunk_local_cumsum
    from vllm.third_party.flash_linear_attention.ops.solve_tril import solve_tril
    from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE
    from vllm.third_party.flash_linear_attention.ops.wy_fast import recompute_w_u_fwd

    decay = chunk_local_cumsum(decay, chunk_size=FLA_CHUNK_SIZE)
    triangular = chunk_scaled_dot_kkt_fwd(k=k, beta=beta, g=decay, output_dtype=torch.float32)
    triangular = solve_tril(A=triangular, output_dtype=k.dtype)
    w, u = recompute_w_u_fwd(k=k, v=v, beta=beta, A=triangular, g_cumsum=decay, cu_seqlens=None)
    _, _, state = chunk_gated_delta_rule_fwd_h(
        k=k, w=w, u=u, g=decay, output_final_state=True, save_new_value=False
    )
    return state


class KVBDStorage:
    def __init__(self, config, device):
        layout = config.kvbd_layout
        assert layout is not None
        attention, gdn = config.kv_cache_groups
        spec = gdn.kv_cache_spec
        self.device = device
        self.page_size = attention.kv_cache_spec.block_size
        tokens = config.num_blocks * self.page_size
        self.layer_names = tuple(gdn.layer_names)
        self.layers = ()
        self.hooks = []
        self.replay = replay_gdn_state
        self.write_plan = None
        self.graph_write_plan = None
        self.written_layers = 0
        self.live_leaders: dict[tuple[tuple[int, ...], int], tuple[str, int]] = {}
        self.inputs = tuple(
            torch.empty((layout.num_layers, tokens, *shape), device=device, dtype=dtype)
            for shape, dtype in (
                (layout.key_shape, layout.data_dtype),
                (layout.value_shape, layout.data_dtype),
                ((layout.value_shape[0],), torch.float32),
                ((layout.value_shape[0],), torch.float32),
            )
        )
        self.conv = torch.empty(
            (layout.num_layers, config.gdn_num_blocks, *layout.conv_shape),
            device=device,
            dtype=spec.dtypes[0],
        )

    def bind(self, runner):
        manager = runner.cudagraph_manager
        mode = runner.vllm_config.compilation_config.cudagraph_mode
        if mode != CUDAGraphMode.NONE and (
            mode != CUDAGraphMode.PIECEWISE or not manager.use_breakable_cg
        ):
            raise ValueError("GDN KVBD requires eager mode or breakable PIECEWISE graphs")

        context = runner.vllm_config.compilation_config.static_forward_context
        self.layers = tuple(context[name] for name in self.layer_names)
        for index, layer in enumerate(self.layers):
            # The native chunk receives K after convolution and L2 norm.
            hook = layer.chunk_gated_delta_rule.register_forward_pre_hook(
                partial(self._write_cuda_layer, index), with_kwargs=True
            )
            self.hooks.append(hook)

        tables = runner.block_tables
        original_append = tables.append_block_ids

        @wraps(original_append)
        def append(req_index, new_block_ids, overwrite):
            attention, gdn = new_block_ids
            # Native align-mode columns encode token positions. All live
            # columns of a request address its own physical working state.
            working = [req_index + 1 if logical_slot else 0 for logical_slot in gdn]
            return original_append(req_index, (attention, working), overwrite)

        tables.append_block_ids = append

    def close(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    def _positions(self, row, start, end):
        positions = np.arange(start, end, dtype=np.int64)
        pages = np.asarray(row.attention_pages, dtype=np.int64)
        return pages[positions // self.page_size] * self.page_size + positions % self.page_size

    def _h2d_int64(self, arr: np.ndarray) -> torch.Tensor:
        from vllm.utils.torch_utils import async_tensor_h2d

        return async_tensor_h2d(arr, dtype=torch.int64, device=self.device)

    def restore(self, runner, output):
        rows = getattr(output, SCORING_KVBD_ATTR, {})
        restored = {}
        conv_dsts, conv_srcs = [], []
        rec_dsts, rec_srcs = [], []
        for row in rows.values():
            if not row.restore_slot:
                continue
            key = (row.attention_pages[: row.start // self.page_size], row.start)
            working = runner.req_states.req_id_to_index[row.req_id] + 1
            leader = self.live_leaders.get(key)
            if leader is not None and runner.req_states.req_id_to_index.get(leader[0]) == leader[1]:
                leader_working = leader[1] + 1
                if working == leader_working:
                    continue
                for i, layer in enumerate(self.layers):
                    conv, recurrent = layer.kv_cache
                    conv_dsts.append(conv[working])
                    conv_srcs.append(self.conv[i, row.restore_slot])
                    rec_dsts.append(recurrent[working])
                    rec_srcs.append(recurrent[leader_working])
                continue
            if key not in restored:
                # Batch siblings share the replay result, then continue with
                # separate mutable recurrent states during suffix prefill.
                positions = self._h2d_int64(self._positions(row, 0, row.start))
                restored[key] = self.replay(
                    *(payload.index_select(1, positions) for payload in self.inputs)
                )
            state = restored[key]
            for i, layer in enumerate(self.layers):
                conv, recurrent = layer.kv_cache
                conv_dsts.append(conv[working])
                conv_srcs.append(self.conv[i, row.restore_slot])
                rec_dsts.append(recurrent[working])
                rec_srcs.append(state[i])
        if conv_dsts:
            torch._foreach_copy_(conv_dsts, conv_srcs)
            torch._foreach_copy_(rec_dsts, rec_srcs)

    def prepare(self, output, batch):
        self.write_plan = None
        self.written_layers = 0
        rows = getattr(output, SCORING_KVBD_ATTR, {})
        sources, destinations = [], []
        for i, req_id in enumerate(batch.req_ids):
            row = rows.get(req_id)
            if row is None or not row.write_tokens:
                continue
            offset = int(batch.query_start_loc_np[i])
            sources.append(np.arange(offset, offset + row.write_tokens, dtype=np.int64))
            destinations.append(self._positions(row, row.start, row.start + row.write_tokens))
        if sources:
            src_arr = np.concatenate(sources)
            dst_arr = np.concatenate(destinations)
            self.write_plan = (
                self._h2d_int64(src_arr),
                self._h2d_int64(dst_arr),
                int(src_arr[0]),
            )

    def _write_cuda_layer(self, index, _module, _args, kwargs):
        if self.graph_write_plan is not None:
            self._write_graph_layer(index, (kwargs["k"], kwargs["v"], kwargs["beta"], kwargs["g"]))
        elif self.write_plan is not None:
            self.write_layer(index, kwargs["k"], kwargs["v"], kwargs["beta"], kwargs["g"])

    def _write_graph_layer(self, index, values):
        sources, destinations = self.graph_write_plan
        for payload, value in zip(self.inputs, values, strict=True):
            layer = payload[index]
            value = value[0]
            width = layer[0].numel()
            head_dim = value.shape[-1] if value.ndim == 3 else 1
            block = 256
            _store_live_kvbd_rows[(destinations.numel(), triton.cdiv(width, block))](
                layer,
                value,
                sources,
                destinations,
                width,
                head_dim,
                value.stride(0),
                value.stride(1),
                value.stride(-1),
                block,
            )
        self.written_layers += 1

    def write_layer(self, index, k, v, beta, decay, *, normalize_key=None):
        if self.write_plan is None:
            return
        sources, destinations, first = self.write_plan
        metadata = get_forward_context().attn_metadata[self.layer_names[index]]
        # GDN peels leading one-token decode rows off the chunk kernel's input.
        # Since writes end on full KV pages, they all belong to prefill rows.
        if first < metadata.num_decode_tokens:
            raise RuntimeError("GDN KVBD payload cannot be captured from a decode row")
        if metadata.num_decode_tokens:
            sources = sources - metadata.num_decode_tokens
        for column, (payload, values) in enumerate(
            zip(self.inputs, (k, v, beta, decay), strict=True)
        ):
            selected = values[0].index_select(0, sources)
            if column == 0 and normalize_key is not None:
                selected = normalize_key(selected)
            payload[index].index_copy_(0, destinations, selected.to(payload.dtype))
        self.written_layers += 1

    def check_writes(self) -> None:
        if (
            self.write_plan is not None or self.graph_write_plan is not None
        ) and self.written_layers != len(self.layers):
            raise RuntimeError(
                f"Scoring forward wrote {self.written_layers}/{len(self.layers)} GDN KVBD layers"
            )

    def publish(self, runner, output):
        self.check_writes()
        rows = getattr(output, SCORING_KVBD_ATTR, {})
        dsts, srcs = [], []
        for row in rows.values():
            if not row.save_slot:
                continue
            working = runner.req_states.req_id_to_index[row.req_id] + 1
            for index, layer in enumerate(self.layers):
                dsts.append(self.conv[index, row.save_slot])
                srcs.append(layer.kv_cache[0][working])
        if dsts:
            torch._foreach_copy_(dsts, srcs)

    def _record_live_leaders(self, runner, output) -> None:
        self.live_leaders.clear()
        rows = getattr(output, SCORING_KVBD_ATTR, {})
        for row in rows.values():
            if not row.write_tokens:
                continue
            end = row.start + row.write_tokens
            if end % self.page_size != 0:
                continue
            working = runner.req_states.req_id_to_index.get(row.req_id)
            if working is not None:
                key = (row.attention_pages[: end // self.page_size], end)
                self.live_leaders[key] = (row.req_id, working)

    @torch.inference_mode()
    def execute(self, runner, forward, output, *args, **kwargs):
        try:
            result = forward(output, *args, **kwargs)
            self.publish(runner, output)
            self._record_live_leaders(runner, output)
            return result
        finally:
            self.write_plan = None


def bind_kvbd_cache(runner):
    config = getattr(runner, "kv_cache_config", None)
    cache = getattr(config, "kvbd_storage", None)
    if cache is None:
        return
    previous = getattr(runner, SCORING_KVBD_ATTR, None)
    if previous is not None:
        previous.close()
    cache.bind(runner)
    setattr(runner, SCORING_KVBD_ATTR, cache)

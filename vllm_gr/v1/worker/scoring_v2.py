# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Native scoring dispatch and readout shared by the V2 model runners."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial, wraps
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.outputs import LogprobsTensors
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
from vllm.v1.worker.gpu.sample.output import SamplerOutput

from vllm_gr.config import GRConfig
from vllm_gr.v1.scoring.gdn_kvbd import SCORING_KVBD_ATTR
from vllm_gr.v1.scoring.protocol import (
    SCORING_ARGS_KEY,
    ScoringOutputType,
    parse_scoring_args,
)
from vllm_gr.v1.scoring.scheduler import SCORING_DISPATCH_ATTR
from vllm_gr.v1.worker.scoring_attn_v2 import scoring_output_pass_context
from vllm_gr.v1.worker.scoring_backbone import (
    ScoringBackboneGraphs,
    can_capture_scoring_backbone,
)

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.worker.gpu.input_batch import InputBatch

_SCORING_SAMPLE_MARKER = "_vllm_gr_scoring_sample_v2"


def execute_scoring_dispatch(runner, forward, output, *args, **kwargs):
    dispatch = getattr(output, SCORING_DISPATCH_ATTR, None)
    if dispatch is None:
        return forward(runner, output, *args, **kwargs)

    base_execute = partial(forward, runner)
    kvbd = getattr(runner, SCORING_KVBD_ATTR, None)

    with scoring_graph_dispatch(runner):
        if kvbd is not None:
            return kvbd.execute(runner, base_execute, output, *args, **kwargs)
        with scoring_output_pass_context(runner, dispatch):
            return base_execute(output, *args, **kwargs)


@contextmanager
def scoring_graph_dispatch(runner: Any) -> Iterator[None]:
    settings = GRConfig.from_vllm_config(runner.vllm_config).deployment
    manager = runner.cudagraph_manager
    full = (
        settings.scoring_token_buckets is not None
        and settings.scoring_graph_mode == "full"
        and not runner.vllm_config.model_config.enforce_eager
    )
    supported = full and manager is not None and can_capture_scoring_backbone(runner)
    if full and not supported and not settings.scoring_graph_exact_tokens:
        raise RuntimeError("Full Scoring CUDA Graphs are unavailable for this runner")
    if supported:
        entry = getattr(runner, "_gr_scoring_backbone", None)
        kvbd = getattr(runner, SCORING_KVBD_ATTR, None)
        # Reinitializing either cache invalidates addresses recorded by the graph.
        if (
            entry is None
            or entry[0] is not manager
            or entry[1].kvbd is not kvbd
            or entry[1].model is not runner.model
            or entry[1].cache_config is not runner.kv_cache_config
        ):
            assert settings.scoring_token_buckets is not None
            graphs = ScoringBackboneGraphs(
                runner,
                settings.scoring_token_buckets,
                settings.scoring_graph_exact_tokens,
                row_buckets=settings.scoring_row_buckets,
            )
            runner._gr_scoring_backbone = (manager, graphs)
        else:
            graphs = entry[1]
        with graphs.dispatch(runner):
            yield
        return

    if manager is None or not settings.scoring_graph_exact_tokens:
        yield
        return

    native_dispatch = manager.dispatch
    prior_override = vars(manager).get("dispatch")

    def exact_dispatch(num_reqs, num_tokens, *args, **kwargs):
        descriptor = native_dispatch(num_reqs, num_tokens, *args, **kwargs)
        if descriptor.num_tokens == num_tokens and descriptor.num_reqs in (None, num_reqs):
            return descriptor

        # Select the real shape before V2 prepares inputs. Trimming outputs
        # after a padded graph replay would still execute its fixed-size GEMMs.
        return BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            num_active_loras=descriptor.num_active_loras,
            num_ubatches=descriptor.num_ubatches,
        )

    manager.dispatch = exact_dispatch
    try:
        yield
    finally:
        if prior_override is None:
            del manager.dispatch
        else:
            manager.dispatch = prior_override


@dataclass(frozen=True)
class _Readout:
    token_ids: list[int]
    output_type: ScoringOutputType


def update_scoring_requests(runner: Any, scheduler_output: SchedulerOutput) -> None:
    """Track score metadata across chunked prefill and native request migration."""
    scoring: dict[str, _Readout] = getattr(runner, "_gr_scoring_requests", {})

    # V2 frees these request slots before registering the next batch. A
    # preempted request supplies its metadata again when rescheduled.
    for request_id in scheduler_output.finished_req_ids:
        scoring.pop(request_id, None)
    for request_id in scheduler_output.preempted_req_ids or ():
        scoring.pop(request_id, None)

    for request in scheduler_output.scheduled_new_reqs:
        scoring.pop(request.req_id, None)
        params = request.sampling_params
        if params is None or not params.extra_args:
            continue

        options = parse_scoring_args(params.extra_args, request.prompt_len)
        if options is not None:
            if not params.logprob_token_ids:
                raise ValueError("Native scoring requires label token IDs")
            _, output_type = options
            scoring[request.req_id] = _Readout(params.logprob_token_ids, output_type)

    runner._gr_scoring_requests = scoring


def try_add_scoring_requests_v2(worker: Any, scheduler_output: SchedulerOutput) -> bool:
    """Register scoring requests without unused V2 sampler state or full cached-prefix H2D."""
    new_reqs = getattr(scheduler_output, "scheduled_new_reqs", None)
    if not new_reqs:
        return False
    if (
        getattr(worker, "adaptive_verification", None) is not None
        or getattr(worker, "pooling_runner", None) is not None
        or getattr(worker, "encoder_cache", None) is not None
        or getattr(worker, "lora_config", None) is not None
        or not getattr(worker, "is_last_pp_rank", True)
        or not hasattr(worker, "req_states")
        or not hasattr(worker, "block_tables")
    ):
        return False
    for req in new_reqs:
        params = getattr(req, "sampling_params", None)
        if (
            params is None
            or not params.extra_args
            or SCORING_ARGS_KEY not in params.extra_args
            or params.prompt_logprobs is not None
            or getattr(req, "mm_features", None)
            or getattr(req, "lora_request", None) is not None
            or getattr(req, "prefill_token_ids", None) is None
        ):
            return False

    states = worker.req_states
    kvbd = getattr(worker, SCORING_KVBD_ATTR, None)
    p_logprobs = getattr(worker, "prompt_logprobs_worker", None)
    for req in new_reqs:
        req_id = req.req_id
        worker._remove_request(req_id)
        prompt_len = req.prompt_len
        all_tokens = req.prefill_token_ids
        prefill_len = len(all_tokens)
        num_computed = req.num_computed_tokens
        max_tokens = req.sampling_params.max_tokens

        req_idx = states.free_indices.pop()
        states.req_id_to_index[req_id] = req_idx
        states.index_to_req_id[req_idx] = req_id
        states.max_seq_len[req_idx] = prompt_len + max_tokens
        states.prompt_len.np[req_idx] = prompt_len
        states.prefill_len.np[req_idx] = prefill_len
        states.total_len.stage_write_elem(req_idx, prefill_len)
        if num_computed > 0 and kvbd is None:
            states.all_token_ids.stage_write(req_idx, num_computed, all_tokens[num_computed:])
        else:
            states.all_token_ids.stage_write(req_idx, 0, all_tokens)
        states.num_computed_prefill_tokens[req_idx] = num_computed
        states.num_computed_tokens_np[req_idx] = num_computed
        states.num_computed_tokens.stage_write_elem(req_idx, num_computed)
        states.draft_tokens[req_idx].zero_()

        worker.model_state.add_request(req_idx, req)
        worker.block_tables.append_block_ids(req_idx, req.block_ids, overwrite=True)
        worker.lora_state.add_request(req_id, req_idx, req.lora_request)
        if p_logprobs is not None:
            p_logprobs.add_request(req_id, req_idx, req.sampling_params)

    states.apply_staged_writes()
    worker.model_state.apply_staged_writes()
    return True


def _transport_tensors(
    runner: Any, readouts: Sequence[_Readout], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    count = len(readouts)
    labels = readouts[0].token_ids
    if all(readout.token_ids == labels for readout in readouts):
        # The same scoring labels are often used across batches. Pre-populate
        # contiguous device buffers up to runner capacity to avoid per-step casts.
        key = tuple(labels)
        capacity = max(count, int(getattr(runner, "max_num_reqs", count) or count))
        cached = getattr(runner, "_gr_scoring_label_row", None)
        if (
            cached is None
            or cached[0] != key
            or cached[1].device != device
            or cached[1].shape[0] < capacity
        ):
            row = [labels[0], *labels]
            ids_i64 = (
                torch.tensor(row, dtype=torch.int64, device=device)
                .unsqueeze(0)
                .repeat(capacity, 1)
                .contiguous()
            )
            ids_i32 = ids_i64.to(torch.int32).contiguous()
            term_i32 = ids_i32[:, :1].contiguous()
            ranks = torch.ones(capacity, dtype=torch.int64, device=device)
            cached = (key, ids_i64, ids_i32, term_i32, ranks)
            runner._gr_scoring_label_row = cached
        _, ids_i64, ids_i32, term_i32, ranks = cached
        return ids_i64[:count], ids_i32[:count], term_i32[:count], ranks[:count]

    width = max(len(readout.token_ids) for readout in readouts)
    rows = []
    for readout in readouts:
        labels = readout.token_ids
        terminal = labels[0]

        # vLLM reserves column zero for its terminal transport token. Pad with
        # the same ID so repeated columns always carry the same value.
        padding = [terminal] * (width - len(labels))
        rows.append([terminal, *labels, *padding])

    ids_i64 = torch.tensor(rows, dtype=torch.int64, device=device)
    ids_i32 = ids_i64.to(torch.int32)
    term_i32 = ids_i32[:, :1].contiguous()
    ranks = torch.ones(count, dtype=torch.int64, device=device)
    return ids_i64, ids_i32, term_i32, ranks


def _transport_token_ids(
    runner: Any, readouts: Sequence[_Readout], device: torch.device
) -> torch.Tensor:
    return _transport_tensors(runner, readouts, device)[0]


def _find_scoring_lm_head(runner: Any) -> tuple[Any, Any] | None:
    parallel = getattr(runner, "parallel_config", None)
    if getattr(parallel, "tensor_parallel_size", 1) != 1:
        return None
    vllm_config = getattr(runner, "vllm_config", None)
    if getattr(vllm_config, "lora_config", None) is not None:
        return None
    model = getattr(runner, "model", None)
    if model is None:
        return None
    from vllm_gr.ops.sliced_logits import is_supported_unquantized_lm_head

    for owner in (model, getattr(model, "language_model", None)):
        if owner is None:
            continue
        lm_head = getattr(owner, "lm_head", None)
        processor = getattr(owner, "logits_processor", None)
        weight = getattr(lm_head, "weight", None)
        if (
            lm_head is not None
            and processor is not None
            and isinstance(weight, torch.Tensor)
            and weight.ndim == 2
            and is_supported_unquantized_lm_head(lm_head)
            and type(processor).__name__ == "LogitsProcessor"
            and not getattr(processor, "logits_as_input", False)
            and weight.shape[0] >= int(getattr(processor, "org_vocab_size", 0))
        ):
            return lm_head, processor
    return None


def _apply_processor_post(logits: torch.Tensor, processor: Any) -> torch.Tensor:
    soft_cap = getattr(processor, "soft_cap", None)
    if soft_cap is not None:
        logits = torch.tanh(logits / soft_cap) * soft_cap
    scale = float(getattr(processor, "scale", 1.0))
    if scale != 1.0:
        logits = logits * scale
    return logits


def _compute_selected_raw_logits(
    runner: Any,
    hidden: torch.Tensor,
    active_ids: torch.Tensor,
    readouts: Sequence[_Readout],
) -> torch.Tensor | None:
    pair = _find_scoring_lm_head(runner)
    if pair is None:
        return None
    lm_head, processor = pair
    weight = lm_head.weight
    bias = getattr(lm_head, "bias", None)
    head_dtype = getattr(processor, "head_dtype", None) or weight.dtype
    x = hidden.to(head_dtype) if hidden.dtype != head_dtype else hidden

    labels = readouts[0].token_ids
    if all(r.token_ids == labels for r in readouts):
        key = tuple(labels)
        cached = getattr(lm_head, "_gr_scoring_selected_head", None)
        if cached is None or cached[0] != key or cached[1].device != weight.device:
            idx = torch.tensor([labels[0], *labels], dtype=torch.int64, device=weight.device)
            w_sub = weight.index_select(0, idx).detach().clone().contiguous()
            b_sub = (
                bias.index_select(0, idx).detach().clone().contiguous()
                if isinstance(bias, torch.Tensor)
                else None
            )
            cached = (key, w_sub, b_sub)
            object.__setattr__(lm_head, "_gr_scoring_selected_head", cached)
        _, w_sub, b_sub = cached
        if w_sub.dtype != head_dtype:
            w_sub = w_sub.to(head_dtype)
        if b_sub is not None and b_sub.dtype != head_dtype:
            b_sub = b_sub.to(head_dtype)
        out = torch.nn.functional.linear(x, w_sub, b_sub)
        return _apply_processor_post(out, processor).float()

    unique_list = sorted({tid for r in readouts for tid in (r.token_ids[0], *r.token_ids)})
    if len(unique_list) > 2048:
        return None
    col_map = {tid: idx for idx, tid in enumerate(unique_list)}
    width = active_ids.shape[1]
    inv_rows = []
    for r in readouts:
        term = r.token_ids[0]
        padded_ids = [term, *r.token_ids, *([term] * (width - 1 - len(r.token_ids)))]
        inv_rows.append([col_map[tid] for tid in padded_ids])
    unique_ids = _ring_h2d_1d(
        runner, "_gr_scoring_unique_ring", np.asarray(unique_list, dtype=np.int64), weight.device
    )
    inv_flat = _ring_h2d_1d(
        runner,
        "_gr_scoring_inv_ring",
        np.asarray(inv_rows, dtype=np.int64).reshape(-1),
        weight.device,
    )
    inverse = inv_flat.view(len(readouts), width)
    w_sub = weight.index_select(0, unique_ids)
    if w_sub.dtype != head_dtype:
        w_sub = w_sub.to(head_dtype)
    b_sub = (
        bias.index_select(0, unique_ids).to(head_dtype) if isinstance(bias, torch.Tensor) else None
    )
    out = torch.nn.functional.linear(x, w_sub, b_sub)
    out = _apply_processor_post(out, processor)
    return out.gather(1, inverse).float()


_LOGSUMEXP_SLICE_COLS = 32768


def _vocab_logsumexp(logits: torch.Tensor) -> torch.Tensor:
    vocab = logits.shape[1]
    if logits.dtype == torch.float32 or vocab <= _LOGSUMEXP_SLICE_COLS:
        return torch.logsumexp(logits.float(), dim=1, keepdim=True)
    parts = [
        torch.logsumexp(logits[:, start : start + _LOGSUMEXP_SLICE_COLS].float(), dim=1)
        for start in range(0, vocab, _LOGSUMEXP_SLICE_COLS)
    ]
    return torch.logsumexp(torch.stack(parts, dim=1), dim=1, keepdim=True)


def _readout_values(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    output_types: Sequence[ScoringOutputType],
) -> torch.Tensor:
    values = logits.gather(1, token_ids).float()
    logprob_rows = [i for i, mode in enumerate(output_types) if mode == "logprobs"]

    # Use the model's entire effective vocabulary for normalization. The
    # transport columns only select which values are returned to the caller.
    if len(logprob_rows) == len(output_types):
        values -= _vocab_logsumexp(logits)
    elif logprob_rows:
        rows = torch.tensor(logprob_rows, dtype=torch.int64, device=logits.device)
        denominators = _vocab_logsumexp(logits.index_select(0, rows))
        values[rows] -= denominators

    return values


_RING_SLOTS = 4


def _ring_h2d_1d(
    runner: Any, attr_name: str, values_np: np.ndarray, device: torch.device
) -> torch.Tensor:
    count = int(values_np.shape[0])
    if device.type != "cuda":
        return torch.from_numpy(np.array(values_np, copy=True)).to(device=device)
    capacity = max(count, int(getattr(runner, "max_num_reqs", count) or count), 16)
    ring = getattr(runner, attr_name, None)
    if ring is None or ring[0] < capacity or ring[2][0].device != device:
        alloc = max(capacity, 128)
        cpus = [
            torch.empty(alloc, dtype=torch.int64, device="cpu", pin_memory=True)
            for _ in range(_RING_SLOTS)
        ]
        gpus = [torch.empty(alloc, dtype=torch.int64, device=device) for _ in range(_RING_SLOTS)]
        ring = [alloc, cpus, gpus, 0]
        setattr(runner, attr_name, ring)
    slot = ring[3] & (_RING_SLOTS - 1)
    ring[3] += 1
    cpu_buf = ring[1][slot]
    gpu_buf = ring[2][slot]
    if count:
        cpu_buf.numpy()[:count] = values_np
        gpu_buf[:count].copy_(cpu_buf[:count], non_blocking=True)
    return gpu_buf[:count]


def _score_prefill(
    runner: Any,
    hidden_states: torch.Tensor,
    batch: InputBatch,
    readouts: Sequence[_Readout],
) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor]:
    # Match V2's native output bookkeeping: a partially computed prompt has
    # no output token. The scheduler can then advance it into its next chunk.
    num_sampled, num_rejected = get_num_sampled_and_rejected(
        batch.seq_lens.new_ones(batch.num_reqs),
        batch.seq_lens,
        batch.cu_num_logits,
        batch.idx_mapping,
        runner.req_states.prefill_len.gpu,
    )

    token_ids, token_ids_i32, terminal_tokens, ranks = _transport_tensors(
        runner, readouts, hidden_states.device
    )
    submitted_end = batch.num_computed_prefill_tokens_np + batch.num_scheduled_tokens
    completed = np.flatnonzero(submitted_end >= batch.prefill_len_np)
    pruned = bool(getattr(runner, "_gr_last_forward_pruned", False))
    runner._gr_last_forward_pruned = False

    logprobs_tensors = None
    if completed.size:
        final_positions = batch.logits_indices[: batch.num_reqs]
        first_labels = readouts[0].token_ids
        uniform_raw = all(
            r.output_type == "raw_logits" and r.token_ids == first_labels for r in readouts
        )
        values = None
        if uniform_raw:
            all_hidden = hidden_states if pruned else hidden_states[final_positions]
            values = _compute_selected_raw_logits(runner, all_hidden, token_ids, readouts)
        if values is None:
            # Only the final prompt chunk needs full-vocab LM-head projection.
            active_ids = token_ids
            active_readouts: Sequence[_Readout] = readouts
            rows = None
            if completed.size != batch.num_reqs:
                rows = _ring_h2d_1d(
                    runner, "_gr_scoring_rows_ring", completed, hidden_states.device
                )
                final_positions = final_positions.index_select(0, rows)
                active_ids = token_ids.index_select(0, rows)
                active_readouts = [readouts[i] for i in completed]

            modes = [r.output_type for r in active_readouts]
            if pruned:
                final_hidden = (
                    hidden_states.index_select(0, rows) if rows is not None else hidden_states
                )
            else:
                final_hidden = hidden_states[final_positions]
            if all(mode == "raw_logits" for mode in modes):
                values = _compute_selected_raw_logits(
                    runner, final_hidden, active_ids, active_readouts
                )
            if values is None:
                logits = runner.model.compute_logits(final_hidden)
                values = _readout_values(logits, active_ids, modes)
            if rows is not None:
                # Restore the original V2 rows for partially completed batches.
                padded = values.new_zeros(token_ids.shape)
                padded.index_copy_(0, rows, values)
                values = padded

        logprobs_tensors = LogprobsTensors(token_ids_i32, values, ranks)

    # The token completes single-step delivery only. It is never surfaced by
    # score_batch or used for an autoregressive model forward.
    output = SamplerOutput(
        sampled_token_ids=terminal_tokens,
        logprobs_tensors=logprobs_tensors,
        num_nans=None,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
    )
    return output, num_sampled, num_rejected


def make_patched_scoring_sample(original: Callable[..., Any]) -> Callable[..., Any]:
    if getattr(original, _SCORING_SAMPLE_MARKER, False):
        return original

    @wraps(original)
    def sample(
        self: Any,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
    ) -> Any:
        scoring = getattr(self, "_gr_scoring_requests", None)
        if not scoring or not any(req_id in scoring for req_id in input_batch.req_ids):
            return original(self, hidden_states, input_batch, grammar_output)

        if (
            input_batch.num_draft_tokens
            or grammar_output is not None
            or any(req_id not in scoring for req_id in input_batch.req_ids)
        ):
            raise RuntimeError("Native scoring requires a scoring-only V2 batch")

        readouts = [scoring[req_id] for req_id in input_batch.req_ids]
        return _score_prefill(self, hidden_states, input_batch, readouts)

    setattr(sample, _SCORING_SAMPLE_MARKER, True)
    return sample


def scoring_sample_installed(runner_class: type[Any]) -> bool:
    sample = getattr(runner_class, "sample", None)
    return bool(getattr(sample, _SCORING_SAMPLE_MARKER, False))

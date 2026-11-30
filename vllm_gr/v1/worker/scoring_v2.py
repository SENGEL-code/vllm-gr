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
from vllm_gr.v1.scoring.protocol import ScoringOutputType, parse_scoring_args
from vllm_gr.v1.scoring.scheduler import SCORING_DISPATCH_ATTR
from vllm_gr.v1.worker.scoring_backbone import ScoringBackboneGraphs, can_capture_scoring_backbone

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.worker.gpu.input_batch import InputBatch

_SCORING_SAMPLE_MARKER = "_vllm_gr_scoring_sample_v2"


def execute_scoring_dispatch(runner, forward, output, *args, **kwargs):
    dispatch = getattr(output, SCORING_DISPATCH_ATTR, None)
    if dispatch is None:
        return forward(runner, output, *args, **kwargs)

    execute = partial(forward, runner)
    kvbd = getattr(runner, SCORING_KVBD_ATTR, None)
    if kvbd is not None:
        execute = partial(kvbd.execute, runner, execute)

    with scoring_graph_dispatch(runner):
        if dispatch.prefix is not None:
            execute(dispatch.prefix, *args, **kwargs)
            advance_scoring_prefix(runner)

        return execute(output, *args, **kwargs)


@contextmanager
def scoring_graph_dispatch(runner: Any) -> Iterator[None]:
    settings = GRConfig.from_vllm_config(runner.vllm_config).deployment
    manager = runner.cudagraph_manager
    if (
        settings.scoring_token_buckets is not None
        and settings.scoring_graph_mode == "full"
        and manager is not None
        and can_capture_scoring_backbone(runner)
    ):
        entry = getattr(runner, "_gr_scoring_backbone", None)
        kvbd = getattr(runner, SCORING_KVBD_ATTR, None)
        # Reinitializing either cache invalidates addresses recorded by the graph.
        if entry is None or entry[0] is not manager or entry[1].kvbd is not kvbd:
            graphs = ScoringBackboneGraphs(
                runner, settings.scoring_token_buckets, settings.scoring_graph_exact_tokens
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


@torch.inference_mode()
def advance_scoring_prefix(runner: Any) -> None:
    state = runner.execute_model_state
    if state is None:
        raise RuntimeError("Scoring prefix forward did not produce V2 execution state")
    runner.execute_model_state = None

    # Both forwards use the runner's compute stream. Advance the token
    # cursors and checkpoint state without sampling or doing a host copy.
    batch = state.input_batch
    runner.postprocess_num_computed_tokens(batch)
    runner.model_state.postprocess_state(
        batch.idx_mapping, 0, runner.req_states.num_computed_tokens.gpu
    )
    runner.kv_connector.post_forward(state.finished_req_ids)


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


def _transport_token_ids(
    runner: Any, readouts: Sequence[_Readout], device: torch.device
) -> torch.Tensor:
    labels = readouts[0].token_ids
    if all(readout.token_ids == labels for readout in readouts):
        # The same scoring labels are often used across batches. Keep one
        # row on the worker to avoid copying it from the host after a replay.
        key = tuple(labels)
        cached = getattr(runner, "_gr_scoring_label_row", None)
        if cached is None or cached[0] != key or cached[1].device != device:
            cached = key, torch.tensor([labels[0], *labels], dtype=torch.int64, device=device)
            runner._gr_scoring_label_row = cached
        return cached[1].expand(len(readouts), -1)

    width = max(len(readout.token_ids) for readout in readouts)
    rows = []
    for readout in readouts:
        labels = readout.token_ids
        terminal = labels[0]

        # vLLM reserves column zero for its terminal transport token. Pad with
        # the same ID so repeated columns always carry the same value.
        padding = [terminal] * (width - len(labels))
        rows.append([terminal, *labels, *padding])

    return torch.tensor(rows, dtype=torch.int64, device=device)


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
        values -= torch.logsumexp(logits.float(), dim=1, keepdim=True)
    elif logprob_rows:
        rows = torch.tensor(logprob_rows, dtype=torch.int64, device=logits.device)
        denominators = torch.logsumexp(logits.index_select(0, rows).float(), dim=1)
        values[rows] -= denominators[:, None]

    return values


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

    token_ids = _transport_token_ids(runner, readouts, hidden_states.device)
    submitted_end = batch.num_computed_prefill_tokens_np + batch.num_scheduled_tokens
    completed = np.flatnonzero(submitted_end >= batch.prefill_len_np)

    logprobs_tensors = None
    if completed.size:
        # Only the final prompt chunk needs LM-head projection.
        final_positions = batch.logits_indices[: batch.num_reqs]
        active_ids = token_ids
        rows = None
        if completed.size != batch.num_reqs:
            rows = torch.as_tensor(completed, device=hidden_states.device)
            final_positions = final_positions.index_select(0, rows)
            active_ids = token_ids.index_select(0, rows)

        logits = runner.model.compute_logits(hidden_states[final_positions])
        modes = [readouts[i].output_type for i in completed]
        values = _readout_values(logits, active_ids, modes)
        if rows is not None:
            # Restore the original V2 rows for partially completed batches.
            padded = values.new_zeros(token_ids.shape)
            padded.index_copy_(0, rows, values)
            values = padded

        ranks = token_ids.new_ones(batch.num_reqs)
        logprobs_tensors = LogprobsTensors(token_ids.to(torch.int32), values, ranks)

    # The token completes single-step delivery only. It is never surfaced by
    # score_batch or used for an autoregressive model forward.
    terminal_tokens = token_ids[:, :1].to(torch.int32)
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

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Submit a scoring batch through native prefill and V2 result delivery."""

from collections.abc import Sequence
from contextlib import suppress
from itertools import count
from time import time
from typing import TYPE_CHECKING

from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine import EngineCoreRequest

from .protocol import (
    SCORING_ARGS_KEY,
    SCORING_GROUP_KEY,
    ScoringOutputType,
    ScoringRequest,
    ScoringResult,
    parse_scoring_args,
    validate_token_ids,
)

if TYPE_CHECKING:
    from vllm_gr.entrypoints.llm import GRLLM

_SCORE_BATCH_SEQ = count(1)


def run_score_batch(
    llm: "GRLLM",
    items: Sequence[ScoringRequest],
    readout_token_ids: Sequence[int],
    output_type: ScoringOutputType,
    *,
    reserve_cold_prefixes: bool = False,
) -> list[ScoringResult]:
    if type(reserve_cold_prefixes) is not bool:
        raise ValueError("reserve_cold_prefixes must be a boolean")
    if not items:
        raise ValueError("A scoring batch must contain at least one item")

    config = llm.llm_engine.vllm_config
    if config.device_config.device_type != "cuda" or not config.use_v2_model_runner:
        raise ValueError("Native scoring requires CUDA ModelRunner V2")
    if config.speculative_config is not None or config.kv_transfer_config is not None:
        raise ValueError("Native scoring requires speculative decoding and KV transfer disabled")
    parallel = config.parallel_config
    if parallel.pipeline_parallel_size != 1 or parallel.prefill_context_parallel_size != 1:
        raise ValueError("Native scoring currently requires pipeline and prefill context size 1")
    if parallel.data_parallel_size != 1 or config.model_config.enable_return_routed_experts:
        raise ValueError(
            "Native scoring currently requires DP=1 and routed expert outputs disabled"
        )
    if llm.llm_engine.has_unfinished_requests():
        raise RuntimeError("Drain pending engine requests before submitting a scoring batch")

    vocab_size = llm.model_config.get_vocab_size()
    max_model_len = config.model_config.max_model_len
    labels = validate_token_ids(readout_token_ids, vocab_size, "readout_token_ids")
    num_labels = len(labels)
    if len(set(labels)) != num_labels:
        raise ValueError("readout_token_ids must be unique")

    batch_seq = next(_SCORE_BATCH_SEQ)
    arrival = time()
    core_requests: list[EngineCoreRequest] = []
    id_to_index: dict[str, int] = {}
    params_by_boundary: dict[int, SamplingParams] = {}
    for index, item in enumerate(items):
        tokens = validate_token_ids(item.input_ids, vocab_size, "input_ids")
        if len(tokens) >= max_model_len:
            raise ValueError(
                f"Scoring prompt length {len(tokens)} exceeds max_model_len - 1 ({max_model_len - 1})"
            )
        boundary = item.cacheable_prefix_len
        if type(boundary) is not int or not 0 <= boundary <= len(tokens):
            raise ValueError("cacheable_prefix_len must be in [0, len(input_ids)]")

        # Share immutable SamplingParams per boundary and submit directly to
        # EngineCore, bypassing renderer, deepcopy, and Logprob dict creation.
        sampling = params_by_boundary.get(boundary)
        if sampling is None:
            extra_args: dict[str, object] = {
                SCORING_ARGS_KEY: {
                    "cacheable_prefix_len": boundary,
                    "output_type": output_type,
                }
            }
            if reserve_cold_prefixes:
                extra_args[SCORING_GROUP_KEY] = [batch_seq, len(items)]
            parse_scoring_args(extra_args, len(tokens))
            sampling = SamplingParams(
                max_tokens=1,
                temperature=0,
                detokenize=False,
                ignore_eos=True,
                output_kind=RequestOutputKind.FINAL_ONLY,
                logprobs=num_labels,
                logprob_token_ids=labels,
                extra_args=extra_args,
            )
            params_by_boundary[boundary] = sampling

        req_id = f"_gr_score_{batch_seq}_{index}"
        id_to_index[req_id] = index
        core_requests.append(
            EngineCoreRequest(
                request_id=req_id,
                prompt_token_ids=tokens,
                mm_features=None,
                sampling_params=sampling,
                pooling_params=None,
                arrival_time=arrival,
                lora_request=None,
                cache_salt=None,
                data_parallel_rank=None,
            )
        )

    engine = llm.llm_engine
    engine_core = engine.engine_core
    if getattr(engine, "should_execute_dummy_batch", False):
        engine.should_execute_dummy_batch = False
        engine_core.execute_dummy_batch()

    total = len(core_requests)
    values: list[tuple[float, ...] | None] = [None] * total
    cached_lens = [0] * total
    remaining = total
    try:
        for req in core_requests:
            engine_core.add_request(req)

        while remaining > 0:
            batch_out = engine_core.get_output()
            for out in batch_out.outputs:
                idx = id_to_index.get(out.request_id)
                if idx is None:
                    continue
                if out.prefill_stats is not None and out.prefill_stats.num_cached_tokens:
                    cached_lens[idx] = out.prefill_stats.num_cached_tokens
                if out.finished:
                    lp = out.new_logprobs
                    if lp is None or len(lp.logprobs) != 1:
                        raise RuntimeError("Native scoring did not return a single readout")
                    # Worker _transport_tensors places [terminal, *labels] in exact order.
                    row_vals = lp.logprobs[0]
                    values[idx] = tuple(row_vals[1 : 1 + num_labels].tolist())
                    remaining -= 1
    except BaseException:
        pending = [req_id for req_id, idx in id_to_index.items() if values[idx] is None]
        if pending:
            with suppress(RuntimeError, OSError):
                engine_core.abort_requests(pending)
        raise

    return [
        ScoringResult(vals, cached_lens[i])  # type: ignore[arg-type]
        for i, vals in enumerate(values)
    ]

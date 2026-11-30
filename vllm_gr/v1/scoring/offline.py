# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Submit a scoring batch through native prefill and V2 result delivery."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

from vllm.inputs import TokensPrompt
from vllm.sampling_params import RequestOutputKind, SamplingParams

from .protocol import (
    SCORING_ARGS_KEY,
    ScoringOutputType,
    ScoringRequest,
    ScoringResult,
    parse_scoring_args,
    validate_token_ids,
)

if TYPE_CHECKING:
    from vllm_gr.entrypoints.llm import GRLLM


def run_score_batch(
    llm: "GRLLM",
    items: Sequence[ScoringRequest],
    readout_token_ids: Sequence[int],
    output_type: ScoringOutputType,
) -> list[ScoringResult]:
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
    labels = validate_token_ids(readout_token_ids, vocab_size, "readout_token_ids")
    if len(set(labels)) != len(labels):
        raise ValueError("readout_token_ids must be unique")

    prompts: list[TokensPrompt] = []
    params: list[SamplingParams] = []
    for item in items:
        tokens = validate_token_ids(item.input_ids, vocab_size, "input_ids")
        extra_args = {
            SCORING_ARGS_KEY: {
                "cacheable_prefix_len": item.cacheable_prefix_len,
                "output_type": output_type,
            }
        }
        parse_scoring_args(extra_args, len(tokens))
        prompts.append(TokensPrompt(prompt_token_ids=tokens))

        # Reuse the native request and response transport. The V2 worker
        # supplies one terminal readout at the end of prefill, so max_tokens=1
        # completes the request before an autoregressive step can be scheduled.
        params.append(
            SamplingParams(
                max_tokens=1,
                temperature=0,
                detokenize=False,
                ignore_eos=True,
                output_kind=RequestOutputKind.FINAL_ONLY,
                logprobs=len(labels),
                logprob_token_ids=labels,
                extra_args=extra_args,
            )
        )

    results = []
    for output in llm.generate(prompts, params, use_tqdm=False):
        step_logprobs = output.outputs[0].logprobs
        if not step_logprobs or len(step_logprobs) != 1:
            raise RuntimeError("Native scoring did not return a single readout")

        row = step_logprobs[0]
        results.append(
            ScoringResult(
                tuple(row[token].logprob for token in labels), output.num_cached_tokens or 0
            )
        )
    return results

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Warm selected scoring shapes before EngineCore accepts external requests."""

from time import time

from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine import EngineCoreRequest

from .protocol import SCORING_ARGS_KEY


def _run_wave(engine, wave, shape, *, context=0, cache_salt=None):
    sampling = SamplingParams(
        max_tokens=1,
        temperature=0,
        detokenize=False,
        ignore_eos=True,
        output_kind=RequestOutputKind.FINAL_ONLY,
        logprobs=1,
        logprob_token_ids=[0],
        extra_args={
            SCORING_ARGS_KEY: {"cacheable_prefix_len": context, "output_type": "raw_logits"}
        },
    )
    for row, tokens in enumerate(shape):
        request = EngineCoreRequest(
            request_id=f"_gr_scoring_warmup_{wave}_{row}",
            prompt_token_ids=[0] * (context + tokens),
            mm_features=None,
            sampling_params=sampling,
            pooling_params=None,
            arrival_time=time(),
            lora_request=None,
            cache_salt=cache_salt,
            data_parallel_rank=None,
        )
        engine.add_request(*engine.preprocess_add_request(request))

    # Use the regular scheduler and keep these outputs inside EngineCore.
    batch_queue = getattr(engine, "batch_queue", None)
    while engine.scheduler.has_requests() or (
        batch_queue is not None and not batch_queue.empty()
    ):
        _, model_executed = engine.step()
        engine.post_step(model_executed)


def prewarm_scoring_shapes(engine, shapes: tuple[tuple[int, ...], ...]) -> None:
    config = engine.vllm_config
    scheduler = config.scheduler_config
    max_length = config.model_config.max_model_len
    for shape in shapes:
        if (
            len(shape) > scheduler.max_num_seqs
            or sum(shape) > scheduler.max_num_batched_tokens
            or max(shape) >= max_length
        ):
            raise ValueError(f"Scoring graph warmup shape {shape} exceeds the engine limits")

    # The first prefill initializes backend workspaces before capture.
    for wave, shape in enumerate((shapes[0], *shapes)):
        _run_wave(engine, wave, shape)

    if not engine.scheduler.reset_prefix_cache():
        raise RuntimeError("Scoring warmup finished with an active prefix cache reference")

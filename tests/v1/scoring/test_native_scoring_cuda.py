# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Qwen3.5 Native Scoring through the CUDA worker and Hybrid KV manager."""

import multiprocessing
import os
import random

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.inputs import TokensPrompt
from vllm.sampling_params import SamplingParams

from vllm_gr import GRLLM
from vllm_gr.v1.scoring import ScoringRequest
from vllm_gr.v1.scoring.scheduler import SCORING_DISPATCH_ATTR


@pytest.mark.l3
@pytest.mark.gpu_test
@pytest.mark.model_test
@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
def test_native_scoring_resumes_at_declared_hybrid_boundary(monkeypatch, async_scheduling):
    model = os.environ.get("VLLM_GR_SCORING_TEST_MODEL")
    if not model or not torch.cuda.is_available():
        pytest.skip("Set VLLM_GR_SCORING_TEST_MODEL to a local Qwen3.5-2B checkpoint on CUDA")
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    if not async_scheduling:
        monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    rng = random.Random(219)
    prefix = [rng.randrange(100, 10_000) for _ in range(635)]
    suffix = [rng.randrange(100, 10_000) for _ in range(665)]
    labels = [451, 71, 32, 200]
    prompt_a = prefix + suffix
    prompt_b = prefix + suffix[::-1]

    with GRLLM(
        model=model,
        gr={
            "beam_width": None,
            "candidate_width": None,
            "prefill_graph_enabled": False,
            "scoring_gdn_slots": 64,
        },
        enforce_eager=True,
        block_size=16,
        max_model_len=2048,
        max_num_batched_tokens=2048,
        max_num_seqs=4,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        mamba_cache_mode="align",
        gpu_memory_utilization=0.35,
        skip_tokenizer_init=True,
        language_model_only=True,
        async_scheduling=async_scheduling,
        logprobs_mode="raw_logprobs",
    ) as llm:
        assert llm.llm_engine.vllm_config.use_v2_model_runner
        dispatches = []
        if not async_scheduling:
            core = llm.llm_engine.engine_core.engine_core
            runner = core.model_executor.driver_worker.worker.model_runner
            config = runner.kv_cache_config
            assert config.gdn_num_blocks == 65
            attention_tensor, state_tensor = config.kv_cache_tensors
            state_pages = config.kv_cache_groups[1].kv_cache_spec
            assert state_pages.page_size_bytes == state_pages.state_content_size_bytes
            assert state_tensor.size == 65 * 18 * state_pages.state_content_size_bytes
            storages = {
                cache.untyped_storage().data_ptr(): cache.untyped_storage().nbytes()
                for cache in runner.kv_caches
            }
            assert sorted(storages.values()) == sorted([attention_tensor.size, state_tensor.size])
            execute = runner.execute_model

            def record_dispatch(output, *args, **kwargs):
                dispatch = getattr(output, SCORING_DISPATCH_ATTR, None)
                if dispatch is not None:
                    dispatches.append((dispatch, output.num_scheduled_tokens))
                return execute(output, *args, **kwargs)

            monkeypatch.setattr(runner, "execute_model", record_dispatch)

        raw_ref = llm.score_batch([ScoringRequest(prompt_b)], labels)[0]
        cold, sibling = llm.score_batch(
            [ScoringRequest(prompt_a, len(prefix)), ScoringRequest(prompt_b, len(prefix))],
            labels,
        )
        hit, miss = llm.score_batch(
            [ScoringRequest(prompt_b, len(prefix)), ScoringRequest(prompt_a)], labels
        )
        block_size = llm.llm_engine.vllm_config.cache_config.block_size
        assert block_size == 16
        boundary = len(prefix) // block_size * block_size
        assert cold.cached_prefix_len == miss.cached_prefix_len == 0
        assert sibling.cached_prefix_len == boundary == 624
        assert hit.cached_prefix_len == boundary

        if not async_scheduling:
            dispatch, suffix = dispatches[1]
            assert dispatch.lane == "miss" and dispatch.prefix is not None
            assert list(dispatch.prefix.num_scheduled_tokens.values()) == [boundary]
            attention_ids, state_ids = dispatch.prefix.scheduled_new_reqs[0].block_ids
            assert len(attention_ids) == boundary // block_size
            assert sum(slot != 0 for slot in state_ids) == 1
            assert list(suffix.values()) == [len(prompt_a) - boundary] * 2
            assert [dispatch.lane for dispatch, _ in dispatches[2:]] == ["hit", "miss"]
            dispatches.clear()

            # Three hit rows fit in each token-budgeted batch. Keep a Miss at
            # the head of the caller batch to exercise lane priority.
            results = llm.score_batch(
                [ScoringRequest(prompt_a)] + [ScoringRequest(prompt_b, len(prefix))] * 10,
                labels,
            )
            assert [dispatch.lane for dispatch, _ in dispatches] == [
                "hit",
                "hit",
                "hit",
                "miss",
                "hit",
            ]
            assert [result.cached_prefix_len for result in results] == [0] + [boundary] * 10

            for _ in range(3):
                llm.score_batch([ScoringRequest(prompt_b, len(prefix))], labels)
            dispatches.clear()
            llm.score_batch(
                [ScoringRequest(prompt_a), ScoringRequest(prompt_b, len(prefix))], labels
            )
            assert [dispatch.lane for dispatch, _ in dispatches] == ["miss", "hit"]

            # A prefix can exceed one forward's token budget. Its private
            # state must survive until the checkpoint can be shared.
            long_a = [prefix[0] + 1, *prompt_a[1:]]
            long_b = [prefix[0] + 1, *prompt_b[1:]]
            dispatches.clear()
            with monkeypatch.context() as scoped:
                scoped.setattr(core.scheduler, "max_num_scheduled_tokens", boundary - block_size)
                split, replayed = llm.score_batch(
                    [ScoringRequest(long_a, len(prefix)), ScoringRequest(long_b, len(prefix))],
                    labels,
                )

            assert split.cached_prefix_len == 0
            assert replayed.cached_prefix_len == boundary
            assert all(sum(tokens.values()) < boundary for _, tokens in dispatches)
            split_ref, replay_ref = llm.score_batch(
                [ScoringRequest(long_a), ScoringRequest(long_b)], labels
            )
            torch.testing.assert_close(
                torch.tensor([split.values, replayed.values]),
                torch.tensor([split_ref.values, replay_ref.values]),
                atol=0.18,
                rtol=0,
            )

            # The longer checkpoint combines inherited KVBD from a hit with
            # freshly collected payload. Reuse it after the producer finishes.
            extended_boundary = boundary + 6 * block_size
            alternate_suffix = [*long_a[:extended_boundary], *long_a[extended_boundary:][::-1]]
            extended = llm.score_batch([ScoringRequest(long_a, extended_boundary)], labels)[0]
            extended_hit = llm.score_batch(
                [ScoringRequest(alternate_suffix, extended_boundary)], labels
            )[0]
            extended_ref = llm.score_batch([ScoringRequest(alternate_suffix)], labels)[0]
            assert extended.cached_prefix_len == boundary
            assert extended_hit.cached_prefix_len == extended_boundary
            torch.testing.assert_close(
                torch.tensor(extended_hit.values),
                torch.tensor(extended_ref.values),
                atol=0.18,
                rtol=0,
            )
        torch.testing.assert_close(
            torch.tensor(hit.values), torch.tensor(raw_ref.values), atol=0.18, rtol=0
        )
        torch.testing.assert_close(
            torch.tensor(miss.values), torch.tensor(cold.values), atol=0.18, rtol=0
        )
        torch.testing.assert_close(
            torch.tensor(sibling.values), torch.tensor(raw_ref.values), atol=0.18, rtol=0
        )

        # With the larger lookup limit, an incorrectly published suffix would
        # allow hitting the second block of the identical prompt.
        replay = llm.score_batch([ScoringRequest(prompt_a, len(prompt_a))], labels)[0]
        assert replay.cached_prefix_len == boundary

        params = SamplingParams(
            temperature=0,
            max_tokens=1,
            detokenize=False,
            logprobs=len(labels),
            logprob_token_ids=labels,
        )
        reference = (
            llm.generate([TokensPrompt(prompt_token_ids=prompt_b)], params, use_tqdm=False)[0]
            .outputs[0]
            .logprobs
        )
        assert reference is not None
        normalized = llm.score_batch([ScoringRequest(prompt_b)], labels, output_type="logprobs")[0]
        torch.testing.assert_close(
            torch.tensor(normalized.values),
            torch.tensor([reference[0][token].logprob for token in labels]),
            atol=0.18,
            rtol=0,
        )


@pytest.mark.l3
@pytest.mark.gpu_test
@pytest.mark.model_test
@pytest.mark.parametrize("exact_tokens", [False, True], ids=["padded", "exact"])
def test_scoring_replays_packed_token_buckets_with_variable_rows(monkeypatch, exact_tokens):
    model = os.environ.get("VLLM_GR_SCORING_TEST_MODEL")
    if not model or not torch.cuda.is_available():
        pytest.skip("Set VLLM_GR_SCORING_TEST_MODEL to a local Qwen3.5-2B checkpoint on CUDA")
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "1")
    # Exercise capture and replay in a fresh CUDA worker process, matching
    # service startup and isolating process-wide native graph state.
    process = multiprocessing.get_context("spawn").Process(
        target=_run_packed_scoring_gpu, args=(model, exact_tokens)
    )
    process.start()
    try:
        process.join(timeout=200)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.kill()
            process.join()


def _run_packed_scoring_gpu(model, exact_tokens):
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

    buckets = [64, 128, 256, 384, 640, 896, 1024]
    if exact_tokens:
        buckets = sorted([*buckets, 16, 220])
    labels = [451, 71, 32, 200]

    with (
        GRLLM(
            model=model,
            gr={
                "beam_width": None,
                "candidate_width": None,
                "scoring_gdn_slots": 64,
                "scoring_token_buckets": buckets,
                "scoring_graph_mode": "piecewise",
                "scoring_graph_exact_tokens": exact_tokens,
            },
            max_model_len=2048,
            block_size=16,
            max_num_batched_tokens=2048,
            max_num_seqs=4,
            enable_prefix_caching=True,
            enable_chunked_prefill=True,
            mamba_cache_mode="align",
            gpu_memory_utilization=0.35,
            skip_tokenizer_init=True,
            language_model_only=True,
            async_scheduling=False,
            logprobs_mode="raw_logprobs",
        ) as llm,
        pytest.MonkeyPatch.context() as monkeypatch,
    ):
        core = llm.llm_engine.engine_core.engine_core
        runner = core.model_executor.driver_worker.worker.model_runner
        graphs = runner.cudagraph_manager
        compilation = runner.vllm_config.compilation_config
        assert compilation.cudagraph_capture_sizes == buckets
        assert compilation.cudagraph_mode == CUDAGraphMode.PIECEWISE

        rng = random.Random(219)
        boundary = core.scheduler.block_size
        assert boundary == 16
        prefix = [rng.randrange(100, 10_000) for _ in range(boundary)]
        suffix = [rng.randrange(100, 10_000) for _ in range(1200)]
        prompts = [
            prefix + suffix[:77],
            prefix + suffix[700:843],
            prefix + suffix[:220],
            prefix + suffix[:219],
            prefix + suffix,
        ]

        # Evaluate the same prompts eagerly through the same initialized
        # worker, with an empty cacheable prefix.
        with monkeypatch.context() as scoped:
            scoped.setattr(graphs, "_graphs_captured", False)
            reference = llm.score_batch(
                [ScoringRequest(prompt) for prompt in prompts], labels, output_type="logprobs"
            )

        steps = []
        prepare_inputs = runner.prepare_inputs
        replay = BreakableCUDAGraphCapture.replay
        replays = []

        def record_inputs(output, req_state, descriptor):
            batch = prepare_inputs(output, req_state, descriptor)
            if exact_tokens:
                assert batch.input_ids.shape[0] == batch.num_tokens
            steps.append(
                (descriptor.cg_mode, descriptor.num_tokens, batch.query_start_loc_np.tolist())
            )
            return batch

        def record_graph(graph):
            replays.append(id(graph))
            return replay(graph)

        monkeypatch.setattr(runner, "prepare_inputs", record_inputs)
        monkeypatch.setattr(BreakableCUDAGraphCapture, "replay", record_graph)
        cold = llm.score_batch(
            [ScoringRequest(prompt, boundary) for prompt in prompts[:2]],
            labels,
            output_type="logprobs",
        )
        warm = [
            llm.score_batch([ScoringRequest(prompt, boundary)], labels, output_type="logprobs")[0]
            for prompt in prompts[2:]
        ]
        assert [row.cached_prefix_len for row in cold + warm] == [0] + [boundary] * 4
        replay_count = 3 if exact_tokens else 4
        assert [mode for mode, _, _ in steps] == (
            [CUDAGraphMode.PIECEWISE] * replay_count + [CUDAGraphMode.NONE] * (5 - replay_count)
        )
        expected_sizes = [16, 220, 220, 219, 1200] if exact_tokens else [64, 256, 256, 256, 1200]
        assert [bucket for _, bucket, _ in steps] == expected_sizes
        assert [offsets for _, _, offsets in steps] == [
            [0, boundary],
            [0, 77, 220],
            [0, 220],
            [0, 219],
            [0, 1200],
        ]
        assert len(replays) == replay_count
        assert replays[1] == replays[2]
        torch.testing.assert_close(
            torch.tensor([row.values for row in cold + warm]),
            torch.tensor([row.values for row in reference]),
            atol=0.18,
            rtol=0,
        )

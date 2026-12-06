# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Native Scoring through the CUDA V2 worker on Hybrid and GQA models."""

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
@pytest.mark.parametrize("cache_mode", ["state", "kvbd"])
def test_native_scoring_resumes_at_declared_hybrid_boundary(
    monkeypatch, async_scheduling, cache_mode
):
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
            "scoring_gdn_cache_mode": cache_mode,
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
            working_slots = 5 if cache_mode == "kvbd" else 65
            assert state_tensor.size == working_slots * 18 * state_pages.state_content_size_bytes
            storages = {
                cache.untyped_storage().data_ptr(): cache.untyped_storage().nbytes()
                for cache in runner.kv_caches
            }
            assert sorted(storages.values()) == sorted([attention_tensor.size, state_tensor.size])
            if cache_mode == "kvbd":
                payload = config.kvbd_storage
                assert payload.conv.shape[:2] == (18, 65)
                assert sum(t.nbytes for t in payload.inputs) == (
                    config.kvbd_layout.bytes_per_token * config.num_blocks * 16
                )
            execute = runner.execute_model

            def record_dispatch(output, *args, **kwargs):
                dispatch = getattr(output, SCORING_DISPATCH_ATTR, None)
                if dispatch is not None:
                    dispatches.append(output)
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
            prefix_step, suffix_step, mixed_step = dispatches[1:]
            assert list(prefix_step.num_scheduled_tokens.values()) == [boundary]
            attention_ids, state_ids = prefix_step.scheduled_new_reqs[0].block_ids
            assert len(attention_ids) == boundary // block_size
            assert sum(slot != 0 for slot in state_ids) == 1
            assert list(suffix_step.num_scheduled_tokens.values()) == [len(prompt_a) - boundary] * 2
            assert sorted(mixed_step.num_scheduled_tokens.values()) == [
                len(prompt_b) - boundary,
                len(prompt_a),
            ]
            dispatches.clear()

            results = llm.score_batch(
                [ScoringRequest(prompt_a)] + [ScoringRequest(prompt_b, len(prefix))] * 10,
                labels,
            )
            first_step = dispatches[0]
            assert sum(first_step.num_scheduled_tokens.values()) <= 2048
            assert (
                list(first_step.num_scheduled_tokens.values()).count(len(prompt_b) - boundary) == 3
            )
            assert [result.cached_prefix_len for result in results] == [0] + [boundary] * 10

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
            assert all(step.total_num_scheduled_tokens < boundary for step in dispatches)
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

        if cache_mode == "kvbd":
            normalized = llm.score_batch(
                [ScoringRequest(prompt_b, len(prefix))], labels, output_type="logprobs"
            )[0]
            uncached = llm.score_batch([ScoringRequest(prompt_b)], labels, output_type="logprobs")[
                0
            ]
            torch.testing.assert_close(
                torch.tensor(normalized.values), torch.tensor(uncached.values), atol=0.18, rtol=0
            )
            return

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
@pytest.mark.parametrize(
    ("exact_tokens", "cache_mode"),
    [(False, "state"), (True, "state"), (False, "kvbd")],
    ids=["padded", "exact", "padded-kvbd"],
)
def test_scoring_replays_packed_token_buckets_with_variable_rows(
    monkeypatch, exact_tokens, cache_mode
):
    model = os.environ.get("VLLM_GR_SCORING_TEST_MODEL")
    if not model or not torch.cuda.is_available():
        pytest.skip("Set VLLM_GR_SCORING_TEST_MODEL to a local Qwen3.5-2B checkpoint on CUDA")
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "1")
    # Exercise capture and replay in a fresh CUDA worker process, matching
    # service startup and isolating process-wide native graph state.
    process = multiprocessing.get_context("spawn").Process(
        target=_run_packed_scoring_gpu, args=(model, exact_tokens, cache_mode)
    )
    process.start()
    try:
        process.join(timeout=200)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.kill()
            process.join()


def _run_packed_scoring_gpu(model, exact_tokens, cache_mode):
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
                "scoring_gdn_cache_mode": cache_mode,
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


@pytest.mark.l3
@pytest.mark.gpu_test
@pytest.mark.model_test
def test_full_kvbd_graph_refreshes_prefix_page_indices(monkeypatch):
    model = os.environ.get("VLLM_GR_SCORING_TEST_MODEL")
    if not model or not torch.cuda.is_available():
        pytest.skip("Set VLLM_GR_SCORING_TEST_MODEL to a local Qwen3.5-2B checkpoint on CUDA")
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    process = multiprocessing.get_context("spawn").Process(
        target=_run_full_kvbd_page_rebind, args=(model,)
    )
    process.start()
    try:
        process.join(timeout=120)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.kill()
            process.join()


def _run_full_kvbd_page_rebind(model):
    rng = random.Random(40)
    boundary = 128
    batches = []
    for _ in range(2):
        prefix = [rng.randrange(100, 10_000) for _ in range(boundary)]
        batches.append(
            [
                ScoringRequest(prefix + [rng.randrange(100, 10_000) for _ in range(size)], boundary)
                for size in (80, 112)
            ]
        )

    with GRLLM(
        model=model,
        gr={
            "beam_width": None,
            "candidate_width": None,
            "scoring_gdn_slots": 64,
            "scoring_gdn_cache_mode": "kvbd",
            "scoring_token_buckets": [128, 192, 256],
            "scoring_graph_warmup_shapes": [[192]],
        },
        max_model_len=512,
        max_num_batched_tokens=512,
        max_num_seqs=4,
        block_size=16,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        mamba_cache_mode="align",
        gpu_memory_utilization=0.25,
        skip_tokenizer_init=True,
        language_model_only=True,
        async_scheduling=False,
    ) as llm:

        def score(batch):
            return llm.score_batch(batch, [32, 33, 34, 35])

        single_token_hits = [
            ScoringRequest(batch[0].input_ids[: boundary + 1], boundary) for batch in batches
        ]
        mixed_token_hits = [
            [
                single_token_hits[0],
                ScoringRequest(batches[1][0].input_ids[: boundary + length], boundary),
            ]
            for length in (17, 23)
        ]
        wide_hit = ScoringRequest(
            batches[0][0].input_ids[:boundary]
            + batches[0][0].input_ids[boundary:]
            + batches[0][1].input_ids[boundary:],
            boundary,
        )
        with pytest.MonkeyPatch.context() as scoped:
            scoped.setattr(llm.llm_engine.vllm_config.model_config, "enforce_eager", True)
            references = [
                score([ScoringRequest(item.input_ids) for item in batch]) for batch in batches
            ]
            single_token_reference = score(
                [ScoringRequest(request.input_ids) for request in single_token_hits]
            )
            mixed_token_references = [
                score([ScoringRequest(item.input_ids) for item in batch])
                for batch in mixed_token_hits
            ]
            wide_reference = score([ScoringRequest(wide_hit.input_ids)])[0]

        runner = (
            llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner
        )
        graphs = runner._gr_scoring_backbone[1]
        first_replays = graphs.replays
        first = score(batches[0])
        assert graphs.replays - first_replays == 2

        key = 128
        live, graph = graphs.graphs[key]
        destinations = live[-1][1]
        first_page_indices = destinations.tolist()

        before = graphs.replays
        second = score(batches[1])
        assert graphs.replays - before == 2
        assert graphs.graphs[key][1] is graph
        assert destinations.tolist() != first_page_indices

        for batch, cold, reference in zip(batches, (first, second), references, strict=True):
            before = graphs.replays
            warm = score(batch)
            assert graphs.replays - before == 1
            assert [item.cached_prefix_len for item in cold] == [0, boundary]
            assert [item.cached_prefix_len for item in warm] == [boundary, boundary]
            for result in (cold, warm):
                torch.testing.assert_close(
                    torch.tensor([item.values for item in result]),
                    torch.tensor([item.values for item in reference]),
                    atol=0.1875,
                    rtol=0,
                )

        if graphs.row_capacity is not None:
            # 1 x 192 and 80 + 112 also have different FLA chunk counts.
            # Both should replay the same fixed token and row capacity graph.
            graph_keys = set(graphs.graphs)
            before = graphs.replays
            wide = score([wide_hit])[0]
            assert wide.cached_prefix_len == boundary
            assert graphs.replays - before == 1
            assert set(graphs.graphs) == graph_keys
            torch.testing.assert_close(
                torch.tensor(wide.values),
                torch.tensor(wide_reference.values),
                atol=0.1875,
                rtol=0,
            )

        # One-token hits reuse the same configured bucket as longer prefills.
        before = graphs.replays
        warm = score(single_token_hits)
        assert graphs.replays - before == 1
        assert [item.cached_prefix_len for item in warm] == [boundary, boundary]
        short_key = graphs.buckets[0]
        short_graph = graphs.graphs[short_key][1]
        reversed_warm = score(single_token_hits[::-1])
        assert graphs.replays - before == 2
        assert graphs.graphs[short_key][1] is short_graph
        torch.testing.assert_close(
            torch.tensor([row.values for row in warm + reversed_warm]),
            torch.tensor(
                [row.values for row in single_token_reference + single_token_reference[::-1]]
            ),
            atol=0.1875,
            rtol=0,
        )

        before = graphs.replays
        first_mixed = score(mixed_token_hits[0])
        mixed_graph_keys = set(graphs.graphs)
        second_mixed = score(mixed_token_hits[1])
        assert graphs.replays - before == 2
        assert set(graphs.graphs) == mixed_graph_keys
        assert set(graphs.graphs) <= set(graphs.buckets)
        assert graphs.layout_fallbacks == 0
        for result, reference in zip(
            (first_mixed, second_mixed), mixed_token_references, strict=True
        ):
            assert [item.cached_prefix_len for item in result] == [boundary, boundary]
            torch.testing.assert_close(
                torch.tensor([row.values for row in result]),
                torch.tensor([row.values for row in reference]),
                atol=0.1875,
                rtol=0,
            )


@pytest.mark.l3
@pytest.mark.gpu_test
@pytest.mark.model_test
@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
def test_gqa_scoring_full_graph_reuses_bucket_for_cold_hot_and_mixed_rows(
    monkeypatch, async_scheduling
):
    model = os.environ.get("VLLM_GR_SCORING_GQA_TEST_MODEL")
    if not model or not torch.cuda.is_available():
        pytest.skip("Set VLLM_GR_SCORING_GQA_TEST_MODEL to a local pure GQA model on CUDA")
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    process = multiprocessing.get_context("spawn").Process(
        target=_run_gqa_scoring_graph, args=(model, async_scheduling)
    )
    process.start()
    try:
        process.join(timeout=120)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.kill()
            process.join()


def _run_gqa_scoring_graph(model, async_scheduling):
    rng = random.Random(235)
    prefix = [rng.randrange(100, 10_000) for _ in range(64)]
    hot = prefix + [302]
    cold = [rng.randrange(100, 10_000) for _ in range(75)]
    shared = [rng.randrange(100, 10_000) for _ in range(80)]
    siblings = [shared + [302], shared + [303]]
    labels = [32, 33, 34]
    with GRLLM(
        model=model,
        gr={
            "beam_width": None,
            "candidate_width": None,
            "scoring_token_buckets": [128],
            "scoring_graph_warmup_shapes": [[128]],
        },
        attention_backend="FLASH_ATTN",
        max_model_len=256,
        max_num_batched_tokens=256,
        max_num_seqs=4,
        block_size=16,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        gpu_memory_utilization=0.3,
        skip_tokenizer_init=True,
        async_scheduling=async_scheduling,
    ) as llm:
        config = llm.llm_engine.vllm_config
        assert not config.model_config.is_hybrid
        runner = (
            llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner
        )
        graphs = runner._gr_scoring_backbone[1]
        assert set(graphs.graphs) == {128}
        graph = graphs.graphs[128][1]

        with pytest.MonkeyPatch.context() as scoped:
            scoped.setattr(llm.llm_engine.vllm_config.model_config, "enforce_eager", True)
            reference = llm.score_batch([ScoringRequest(hot), ScoringRequest(cold)], labels)
            sibling_reference = llm.score_batch([ScoringRequest(ids) for ids in siblings], labels)
        before = graphs.replays
        isolated = llm.score_batch([ScoringRequest(hot, len(prefix))], labels)[0]
        assert graphs.replays == before + 1
        assert isolated.cached_prefix_len == 0
        before = graphs.replays
        mixed = llm.score_batch([ScoringRequest(hot, len(prefix)), ScoringRequest(cold)], labels)
        single = llm.score_batch([ScoringRequest(hot, len(prefix))], labels)
        assert graphs.replays == before + 2
        assert set(graphs.graphs) == {128}
        assert graphs.graphs[128][1] is graph
        assert graphs.layout_fallbacks == 0
        assert [item.cached_prefix_len for item in mixed + single] == [64, 0, 64]
        for actual, expected in zip(mixed + single, reference + reference[:1], strict=True):
            torch.testing.assert_close(
                torch.tensor(actual.values), torch.tensor(expected.values), atol=0.18, rtol=0
            )
        before = graphs.replays
        shared_batch = llm.score_batch([ScoringRequest(ids, 64) for ids in siblings], labels)
        assert graphs.replays == before + 1
        assert [item.cached_prefix_len for item in shared_batch] == [0, 64]
        for actual, expected in zip(shared_batch, sibling_reference, strict=True):
            torch.testing.assert_close(
                torch.tensor(actual.values), torch.tensor(expected.values), atol=0.18, rtol=0
            )
        later = llm.score_batch([ScoringRequest(siblings[0], 80)], labels)[0]
        assert later.cached_prefix_len == 64

        long = [rng.randrange(100, 10_000) for _ in range(193)]
        before, eager = graphs.replays, graphs.eager
        llm.score_batch([ScoringRequest(long)], labels)
        assert graphs.replays == before + 2
        assert graphs.eager == eager


@pytest.mark.l3
@pytest.mark.gpu_test
@pytest.mark.model_test
def test_gqa_piecewise_cascade_with_thirty_percent_shared_docs(monkeypatch):
    from vllm_gr.v1.scoring import scheduler as scoring_scheduler
    from vllm_gr.v1.worker import scoring_attn_v2

    model = os.environ.get("VLLM_GR_SCORING_GQA_TEST_MODEL")
    if not model or not torch.cuda.is_available():
        pytest.skip("Set VLLM_GR_SCORING_GQA_TEST_MODEL to a local pure GQA model on CUDA")
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    rng = random.Random(1123)
    docs = [[rng.randrange(200, 10_000) for _ in range(608)] for _ in range(17)]
    labels = [32, 71, 128]
    requests = [
        ScoringRequest(doc + [301 + i] * (18 + i % 4), len(doc))
        for i, doc in enumerate(docs + docs[:7])
    ]
    with GRLLM(
        model=model,
        gr={
            "beam_width": None,
            "candidate_width": None,
            "scoring_token_buckets": [128, 512, 1024, 2048],
            "scoring_graph_mode": "piecewise",
        },
        attention_backend="FLASH_ATTN",
        max_model_len=1024,
        max_num_batched_tokens=2048,
        max_num_seqs=32,
        block_size=16,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        gpu_memory_utilization=0.35,
        skip_tokenizer_init=True,
        async_scheduling=True,
    ) as llm:
        llm.score_batch(requests[:17], labels)
        core = llm.llm_engine.engine_core.engine_core
        runner = core.model_executor.driver_worker.worker.model_runner
        prepare = runner.prepare_inputs
        observed = []

        def on_prepare(output, req_state, descriptor):
            batch = prepare(output, req_state, descriptor)
            plan = scoring_attn_v2._STATE.ephemeral_plan
            if plan is not None:
                observed.append((plan.mode, descriptor.cg_mode, batch.num_reqs))
            return batch

        monkeypatch.setattr(runner, "prepare_inputs", on_prepare)
        with monkeypatch.context() as scoped:
            scoped.setattr(scoring_scheduler, "_CASCADE_MIN_SAVED_TOKENS", float("inf"))
            reference = llm.score_batch(requests, labels)
        assert not observed
        actual = llm.score_batch(requests, labels)
        assert observed == [("cascade", CUDAGraphMode.PIECEWISE, 24)]
        assert all(row.cached_prefix_len == 608 for row in actual)
        torch.testing.assert_close(
            torch.tensor([row.values for row in actual]),
            torch.tensor([row.values for row in reference]),
            atol=0.1875,
            rtol=0,
        )

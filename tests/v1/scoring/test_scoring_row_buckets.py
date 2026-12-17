# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Full Scoring graph dispatch and replay with independent GDN row capacities."""

import multiprocessing
import os
import random
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_gr import GRLLM
from vllm_gr.v1.scoring import ScoringRequest
from vllm_gr.v1.worker.scoring_backbone import ScoringBackboneGraphs

_ROW_BUCKETS = (8, 16, 32, 64)
_BATCH_SIZES = (8, 9, 16, 17, 32, 33, 64, 65, 128, 7, 8)
_PADDED_ROWS = (8, 16, 16, 32, 32, 64, 64, 128, 128, 8, 8)


def _runner(model_type: str, independent: bool) -> SimpleNamespace:
    config = SimpleNamespace(
        max_model_len=4096, hf_text_config=SimpleNamespace(model_type=model_type)
    )
    native = SimpleNamespace(num_active_loras=0)
    return SimpleNamespace(
        max_num_reqs=128,
        max_num_tokens=4096,
        vllm_config=SimpleNamespace(model_config=config),
        kv_cache_config=SimpleNamespace(gdn_working_blocks=257 if independent else None),
        device="cuda",
        model=SimpleNamespace(forward=None),
        model_state=SimpleNamespace(prepare_attn=None),
        cudagraph_manager=SimpleNamespace(dispatch=lambda *_: native),
    )


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_row_buckets_follow_each_packed_step(monkeypatch: pytest.MonkeyPatch) -> None:
    device = SimpleNamespace(graph_pool_handle=lambda: None)
    monkeypatch.setattr(torch, "get_device_module", lambda _: device)
    runner = _runner("qwen3_5_text", True)
    graphs = ScoringBackboneGraphs(runner, (96, 640, 1536), False, row_buckets=_ROW_BUCKETS)
    with graphs.dispatch(runner):
        dispatch = runner.cudagraph_manager.dispatch
        # Different request counts can round up to the same packed token bucket.
        for size, tokens, rows in ((8, 640, 8), (9, 630, 16), (16, 640, 16), (65, 640, 128)):
            step = dispatch(size, tokens, None)
            assert (step.num_tokens, step.num_reqs) == (640, rows)
        # One cold document in an otherwise cached B16 batch leaves one suffix.
        first = dispatch(16, 1424, None)
        last = dispatch(1, 80, None)
        assert (first.num_tokens, first.num_reqs) == (1536, 16)
        assert (last.num_tokens, last.num_reqs) == (96, 8)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "buckets,model_type,independent,expected",
    [
        (None, "qwen3_5_text", True, (128,) * len(_BATCH_SIZES)),
        ((8,), "qwen3_5_text", True, tuple(8 if n <= 8 else 128 for n in _BATCH_SIZES)),
        (_ROW_BUCKETS, "qwen3_5_text", True, _PADDED_ROWS),
        ((*_ROW_BUCKETS, 256), "qwen3_5_text", True, _PADDED_ROWS),
        (_ROW_BUCKETS, "other", True, (128,) * len(_BATCH_SIZES)),
        (_ROW_BUCKETS, "qwen3_5_text", False, (128,) * len(_BATCH_SIZES)),
    ],
)
def test_full_scoring_row_capacity(
    monkeypatch: pytest.MonkeyPatch,
    buckets: tuple[int, ...] | None,
    model_type: str,
    independent: bool,
    expected: tuple[int, ...],
) -> None:
    device = SimpleNamespace(graph_pool_handle=lambda: None)
    monkeypatch.setattr(torch, "get_device_module", lambda _: device)
    runner = _runner(model_type, independent)
    native = runner.cudagraph_manager.dispatch(1, 639, None)
    graphs = ScoringBackboneGraphs(runner, (4, 640), True, row_buckets=buckets)
    with graphs.dispatch(runner):
        dispatch = runner.cudagraph_manager.dispatch
        assert tuple(dispatch(n, 640, None).num_reqs for n in _BATCH_SIZES) == expected
        assert dispatch(1, 640, None).num_reqs == expected[0]
        assert dispatch(1, 4, None).num_reqs == 4
        assert dispatch(1, 639, None) is native
    assert runner.max_num_reqs == 128


@pytest.mark.l3  # type: ignore[misc]
@pytest.mark.gpu_test  # type: ignore[misc]
@pytest.mark.model_test  # type: ignore[misc]
def test_full_gdn_graph_switches_row_buckets(monkeypatch: pytest.MonkeyPatch) -> None:
    model = os.environ.get("VLLM_GR_SCORING_TEST_MODEL")
    if not model or not torch.cuda.is_available():
        pytest.skip("Set VLLM_GR_SCORING_TEST_MODEL to a local Qwen3.5 checkpoint on CUDA")
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    process = multiprocessing.get_context("spawn").Process(
        target=_run_full_gdn_row_buckets, args=(model,)
    )
    process.start()
    try:
        process.join(timeout=240)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.kill()
            process.join()


def _run_full_gdn_row_buckets(model: str) -> None:
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    with GRLLM(
        model=model,
        gr={
            "beam_width": None,
            "candidate_width": None,
            "prefill_graph_enabled": False,
            "scoring_gdn_slots": 256,
            "scoring_token_buckets": [640],
            "scoring_row_buckets": list(_ROW_BUCKETS),
            "scoring_graph_warmup_shapes": [[640 // n] * n for n in (*_ROW_BUCKETS, 128)],
        },
        attention_backend="FLASH_ATTN",
        dtype="bfloat16",
        max_model_len=512,
        max_num_batched_tokens=1024,
        max_num_seqs=128,
        block_size=16,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        mamba_cache_mode="align",
        gpu_memory_utilization=0.35,
        skip_tokenizer_init=True,
        language_model_only=True,
        async_scheduling=False,
    ) as llm:
        core = llm.llm_engine.engine_core.engine_core
        runner = core.model_executor.driver_worker.worker.model_runner
        graphs = runner._gr_scoring_backbone[1]
        assert graphs.row_buckets == _ROW_BUCKETS
        captured = {n: graphs.graphs[(640, n)][1] for n in _ROW_BUCKETS}
        captured[128] = graphs.graphs[640][1]  # Original capacity keeps the token-only key.
        rng = random.Random(1151)
        labels = [32, 71, 128, 271]
        # Keep 640 tokens even when the request count does not divide the bucket evenly.
        for size, rows in zip(_BATCH_SIZES, _PADDED_ROWS, strict=True):
            length, extra = divmod(640, size)
            lengths = [length + 1] * extra + [length] * (size - extra)
            batch = [
                ScoringRequest([rng.randrange(100, 10_000) for _ in range(n)]) for n in lengths
            ]
            with patch.object(runner.vllm_config.model_config, "enforce_eager", True):
                reference = llm.score_batch(batch, labels)
            graph = captured[rows]
            with patch.object(graph, "replay", wraps=graph.replay) as replay:
                actual = llm.score_batch(batch, labels)
            replay.assert_called_once()
            metadata = replay.call_args.args[0]
            assert {
                (m.num_prefill_tokens, m.num_prefills)
                for m in metadata.values()
                if isinstance(m, GDNAttentionMetadata)
            } == {(640, rows)}
            assert len(actual) == len(batch)
            torch.testing.assert_close(
                torch.tensor([row.values for row in actual]),
                torch.tensor([row.values for row in reference]),
                atol=0.1875,
                rtol=0,
            )
        assert len(graphs.graphs) == len(captured)
        assert graphs.layout_fallbacks == 0

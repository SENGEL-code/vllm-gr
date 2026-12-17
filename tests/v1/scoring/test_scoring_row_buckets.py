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


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "buckets,model_type,independent,expected",
    [
        (None, "qwen3_5_text", True, [32] * 5),
        ((8,), "qwen3_5_text", True, [8, 8, 32, 32, 8]),
        ((8, 16, 64), "qwen3_5_text", True, [8, 8, 16, 32, 8]),
        ((8,), "other", True, [32] * 5),
        ((8,), "qwen3_5_text", False, [32] * 5),
    ],
)
def test_full_scoring_row_capacity(
    monkeypatch: pytest.MonkeyPatch,
    buckets: tuple[int, ...] | None,
    model_type: str,
    independent: bool,
    expected: list[int],
) -> None:
    device = SimpleNamespace(graph_pool_handle=lambda: None)
    monkeypatch.setattr(torch, "get_device_module", lambda _: device)
    config = SimpleNamespace(
        max_model_len=1024, hf_text_config=SimpleNamespace(model_type=model_type)
    )
    native = SimpleNamespace(num_active_loras=0)
    runner = SimpleNamespace(
        max_num_reqs=32,
        max_num_tokens=1024,
        vllm_config=SimpleNamespace(model_config=config),
        kv_cache_config=SimpleNamespace(gdn_working_blocks=65 if independent else None),
        device="cuda",
        model=SimpleNamespace(forward=None),
        model_state=SimpleNamespace(prepare_attn=None),
        cudagraph_manager=SimpleNamespace(dispatch=lambda *_: native),
    )
    graphs = ScoringBackboneGraphs(runner, (4, 640), True, row_buckets=buckets)
    with graphs.dispatch(runner):
        dispatch = runner.cudagraph_manager.dispatch
        assert [dispatch(n, 640, None).num_reqs for n in (1, 8, 9, 17, 7)] == expected
        assert dispatch(1, 4, None).num_reqs == 4
        assert dispatch(1, 639, None) is native
    assert runner.max_num_reqs == 32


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
            "scoring_gdn_slots": 64,
            "scoring_token_buckets": [640],
            "scoring_row_buckets": [8],
            "scoring_graph_warmup_shapes": [[80] * 8, [40] * 16],
        },
        attention_backend="FLASH_ATTN",
        dtype="bfloat16",
        max_model_len=512,
        max_num_batched_tokens=1024,
        max_num_seqs=16,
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
        small = graphs.graphs[(640, 8)][1]
        large = graphs.graphs[640][1]
        rng = random.Random(1151)
        labels = [32, 71, 128, 271]
        # Keep the token total fixed while crossing the row boundary in both directions.
        for lengths in ([80] * 8, [71] * 8 + [72], [40] * 16, [90] * 6 + [100], [80] * 8):
            batch = [
                ScoringRequest([rng.randrange(100, 10_000) for _ in range(n)]) for n in lengths
            ]
            with patch.object(runner.vllm_config.model_config, "enforce_eager", True):
                reference = llm.score_batch(batch, labels)
            graph = small if len(batch) <= 8 else large
            with patch.object(graph, "replay", wraps=graph.replay) as replay:
                actual = llm.score_batch(batch, labels)
            replay.assert_called_once()
            metadata = replay.call_args.args[0]
            assert {
                m.num_prefills for m in metadata.values() if isinstance(m, GDNAttentionMetadata)
            } == {8 if len(batch) <= 8 else 16}
            assert len(actual) == len(batch)
            torch.testing.assert_close(
                torch.tensor([row.values for row in actual]),
                torch.tensor([row.values for row in reference]),
                atol=0.1875,
                rtol=0,
            )
        assert graphs.layout_fallbacks == 0

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Native Scoring prefix-cap and selected-token result contracts."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.config import CompilationConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, MambaSpec

from vllm_gr.config import GRConfig
from vllm_gr.config.models import DeploymentOptions
from vllm_gr.v1.scoring.cache_policy import (
    _cap_lookup,
    _cap_write,
    _keep_scoring_checkpoint,
    _split_at_boundary,
)
from vllm_gr.v1.scoring.gdn_slots import partition_gdn_slots
from vllm_gr.v1.scoring.graph_policy import configure_scoring_graphs
from vllm_gr.v1.scoring.protocol import SCORING_ARGS_KEY, parse_scoring_args
from vllm_gr.v1.scoring.scheduler import _make_wave, _Row, select_lane
from vllm_gr.v1.worker import scoring_v2

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def request(boundary, output_type="raw_logits"):
    return SimpleNamespace(
        num_prompt_tokens=112,
        sampling_params=SimpleNamespace(
            extra_args={
                SCORING_ARGS_KEY: {
                    "cacheable_prefix_len": boundary,
                    "output_type": output_type,
                }
            }
        ),
        block_hashes=[],
    )


@pytest.mark.parametrize("boundary", [-1, 113, True, 1.5])
def test_invalid_boundary(boundary):
    with pytest.raises(ValueError, match="cacheable_prefix_len"):
        parse_scoring_args(request(boundary).sampling_params.extra_args, 112)


def test_prefix_read_and_publish_use_native_boundaries():
    lookup_limits = []
    writes = []

    def find_hit(_hashes, limit):
        lookup_limits.append(limit)
        return ["blocks"], limit, 0

    coordinator = SimpleNamespace(scheduler_block_size=16, find_longest_cache_hit=find_hit)
    manager = SimpleNamespace(
        coordinator=coordinator,
        empty_kv_cache_blocks=(),
        enable_kv_cache_events=False,
        prefix_cache_lookup_enabled=lambda _request: True,
        create_kv_cache_blocks=lambda blocks: blocks,
    )
    lookup = _cap_lookup(lambda _manager, _request: ("native", 112, 0))
    publish = _cap_write(lambda _coordinator, _request, count: writes.append(count))
    assert lookup(manager, request(0)) == ((), 0, 0)
    assert lookup(manager, request(103)) == (["blocks"], 96, 0)
    assert lookup(manager, request(112)) == (["blocks"], 96, 0)
    assert lookup(manager, SimpleNamespace(sampling_params=None, num_prompt_tokens=112)) == (
        "native",
        112,
        0,
    )
    publish(coordinator, request(103), 111)
    publish(coordinator, request(103), 64)
    publish(coordinator, request(0), 112)
    assert lookup_limits == [96, 96]
    assert writes == [96, 64, 0]


def test_label_row_reuse_keeps_token_order_across_batches():
    runner = SimpleNamespace()
    device = torch.device("cpu")
    first = scoring_v2._Readout([3, 0], "raw_logits")
    second = scoring_v2._Readout([2, 1, 4], "logprobs")

    batch = scoring_v2._transport_token_ids(runner, [first, first], device)
    single = scoring_v2._transport_token_ids(runner, [first], device)
    assert single.data_ptr() == batch.data_ptr()
    assert batch.tolist() == [[3, 3, 0], [3, 3, 0]]

    mixed = scoring_v2._transport_token_ids(runner, [first, second], device)
    updated = scoring_v2._transport_token_ids(runner, [second], device)
    assert mixed.tolist() == [[3, 3, 0, 3], [2, 2, 1, 4]]
    assert updated.tolist() == [[2, 2, 1, 4]]


def test_score_readout_preserves_token_order_and_full_vocab_normalization(monkeypatch):
    hidden_states = torch.tensor(
        [[1.0, 2.0, 5.0, 4.0], [0.0, 0.0, 0.0, 0.0], [-1.0, 2.0, 1.0, 3.0]]
    )
    projected = []

    def compute_logits(rows):
        projected.append(rows)
        return rows

    def output_counts(counts, seq_lens, _offsets, _mapping, prefill_lens):
        return counts.masked_fill(seq_lens < prefill_lens, 0), torch.zeros_like(counts)

    monkeypatch.setattr(scoring_v2, "get_num_sampled_and_rejected", output_counts)
    runner = SimpleNamespace(
        model=SimpleNamespace(compute_logits=compute_logits),
        req_states=SimpleNamespace(prefill_len=SimpleNamespace(gpu=torch.tensor([2, 2, 2]))),
    )
    new_requests = []
    for request_id, token_ids, mode in (
        ("a", [3, 0], "raw_logits"),
        ("b", [2, 1], "logprobs"),
        ("c", [0, 2], "logprobs"),
    ):
        params = request(0, mode).sampling_params
        params.logprob_token_ids = token_ids
        new_requests.append(
            SimpleNamespace(req_id=request_id, prompt_len=2, sampling_params=params)
        )
    scoring_v2.update_scoring_requests(
        runner,
        SimpleNamespace(
            finished_req_ids=set(), preempted_req_ids=None, scheduled_new_reqs=new_requests
        ),
    )

    batch = SimpleNamespace(
        req_ids=["a", "b", "c"],
        num_reqs=3,
        num_draft_tokens=0,
        seq_lens=torch.tensor([2, 1, 2]),
        cu_num_logits=torch.arange(4),
        idx_mapping=torch.arange(3),
        logits_indices=torch.arange(3),
        num_computed_prefill_tokens_np=np.array([1, 0, 1]),
        num_scheduled_tokens=np.ones(3, dtype=int),
        prefill_len_np=np.array([2, 2, 2]),
    )
    sample = scoring_v2.make_patched_scoring_sample(lambda *_: "native")
    result, counts, _ = sample(runner, hidden_states, batch, None)
    assert result.sampled_token_ids.tolist() == [[3], [2], [0]]
    assert counts.tolist() == [1, 0, 1]
    torch.testing.assert_close(projected[0], hidden_states[[0, 2]])
    expected = torch.stack((hidden_states[0, [3, 0]], hidden_states[2].log_softmax(0)[[0, 2]]))
    torch.testing.assert_close(result.logprobs_tensors.logprobs[[0, 2], 1:], expected)

    scoring_v2.update_scoring_requests(
        runner,
        SimpleNamespace(
            finished_req_ids={"a", "b"}, preempted_req_ids={"c"}, scheduled_new_reqs=[]
        ),
    )
    assert sample(runner, hidden_states, batch, None) == "native"


def test_align_chunk_materializes_state_at_the_cache_boundary():
    scheduler = SimpleNamespace(
        kv_cache_manager=SimpleNamespace(coordinator=SimpleNamespace(scheduler_block_size=16)),
        cache_config=SimpleNamespace(block_size=16, mamba_cache_mode="align"),
        has_mamba_layers=True,
    )
    split = _split_at_boundary(lambda _scheduler, _request, count, *_: count)
    prompt = request(100)
    prompt.num_computed_tokens = 0
    assert split(scheduler, prompt, 112) == 96
    assert split(scheduler, prompt, 70, num_new_local_computed_tokens=64) == 32
    assert split(scheduler, prompt, 16, num_new_local_computed_tokens=96) == 16

    retain = _keep_scoring_checkpoint(lambda _coordinator, _request: (111,))
    coordinator = scheduler.kv_cache_manager.coordinator
    assert retain(coordinator, prompt) == (111, 96)
    assert retain(coordinator, request(0)) == (111,)


def test_scoring_dispatch_ratio_is_work_conserving():
    assert [select_lane(True, True, streak) for streak in range(4)] == [
        "hit",
        "hit",
        "hit",
        "miss",
    ]
    assert select_lane(True, False, 3) == "hit"
    assert select_lane(False, True, 0) == "miss"


def test_scoring_graph_buckets_configure_native_piecewise_capture():
    compilation = CompilationConfig()
    native_args = SimpleNamespace(compilation_config=compilation, enforce_eager=False)
    gr = GRConfig(
        deployment=DeploymentOptions(
            scoring_token_buckets=(64, 256, 1024), scoring_graph_mode="piecewise"
        )
    )
    configure_scoring_graphs(native_args, gr)
    assert native_args.compilation_config.cudagraph_mode == CUDAGraphMode.PIECEWISE
    assert native_args.compilation_config.cudagraph_capture_sizes == [64, 256, 1024]
    assert compilation.cudagraph_capture_sizes is None

    native_args.enforce_eager = True
    native_args.compilation_config = compilation
    configure_scoring_graphs(native_args, gr)
    assert native_args.compilation_config is compilation


def test_scoring_graph_buckets_disable_native_capture_for_full_backbone():
    native_args = SimpleNamespace(compilation_config=CompilationConfig(), enforce_eager=False)
    gr = GRConfig(deployment=DeploymentOptions(scoring_token_buckets=(64, 256, 1024)))
    configure_scoring_graphs(native_args, gr)
    assert native_args.compilation_config.cudagraph_mode == CUDAGraphMode.NONE
    assert native_args.compilation_config.cudagraph_capture_sizes is None


def test_scoring_wave_keeps_each_pass_within_graph_budget_when_possible():
    cache = SimpleNamespace(coordinator=SimpleNamespace(), enable_caching=False)
    scheduler = SimpleNamespace(
        kv_cache_manager=cache, max_num_scheduled_tokens=2048, max_num_running_reqs=8
    )
    rows = [_Row(SimpleNamespace(num_prompt_tokens=600), 0, 0) for _ in range(3)]
    _, _, suffixes = _make_wave(scheduler, rows, graph_cap=1024)
    assert suffixes == rows[:1]

    oversized = _Row(SimpleNamespace(num_prompt_tokens=1200), 0, 0)
    _, _, suffixes = _make_wave(scheduler, [oversized, *rows], graph_cap=1024)
    assert suffixes == [oversized, rows[0]]

    miss = [_Row(SimpleNamespace(num_prompt_tokens=760), 600, 0) for _ in range(3)]
    leaders, _, _ = _make_wave(scheduler, miss, graph_cap=1024)
    assert leaders == miss[:1]


def test_gdn_slot_capacity_and_reclamation_are_independent():
    attention = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    recurrent = MambaSpec(
        block_size=16,
        shapes=((4, 8), (1, 8, 8)),
        dtypes=(torch.bfloat16, torch.float32),
        mamba_cache_mode="align",
    )
    config = KVCacheConfig(
        num_blocks=24,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["attention"], attention),
            KVCacheGroupSpec(["gdn"], recurrent),
        ],
    )
    manager = KVCacheManager(config, max_model_len=64, scheduler_block_size=16, hash_block_size=16)
    state = partition_gdn_slots(manager, 8)
    pages = manager.block_pool
    held_state = state.get_new_blocks(8)
    assert state.get_num_free_blocks() == 0
    assert pages.get_num_free_blocks() == 23
    assert {block.block_id for block in held_state} == set(range(1, 9))

    # Capacity failure is detected before either manager consumes a page.
    request = SimpleNamespace(request_id="blocked")
    required = manager.coordinator.get_num_blocks_to_allocate(
        request.request_id, 16, ((), ()), 0, 0, 0, 16
    )
    assert required > pages.get_num_free_blocks()
    assert pages.get_num_free_blocks() == 23

    held_page = pages.get_new_blocks(1)
    assert held_page[0].block_id == 1
    pages.free_blocks(held_page + held_state)
    assert pages.get_num_free_blocks() == 23
    assert state.get_num_free_blocks() == 8
    assert manager.reset_prefix_cache()

    scheduler = SimpleNamespace(
        kv_cache_manager=manager, max_num_scheduled_tokens=512, max_num_running_reqs=4, running=[]
    )
    requests = [
        SimpleNamespace(num_prompt_tokens=64, block_hashes=[bytes([index])]) for index in range(3)
    ]
    leaders, followers, suffixes = _make_wave(scheduler, [_Row(item, 16, 0) for item in requests])
    assert [row.request for row in leaders] == requests[:2]
    assert not followers and not suffixes


def test_raw_logits_slices_unquantized_lm_head_without_full_projection():
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    torch.manual_seed(7)
    weight = torch.randn(256, 16, dtype=torch.float32)
    bias = torch.randn(256, dtype=torch.float32)
    lm_head = SimpleNamespace(weight=weight, bias=bias, quant_method=None)
    processor = object.__new__(LogitsProcessor)
    object.__setattr__(processor, "org_vocab_size", 256)
    object.__setattr__(processor, "logits_as_input", False)
    object.__setattr__(processor, "scale", 1.0)
    object.__setattr__(processor, "soft_cap", None)
    object.__setattr__(processor, "head_dtype", None)
    full_calls = []

    def fail_full_compute(_rows):
        full_calls.append(1)
        raise AssertionError("full compute_logits should be bypassed for raw_logits")

    runner = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        vllm_config=SimpleNamespace(lora_config=None),
        model=SimpleNamespace(
            lm_head=lm_head, logits_processor=processor, compute_logits=fail_full_compute
        ),
    )
    hidden = torch.randn(3, 16, dtype=torch.float32)
    labels = [19, 3, 240, 88]
    readouts = [scoring_v2._Readout(labels, "raw_logits") for _ in range(3)]
    token_ids = scoring_v2._transport_token_ids(runner, readouts, hidden.device)
    selected = scoring_v2._compute_selected_raw_logits(runner, hidden, token_ids, readouts)
    assert selected is not None
    assert not full_calls
    expected_full = hidden @ weight.T + bias
    torch.testing.assert_close(selected[:, 1:], expected_full[:, labels])


def test_scoring_prefix_chain_memo_reuses_shared_prefix_across_distinct_suffixes():
    from vllm.utils.hashing import sha256
    from vllm.v1.core import kv_cache_utils as upstream_kv

    from vllm_gr.v1.core.kv_cache_utils import apply_kv_hash_memo_patch

    apply_kv_hash_memo_patch()
    upstream_kv.init_none_hash(sha256)
    hasher = upstream_kv.get_request_block_hasher(16, sha256)
    memo = upstream_kv.get_request_block_hasher._gr_chain_memo_entries
    memo.clear()

    prefix = list(range(10, 74))  # 64 tokens = 4 blocks
    req_a = SimpleNamespace(
        all_token_ids=prefix + list(range(100, 132)),
        num_tokens=96,
        num_prompt_tokens=96,
        block_hashes=[],
        mm_features=None,
        lora_request=None,
        cache_salt=None,
        prompt_embeds=None,
        sampling_params=request(64).sampling_params,
    )
    req_b = SimpleNamespace(
        all_token_ids=prefix + list(range(200, 232)),
        num_tokens=96,
        num_prompt_tokens=96,
        block_hashes=[],
        mm_features=None,
        lora_request=None,
        cache_salt=None,
        prompt_embeds=None,
        sampling_params=request(64).sampling_params,
    )
    ref_req_b = SimpleNamespace(
        all_token_ids=list(req_b.all_token_ids),
        num_tokens=96,
        num_prompt_tokens=96,
        block_hashes=[],
        mm_features=None,
        lora_request=None,
        cache_salt=None,
        prompt_embeds=None,
        sampling_params=None,
    )
    hashes_a = hasher(req_a)
    assert len(memo) == 1
    hashes_b = hasher(req_b)
    assert len(memo) == 1  # Suffix variation did not add a second chain entry!
    assert hashes_a[:4] == hashes_b[:4]
    assert hashes_a[4:] != hashes_b[4:]
    assert hashes_b == hasher(ref_req_b)


def test_kvbd_cold_wave_broadcasts_leader_state_without_replay():
    from vllm_gr.v1.scoring.gdn_kvbd import SCORING_KVBD_ATTR, KVBDLayout, KVBDRow
    from vllm_gr.v1.worker.gdn_kvbd_storage import KVBDStorage

    layout = KVBDLayout(
        num_layers=2,
        key_shape=(2, 4),
        value_shape=(2, 4),
        conv_shape=(3, 8),
        data_dtype=torch.float32,
        conv_dtype_bytes=4,
    )
    config = SimpleNamespace(
        kvbd_layout=layout,
        num_blocks=8,
        gdn_num_blocks=5,
        kv_cache_groups=(
            SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=16)),
            SimpleNamespace(
                layer_names=["l0", "l1"],
                kv_cache_spec=SimpleNamespace(dtypes=(torch.float32, torch.float32)),
            ),
        ),
    )
    storage = KVBDStorage(config, torch.device("cpu"))
    storage.layers = tuple(
        SimpleNamespace(
            kv_cache=(torch.zeros(4, 3, 8), torch.zeros(4, 2, 4, 4)),
        )
        for _ in range(2)
    )
    replay_calls = []
    storage.replay = lambda *_args: replay_calls.append(1)
    runner = SimpleNamespace(
        req_states=SimpleNamespace(req_id_to_index={"leader": 0, "f1": 1, "f2": 2})
    )

    # Simulate leader finishing Pass 1 in working slot 1 (req_index 0 + 1).
    for idx, layer in enumerate(storage.layers):
        layer.kv_cache[0][1].fill_(float(idx + 10))
        layer.kv_cache[1][1].fill_(float(idx + 20))
    prefix_out = SimpleNamespace()
    setattr(
        prefix_out,
        SCORING_KVBD_ATTR,
        {"leader": KVBDRow("leader", start=0, write_tokens=16, attention_pages=(1,), save_slot=2)},
    )
    storage.written_layers = 2
    storage.publish(runner, prefix_out)
    storage._record_live_leaders(runner, prefix_out)

    suffix_out = SimpleNamespace()
    setattr(
        suffix_out,
        SCORING_KVBD_ATTR,
        {
            "f1": KVBDRow("f1", start=16, write_tokens=0, attention_pages=(1, 2), restore_slot=2),
            "f2": KVBDRow("f2", start=16, write_tokens=0, attention_pages=(1, 3), restore_slot=2),
        },
    )
    storage.restore(runner, suffix_out)
    assert not replay_calls
    for idx, layer in enumerate(storage.layers):
        for slot in (2, 3):
            torch.testing.assert_close(
                layer.kv_cache[0][slot], torch.full((3, 8), float(idx + 10))
            )
            torch.testing.assert_close(
                layer.kv_cache[1][slot], torch.full((2, 4, 4), float(idx + 20))
            )


def test_interleaved_wave_packs_followers_past_overflowing_second_leader():
    cache = SimpleNamespace(
        coordinator=SimpleNamespace(),
        enable_caching=True,
        block_pool=SimpleNamespace(hash_block_size=16),
    )
    scheduler = SimpleNamespace(
        kv_cache_manager=cache,
        max_num_scheduled_tokens=2048,
        max_num_running_reqs=8,
        running=[],
    )

    def make_req(prefix_tag: int):
        return SimpleNamespace(
            num_prompt_tokens=704,
            block_hashes=[bytes([prefix_tag])] * 44,
        )

    # Prefix A = 640 tokens, Prefix B = 640 tokens, graph_cap = 1024.
    # A0 (640 prefix, 64 suffix) fits; B0 (640 prefix) overflows prefix_cap=1024,
    # while A1 and A2 (0 additional prefix, 64 suffix each) still fit in Wave 1!
    a0, b0, a1, a2 = make_req(1), make_req(2), make_req(1), make_req(1)
    rows = [_Row(r, 640, 0) for r in (a0, b0, a1, a2)]
    leaders, followers, suffixes = _make_wave(scheduler, rows, graph_cap=1024)
    assert [r.request for r in leaders] == [a0]
    assert [r.request for r in followers] == [a1, a2]
    assert not suffixes


def test_queue_rows_early_exits_once_hit_wave_is_full_within_burst_budget():
    from vllm_gr.v1.scoring.scheduler import _queue_rows

    lookups = 0

    def get_computed_blocks(req):
        nonlocal lookups
        lookups += 1
        is_hit = getattr(req, "is_hit", False)
        return ("blocks", 64 if is_hit else 0, 0)

    scheduler = SimpleNamespace(
        max_num_running_reqs=4,
        kv_cache_manager=SimpleNamespace(
            enable_caching=True,
            coordinator=SimpleNamespace(scheduler_block_size=16),
            get_computed_blocks=get_computed_blocks,
        ),
    )
    queue = []
    for i in range(12):
        r = request(64)
        r.is_hit = i < 8
        queue.append(r)

    rows = _queue_rows(scheduler, queue, row_limit=4, hit_streak=0)
    assert len(rows["hit"]) == 4
    assert lookups == 4  # Stopped scanning as soon as the hit wave filled!

    lookups = 0
    rows_after_burst = _queue_rows(scheduler, queue, row_limit=4, hit_streak=3)
    assert len(rows_after_burst["hit"]) == 4
    assert len(rows_after_burst["miss"]) == 4
    assert lookups == 12  # Scanned past hits to find misses when burst is exhausted!


def test_bound_attention_metadata_caps_max_query_len_for_dense_models():
    from vllm_gr.v1.worker.scoring_backbone import _bound_attention_metadata

    meta = {"l0": SimpleNamespace(max_query_len=64, max_seq_len=704, num_actual_tokens=512)}
    bound, _ = _bound_attention_metadata(
        meta,
        1024,
        2048,
        cuda=True,
        single_token_rows=False,
        query_cap=128,
    )
    assert bound["l0"].max_query_len == 128
    assert bound["l0"].num_actual_tokens == 1024
    assert bound["l0"].max_seq_len == 2048


def test_scoring_graph_mode_compile_keeps_inductor_without_cudagraph_padding():
    from vllm.config.compilation import CompilationMode

    native_args = SimpleNamespace(compilation_config=CompilationConfig(), enforce_eager=False)
    gr = GRConfig(
        deployment=DeploymentOptions(
            scoring_token_buckets=(64, 256, 1024), scoring_graph_mode="compile"
        )
    )
    configure_scoring_graphs(native_args, gr)
    assert native_args.compilation_config.mode == CompilationMode.VLLM_COMPILE
    assert native_args.compilation_config.cudagraph_mode == CUDAGraphMode.NONE


def test_ephemeral_suffix_skips_physical_kv_block_allocation():
    from vllm_gr.v1.scoring.cache_policy import install_scoring_cache_policy

    class _DummyScheduler:
        def _mamba_block_aligned_split(self, *args, **kwargs):
            return args[1]

    install_scoring_cache_policy(_DummyScheduler)
    attention = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    config = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["attention"], attention)],
    )
    manager = KVCacheManager(
        config,
        max_model_len=128,
        enable_caching=False,
        scheduler_block_size=16,
        hash_block_size=16,
    )
    pool = manager.block_pool
    attn_mgr = manager.coordinator.single_type_managers[0]
    free_before = pool.get_num_free_blocks()
    null_ref_before = pool.null_block.ref_cnt

    req = SimpleNamespace(
        request_id="ephem_req",
        num_tokens=64,
        num_prompt_tokens=64,
        num_computed_tokens=0,
        num_in_flight_tokens=0,
        status=None,
        block_hashes=[],
        sampling_params=request(16).sampling_params,
    )
    # Allocate 16 prefix tokens normally (1 physical block), then 48 suffix tokens ephemerally!
    prefix_blocks = manager.allocate_slots(req, 16)
    assert prefix_blocks is not None
    assert pool.get_num_free_blocks() == free_before - 1
    req.num_computed_tokens = 16

    attn_mgr._scoring_ephemeral_boundaries = {"ephem_req": 16}
    try:
        suffix_blocks = manager.allocate_slots(req, 48)
    finally:
        attn_mgr._scoring_ephemeral_boundaries = None

    assert suffix_blocks is not None
    # Zero physical blocks were consumed for the 48-token suffix!
    assert pool.get_num_free_blocks() == free_before - 1
    assert suffix_blocks.get_block_ids() == ([0, 0, 0],)

    manager.free(req)
    assert pool.get_num_free_blocks() == free_before
    assert pool.null_block.ref_cnt == null_ref_before



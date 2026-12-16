# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Native Scoring prefix-cap and selected-token result contracts."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.config import CompilationConfig
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
)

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
from vllm_gr.v1.scoring.protocol import (
    SCORING_ARGS_KEY,
    SCORING_GROUP_KEY,
    parse_scoring_args,
)
from vllm_gr.v1.scoring.scheduler import _pack_waiting, _plan_fifo, _Row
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


def test_offline_reservation_marks_only_one_call_and_preserves_output_order():
    from vllm_gr import GRLLM
    from vllm_gr.v1.scoring import ScoringRequest

    pending = []

    def get_output():
        outputs = [
            SimpleNamespace(
                request_id=req.request_id,
                prefill_stats=None,
                finished=True,
                new_logprobs=SimpleNamespace(logprobs=np.array([[0, i]])),
            )
            for i, req in enumerate(pending)
        ]
        return SimpleNamespace(outputs=outputs[::-1])

    config = SimpleNamespace(
        device_config=SimpleNamespace(device_type="cuda"),
        use_v2_model_runner=True,
        speculative_config=None,
        kv_transfer_config=None,
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1, prefill_context_parallel_size=1, data_parallel_size=1
        ),
        model_config=SimpleNamespace(max_model_len=128, enable_return_routed_experts=False),
    )
    engine = SimpleNamespace(
        vllm_config=config,
        has_unfinished_requests=lambda: False,
        engine_core=SimpleNamespace(add_request=pending.append, get_output=get_output),
    )
    llm = SimpleNamespace(llm_engine=engine, model_config=SimpleNamespace(get_vocab_size=lambda: 8))
    items = [ScoringRequest([i] * 64, boundary) for i, boundary in enumerate([16, 32, 16])]
    with pytest.raises(ValueError, match="reserve_cold_prefixes"):
        GRLLM.score_batch(llm, items, [1], reserve_cold_prefixes="false")

    def submit(**kwargs):
        pending.clear()
        results = GRLLM.score_batch(llm, items, [1], **kwargs)
        assert [r.values for r in results] == [(0,), (1,), (2,)]
        return [r.sampling_params.extra_args.get(SCORING_GROUP_KEY) for r in pending]

    assert submit() == [None] * 3
    first = submit(reserve_cold_prefixes=True)
    assert first[0][1] == 3 and first == [first[0]] * 3
    assert submit(reserve_cold_prefixes=True)[0] != first[0]
    assert submit(reserve_cold_prefixes=False) == [None] * 3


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
    assert native_args.compilation_config.mode == CompilationMode.NONE
    assert native_args.compilation_config.cudagraph_capture_sizes is None
    assert native_args.additional_config["gdn_prefill_backend"] == "triton"

    explicit = {"gdn_prefill_backend": "flashinfer"}
    native_args.additional_config = explicit
    native_args.compilation_config.mode = CompilationMode.VLLM_COMPILE
    configure_scoring_graphs(native_args, gr)
    assert native_args.additional_config == explicit
    assert native_args.compilation_config.mode == CompilationMode.VLLM_COMPILE


def _planner(block_size=16):
    return SimpleNamespace(
        kv_cache_manager=SimpleNamespace(
            coordinator=SimpleNamespace(scheduler_block_size=block_size),
            block_pool=SimpleNamespace(hash_block_size=block_size),
            enable_caching=True,
        ),
        scheduler_config=SimpleNamespace(
            async_scheduling=True, enable_chunked_prefill=True, long_prefill_token_threshold=0
        ),
        max_num_running_reqs=8,
        max_num_scheduled_tokens=128,
        _mamba_block_aligned_split=lambda req, count, hit: min(
            count, max(req.boundary - (req.num_computed_tokens + hit), 0) or count
        ),
    )


def _scoring_row(request_id, prompt, boundary, computed=0, *, running=False, prefix=None):
    req = request(boundary)
    req.request_id = request_id
    req.num_prompt_tokens = prompt
    req.num_computed_tokens = computed if running else 0
    req.arrival_time = float("inf")
    req.boundary = boundary
    req.block_hashes = [prefix or request_id] * (prompt // 16)
    return _Row(req, boundary, computed, None if running else SimpleNamespace(blocks=()))


def test_scoring_packs_hits_miss_chunks_and_continuations_in_one_budget():
    scheduler = _planner()
    continuing = _scoring_row("continuing", 256, 192, 128, running=True)
    hit = _scoring_row("hit", 80, 64, 64)
    miss = _scoring_row("miss", 192, 112)
    sibling = _scoring_row("sibling", 224, 112, prefix="miss")
    waiting = {"hit": [hit], "miss": [miss, sibling]}

    assert _pack_waiting(scheduler, [continuing], waiting, 128, 8, []) == [(hit, 16), (miss, 48)]
    assert _pack_waiting(scheduler, [continuing], waiting, 128, 1, []) == [(hit, 16)]

    # Aged Miss gets the first remaining budget, while the sibling never
    # reads the prefix being produced by that same forward.
    assert _pack_waiting(scheduler, [continuing], waiting, 128, 8, [miss]) == [
        (miss, 16),
        (hit, 16),
    ]


def test_dense_fifo_limits_overtaking_to_a_young_oversized_doc():
    scheduler = _planner()
    cold = _scoring_row("cold", 240, 192)
    second = _scoring_row("second", 96, 64)
    hit = _scoring_row("hit", 96, 64, 64)
    waiting = [cold, second, hit]
    scheduler.need_mamba_block_aligned_split = False

    ordered, _, limits = _plan_fifo(scheduler, [], waiting, 256, 0)
    assert ordered == waiting
    assert not limits
    ordered, admitted, limits = _plan_fifo(scheduler, [], waiting, 128, 0)
    assert ordered == [cold, hit, second]
    assert admitted[:2] == [cold, hit]
    assert limits == {"cold": 64}
    cold.request.arrival_time = 0
    ordered, admitted, limits = _plan_fifo(scheduler, [], waiting, 128, 0)
    assert ordered == waiting
    assert admitted == [cold]
    assert not limits


def test_scoring_packs_multiple_aged_misses_before_hits():
    scheduler = _planner()
    misses = [_scoring_row(rid, 96, 48) for rid in ("old-1", "old-2", "new")]
    hit = _scoring_row("hit", 80, 64, 64)
    planned = _pack_waiting(scheduler, [], {"hit": [hit], "miss": misses}, 160, 4, misses[:2])
    assert [row for row, _ in planned][:3] == [*misses[:2], hit]


def test_step_capacity_charges_shared_hits_once_in_the_owning_pool():
    from collections import defaultdict
    from unittest.mock import Mock

    from vllm_gr.v1.scoring.scheduler import _StepCapacity

    pages = Mock()
    pages.get_num_free_blocks.return_value = 3
    slots = Mock()
    slots.get_num_free_blocks.return_value = 2
    shared = SimpleNamespace(block_id=1, ref_cnt=0, is_null=False)

    def require(_, end, blocks, *args, **kwargs):
        assert end == 80
        return 1 + len(blocks)

    attention = SimpleNamespace(
        block_pool=pages, req_to_blocks=defaultdict(list), get_num_blocks_to_allocate=require
    )
    state = SimpleNamespace(
        block_pool=slots, req_to_blocks=defaultdict(list), get_num_blocks_to_allocate=require
    )
    cache = SimpleNamespace(
        coordinator=SimpleNamespace(single_type_managers=(attention, state)),
        new_step_starts=Mock(),
    )
    budget = _StepCapacity(cache)
    for req_id in ("first", "second", "third"):
        row = _scoring_row(req_id, 80, 64, 64)
        row.blocks.blocks = ((shared,), ())
        assert budget.reserve(row, 16) == (req_id != "third")
    assert budget.available == {pages: 0, slots: 0}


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
    # A held GDN slot must prevent clearing an otherwise idle Attention pool.
    marker = pages.blocks[1]
    marker.set_block_hash(b"prefix")
    state_held = state.get_new_blocks(1)
    assert not manager.reset_prefix_cache()
    assert marker.block_hash == b"prefix"
    state_held[0].set_block_hash(b"checkpoint")
    state.free_blocks(state_held)
    assert manager.reset_prefix_cache()
    assert marker.block_hash is None
    assert state_held[0].block_hash is None


def test_raw_logits_slices_unquantized_lm_head_without_full_projection():
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    torch.manual_seed(7)
    weight = torch.randn(256, 16, dtype=torch.float32)
    bias = torch.randn(256, dtype=torch.float32)
    lm_head = SimpleNamespace(weight=weight, bias=bias, quant_method=None)
    processor = object.__new__(LogitsProcessor)
    object.__setattr__(processor, "org_vocab_size", 256)
    object.__setattr__(processor, "logits_as_input", False)
    object.__setattr__(processor, "scale", 0.3)
    object.__setattr__(processor, "soft_cap", 2.0)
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
    expected_full = torch.tanh((hidden @ weight.T + bias) / 2.0) * 2.0 * 0.3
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
            torch.testing.assert_close(layer.kv_cache[0][slot], torch.full((3, 8), float(idx + 10)))
            torch.testing.assert_close(
                layer.kv_cache[1][slot], torch.full((2, 4, 4), float(idx + 20))
            )


def test_queue_rows_bounds_prefix_lookups():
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

    rows = _queue_rows(scheduler, queue, scan_limit=10)
    assert [row.request for row in rows] == queue[:10]
    assert sum(row.is_hit for row in rows) == 8
    assert lookups == 10


def test_bound_attention_metadata_uses_only_token_bucket_and_model_limits():
    from vllm_gr.v1.worker.scoring_backbone import _bound_attention_metadata

    meta = {"l0": SimpleNamespace(max_query_len=64, max_seq_len=704, num_actual_tokens=512)}
    bound = _bound_attention_metadata(meta, 1024, 2048, {})
    assert bound["l0"].max_query_len == 1024
    assert bound["l0"].num_actual_tokens == 1024
    assert bound["l0"].max_seq_len == 2048
    assert meta["l0"].max_query_len == 64


def test_gdn_bucket_metadata_zeroes_padding_and_keeps_fixed_indices():
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
    from vllm.v1.attention.backends.utils import PAD_SLOT_ID

    from vllm_gr.v1.worker.scoring_backbone import _bound_attention_metadata

    def metadata(offsets, indices):
        return GDNAttentionMetadata(
            num_prefills=2,
            num_prefill_tokens=offsets[-1],
            num_decodes=0,
            num_decode_tokens=0,
            num_spec_decodes=0,
            num_spec_decode_tokens=0,
            num_actual_tokens=offsets[-1],
            non_spec_query_start_loc=torch.tensor(offsets, dtype=torch.int32),
            prefill_state_indices=torch.tensor([1, 2, 99], dtype=torch.int32),
            prefill_has_initial_state=torch.tensor([True, False, True]),
            nums_dict={
                8: {
                    "tot": 2,
                    "batch_ptr": torch.tensor([0, 1]),
                    "token_chunk_offset_ptr": torch.tensor([0, 0]),
                }
            },
            chunk_indices=torch.tensor(indices, dtype=torch.int32),
        )

    workspaces = {}
    first = _bound_attention_metadata(
        {"gdn": metadata([0, 1, 9, 9], [[0, 0], [1, 0]])}, 16, 128, workspaces
    )["gdn"]
    assert first.num_prefills == 3
    assert first.num_actual_tokens == first.num_prefill_tokens == 16
    assert first.prefill_state_indices.tolist() == [1, 2, 0]
    assert first.prefill_has_initial_state.tolist() == [True, False, False]
    assert first.nums_dict[8]["batch_ptr"].tolist() == [0, 1, PAD_SLOT_ID, PAD_SLOT_ID]
    second = _bound_attention_metadata(
        {"gdn": metadata([0, 7, 8, 8], [[0, 0], [1, 0]])}, 16, 128, workspaces
    )["gdn"]
    assert second.chunk_indices is first.chunk_indices
    assert second.batch_ptr is first.batch_ptr
    assert second.num_decode_tokens == 0


def test_scoring_warmup_drains_native_async_queue():
    from collections import deque

    from vllm_gr.v1.scoring.warmup import _run_wave

    waiting = deque()
    batch_queue = deque()
    steps = []

    def step_fn():
        if waiting:
            batch_queue.append(waiting.popleft())
            return None, True
        batch_queue.popleft()
        return {}, False

    engine = SimpleNamespace(
        scheduler=SimpleNamespace(has_requests=lambda: bool(waiting)),
        batch_queue=batch_queue,
        preprocess_add_request=lambda request: (request,),
        add_request=waiting.append,
        step_fn=step_fn,
        post_step=steps.append,
    )
    _run_wave(engine, 0, (16,))
    assert steps == [True, False]
    assert not batch_queue


def _scoring_engine(monkeypatch, *, dense=False):
    from vllm.v1.core.sched.request_queue import FCFSRequestQueue

    from vllm_gr.v1.scoring import scheduler as scoring

    engine = _planner()
    engine.cache_config = SimpleNamespace(mamba_cache_mode="align", block_size=16)
    engine.use_v2_model_runner = True
    engine.vllm_config = SimpleNamespace(
        device_config=SimpleNamespace(device_type="cuda"),
        model_config=SimpleNamespace(is_hybrid=not dense),
    )
    engine.has_mamba_layers = not dense
    if dense:
        split = _split_at_boundary(lambda _scheduler, _request, count, *_: count)
        engine._mamba_block_aligned_split = lambda *args: split(engine, *args)
    engine.running = []
    engine.waiting = FCFSRequestQueue()
    engine.skipped_waiting = FCFSRequestQueue()
    engine.need_mamba_block_aligned_split = False
    engine.kv_cache_manager.coordinator.single_type_managers = ()
    engine._get_local_prefix_cache_hit = lambda _: None
    monkeypatch.setattr(scoring, "scoring_graph_token_cap", lambda _: None)
    monkeypatch.setattr(scoring, "_ephemeral_suffix_plan", lambda *_: (None, None))

    def native_schedule(scheduler, throttle_prefills):
        del throttle_prefills
        budget = scheduler.max_num_scheduled_tokens
        issued = {}
        for req in list(scheduler.running) + list(scheduler.waiting):
            if req in scheduler.running:
                hit = 0
            else:
                assert req is scheduler.waiting.pop_request()
                _, hit, _, _ = scheduler._get_local_prefix_cache_hit(req)
                scheduler.running.append(req)
            count = scheduler._mamba_block_aligned_split(req, budget, hit)
            count = min(count, req.num_prompt_tokens - req.num_computed_tokens - hit)
            req.num_computed_tokens += hit + count
            issued[req.request_id] = count
            budget -= count
        return SimpleNamespace(
            num_scheduled_tokens=issued, total_num_scheduled_tokens=sum(issued.values())
        )

    return engine, native_schedule


@pytest.mark.parametrize(
    ("dense", "follower", "producer_tokens"),
    [(False, False, 64), (True, False, 128), (True, True, 64)],
)
def test_scoring_schedules_continuation_and_unrelated_hit_before_receipt(
    monkeypatch, dense, follower, producer_tokens
):
    from vllm_gr.v1.scoring import scheduler as scoring

    engine, native_schedule = _scoring_engine(monkeypatch, dense=dense)
    producer = _scoring_row("producer", 256, 192)
    hot = _scoring_row("hot", 80, 64, 64)
    engine.waiting.add_request(producer.request)
    engine.kv_cache_manager.get_computed_blocks = lambda req: (
        (hot.blocks, hot.computed, 0) if req is hot.request else (producer.blocks, 0, 0)
    )
    first = scoring.schedule_scoring(engine, native_schedule, False)
    assert first.num_scheduled_tokens == {"producer": 128}
    if follower:
        sibling = _scoring_row("sibling", 240, 192, prefix="producer")
        engine.waiting.add_request(sibling.request)
    engine.waiting.add_request(hot.request)
    second = scoring.schedule_scoring(engine, native_schedule, False)
    expected = {"producer": producer_tokens}
    if producer_tokens < engine.max_num_scheduled_tokens:
        expected["hot"] = 16
    assert second.num_scheduled_tokens == expected
    assert engine._scoring_step_uses == {**dict.fromkeys(expected, 1), "producer": 2}
    scoring.complete_scoring_step(engine, first)
    assert engine._scoring_step_uses == dict.fromkeys(expected, 1)
    scoring.complete_scoring_step(engine, second)
    assert not engine._scoring_step_uses


def _scoring_group(monkeypatch, rows, *, reserve=True):
    from vllm_gr.v1.scoring import scheduler as scoring

    engine, native_schedule = _scoring_engine(monkeypatch)
    engine.scheduler_config.async_scheduling = False
    by_id = {r.request.request_id: r for r in rows}
    published = set()
    for row in rows:
        req = row.request
        req.num_preemptions = 0
        if reserve:
            req.sampling_params.extra_args[SCORING_GROUP_KEY] = [7, len(rows)]
        engine.waiting.add_request(req)

    def lookup(req):
        row = by_id[req.request_id]
        hit = row.boundary if req.block_hashes[0] in published else row.computed
        return row.blocks, hit, 0

    engine.kv_cache_manager.get_computed_blocks = lookup

    def step():
        out = scoring.schedule_scoring(engine, native_schedule, False)
        scoring.complete_scoring_step(engine, out)
        # Siblings may see a checkpoint only after the producing step completes.
        for req in engine.running:
            if req.num_computed_tokens >= req.boundary:
                published.add(req.block_hashes[0])
        engine.running = [r for r in engine.running if r.num_computed_tokens < r.num_prompt_tokens]
        return out.num_scheduled_tokens

    return engine, step


@pytest.mark.parametrize("reserve", [False, True])
def test_scoring_reserves_one_shared_checkpoint_and_packs_a_smaller_hit(monkeypatch, reserve):
    rows = [
        _scoring_row("large", 128, 64, 64),
        _scoring_row("small", 96, 64, 64),
        _scoring_row("cold", 112, 80),
        _scoring_row("sibling", 112, 80, prefix="cold"),
    ]
    engine, step = _scoring_group(monkeypatch, rows, reserve=reserve)
    if reserve:
        # After the checkpoint only 48 tokens fit. Defer the large hit and
        # fill the remaining space with the small one to fit step two exactly.
        assert step() == {"cold": 80, "small": 32}
        assert step() == {"cold": 32, "large": 64, "sibling": 32}
    else:
        assert step() == {"large": 64, "small": 32, "cold": 32}
        assert step() == {"cold": 48}
        assert step() == {"cold": 32, "sibling": 32}
    assert not engine.waiting and not engine.running


@pytest.mark.parametrize(
    ("boundary", "cached", "suffix"),
    [
        pytest.param(96, 16, 16, id="partial-hit"),
        pytest.param(64, 0, 16, id="already-fits"),
        pytest.param(144, 0, 16, id="prefix-exceeds-budget"),
        pytest.param(80, 0, 80, id="suffixes-need-another-step"),
    ],
)
def test_scoring_keeps_hits_first_without_a_two_step_plan(monkeypatch, boundary, cached, suffix):
    hot = _scoring_row("hot", 128, 64, 64)
    cold = _scoring_row("cold", boundary + suffix, boundary, cached)
    _, step = _scoring_group(monkeypatch, [hot, cold])
    assert list(step().items()) == [("hot", 64), ("cold", 64)]


def test_scoring_keeps_hit_order_when_skipping_one_hit_leaves_room_for_the_prefix(monkeypatch):
    rows = [
        _scoring_row("small", 128, 64, 64),
        _scoring_row("large", 144, 64, 64),
        _scoring_row("cold", 80, 64),
    ]
    _, step = _scoring_group(monkeypatch, rows)
    assert list(step().items()) == [("small", 64), ("cold", 64)]
    assert step() == {"cold": 16, "large": 80}


@pytest.mark.parametrize("guard", ["incomplete", "different-group", "async", "preempted"])
def test_scoring_requires_a_complete_fresh_synchronous_group(monkeypatch, guard):
    hot = _scoring_row("hot", 128, 64, 64)
    cold = _scoring_row("cold", 96, 80)
    engine, step = _scoring_group(monkeypatch, [hot, cold])
    if guard == "incomplete":
        for row in (hot, cold):
            row.request.sampling_params.extra_args[SCORING_GROUP_KEY] = [7, 3]
    elif guard == "different-group":
        cold.request.sampling_params.extra_args[SCORING_GROUP_KEY] = [8, 2]
    elif guard == "async":
        engine.scheduler_config.async_scheduling = True
    else:
        cold.request.num_preemptions = 1
    assert list(step().items()) == [("hot", 64), ("cold", 64)]


def test_scoring_defers_aborted_blocks_to_each_pool_until_last_use():
    from unittest.mock import Mock

    from vllm_gr.v1.core.sched.scheduler_patch import _patch_scoring_block_lifetime
    from vllm_gr.v1.scoring.scheduler import complete_scoring_step

    class Scheduler:
        def _request_blocks_can_be_freed(self, request):
            return True

        def _free_request_blocks(self, request):
            raise AssertionError("in-flight scoring must retire through its own pools")

    _patch_scoring_block_lifetime(Scheduler)
    scheduler = Scheduler()
    scheduler._scoring_in_flight = 2
    scheduler._scoring_step_uses = {"score": 2}
    managers = [
        SimpleNamespace(block_pool=Mock(), pop_blocks_for_free=Mock(return_value=[first, second]))
        for first, second in ((1, 2), (3, 4))
    ]
    scheduler.kv_cache_manager = SimpleNamespace(
        coordinator=SimpleNamespace(single_type_managers=managers),
    )
    req = SimpleNamespace(request_id="score")
    assert not scheduler._request_blocks_can_be_freed(req)
    scheduler._free_request_blocks(req)
    output = SimpleNamespace(num_scheduled_tokens={"score": 16})

    complete_scoring_step(scheduler, output)
    for manager in managers:
        manager.block_pool.free_blocks.assert_not_called()
    complete_scoring_step(scheduler, output)
    assert scheduler._request_blocks_can_be_freed(req)
    assert not scheduler._scoring_retired_blocks
    for manager, expected in zip(managers, ([2, 1], [4, 3]), strict=True):
        assert list(manager.block_pool.free_blocks.call_args.args[0]) == expected


def test_scoring_graph_mode_compile_keeps_inductor_without_cudagraph_padding():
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


def test_newer_misses_never_preempt_older_or_same_bundle_hits():
    from vllm.v1.core.sched.request_queue import FCFSRequestQueue

    from vllm_gr.v1.scoring import scheduler as scoring

    engine = _planner()
    sibling_hit = _scoring_row("sibling_hit", 80, 64, 64)
    sibling_hit.request.arrival_time = 10.0
    newer_miss = _scoring_row("newer_miss", 192, 128)
    newer_miss.request.arrival_time = 10.05  # arrived after sibling_hit
    engine.use_v2_model_runner = True
    engine.vllm_config = SimpleNamespace(
        device_config=SimpleNamespace(device_type="cuda"),
        model_config=SimpleNamespace(is_hybrid=True),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE, splitting_ops=()),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1, prefill_context_parallel_size=1
        ),
    )
    engine.has_mamba_layers = True
    engine.running = []
    engine.waiting = FCFSRequestQueue([sibling_hit.request, newer_miss.request])
    engine.skipped_waiting = FCFSRequestQueue()
    engine.need_mamba_block_aligned_split = True
    engine.kv_cache_manager.coordinator.single_type_managers = ()
    engine.kv_cache_manager.get_computed_blocks = lambda req: (
        (sibling_hit.blocks, 64, 0) if req is sibling_hit.request else (newer_miss.blocks, 0, 0)
    )
    engine._get_local_prefix_cache_hit = lambda _: None
    engine.max_num_scheduled_tokens = 64

    scheduled_order: list[str] = []

    def native_schedule(sched, **_):
        while sched.waiting:
            req = sched.waiting.pop_request()
            scheduled_order.append(req.request_id)
            break
        return SimpleNamespace(
            total_num_scheduled_tokens=16, num_scheduled_tokens={scheduled_order[0]: 16}
        )

    out = scoring.schedule_scoring(engine, native_schedule, False)
    assert scheduled_order == ["sibling_hit"]
    scoring.complete_scoring_step(engine, out)


def test_dense_fifo_accounts_for_same_step_shared_doc_publication():
    scheduler = _planner()
    scheduler.need_mamba_block_aligned_split = False
    producer = _scoring_row("producer", 96, 64, prefix="shared_doc")
    follower = _scoring_row("follower", 96, 64, prefix="shared_doc")
    trailing_hit = _scoring_row("trailing_hit", 80, 64, 64)
    # Without same-step publication accounting, producer (96) + follower (96) > 160
    # would omit trailing_hit; with same-step Doc publication, follower only needs
    # 32 suffix tokens (96 + 32 + 16 = 144 <= 160), so trailing_hit is reached and pinned.
    _, admitted, _ = _plan_fifo(scheduler, [], [producer, follower, trailing_hit], 160, 0)
    assert admitted == [producer, follower, trailing_hit]


def test_schedule_scoring_dense_fifo_bounds_lazy_scan(monkeypatch):
    from vllm.v1.core.sched.request_queue import FCFSRequestQueue

    from vllm_gr.v1.scoring import scheduler as scoring

    monkeypatch.setattr(scoring, "_can_share_prefix_in_forward", lambda _sched: True)
    engine = _planner()
    rows = [_scoring_row(f"r{i}", 80, 64, 64) for i in range(6)]
    engine.use_v2_model_runner = True
    engine.vllm_config = SimpleNamespace(
        device_config=SimpleNamespace(device_type="cuda"),
        model_config=SimpleNamespace(is_hybrid=False),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE, splitting_ops=()),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1, prefill_context_parallel_size=1
        ),
    )
    engine.has_mamba_layers = False
    engine.running = []
    engine.waiting = FCFSRequestQueue([r.request for r in rows])
    engine.skipped_waiting = FCFSRequestQueue()
    engine.need_mamba_block_aligned_split = False
    engine.kv_cache_manager.coordinator.single_type_managers = ()
    lookups = 0

    def get_blocks(req):
        nonlocal lookups
        lookups += 1
        return (rows[0].blocks, 64, 0)

    engine.kv_cache_manager.get_computed_blocks = get_blocks
    engine._get_local_prefix_cache_hit = lambda _: None
    engine.max_num_scheduled_tokens = 32

    def native_schedule(sched, **_):
        admitted: dict[str, int] = {}
        while sched.waiting and len(admitted) < 2:
            req = sched.waiting.pop_request()
            admitted[req.request_id] = 16
        return SimpleNamespace(total_num_scheduled_tokens=32, num_scheduled_tokens=admitted)

    out = scoring.schedule_scoring(engine, native_schedule, False)
    assert list(out.num_scheduled_tokens) == ["r0", "r1"]
    assert lookups <= 3
    scoring.complete_scoring_step(engine, out)

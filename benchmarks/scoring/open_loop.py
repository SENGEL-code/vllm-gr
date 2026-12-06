# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Run paired open-loop scoring traffic through a CUDA V2 EngineCore."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from array import array
from collections import Counter
from dataclasses import dataclass, field
from itertools import accumulate
from pathlib import Path
from time import perf_counter, sleep, time

import torch
import vllm
from vllm import LLM, SamplingParams
from vllm.config import CompilationConfig
from vllm.config.compilation import CompilationMode
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine import EngineCoreRequest

from benchmarks.metrics import linear_percentile_sorted

LABELS = [32, 71, 128, 271, 392, 512, 1024, 2048]
BUCKETS = [16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096]
SLOS = (60, 100)
SEED = 20261206
TOKEN_REFERENCE = 200_000
FANOUT = (16, 32, 64)
FANOUT_WEIGHT = (3, 5, 2)


@dataclass(frozen=True)
class Candidate:
    prefix: tuple[int, ...]
    suffix: tuple[int, ...]
    category: str
    doc_id: int


@dataclass(frozen=True)
class SearchBundle:
    offset: float
    candidates: list[Candidate]
    category: str
    expected_reuse: bool
    appended: bool = False
    cold_candidates: int = 0


@dataclass
class QueryResult:
    remaining: int
    candidates: list[tuple[Candidate, float, int]] = field(default_factory=list)
    rank_scores: dict[int, float] = field(default_factory=dict)
    first_schedule_ms: float | None = None
    last_candidate_queue_ms: float = 0.0
    latency_ms: float | None = None


class Workload:
    def __init__(self, kind, token_reference):
        self.kind = kind
        rng = random.Random(SEED + (kind == "real"))
        self.catalog = []
        total = 0
        while total < math.ceil(1.8 * token_reference):
            category, size = self.shape(rng)
            self.catalog.append((category, self.tokens(rng, size)))
            total += size
        self.catalog_tokens = total
        # Shuffle independent of length so Zipf popularity does not favor one stratum.
        rng.shuffle(self.catalog)
        self.weights = [1 / (i + 1) ** 1.1 for i in range(len(self.catalog))]
        # Conditional Zipf keeps the intended arrival mix instead of letting
        # the lengths of a few high-ranked prefixes determine the workload.
        self.by_category = {
            category: [index for index, (value, _) in enumerate(self.catalog) if value == category]
            for category in {x[0] for x in self.catalog}
        }
        self.category_weights = {
            category: [self.weights[index] for index in indices]
            for category, indices in self.by_category.items()
        }

    @staticmethod
    def tokens(rng, size):
        return tuple(rng.randrange(200, 15_000) for _ in range(size))

    def shape(self, rng):
        if self.kind == "real":
            return "real", rng.randint(280, 350) - rng.randint(70, 100)
        category = rng.choices(("short", "medium", "long"), (50, 35, 15))[0]
        limits = {"short": (128, 384), "medium": (512, 1536), "long": (2048, 3840)}
        return category, rng.randint(*limits[category])

    def suffix(self, rng, prefix_size):
        if self.kind == "real":
            return self.tokens(
                rng, rng.randint(max(70, 280 - prefix_size), min(100, 350 - prefix_size))
            )
        return self.tokens(rng, rng.randint(16, 64))

    def arrivals(self, *, rate, seconds, seed, reuse=None, burst=None):
        rng = random.Random(seed)
        clock = random.Random(seed + 100_000)
        cold_tokens = random.Random(seed + 200_000)
        session = {}
        run = []
        offset = 0.0
        limit = burst if burst is not None else 1500
        while len(run) < limit:
            if burst is None:
                offset += clock.expovariate(rate)
                if offset >= seconds:
                    break
            category, _ = self.shape(rng)
            reuse_existing = self.kind == "mixed" or rng.random() < reuse
            i = rng.choices(self.by_category[category], self.category_weights[category])[0]
            _, base = self.catalog[i]
            appended = False
            if reuse_existing:
                prefix = session.get(i, base)
                if self.kind == "mixed" and rng.random() < 0.15 and len(prefix) <= 3776:
                    prefix += self.tokens(rng, rng.randint(32, 64))
                    session[i] = prefix
                    appended = True
            else:
                prefix = self.tokens(cold_tokens, len(base))
            k = rng.choices(FANOUT, FANOUT_WEIGHT)[0]
            run.append(
                SearchBundle(
                    offset,
                    [
                        Candidate(prefix, self.suffix(rng, len(prefix)), category, id(prefix))
                        for _ in range(k)
                    ],
                    category,
                    reuse_existing,
                    appended,
                )
            )
        window = min(seconds, run[-1].offset) if burst is None and len(run) == limit else seconds
        return run, window

    def prefill(self, token_count):
        rng = random.Random(SEED + 30)
        prepared = []
        total = 0
        for category, prefix in self.catalog:
            candidate = Candidate(prefix, self.suffix(rng, len(prefix)), category, id(prefix))
            prepared.append(SearchBundle(0, [candidate], category, False))
            total += len(prefix)
            if total >= token_count:
                break
        return prepared


class ItemDocRecallWorkload:
    def __init__(self, kind, token_reference, intra_share):
        self.real = kind == "doc-real"
        self.intra_share = intra_share
        rng = random.Random(SEED + int(self.real))
        warm_catalog = []
        warm_tokens = 0
        while warm_tokens < 2 * token_reference:
            category, size = self.doc_shape(rng)
            warm_catalog.append((category, Workload.tokens(rng, size)))
            warm_tokens += size
        rng.shuffle(warm_catalog)
        self.warm_count = len(warm_catalog)

        tail_catalog = []
        tail_tokens = 0
        while tail_tokens < 4 * token_reference:
            category, size = self.doc_shape(rng)
            tail_catalog.append((category, Workload.tokens(rng, size)))
            tail_tokens += size
        rng.shuffle(tail_catalog)

        self.catalog = warm_catalog + tail_catalog
        self.catalog_tokens = warm_tokens + tail_tokens
        self.by_category = {}
        for doc_id in range(self.warm_count):
            category, _ = self.catalog[doc_id]
            self.by_category.setdefault(category, []).append(doc_id)
        self.tail_by_category = {}
        for doc_id in range(self.warm_count, len(self.catalog)):
            category, _ = self.catalog[doc_id]
            self.tail_by_category.setdefault(category, []).append(doc_id)
        self.zipf = {
            category: list(accumulate(1 / (rank + 1) ** 1.15 for rank in range(len(ids))))
            for category, ids in self.by_category.items()
        }

    def doc_shape(self, rng):
        if self.real:
            return "real", rng.randint(180, 280)
        category = rng.choices(("short", "medium", "long"), (50, 35, 15))[0]
        limits = {"short": (128, 384), "medium": (512, 1536), "long": (2048, 3584)}
        return category, rng.randint(*limits[category])

    def query(self, rng, seed, index):
        # Include a trace and bundle nonce before the random Query body so two
        # searches never share a complete Query by chance.
        nonce = seed * 2048 + index
        length = rng.randint(64, 96) if self.real else rng.randint(24, 80)
        return (
            200 + nonce // 10_000**2,
            200 + nonce // 10_000 % 10_000,
            200 + nonce % 10_000,
            *Workload.tokens(rng, length - 3),
        )

    def _pick_unique(self, rng, pool_ids, used_docs, cum_weights=None):
        if not pool_ids:
            return None
        draws = (
            rng.choices(pool_ids, cum_weights=cum_weights, k=12)
            if cum_weights is not None
            else [rng.choice(pool_ids) for _ in range(8)]
        )
        doc_id = next((i for i in draws if i not in used_docs), None)
        if doc_id is not None:
            return doc_id
        start = rng.randrange(len(pool_ids))
        return next(
            (
                pool_ids[i % len(pool_ids)]
                for i in range(start, start + len(pool_ids))
                if pool_ids[i % len(pool_ids)] not in used_docs
            ),
            None,
        )

    def arrivals(self, *, rate, seconds, seed, reuse=None, burst=None):
        rng = random.Random(seed)
        clock = random.Random(seed + 100_000)
        run = []
        offset = 0.0
        limit = burst if burst is not None else 1500
        cold_ratio = 1 - (reuse if reuse is not None else 0.85)
        # Mix pure Head searches (0% tail recall) with Torso/Long-Tail searches
        # while preserving the exact expected cold_ratio across all candidates.
        if cold_ratio <= 0.0:
            tail_query_prob, query_cold_frac = 0.0, 0.0
        elif cold_ratio <= 0.5:
            tail_query_prob, query_cold_frac = 2.0 * cold_ratio, 0.5
        else:
            tail_query_prob, query_cold_frac = 1.0, cold_ratio
        window, trending = None, {}
        while len(run) < limit:
            if burst is None:
                offset += clock.expovariate(rate)
                if offset >= seconds:
                    break
            trending_window = int(offset / 0.075)
            if trending_window != window:
                window = trending_window
                trending = {
                    category: rng.choices(ids, cum_weights=self.zipf[category], k=12)
                    for category, ids in self.by_category.items()
                }
            bundle = len(run)
            suffix = self.query(rng, seed, bundle)
            k = rng.choices(FANOUT, FANOUT_WEIGHT)[0]
            duplicates = round(k * self.intra_share)
            unique = k - duplicates
            paired_positions = set(rng.sample(range(unique), duplicates))
            cold_positions = set()
            if rng.random() < tail_query_prob:
                remaining_cold = round(k * query_cold_frac)
                for position in rng.sample(range(unique), unique):
                    weight = 1 + (position in paired_positions)
                    if weight <= remaining_cold:
                        cold_positions.add(position)
                        remaining_cold -= weight
            used_docs = set()
            rows = []
            for position in range(unique):
                category, size = self.doc_shape(rng)
                doc_id = None
                if position in cold_positions:
                    tail_ids = self.tail_by_category.get(category, ())
                    doc_id = self._pick_unique(rng, tail_ids, used_docs)
                else:
                    ids = self.by_category.get(category, ())
                    if ids:
                        if rng.random() < 0.25:
                            cand_id = rng.choice(trending[category])
                            if cand_id not in used_docs:
                                doc_id = cand_id
                        if doc_id is None:
                            doc_id = self._pick_unique(
                                rng, ids, used_docs, cum_weights=self.zipf[category]
                            )
                if doc_id is None:
                    doc_id = -(seed * 100_000 + bundle * 64 + position + 1)
                    doc = Workload.tokens(rng, size)
                else:
                    category, doc = self.catalog[doc_id]
                used_docs.add(doc_id)
                rows.append(Candidate(doc, suffix, category, doc_id))
                if position in paired_positions:
                    # An alternate query rendering for a variant of the same
                    # product keeps the Doc identical and the prompt distinct.
                    variant = (15_000 + position, *suffix[1:])
                    rows.append(Candidate(doc, variant, category, doc_id))
            lead = max(rows, key=lambda row: len(row.prefix))
            run.append(
                SearchBundle(
                    offset,
                    rows,
                    lead.category,
                    len(cold_positions) == 0,
                    cold_candidates=sum(
                        row.doc_id < 0 or row.doc_id >= self.warm_count for row in rows
                    ),
                )
            )
        window = min(seconds, run[-1].offset) if burst is None and len(run) == limit else seconds
        return run, window

    def prefill(self, token_count):
        rng = random.Random(SEED + 30)
        prepared = []
        total = 0
        for doc_id in range(self.warm_count):
            category, doc = self.catalog[doc_id]
            row = Candidate(doc, self.query(rng, SEED + 30, doc_id), category, doc_id)
            prepared.append(SearchBundle(0, [row], category, False))
            total += len(doc)
            if total >= token_count:
                break
        return prepared


def fingerprint(bundles):
    digest = hashlib.sha256()
    for item in bundles:
        digest.update(
            f"{item.offset:.12f}|{item.category}|{int(item.expected_reuse)}|{int(item.appended)}|".encode()
        )
        for candidate in item.candidates:
            for tokens in (candidate.prefix, candidate.suffix):
                digest.update(len(tokens).to_bytes(4, "little"))
                digest.update(array("I", tokens).tobytes())
    return digest.hexdigest()


def percentiles(values, total=None):
    if not values:
        return {"p50": None, "p95": None, "p99": None}
    ordered = sorted(values)
    if total is not None:
        ordered.extend([math.inf] * (total - len(ordered)))
    result = {}
    for name, q in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99)):
        # A censored percentile has no finite upper bound.
        i = (len(ordered) - 1) * q
        val = linear_percentile_sorted(ordered, q) if math.isfinite(ordered[math.ceil(i)]) else None
        result[name] = val
    return result


def allocated_kv_bytes(runner):
    storages = {}
    for cache in runner.kv_caches:
        storage = cache.untyped_storage()
        storages[storage.data_ptr()] = storage.nbytes()
    return sum(storages.values())


class Driver:
    def __init__(self, model, *, scoring, instrument, audit_scores=False):
        self.core = model.llm_engine.engine_core.engine_core
        self.scoring = scoring
        self.config = model.llm_engine.vllm_config
        self.runner = self.core.model_executor.driver_worker.worker.model_runner
        self.candidate_requests = {}
        self.params = {}
        self.stage_id = 0
        self.stats = Counter()
        self.events = []
        self.instrument = instrument
        self.audit_scores = audit_scores
        self.results = {}
        self.admitted = set()
        self.cached_lengths = {}
        self.scheduler = self.core.scheduler
        coord = self.scheduler.kv_cache_manager.coordinator
        self.managers = coord.single_type_managers
        self.block_size = self.config.cache_config.block_size
        self.step_publications = {}
        self.pools = {"attention_or_native": coord.block_pool}
        gdn = getattr(coord, "scoring_gdn_pool", None)
        if gdn is not None:
            self.pools["gdn"] = gdn
        if scoring:
            from vllm_gr.v1.scoring.protocol import SCORING_ARGS_KEY

            self.scoring_key = SCORING_ARGS_KEY
        else:
            self.scoring_key = None

        self._attach_counters()

    def _attach_counters(self):
        schedule = self.scheduler.schedule
        execute = self.runner.execute_model
        if self.scoring:
            from vllm_gr.v1.worker import scoring_attn_v2

            prepare = self.runner.prepare_inputs

            def on_prepare(*args, **kwargs):
                batch = prepare(*args, **kwargs)
                if self.instrument and scoring_attn_v2._STATE.ephemeral_plan is not None:
                    self.stats["ephemeral_worker_rows"] += batch.num_reqs
                return batch

            self.runner.prepare_inputs = on_prepare

        def on_schedule(*args, **kwargs):
            self.step_publications.clear()
            start = perf_counter()
            output = schedule(*args, **kwargs)
            now = perf_counter()
            if self.instrument and output.total_num_scheduled_tokens:
                self.stats["steps"] += 1
                self.stats["schedule_ms"] += (now - start) * 1000
                self.stats["scheduled_tokens"] += output.total_num_scheduled_tokens
                dispatch = getattr(output, "_gr_scoring_dispatch", None)
                self.stats["ephemeral_rows"] += len(
                    getattr(dispatch, "ephemeral_boundaries", None) or {}
                )
                doc_ids = set()
                newly_scheduled = {row.req_id: row for row in output.scheduled_new_reqs}
                for request_id in output.num_scheduled_tokens:
                    if request_id not in self.candidate_requests:
                        continue
                    qid, idx = self.candidate_requests[request_id]
                    candidate = self.bundles[qid].candidates[idx]
                    self.stats["step_doc_rows"] += 1
                    self.stats["step_doc_repeats"] += candidate.doc_id in doc_ids
                    doc_ids.add(candidate.doc_id)
                    if request_id in self.admitted:
                        continue
                    self.admitted.add(request_id)
                    new = newly_scheduled.get(request_id)
                    if new is not None:
                        self.stats["doc_cache_audited"] += 1
                        self.stats["cross_step_doc_hits"] += self.cross_step_doc_hit(new, candidate)
                    result = self.results[qid]
                    elapsed = (now - self.started - self.bundles[qid].offset) * 1000
                    if result.first_schedule_ms is None:
                        result.first_schedule_ms = elapsed
                    result.last_candidate_queue_ms = max(result.last_candidate_queue_ms, elapsed)
            return output

        def on_execute(output, *args, **kwargs):
            if (
                not self.instrument
                or not output.total_num_scheduled_tokens
                or self.stats["steps"] % 16
            ):
                return execute(output, *args, **kwargs)
            begin = torch.Event("cuda", enable_timing=True)
            end = torch.Event("cuda", enable_timing=True)
            begin.record()
            result = execute(output, *args, **kwargs)
            end.record()
            self.events.append((begin, end))
            return result

        self.scheduler.schedule = on_schedule
        self.runner.execute_model = on_execute
        for name, pool in self.pools.items():
            original = pool._maybe_evict_cached_block
            original_insert = pool.cached_block_hash_to_block.insert

            def evict(block, *, evict_original=original, pool_name=name):
                freed = evict_original(block)
                if freed:
                    self.stats[f"evictions_{pool_name}"] += 1
                return freed

            pool._maybe_evict_cached_block = evict

            def insert(key, block, *, insert_original=original_insert, owner=pool):
                insert_original(key, block)
                if self.instrument:
                    self.step_publications[(owner, block.block_id)] = key

            pool.cached_block_hash_to_block.insert = insert

    def cross_step_doc_hit(self, new, candidate):
        """An actual cache hit whose Doc checkpoints predate this schedule call."""
        boundary = len(candidate.prefix) // self.block_size * self.block_size
        if not boundary or new.num_computed_tokens < boundary:
            return False
        for manager, ids in zip(self.managers, new.block_ids, strict=True):
            index = math.ceil(boundary / manager.block_size) - 1
            if index >= len(ids):
                return False
            block = manager.block_pool.blocks[ids[index]]
            if block.is_null or (manager.block_pool, block.block_id) in self.step_publications:
                return False
        return True

    def pool_snapshot(self):
        return {
            name: {
                "usable_blocks": pool.num_gpu_blocks - 1,
                "free_blocks": pool.get_num_free_blocks(),
                "cached_hashes": len(pool.cached_block_hash_to_block),
                "cached_physical_blocks": sum(
                    block.block_hash is not None for block in pool.blocks
                ),
            }
            for name, pool in self.pools.items()
        }

    def sampling(self, boundary):
        key = boundary if self.scoring else None
        if key not in self.params:
            extra = (
                {self.scoring_key: {"cacheable_prefix_len": boundary, "output_type": "raw_logits"}}
                if self.scoring
                else None
            )
            self.params[key] = SamplingParams(
                max_tokens=1,
                temperature=0,
                ignore_eos=True,
                detokenize=False,
                output_kind=RequestOutputKind.FINAL_ONLY,
                logprobs=len(LABELS),
                logprob_token_ids=LABELS,
                extra_args=extra,
            )
        return self.params[key]

    def submit(self, qid):
        item = self.bundles[qid]
        self.results[qid] = QueryResult(len(item.candidates))
        for idx, candidate in enumerate(item.candidates):
            request_id = f"ol_{self.stage_id}_{qid}_{idx}"
            request = EngineCoreRequest(
                request_id=request_id,
                prompt_token_ids=list(candidate.prefix + candidate.suffix),
                mm_features=None,
                sampling_params=self.sampling(len(candidate.prefix)),
                pooling_params=None,
                arrival_time=self.wall_start + item.offset,
                lora_request=None,
                cache_salt=None,
                data_parallel_rank=None,
            )
            self.candidate_requests[request_id] = (qid, idx)
            self.core.add_request(*self.core.preprocess_add_request(request))

    def consume(self, outputs):
        now = perf_counter() - self.started
        for engine_output in (outputs or {}).values():
            for output in engine_output.outputs:
                if output.request_id not in self.candidate_requests:
                    continue
                if output.prefill_stats is not None:
                    self.cached_lengths[output.request_id] = output.prefill_stats.num_cached_tokens
                if not output.finished:
                    continue
                qid, idx = self.candidate_requests.pop(output.request_id)
                query = self.results[qid]
                if output.request_id not in self.cached_lengths:
                    raise RuntimeError(f"Missing prefill stats at completion: {output.request_id}")
                candidate = self.bundles[qid].candidates[idx]
                latency = (now - self.bundles[qid].offset) * 1000
                query.candidates.append(
                    (candidate, latency, self.cached_lengths.pop(output.request_id))
                )
                if output.new_logprobs is None:
                    raise RuntimeError(f"No label readout: {output.request_id}")
                if self.instrument and (self.audit_scores or qid % 7 == 0):
                    lp = output.new_logprobs
                    ids = lp.logprob_token_ids[0].tolist()
                    value = float(lp.logprobs[0][ids.index(LABELS[0])])
                    if not math.isfinite(value):
                        raise RuntimeError(f"Non-finite label score: {output.request_id}")
                    query.rank_scores[idx] = value
                query.remaining -= 1
                if query.remaining == 0:
                    query.latency_ms = latency

    def drive(self, bundles, *, window=0, drain=20, burst=False, instrument=True):
        self.instrument = instrument
        self.bundles = bundles
        self.results = {}
        self.admitted = set()
        self.cached_lengths = {}
        self.stats = Counter()
        self.events = []
        self.stage_id += 1
        self.started = perf_counter()
        self.wall_start = time()
        cache_before = self.pool_snapshot()
        last_progress = self.started
        submitted = 0
        timed_out = False
        pending_peak = 0
        while submitted < len(bundles) or self.candidate_requests:
            elapsed = perf_counter() - self.started
            if elapsed > window + drain:
                timed_out = True
                break
            while submitted < len(bundles) and bundles[submitted].offset <= elapsed:
                if (
                    burst
                    and len(self.candidate_requests) >= 2 * self.scheduler.max_num_running_reqs
                ):
                    break
                self.submit(submitted)
                submitted += 1
            pending_peak = max(pending_peak, len(self.candidate_requests))
            if self.candidate_requests:
                outputs, executed = self.core.step_fn()
                self.core.post_step(executed)
                before = len(self.candidate_requests)
                self.consume(outputs)
                now = perf_counter()
                if executed or len(self.candidate_requests) != before:
                    last_progress = now
                elif now - last_progress > 5:
                    raise RuntimeError("Engine made no progress for five seconds with pending work")
            elif submitted < len(bundles):
                sleep(max(0, bundles[submitted].offset - (perf_counter() - self.started)))
                last_progress = perf_counter()
        active_ms = (perf_counter() - self.started) * 1000
        if timed_out and self.candidate_requests:
            self.core.abort_requests(list(self.candidate_requests))
            self.candidate_requests.clear()
        # Retire async receipts and cancellation messages before starting the next level.
        while self.scheduler.has_requests() or self.core.batch_queue:
            _, executed = self.core.step_fn()
            self.core.post_step(executed)
        torch.accelerator.synchronize()
        return self.summarize(bundles, window, active_ms, submitted, cache_before, pending_peak)

    def summarize(self, bundles, window, active_ms, submitted, cache_before, pending_peak):
        completed = [q for q, row in self.results.items() if row.latency_ms is not None]
        elapsed = window or active_ms / 1000
        latencies = [self.results[q].latency_ms for q in completed]
        completed_in_window = [
            q for q in completed if self.results[q].latency_ms / 1000 + bundles[q].offset <= elapsed
        ]
        hit_rows = hits_tokens = possible_tokens = completed_requests_in_window = 0
        inter_hits = inter_seen = 0
        request_latencies = []
        strata_latencies = {}
        for qid, row in self.results.items():
            all_hit = True
            for candidate, latency, cached in row.candidates:
                prefix = len(candidate.prefix)
                cap = prefix // self.block_size * self.block_size
                hit_rows += cached >= cap
                hits_tokens += min(cached, prefix)
                possible_tokens += prefix
                all_hit &= cached >= cap
                request_latencies.append(latency)
                strata_latencies.setdefault(candidate.category, []).append(latency)
                completed_requests_in_window += latency / 1000 + bundles[qid].offset <= elapsed
            if row.latency_ms is not None:
                inter_hits += all_hit
                inter_seen += 1
        candidates = len(request_latencies)
        offered_candidates = sum(len(b.candidates) for b in bundles)
        offered_strata = Counter(c.category for b in bundles for c in b.candidates)
        bundle_spreads = [
            self.results[q].latency_ms - self.results[q].candidates[0][1] for q in completed
        ]
        deadline = {}
        for slo in SLOS:
            ids = [q for q in completed if self.results[q].latency_ms <= slo]
            deadline[str(slo)] = {
                "qps": len(ids) / elapsed,
                "candidates_per_s": sum(len(bundles[q].candidates) for q in ids) / elapsed,
                "requests_per_s": sum(ms <= slo for ms in request_latencies) / elapsed,
                "pass_fraction": len(ids) / max(1, len(bundles)),
            }
        strata = {}
        for kind in sorted({b.category for b in bundles}):
            indices = [i for i, b in enumerate(bundles) if b.category == kind]
            done = [
                self.results[k].latency_ms
                for k in indices
                if k in self.results and self.results[k].latency_ms is not None
            ]
            strata[kind] = dict(
                offered=len(indices), completed=len(done), **percentiles(done, len(indices))
            )
        steps = self.stats["steps"]
        gpu = [begin.elapsed_time(end) for begin, end in self.events]
        graph = getattr(self.runner, "_gr_scoring_backbone", None)
        summary = {
            "offered": len(bundles),
            "submitted": submitted,
            "completed": len(completed),
            "candidates_offered": offered_candidates,
            "candidates_completed": candidates,
            "window_s": elapsed,
            "active_ms": active_ms,
            "offered_qps": len(bundles) / elapsed,
            "completed_qps": len(completed_in_window) / elapsed,
            "completed_candidates_per_s": sum(
                len(bundles[q].candidates) for q in completed_in_window
            )
            / elapsed,
            "request_offered_per_s": offered_candidates / elapsed,
            "request_completed_per_s": completed_requests_in_window / elapsed,
            "request_ms": percentiles(request_latencies, offered_candidates),
            "request_strata_ms": {
                category: percentiles(strata_latencies.get(category, []), count)
                for category, count in offered_strata.items()
            },
            "bundle_tail_spread_ms": percentiles(bundle_spreads, len(bundles)),
            "completion_fraction": len(completed) / max(1, len(bundles)),
            "pending_candidates_peak": pending_peak,
            "query_ms": percentiles(latencies, len(bundles)),
            "completed_only_ms": percentiles(latencies),
            "strata_ms": strata,
            "deadlines": deadline,
            "cache": {
                "candidate_full_prefix_fraction": hit_rows / max(1, candidates),
                "prefix_token_reuse_fraction": hits_tokens / max(1, possible_tokens),
                "all_candidates_full_prefix_fraction": inter_hits / max(1, inter_seen),
                "observed_intra_step_doc_share_rate": (
                    self.stats["step_doc_repeats"] / max(1, self.stats["step_doc_rows"])
                ),
                "observed_doc_cache_hit_rate": (
                    self.stats["cross_step_doc_hits"] / max(1, self.stats["doc_cache_audited"])
                ),
                "cross_step_doc_hits": self.stats["cross_step_doc_hits"],
                "doc_cache_audited_rows": self.stats["doc_cache_audited"],
                "first_admission_rows": len(self.admitted),
                "before": cache_before,
                "after": self.pool_snapshot(),
                "evicted_blocks_per_s": {
                    name: self.stats[f"evictions_{name}"] / elapsed for name in self.pools
                },
                "evicted_blocks": {name: self.stats[f"evictions_{name}"] for name in self.pools},
            },
            "cpu": {
                "scheduled_steps": steps,
                "scheduled_tokens": self.stats["scheduled_tokens"],
                "schedule_wall_ms_per_step": self.stats["schedule_ms"] / max(1, steps),
                "last_candidate_queue_ms": percentiles(
                    [self.results[q].last_candidate_queue_ms for q in completed]
                ),
                "sampled_forward_stream_ms": percentiles(gpu),
                "sampled_forward_steps": len(gpu),
                "ephemeral_rows": self.stats["ephemeral_rows"],
                "ephemeral_worker_rows": self.stats["ephemeral_worker_rows"],
            },
            "graph": (
                {
                    "replays": graph[1].replays,
                    "eager": graph[1].eager,
                    "layout_fallbacks": graph[1].layout_fallbacks,
                }
                if graph
                else None
            ),
            "ranks": {
                q: sorted(
                    self.results[q].rank_scores, key=lambda k: (-self.results[q].rank_scores[k], k)
                )[:5]
                for q in completed
                if self.results[q].rank_scores
            },
        }
        if self.audit_scores and self.instrument:
            summary["sampled_scores"] = {
                qid: self.results[qid].rank_scores
                for qid in completed
                if self.results[qid].rank_scores
            }
        return summary


def main(args):
    hybrid = args.model_kind == "hybrid"
    scoring = args.mode == "score"
    opts = {}
    if scoring:
        import vllm_gr
        from vllm_gr import GRLLM

        cls = GRLLM
        source = vllm_gr.__file__
        if args.expected_gr_root and not Path(source).resolve().is_relative_to(
            args.expected_gr_root.resolve()
        ):
            raise RuntimeError(f"Unexpected GR source: {source}")
        opts["gr"] = {
            "beam_width": None,
            "candidate_width": None,
            "prefill_graph_enabled": False,
            "scoring_token_buckets": BUCKETS
            if hybrid or args.dense_graph_mode == "piecewise"
            else [4096],
            "scoring_graph_mode": "full" if hybrid else args.dense_graph_mode,
        }
        if hybrid:
            opts["gr"].update(
                scoring_gdn_slots=args.gdn_slots,
                scoring_gdn_cache_mode="state",
                scoring_graph_warmup_shapes=[[b] if b < 4096 else [2048, 2048] for b in BUCKETS],
            )
            opts["compilation_config"] = CompilationConfig(mode=CompilationMode.VLLM_COMPILE)
    else:
        cls = LLM
        source = vllm.__file__
    with torch.inference_mode():
        model = cls(
            model=args.model,
            max_model_len=4096,
            max_num_batched_tokens=4096,
            max_num_seqs=128,
            block_size=16,
            enable_prefix_caching=True,
            enable_chunked_prefill=True,
            attention_backend="FLASH_ATTN",
            skip_tokenizer_init=True,
            language_model_only=True,
            async_scheduling=True,
            mamba_cache_mode="align" if hybrid else "none",
            logprobs_mode="raw_logits",
            kv_cache_memory_bytes=args.kv_bytes,
            **opts,
        )
        if not scoring and "vllm_gr" in sys.modules:
            raise RuntimeError("Native baseline loaded vllm-gr")
        driver = Driver(model, scoring=scoring, instrument=True, audit_scores=args.audit_scores)
        cfg = driver.config
        if (
            not cfg.use_v2_model_runner
            or not cfg.scheduler_config.async_scheduling
            or not driver.core.batch_queue_size
            or driver.core.batch_queue_size < 2
        ):
            raise RuntimeError("This workload requires the async V2 runner")
        if cfg.compilation_config.mode != CompilationMode.VLLM_COMPILE:
            raise RuntimeError(f"Expected VLLM_COMPILE, got {cfg.compilation_config.mode}")
        result = {
            "model": args.model,
            "model_kind": args.model_kind,
            "mode": args.mode,
            "source": source,
            "vllm": vllm.__version__,
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "max_model_len": cfg.model_config.max_model_len,
            "max_num_batched_tokens": cfg.scheduler_config.max_num_batched_tokens,
            "max_num_seqs": cfg.scheduler_config.max_num_seqs,
            "async_batch_queue_size": driver.core.batch_queue_size,
            "kv_requested_bytes": args.kv_bytes,
            "kv_allocated_tensor_bytes": allocated_kv_bytes(driver.runner),
            "block_size": cfg.cache_config.block_size,
            "pools": driver.pool_snapshot(),
            "compile_mode": cfg.compilation_config.mode.name,
            "native_graph_mode": cfg.compilation_config.cudagraph_mode.name,
            "trials": [],
            "calibration": {},
        }

        def save():
            tmp = args.output.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
            tmp.replace(args.output)

        print("RUNTIME", json.dumps(result), flush=True)
        save()
        try:
            for workload_index, kind in enumerate(args.workload):
                doc_workload = kind.startswith("doc-")
                workload = (
                    ItemDocRecallWorkload(kind, args.token_reference, args.intra_share)
                    if doc_workload
                    else Workload(kind, args.token_reference)
                )
                pilot, _ = workload.arrivals(
                    rate=1,
                    seconds=0,
                    seed=SEED + 231 + workload_index,
                    reuse=0.85 if doc_workload else 0.5,
                    burst=args.pilot_queries,
                )
                calibration = driver.drive(pilot, burst=True, drain=120, instrument=False)
                if calibration["completed"] != len(pilot):
                    raise RuntimeError(f"Capacity calibration timed out: {kind}")
                own_qps = calibration["completed"] * 1000 / calibration["active_ms"]
                ref = own_qps
                if args.reference:
                    ref = json.loads(args.reference.read_text())["calibration"][kind]["qps"]
                result["calibration"][kind] = {
                    "qps": ref,
                    "own_pilot_qps": own_qps,
                    "pilot_sha256": fingerprint(pilot),
                    "catalog_tokens": workload.catalog_tokens,
                }
                primes = workload.prefill(int(args.token_reference * args.prime_ratio))
                p = driver.drive(primes, burst=True, drain=180, instrument=False)
                if p["completed"] != len(primes):
                    raise RuntimeError(f"Cache priming timed out: {kind}")
                result["calibration"][kind]["primed"] = {
                    "bundles": len(primes),
                    "cached_pool": p["cache"]["after"],
                    "evictions": p["cache"]["evicted_blocks"],
                }
                save()

                scenarios = (
                    [
                        (
                            load,
                            1 - args.cold_ratios[0] if doc_workload else None,
                            args.mixed_seconds,
                        )
                        for load in args.loads
                    ]
                    if kind.endswith("mixed")
                    else [
                        (args.real_load, hit, args.real_seconds)
                        for hit in (
                            [1 - cold for cold in args.cold_ratios] if doc_workload else args.reuse
                        )
                    ]
                )
                for i, (load, reuse, seconds) in enumerate(scenarios):
                    rate = max(0.1, load * ref)
                    seed = SEED + 10_000 * (workload_index + 1) + 17 * i
                    warm, interval = workload.arrivals(
                        rate=rate,
                        seconds=args.warm,
                        seed=seed + 1,
                        reuse=reuse,
                    )
                    if warm:
                        driver.drive(warm, window=interval, drain=args.drain, instrument=False)
                    bundles, interval = workload.arrivals(
                        rate=rate,
                        seconds=seconds,
                        seed=seed,
                        reuse=reuse,
                    )
                    if not bundles:
                        raise RuntimeError(f"Arrival window generated no queries: {kind}, {rate}")
                    print("START", kind, load, reuse, round(rate, 3), len(bundles), flush=True)
                    measured = driver.drive(bundles, window=interval, drain=args.drain)
                    measured.update(
                        workload=kind,
                        load=load,
                        reuse_target=reuse,
                        rate=rate,
                        input_sha256=fingerprint(bundles),
                        actual_revisit_fraction=sum(b.expected_reuse for b in bundles)
                        / len(bundles),
                        actual_session_append_fraction=sum(b.appended for b in bundles)
                        / len(bundles),
                        requested_intra_share=args.intra_share if doc_workload else None,
                        actual_cold_doc_fraction=(
                            sum(b.cold_candidates for b in bundles) / measured["candidates_offered"]
                            if doc_workload
                            else None
                        ),
                    )
                    result["trials"].append(measured)
                    save()
                    print(
                        "DONE",
                        kind,
                        load,
                        reuse,
                        json.dumps(
                            {
                                k: measured[k]
                                for k in (
                                    "offered",
                                    "completed",
                                    "request_completed_per_s",
                                    "request_ms",
                                    "query_ms",
                                    "deadlines",
                                )
                            }
                        ),
                        flush=True,
                    )
        finally:
            driver.core.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-kind", choices=("dense", "hybrid"), required=True)
    parser.add_argument("--mode", choices=("native", "score"), required=True)
    parser.add_argument("--expected-gr-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--reference", type=Path, help="Read shared arrival-rate calibration from native run."
    )
    parser.add_argument("--kv-bytes", type=int, required=True)
    parser.add_argument("--gdn-slots", type=int, default=372)
    parser.add_argument("--token-reference", type=int, default=TOKEN_REFERENCE)
    parser.add_argument("--prime-ratio", type=float, default=1.15)
    parser.add_argument(
        "--workload",
        nargs="+",
        choices=("mixed", "real", "doc-mixed", "doc-real"),
        default=["doc-mixed", "doc-real"],
    )
    parser.add_argument("--loads", type=float, nargs="+", default=[0.3, 0.5, 0.7, 0.85, 1.1])
    parser.add_argument("--reuse", type=float, nargs="+", default=[0.15, 0.5, 0.85])
    parser.add_argument("--cold-ratios", type=float, nargs="+", default=[0.15, 0.30])
    parser.add_argument("--intra-share", type=float, default=0.30)
    parser.add_argument("--audit-scores", action="store_true")
    parser.add_argument("--dense-graph-mode", choices=("compile", "piecewise"), default="compile")
    parser.add_argument("--mixed-seconds", type=float, default=60)
    parser.add_argument("--real-seconds", type=float, default=60)
    parser.add_argument("--real-load", type=float, default=0.7)
    parser.add_argument("--pilot-queries", type=int, default=80)
    parser.add_argument("--warm", type=float, default=8)
    parser.add_argument("--drain", type=float, default=20)
    args = parser.parse_args()
    if not 0 <= args.intra_share <= 0.5 or not all(0 <= r <= 1 for r in args.cold_ratios):
        parser.error("intra-share must be in [0, .5] and cold-ratios in [0, 1]")
    main(args)

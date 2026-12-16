# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Compare cold-prefix reservation on one CUDA GPU using a Qwen3.5 checkpoint.

Run python benchmarks/scoring/reserve_cold_prefixes.py --model Qwen/Qwen3.5-0.8B
Use an unquantized checkpoint for both BF16 and online FP8 quantization.
Top-1 measures agreement on synthetic inputs using label 0 minus label 1.
"""

import argparse
import math
import os
import random
from statistics import fmean
from time import perf_counter

import torch

LABELS = [32, 71, 128, 271]
BUCKETS = [16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096]
SEED = 20261216


def inputs(hot, seed):
    from vllm_gr.v1.scoring import ScoringRequest

    rng = random.Random(seed)

    def tokens(n):
        return [rng.randrange(200, 15000) for _ in range(n)]

    prefixes = [tokens(224) for _ in range(hot)]
    cold = tokens(2048)
    prime = [ScoringRequest(p + tokens(16), len(p)) for p in prefixes]
    prefixes.extend([cold] * (32 - hot))
    items = [ScoringRequest(p + tokens(80), len(p)) for p in prefixes]
    return prime, items, [224] * hot + [0] + [2048] * (31 - hot)


def measure(llm, work, reserve):
    prime, items, expected = work
    if not llm.reset_prefix_cache():
        raise RuntimeError("Prefix cache reset failed")
    llm.score_batch(prime, LABELS)
    torch.accelerator.synchronize()
    start = perf_counter()
    results = llm.score_batch(items, LABELS, reserve_cold_prefixes=reserve)
    torch.accelerator.synchronize()
    ms = (perf_counter() - start) * 1000
    cached = [r.cached_prefix_len for r in results]
    if cached != expected:
        raise RuntimeError(f"Unexpected prefix hits: {cached=} {expected=}")
    logits = [x for r in results for x in r.values]
    if len(logits) != len(items) * len(LABELS) or not all(map(math.isfinite, logits)):
        raise RuntimeError("Missing or non-finite logits")
    margins = [r.values[0] - r.values[1] for r in results]
    return ms, logits, margins.index(max(margins))


def compare(llm, name, hot, pairs):
    baseline, treatment, errors = [], [], []
    flips = 0
    for i in range(-4, pairs):
        work = inputs(hot, SEED + i)
        order = (True, False) if i % 2 else (False, True)
        runs = {flag: measure(llm, work, flag) for flag in order}
        if i < 0:
            continue
        a, x, top_a = runs[False]
        b, y, top_b = runs[True]
        baseline.append(a)
        treatment.append(b)
        errors.append(max(abs(u - v) for u, v in zip(x, y, strict=True)))
        flips += top_a != top_b
        print(
            f"{name} seed={SEED + i} order={'BA' if i % 2 else 'AB'} "
            f"base_ms={a:.4f} reserve_ms={b:.4f} top1={top_a}/{top_b} max_diff={errors[-1]:.6g}",
            flush=True,
        )
    a, b = fmean(baseline), fmean(treatment)
    print(
        f"{name} mean_base_ms={a:.4f} mean_reserve_ms={b:.4f} reduction={1 - b / a:.2%} "
        f"top1_agreement={pairs - flips}/{pairs} max_diff={max(errors):.6g}",
        flush=True,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--pairs", type=int, default=24)
    parser.add_argument("--quantization", choices=["fp8", "bf16"], default="bf16")
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    os.environ.update(VLLM_USE_V2_MODEL_RUNNER="1", VLLM_ENABLE_V1_MULTIPROCESSING="0")
    import vllm

    from vllm_gr import GRLLM

    print(
        f"{args} torch={torch.__version__} vllm={vllm.__version__} gpu={torch.cuda.get_device_name()}"
    )
    gr = dict(
        beam_width=None,
        candidate_width=None,
        prefill_graph_enabled=False,
        scoring_gdn_slots=128,
        scoring_gdn_cache_mode="state",
        scoring_token_buckets=BUCKETS,
        scoring_graph_mode="full",
    )
    with GRLLM(
        model=args.model,
        gr=gr,
        dtype="bfloat16",
        quantization="fp8" if args.quantization == "fp8" else None,
        max_model_len=4096,
        max_num_batched_tokens=4096,
        max_num_seqs=64,
        block_size=16,
        kv_cache_memory_bytes=8 * 1024**3,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        attention_backend="FLASH_ATTN",
        mamba_cache_mode="align",
        language_model_only=True,
        skip_tokenizer_init=True,
        async_scheduling=False,
        logprobs_mode="raw_logits",
        additional_config={"gdn_prefill_backend": "triton"},
        seed=SEED,
    ) as llm:
        compare(llm, "one80", 31, args.pairs)
        # The control has 12 rows sharing one cold prefix, including 11 followers.
        compare(llm, "control", 20, args.pairs)


if __name__ == "__main__":
    main()

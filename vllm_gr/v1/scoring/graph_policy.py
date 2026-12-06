# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Configure the packed token bucket plan for Native Scoring."""

from copy import deepcopy
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.engine.arg_utils import EngineArgs

    from vllm_gr.config import GRConfig


def configure_scoring_graphs(native_args: "EngineArgs", gr: "GRConfig") -> None:
    buckets = gr.deployment.scoring_token_buckets
    if buckets is None:
        return
    if gr.beam_max_width is not None:
        raise ValueError("gr.scoring_token_buckets requires Beam disabled")
    if native_args.enforce_eager:
        if gr.deployment.scoring_graph_warmup_shapes is not None:
            raise ValueError("Scoring graph warmup requires enforce_eager=False")
        return

    from vllm.config import CompilationConfig
    from vllm.config.compilation import CompilationMode, CUDAGraphMode

    compilation = deepcopy(native_args.compilation_config) or CompilationConfig()
    if (
        compilation.cudagraph_capture_sizes is not None
        or compilation.max_cudagraph_capture_size is not None
    ):
        raise ValueError("Set CUDA graph sizes with gr.scoring_token_buckets for Native Scoring")

    if gr.deployment.scoring_graph_mode == "full":
        if compilation.cudagraph_mode not in (None, CUDAGraphMode.NONE):
            raise ValueError("Full Scoring graphs manage capture independently of native graphs")
        # V2 still prepares the real prefill metadata. GR owns capture and replay
        # because the native full graph manager only captures GDN decode shapes.
        # Full scoring uses the native Triton GDN path for fixed chunk grids.
        additional = dict(getattr(native_args, "additional_config", None) or {})
        if additional.get("gdn_prefill_backend", "auto") == "auto":
            additional["gdn_prefill_backend"] = "triton"
        native_args.additional_config = additional
        if compilation.mode is None:
            compilation.mode = CompilationMode.NONE
        compilation.cudagraph_mode = CUDAGraphMode.NONE
        native_args.compilation_config = compilation
        return

    if gr.deployment.scoring_graph_mode == "compile":
        # Decouple TorchInductor operator fusion from fixed-bucket CUDA graphs:
        # keep dynamic-shape VLLM_COMPILE fusion enabled without bucket padding.
        compilation.mode = CompilationMode.VLLM_COMPILE
        compilation.cudagraph_mode = CUDAGraphMode.NONE
        native_args.compilation_config = compilation
        return

    if compilation.cudagraph_mode not in (None, CUDAGraphMode.PIECEWISE):
        raise ValueError("gr.scoring_graph_mode=piecewise requires PIECEWISE native graphs")

    # Native setup filters the sizes against the worker capacity and warms
    # the graph cache before accepting requests.
    compilation.cudagraph_mode = CUDAGraphMode.PIECEWISE
    compilation.cudagraph_capture_sizes = list(buckets)
    native_args.compilation_config = compilation


def scoring_graph_token_cap(config) -> int | None:
    from vllm.config.compilation import CUDAGraphMode

    from vllm_gr.config import GRConfig

    settings = GRConfig.from_vllm_config(config).deployment
    # A bucket boundary only limits batching when it guarantees replay.
    if settings.scoring_token_buckets is None or settings.scoring_graph_exact_tokens:
        return None
    if settings.scoring_graph_mode == "full":
        if config.model_config.enforce_eager:
            return None
        scheduler = config.scheduler_config
        cap = max(
            (
                size
                for size in settings.scoring_token_buckets
                if size <= scheduler.max_num_batched_tokens
            ),
            default=0,
        )
        if not cap:
            raise ValueError("Full Scoring needs a token bucket within max_num_batched_tokens")
        if not scheduler.enable_chunked_prefill and cap < config.model_config.max_model_len:
            raise ValueError(
                "Full Scoring needs chunked prefill when the largest bucket "
                "cannot fit max_model_len"
            )
        return cap
    compilation = config.compilation_config
    if compilation.cudagraph_mode != CUDAGraphMode.PIECEWISE:
        return None
    return max(compilation.cudagraph_capture_sizes or (), default=None)

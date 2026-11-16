# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CUDA Graph capture and replay for request-local Radix Beam selection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from vllm_gr.v1.worker.cudagraph_capture import is_recoverable_capture_error

if TYPE_CHECKING:
    from vllm_gr.ops.cuda.beam_radix_topk import BeamRadixScratch


_InputSignature = tuple[int, torch.Size, tuple[int, ...], torch.dtype, torch.device]


def _input_signature(tensor: torch.Tensor) -> _InputSignature:
    return tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype, tensor.device


@dataclass(frozen=True, slots=True)
class BeamRadixSelectionGraph:
    """A startup capture bound to one persistent candidate workspace row."""

    graph: torch.cuda.CUDAGraph
    inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    scratch: BeamRadixScratch
    _input_signatures: tuple[_InputSignature, ...] = field(init=False)

    def __post_init__(self) -> None:
        parents, scores, mask = self.inputs
        # Keep the captured storage alive independently of changes to caller tensor metadata.
        inputs = (parents.detach(), scores.detach(), mask.detach())
        object.__setattr__(self, "inputs", inputs)
        object.__setattr__(self, "_input_signatures", tuple(map(_input_signature, inputs)))

    @classmethod
    def capture(
        cls,
        parent_scores: torch.Tensor,
        local_scores: torch.Tensor,
        candidate_mask: torch.Tensor,
        scratch: BeamRadixScratch,
    ) -> BeamRadixSelectionGraph | None:
        from vllm_gr.ops.cuda.beam_radix_topk import beam_radix_topk_out

        beam_width, candidate_width = local_scores.shape
        device = local_scores.device
        inputs = (parent_scores, local_scores, candidate_mask)
        args = (*inputs, 1, beam_width, candidate_width, beam_width, scratch)
        stream = torch.cuda.current_stream(device)
        side = torch.cuda.Stream(device=device)  # type: ignore[no-untyped-call]
        side.wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(side):
            # The startup workspace has no live candidates. An empty mask
            # warms compilation without reading the uninitialized scores.
            candidate_mask.zero_()
            beam_radix_topk_out(*args, mask_invalid_indices=True)
            try:
                with torch.cuda.graph(graph, stream=side):
                    beam_radix_topk_out(*args, mask_invalid_indices=True)
            except RuntimeError as error:
                if not is_recoverable_capture_error(error):
                    raise
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "Radix selection capture did not leave capture mode"
                    ) from error
                torch.accelerator.synchronize(device)
                return None
        stream.wait_stream(side)
        return cls(graph, inputs, scratch)

    def replay(
        self,
        parent_scores: torch.Tensor,
        local_scores: torch.Tensor,
        candidate_mask: torch.Tensor,
        *,
        selection_width: int,
    ) -> tuple[torch.Tensor, torch.Tensor, int] | None:
        if (
            selection_width != self.scratch.scores.shape[1]
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        if any(
            _input_signature(live) != bound
            for live, bound in zip(
                (parent_scores, local_scores, candidate_mask), self._input_signatures, strict=True
            )
        ):
            return None
        self.graph.replay()
        return self.scratch.scores, self.scratch.indices, selection_width

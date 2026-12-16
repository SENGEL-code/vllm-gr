# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Request and result for scoring the next token of a complete prompt."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast

ScoringOutputType = Literal["raw_logits", "logprobs"]
SCORING_ARGS_KEY = "vllm_gr_native_scoring"
SCORING_GROUP_KEY = "vllm_gr_scoring_group"


@dataclass(frozen=True)
class ScoringRequest:
    """Complete tokenized prompt and exclusive prefix-cache boundary.

    The boundary caps both reuse and publication of shared cache. Zero keeps
    this request's working KV and recurrent state private.
    """

    input_ids: Sequence[int]
    cacheable_prefix_len: int = 0


@dataclass(frozen=True)
class ScoringResult:
    """Values in requested token order and the actual reused prefix length."""

    values: tuple[float, ...]
    cached_prefix_len: int


def validate_token_ids(ids: Sequence[int], vocab_size: int, name: str) -> list[int]:
    tokens = ids if isinstance(ids, list) else list(ids)
    if (
        not tokens
        or set(map(type, tokens)) != {int}
        or min(tokens) < 0
        or max(tokens) >= vocab_size
    ):
        raise ValueError(f"{name} must contain valid token IDs")
    return tokens


def parse_scoring_args(
    extra_args: Mapping[str, object] | None, num_prompt_tokens: int
) -> tuple[int, ScoringOutputType] | None:
    if not extra_args or SCORING_ARGS_KEY not in extra_args:
        return None

    config = extra_args[SCORING_ARGS_KEY]
    if not isinstance(config, dict) or config.keys() != {"cacheable_prefix_len", "output_type"}:
        raise ValueError("Invalid native scoring arguments")

    boundary = config["cacheable_prefix_len"]
    if type(boundary) is not int or not 0 <= boundary <= num_prompt_tokens:
        raise ValueError("cacheable_prefix_len must be in [0, len(input_ids)]")

    output_type = config["output_type"]
    if output_type not in ("raw_logits", "logprobs"):
        raise ValueError("output_type must be raw_logits or logprobs")

    return boundary, cast(ScoringOutputType, output_type)

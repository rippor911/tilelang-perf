#!/usr/bin/env python3
"""Pure-Python metrics for Fused MoE GEMM profiling.

The fused MLP computes gate, up, and down GEMMs. Each multiply-add counts as
2 FLOPs, so the useful work for valid tokens is:

    3 GEMMs * 2 FLOPs * token_count * d_hidden * d_expert

This module intentionally has no torch/tilelang dependency.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from typing import Iterable, Sequence


def _check_non_negative_int(name: str, value: int) -> int:
    if not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _check_positive_number(name: str, value: float) -> float:
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return value


def align_up(value: int, alignment: int = 128) -> int:
    """Round a non-negative token count up to an M-aligned token count."""
    _check_non_negative_int("value", value)
    _check_positive_number("alignment", alignment)
    if value == 0:
        return 0
    return int(math.ceil(value / alignment) * alignment)


def useful_flops(valid_tokens: int, d_hidden: int, d_expert: int) -> int:
    """Effective FLOPs for gate/up/down GEMMs over valid routed tokens."""
    _check_non_negative_int("valid_tokens", valid_tokens)
    _check_non_negative_int("d_hidden", d_hidden)
    _check_non_negative_int("d_expert", d_expert)
    return 6 * valid_tokens * d_hidden * d_expert


def padded_flops(padded_tokens: int, d_hidden: int, d_expert: int) -> int:
    """Executed GEMM FLOPs if padded routed rows are included."""
    _check_non_negative_int("padded_tokens", padded_tokens)
    _check_non_negative_int("d_hidden", d_hidden)
    _check_non_negative_int("d_expert", d_expert)
    return 6 * padded_tokens * d_hidden * d_expert


def useful_tflops(flops: int, latency_ms: float) -> float:
    """Convert FLOPs and milliseconds to TFLOP/s."""
    _check_non_negative_int("flops", flops)
    _check_positive_number("latency_ms", latency_ms)
    return flops / (latency_ms * 1.0e9)


def padding_ratio(valid_tokens: int, padded_tokens: int) -> float:
    """Return padded/valid token ratio.

    A value of 1.0 means no padding. Infinite means only padded rows exist.
    """
    _check_non_negative_int("valid_tokens", valid_tokens)
    _check_non_negative_int("padded_tokens", padded_tokens)
    if padded_tokens < valid_tokens:
        raise ValueError("padded_tokens must be >= valid_tokens")
    if valid_tokens == 0:
        return 0.0 if padded_tokens == 0 else math.inf
    return padded_tokens / valid_tokens


def padding_waste_ratio(valid_tokens: int, padded_tokens: int) -> float:
    """Return the fraction of padded rows that are not useful work."""
    _check_non_negative_int("valid_tokens", valid_tokens)
    _check_non_negative_int("padded_tokens", padded_tokens)
    if padded_tokens < valid_tokens:
        raise ValueError("padded_tokens must be >= valid_tokens")
    if padded_tokens == 0:
        return 0.0
    return (padded_tokens - valid_tokens) / padded_tokens


def _as_int_list(group_sizes: Iterable[int]) -> list[int]:
    result = []
    for index, value in enumerate(group_sizes):
        if not isinstance(value, int):
            raise TypeError(f"group_sizes[{index}] must be an int, got {type(value).__name__}")
        if value < 0:
            raise ValueError(f"group_sizes[{index}] must be >= 0, got {value}")
        result.append(value)
    return result


def expert_group_metrics(group_sizes: Iterable[int], block_m: int = 128) -> dict:
    """Summarize valid tokens, M padding, empty experts, and load imbalance."""
    sizes = _as_int_list(group_sizes)
    _check_positive_number("block_m", block_m)

    padded_per_expert = [align_up(size, int(block_m)) for size in sizes]
    valid_total = sum(sizes)
    padded_total = sum(padded_per_expert)
    expert_count = len(sizes)
    empty_experts = sum(1 for size in sizes if size == 0)

    if expert_count:
        avg_tokens = valid_total / expert_count
        max_tokens = max(sizes)
        min_tokens = min(sizes)
    else:
        avg_tokens = 0.0
        max_tokens = 0
        min_tokens = 0

    if expert_count > 1:
        stdev_tokens = statistics.pstdev(sizes)
    else:
        stdev_tokens = 0.0

    imbalance_ratio = (max_tokens / avg_tokens) if avg_tokens else 0.0
    load_cv = (stdev_tokens / avg_tokens) if avg_tokens else 0.0

    return {
        "expert_count": expert_count,
        "block_m": int(block_m),
        "group_sizes": sizes,
        "padded_per_expert": padded_per_expert,
        "valid_tokens": valid_total,
        "padded_tokens": padded_total,
        "padding_tokens": padded_total - valid_total,
        "empty_experts": empty_experts,
        "max_tokens": max_tokens,
        "min_tokens": min_tokens,
        "avg_tokens": avg_tokens,
        "stdev_tokens": stdev_tokens,
        "imbalance_ratio": imbalance_ratio,
        "load_cv": load_cv,
        "padding_ratio": padding_ratio(valid_total, padded_total),
        "padding_waste_ratio": padding_waste_ratio(valid_total, padded_total),
    }


def estimate_bytes(
    valid_tokens: int,
    padded_tokens: int,
    d_hidden: int,
    d_expert: int,
    n_experts: int,
    dtype_bytes: int = 2,
    metadata_index_bytes: int = 4,
) -> dict:
    """Estimate theoretical bytes touched by the routed fused MLP path."""
    _check_non_negative_int("valid_tokens", valid_tokens)
    _check_non_negative_int("padded_tokens", padded_tokens)
    _check_non_negative_int("d_hidden", d_hidden)
    _check_non_negative_int("d_expert", d_expert)
    _check_non_negative_int("n_experts", n_experts)
    _check_positive_number("dtype_bytes", dtype_bytes)
    _check_positive_number("metadata_index_bytes", metadata_index_bytes)
    if padded_tokens < valid_tokens:
        raise ValueError("padded_tokens must be >= valid_tokens")

    input_bytes = valid_tokens * d_hidden * dtype_bytes
    weights_bytes = 3 * n_experts * d_hidden * d_expert * dtype_bytes
    routed_weights_bytes = valid_tokens * dtype_bytes
    workspace_bytes = padded_tokens * d_expert * dtype_bytes
    output_bytes = valid_tokens * d_hidden * dtype_bytes
    metadata_bytes = (3 * n_experts + max(1, math.ceil(padded_tokens / 128))) * metadata_index_bytes

    total = (
        input_bytes
        + weights_bytes
        + routed_weights_bytes
        + workspace_bytes
        + output_bytes
        + metadata_bytes
    )
    return {
        "input_bytes": input_bytes,
        "weights_bytes": weights_bytes,
        "routed_expert_weights_bytes": routed_weights_bytes,
        "workspace_bytes": workspace_bytes,
        "output_bytes": output_bytes,
        "metadata_bytes": metadata_bytes,
        "total_bytes": total,
        "dtype_bytes": dtype_bytes,
    }


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile for small benchmark sample lists."""
    if not values:
        raise ValueError("values must not be empty")
    if not 0 <= q <= 100:
        raise ValueError("q must be between 0 and 100")
    ordered = sorted(values)
    index = int(math.ceil((q / 100.0) * len(ordered))) - 1
    index = min(max(index, 0), len(ordered) - 1)
    return ordered[index]


def latency_summary(latencies_ms: Sequence[float]) -> dict:
    """Return common latency statistics in milliseconds."""
    values = [float(v) for v in latencies_ms]
    if not values:
        raise ValueError("latencies_ms must not be empty")
    mean = statistics.fmean(values)
    stdev = statistics.pstdev(values) if len(values) > 1 else 0.0
    return {
        "count": len(values),
        "mean_ms": mean,
        "median_ms": statistics.median(values),
        "min_ms": min(values),
        "max_ms": max(values),
        "p50_ms": percentile(values, 50),
        "p90_ms": percentile(values, 90),
        "stdev_ms": stdev,
        "cv": (stdev / mean) if mean else 0.0,
    }


def _parse_group_sizes(raw: str) -> list[int]:
    try:
        return [int(part.strip()) for part in raw.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid comma-separated integer list: {raw}") from exc


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compute pure-Python Fused MoE profiling metrics.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    flops = subparsers.add_parser("flops", help="Compute useful/padded FLOPs and TFLOP/s.")
    flops.add_argument("--valid-tokens", type=int, required=True)
    flops.add_argument("--padded-tokens", type=int, required=True)
    flops.add_argument("--d-hidden", type=int, required=True)
    flops.add_argument("--d-expert", type=int, required=True)
    flops.add_argument("--latency-ms", type=float)

    groups = subparsers.add_parser("groups", help="Summarize per-expert group sizes.")
    groups.add_argument("--group-sizes", type=_parse_group_sizes, required=True)
    groups.add_argument("--block-m", type=int, default=128)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "flops":
            useful = useful_flops(args.valid_tokens, args.d_hidden, args.d_expert)
            padded = padded_flops(args.padded_tokens, args.d_hidden, args.d_expert)
            payload = {
                "useful_flops": useful,
                "padded_flops": padded,
                "padding_ratio": padding_ratio(args.valid_tokens, args.padded_tokens),
                "padding_waste_ratio": padding_waste_ratio(args.valid_tokens, args.padded_tokens),
            }
            if args.latency_ms is not None:
                payload["useful_tflops"] = useful_tflops(useful, args.latency_ms)
                payload["padded_tflops"] = useful_tflops(padded, args.latency_ms)
        elif args.command == "groups":
            payload = expert_group_metrics(args.group_sizes, args.block_m)
        else:
            parser.error(f"unknown command: {args.command}")
            return 2
    except (TypeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Profile the public Fused MoE sample without modifying official files."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import env_check  # type: ignore
    import metrics  # type: ignore
    import result_io  # type: ignore
    import static_audit  # type: ignore
else:
    from . import env_check, metrics, result_io, static_audit


def repo_root() -> Path:
    root = env_check.find_git_root(Path.cwd()) or env_check.find_git_root(Path(__file__).resolve())
    return root or Path.cwd()


def load_configs(config_file: Path, case_type: str) -> list[dict]:
    with config_file.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    cases = payload.get(case_type, [])
    if not isinstance(cases, list):
        raise ValueError(f"{config_file}: {case_type} must be a list")
    return cases


def case_id(case_type: str, index: int, cfg: dict) -> str:
    return (
        f"{case_type}_{index}"
        f"_dh{cfg.get('dhidden')}"
        f"_de{cfg.get('dexpert')}"
        f"_e{cfg.get('nroutedexperts')}"
        f"_k{cfg.get('nexpertspertoken')}"
        f"_bs{cfg.get('bs')}"
        f"_s{cfg.get('seqlen')}"
    )


def inspect_official_benchmark(root: Path) -> dict:
    path = root / "race_tests/moe/fusedmoe_benchmark.py"
    if not path.exists():
        return {"exists": False, "error": "official benchmark file is missing"}
    audit = static_audit.audit(root)
    benchmark_locations = audit["locations"]["fusedmoe_benchmark"]
    return {
        "exists": True,
        "path": str(path.relative_to(root)),
        "locations": benchmark_locations,
        "has_run_moe_test": "def run_moe_test" in path.read_text(encoding="utf-8", errors="replace"),
        "has_custom_kernel": "def custom_kernel" in path.read_text(encoding="utf-8", errors="replace"),
    }


def _write_records(output_dir: Path, jsonl_name: str, csv_name: str, records: list[dict]) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / jsonl_name
    csv_path = output_dir / csv_name
    result_io.write_jsonl(jsonl_path, records)
    result_io.write_csv(csv_path, [result_io.flatten_record(record) for record in records])
    return jsonl_path, csv_path


def _write_markdown(output_dir: Path, mode: str, records: list[dict]) -> Path:
    name = "diagnostic_report.md" if mode == "diagnostic-stage" else "sample_report.md"
    path = output_dir / name
    lines = ["# MoE Sample Profile Report", ""]
    lines.append(f"- mode: {mode}")
    lines.append("- comparison: not performed")
    if mode == "diagnostic-stage":
        lines.append("- diagnostic_only: true")
    lines.append("")

    for record in records:
        if record.get("record_type") == "group_metrics":
            lines.extend(
                [
                    f"## Group Metrics {record.get('case_id', '')}".rstrip(),
                    "",
                    f"- status: {record.get('status')}",
                    f"- seed: {record.get('seed')}",
                    f"- expected_routed_tokens: {record.get('expected_routed_tokens')}",
                    f"- observed_routed_tokens: {record.get('observed_routed_tokens')}",
                    f"- token_count_consistent: {record.get('token_count_consistent')}",
                    f"- group_sizes: {record.get('group_sizes')}",
                    f"- empty_experts: {record.get('empty_experts')}",
                    f"- max/min/mean/std: {record.get('max_tokens')}/{record.get('min_tokens')}/{record.get('mean_tokens')}/{record.get('std_tokens')}",
                    f"- imbalance_ratio: {record.get('imbalance_ratio')}",
                    f"- padded_tokens: {record.get('padded_tokens')}",
                    f"- padding_ratio: {record.get('padding_ratio')}",
                    f"- padding_waste_ratio: {record.get('padding_waste_ratio')}",
                    f"- same_case_config_seed_input_weights: {record.get('same_case_config_seed_input_weights')}",
                ]
            )
            if record.get("invalid_reason"):
                lines.append(f"- invalid_reason: {record.get('invalid_reason')}")
            lines.append("")
        elif record.get("record_type") == "summary":
            lines.extend(
                [
                    f"## Summary {record.get('case_id', '')}".rstrip(),
                    "",
                    f"- status: {record.get('status', 'valid')}",
                    f"- median_ms: {record.get('median_ms')}",
                    f"- mean_ms: {record.get('mean_ms')}",
                    f"- cv: {record.get('cv')}",
                    f"- useful_tflops: {record.get('useful_tflops')}",
                    f"- padded_tflops: {record.get('padded_tflops')}",
                    f"- padding_ratio: {record.get('padding_ratio')}",
                    "",
                ]
            )
        elif record.get("record_type") == "diagnostic_stage":
            lines.append(
                f"- diagnostic_stage case={record.get('case_id')} stage={record.get('stage')} "
                f"repeat={record.get('repeat')} latency_ms={record.get('latency_ms')} diagnostic_only=true"
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def group_metrics_from_counts(
    group_sizes: Sequence[int],
    block_m: int = 128,
    *,
    cfg: dict | None = None,
) -> dict:
    group_metrics = metrics.expert_group_metrics([int(size) for size in group_sizes], block_m=block_m)
    expected_routed_tokens = None
    seed = None
    if cfg is not None:
        seed = cfg.get("seed")
        expected_routed_tokens = int(cfg["bs"]) * int(cfg["seqlen"]) * int(cfg["nexpertspertoken"])
    observed_routed_tokens = group_metrics["valid_tokens"]
    token_count_consistent = expected_routed_tokens is None or observed_routed_tokens == expected_routed_tokens

    payload = {
        "seed": seed,
        "group_sizes": group_metrics["group_sizes"],
        "expert_token_counts": group_metrics["group_sizes"],
        "expected_routed_tokens": expected_routed_tokens,
        "observed_routed_tokens": observed_routed_tokens,
        "token_count_consistent": token_count_consistent,
        "status": "valid" if token_count_consistent else "invalid",
        "padding_conclusion_trusted": token_count_consistent,
        "empty_experts": group_metrics["empty_experts"],
        "max_tokens": group_metrics["max_tokens"],
        "min_tokens": group_metrics["min_tokens"],
        "mean_tokens": group_metrics["avg_tokens"],
        "std_tokens": group_metrics["stdev_tokens"],
        "imbalance_ratio": group_metrics["imbalance_ratio"],
        "padded_per_expert": group_metrics["padded_per_expert"],
        "valid_tokens": group_metrics["valid_tokens"],
        "padding_tokens": group_metrics["padding_tokens"],
        "padding_block_m": group_metrics["block_m"],
        "same_case_config_seed_input_weights": True,
        "same_case_note": "group_sizes are collected from the same generated data tuple used for the measured case: same config, seed, input tensor, and weights",
    }
    if token_count_consistent:
        payload.update(
            {
                "padded_tokens": group_metrics["padded_tokens"],
                "padding_ratio": group_metrics["padding_ratio"],
                "padding_waste_ratio": group_metrics["padding_waste_ratio"],
            }
        )
    else:
        payload.update(
            {
                "padded_tokens": None,
                "padding_tokens": None,
                "padding_ratio": None,
                "padding_waste_ratio": None,
                "invalid_reason": "observed_routed_tokens does not match expected_routed_tokens; padding conclusion is not trusted",
            }
        )
    return payload


def _require_torch_cuda():
    try:
        import torch  # type: ignore
    except Exception as exc:
        raise RuntimeError(f"torch is required for profiling but could not be imported: {exc}") from exc
    if not hasattr(torch, "cuda") or not callable(getattr(torch.cuda, "is_available", None)):
        raise RuntimeError("torch.cuda is not available; use --dry-run on WSL")
    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is false; use --dry-run on WSL")
    if not hasattr(torch.cuda, "Event"):
        raise RuntimeError("torch.cuda.Event is not available; cannot use GPU event timing")
    return torch


def _import_sample_module(root: Path):
    moe_dir = root / "race_tests/moe"
    sys.path.insert(0, str(moe_dir))
    try:
        return importlib.import_module("fusedmoe_benchmark")
    finally:
        try:
            sys.path.remove(str(moe_dir))
        except ValueError:
            pass


def collect_group_metrics(torch, bench, data, cfg: dict) -> dict:
    input_tensor, weights, sample_config = data
    gate = bench.MoEGate(sample_config, weights).to(input_tensor.device)
    with torch.no_grad():
        expert_indices, _ = gate(input_tensor)
        flat_expert_indices = expert_indices.reshape(-1)
        counts_tensor = flat_expert_indices.bincount(minlength=sample_config["n_routed_experts"])
        group_sizes = [int(value) for value in counts_tensor.detach().cpu().tolist()]
    payload = group_metrics_from_counts(group_sizes, block_m=128, cfg=cfg)
    payload.update(
        {
            "record_type": "group_metrics",
            "metric_source": "instrumented_router_bincount",
            "diagnostic_only": False,
            "official_benchmark_latency": False,
        }
    )
    return payload


def _compute_case_metrics(cfg: dict, latency_ms: float, group_metrics: dict | None = None) -> dict:
    if group_metrics is None:
        valid_tokens = int(cfg["bs"]) * int(cfg["seqlen"]) * int(cfg["nexpertspertoken"])
        padded_tokens = metrics.align_up(valid_tokens, 128)
        metric_source = "config_fallback_no_group_metrics"
        padding_payload = {
            "valid_tokens": valid_tokens,
            "padded_tokens": padded_tokens,
            "padding_ratio": metrics.padding_ratio(valid_tokens, padded_tokens),
            "padding_waste_ratio": metrics.padding_waste_ratio(valid_tokens, padded_tokens),
        }
    else:
        if group_metrics.get("status") == "invalid":
            return {
                "status": "invalid",
                "metric_source": group_metrics.get("metric_source", "instrumented_group_metrics"),
                "seed": group_metrics.get("seed"),
                "group_sizes": group_metrics.get("group_sizes"),
                "expected_routed_tokens": group_metrics.get("expected_routed_tokens"),
                "observed_routed_tokens": group_metrics.get("observed_routed_tokens"),
                "token_count_consistent": False,
                "padding_conclusion_trusted": False,
                "invalid_reason": group_metrics.get("invalid_reason"),
            }
        valid_tokens = int(group_metrics["valid_tokens"])
        padded_tokens = int(group_metrics["padded_tokens"])
        metric_source = group_metrics.get("metric_source", "instrumented_group_metrics")
        padding_payload = {
            key: group_metrics[key]
            for key in [
                "expert_token_counts",
                "group_sizes",
                "seed",
                "expected_routed_tokens",
                "observed_routed_tokens",
                "token_count_consistent",
                "padding_conclusion_trusted",
                "same_case_config_seed_input_weights",
                "empty_experts",
                "max_tokens",
                "min_tokens",
                "mean_tokens",
                "std_tokens",
                "imbalance_ratio",
                "padded_per_expert",
                "valid_tokens",
                "padded_tokens",
                "padding_tokens",
                "padding_ratio",
                "padding_waste_ratio",
                "padding_block_m",
            ]
            if key in group_metrics
        }
    useful = metrics.useful_flops(valid_tokens, int(cfg["dhidden"]), int(cfg["dexpert"]))
    padded = metrics.padded_flops(padded_tokens, int(cfg["dhidden"]), int(cfg["dexpert"]))
    payload = {
        **padding_payload,
        "metric_source": metric_source,
        "useful_flops": useful,
        "padded_flops": padded,
        "useful_tflops": metrics.useful_tflops(useful, latency_ms),
        "padded_tflops": metrics.useful_tflops(padded, latency_ms),
    }
    return payload


def _validate_timing_args(args: argparse.Namespace) -> None:
    if args.warmup < 0:
        raise ValueError("--warmup must be >= 0")
    if args.iterations <= 0:
        raise ValueError("--iterations must be > 0")
    if args.repeat <= 0:
        raise ValueError("--repeat must be > 0")


def _tilelang_cache_info(args: argparse.Namespace) -> dict:
    cache_dir = Path.home() / ".tilelang" / "cache"
    return {
        "tilelang_cache_cleared": bool(args.tilelang_cache_cleared),
        "tilelang_cache_dir": str(cache_dir),
        "tilelang_cache_exists_at_start": cache_dir.exists(),
        "observed_compile_log": bool(args.observed_compile_log),
        "compile_log_source": "cli" if args.observed_compile_log else "not_observed_by_profile_sample",
    }


def _probe_device_profiler(torch) -> dict:
    try:
        from torch.profiler import ProfilerActivity, profile  # type: ignore
    except Exception as exc:
        return {
            "record_type": "profiler_probe",
            "torch_profiler_importable": False,
            "device_profiler_working": False,
            "device_profiler_error": f"{type(exc).__name__}: {exc}",
        }
    try:
        a = torch.ones((16,), device="cuda", dtype=torch.float32)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            _ = a + 1.0
            torch.cuda.synchronize()
        device_time_us = 0.0
        for event in prof.key_averages():
            device_time_us += float(getattr(event, "cuda_time_total", 0.0) or getattr(event, "device_time_total", 0.0) or 0.0)
        return {
            "record_type": "profiler_probe",
            "torch_profiler_importable": True,
            "device_profiler_working": device_time_us > 0.0,
            "device_profiler_time_us": device_time_us,
            "device_profiler_error": None if device_time_us > 0.0 else "profiler produced zero device kernel time",
        }
    except Exception as exc:
        return {
            "record_type": "profiler_probe",
            "torch_profiler_importable": True,
            "device_profiler_working": False,
            "device_profiler_error": f"{type(exc).__name__}: {exc}",
        }


def run_whole_call(root: Path, cfg: dict, args: argparse.Namespace) -> list[dict]:
    torch = _require_torch_cuda()
    bench = _import_sample_module(root)
    records: list[dict] = [_probe_device_profiler(torch)]

    data = bench.generate_input(**cfg)
    group_metrics = collect_group_metrics(torch, bench, data, cfg)
    records.append(group_metrics)

    torch.cuda.synchronize()
    cold_start = time.perf_counter()
    _ = bench.custom_kernel(bench.clone_data(data))
    torch.cuda.synchronize()
    cold_ms = (time.perf_counter() - cold_start) * 1000.0
    records.append(
        {
            "record_type": "first_call",
            "latency_ms": cold_ms,
            "official_benchmark_latency": False,
            "note": "first call is not steady-state latency; without explicit cache clear this is not compile_time",
            **_tilelang_cache_info(args),
        }
    )

    for _ in range(args.warmup):
        _ = bench.custom_kernel(bench.clone_data(data))
    torch.cuda.synchronize()

    latencies = []
    for repeat_index in range(args.repeat):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        for _ in range(args.iterations):
            _ = bench.custom_kernel(bench.clone_data(data))
        end_event.record()
        torch.cuda.synchronize()
        latency_ms = start_event.elapsed_time(end_event) / args.iterations
        latencies.append(latency_ms)
        records.append({"record_type": "iteration", "repeat": repeat_index, "latency_ms": latency_ms, "official_benchmark_latency": True})

    summary = metrics.latency_summary(latencies)
    summary.update(_compute_case_metrics(cfg, summary["median_ms"], group_metrics))
    records.append({"record_type": "summary", **summary})
    return records


def _event_measure(torch, fn) -> float:
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end))


def run_diagnostic_stage(root: Path, cfg: dict, args: argparse.Namespace) -> list[dict]:
    torch = _require_torch_cuda()
    bench = _import_sample_module(root)
    records: list[dict] = [_probe_device_profiler(torch)]

    data = bench.generate_input(**cfg)
    group_metrics = collect_group_metrics(torch, bench, data, cfg)
    group_metrics["diagnostic_only"] = True
    records.append(group_metrics)
    input_tensor, weights, sample_config = data
    routed_kernel = bench.RoutedMoEKernel(
        sample_config["d_hidden"],
        sample_config["d_expert"],
        sample_config["n_routed_experts"],
        group_sum=sample_config["batch_size"] * sample_config["seq_len"] * sample_config["n_experts_per_token"],
        group_count=sample_config["n_routed_experts"],
    )
    moe = bench.MoE(sample_config, routed_kernel, weights, padding_M=128)

    state: dict = {}

    def clone_input_preparation_stage():
        cloned_input, _, _ = bench.clone_data(data)
        state["input_tensor"] = cloned_input

    def router_stage():
        current_input = state.get("input_tensor", input_tensor)
        state["orig_shape"] = current_input.shape
        state["batch_size"], state["seq_len"], state["hidden_dim"] = current_input.shape
        state["expert_indices"], state["expert_scores"] = moe.gating_network(current_input)

    def sort_metadata_stage():
        flat_expert_indices = state["expert_indices"].view(-1)
        flat_expert_weights = state["expert_scores"].view(-1)
        state["flat_expert_indices"] = flat_expert_indices
        state["flat_expert_weights"] = flat_expert_weights
        current_input = state.get("input_tensor", input_tensor)
        state["x_flat"] = current_input.view(-1, state["hidden_dim"])
        state["idxs"] = flat_expert_indices.argsort()
        state["counts"] = flat_expert_indices.bincount(minlength=sample_config["n_routed_experts"]).cpu().numpy()
        state["tokens_per_expert"] = state["counts"].cumsum()
        state["token_idxs"] = state["idxs"] // sample_config["n_experts_per_token"]

    def stack_tokens_stage():
        for expert_id, end_idx in enumerate(state["tokens_per_expert"]):
            start_idx = 0 if expert_id == 0 else state["tokens_per_expert"][expert_id - 1]
            if start_idx == end_idx:
                continue
            exp_token_idxs = state["token_idxs"][start_idx:end_idx]
            expert_tokens = state["x_flat"][exp_token_idxs]
            moe.stacked_expert_tokens[start_idx:end_idx] = expert_tokens
            moe.stacked_expert_tokens_idxs[start_idx:end_idx] = exp_token_idxs
            moe.stacked_expert_weights[start_idx:end_idx] = state["flat_expert_weights"][state["idxs"][start_idx:end_idx]]

    def metadata_tensors_stage():
        counts = state["counts"]
        group_sizes = torch.tensor(counts, dtype=torch.int32, device=moe.device)
        group_offset = torch.tensor(state["tokens_per_expert"] - counts, dtype=torch.int32, device=moe.device)
        group_padded_offsets = [0 for _ in range(len(group_sizes))]
        for i in range(1, len(group_sizes)):
            group_padded_offsets[i] = group_padded_offsets[i - 1] + math.ceil((counts[i - 1] + 1) / moe.padding_M) * moe.padding_M
        block_token = 128
        m_blocks = (
            math.ceil(sample_config["batch_size"] * sample_config["seq_len"] * sample_config["n_experts_per_token"] / block_token)
            + sample_config["n_routed_experts"]
        )
        group_idx_for_bx = [0 for _ in range(m_blocks)]
        for bx in range(m_blocks):
            m_start_padded = bx * block_token
            for i in range(sample_config["n_routed_experts"]):
                if m_start_padded >= group_padded_offsets[i]:
                    group_idx_for_bx[bx] = i
        state["group_sizes"] = group_sizes
        state["group_offset"] = group_offset
        state["group_padded_offsets"] = torch.tensor(group_padded_offsets, dtype=torch.int32, device=moe.device)
        state["group_idx_for_bx"] = torch.tensor(group_idx_for_bx, dtype=torch.int32, device=moe.device)

    def tilelang_kernel_stage():
        moe.routed_kernel(
            moe.stacked_expert_tokens,
            moe.stacked_expert_w_gate,
            moe.stacked_expert_w_up,
            moe.stacked_expert_w_down,
            moe.stacked_expert_weights,
            state["group_sizes"],
            state["group_offset"],
            state["group_padded_offsets"],
            state["group_idx_for_bx"],
            moe.up_logits_routed,
            moe.expert_output_routed,
        )

    def scatter_reduce_stage():
        state["routed_output"] = torch.scatter_reduce(
            moe.expert_cache,
            0,
            moe.stacked_expert_tokens_idxs.view(-1, 1).repeat(1, state["x_flat"].shape[-1]),
            moe.expert_output_routed,
            reduce="sum",
        ).view(*state["orig_shape"])

    stages = [
        ("clone_input_preparation", clone_input_preparation_stage),
        ("router", router_stage),
        ("argsort_bincount_cpu_metadata", sort_metadata_stage),
        ("token_packing", stack_tokens_stage),
        ("group_metadata_construction", metadata_tensors_stage),
        ("tilelang_routed_kernel", tilelang_kernel_stage),
        ("scatter_reduce", scatter_reduce_stage),
    ]

    for _ in range(args.warmup):
        for _, fn in stages:
            fn()
        torch.cuda.synchronize()

    for repeat_index in range(args.repeat):
        for stage_name, fn in stages:
            latency_ms = _event_measure(torch, fn)
            records.append(
                {
                    "record_type": "diagnostic_stage",
                    "stage": stage_name,
                    "repeat": repeat_index,
                    "latency_ms": latency_ms,
                    "diagnostic_only": True,
                    "official_benchmark_latency": False,
                    "note": "diagnostic stage timing synchronizes between stages and is not an official benchmark",
                }
            )
    return records


def _torch_profiler_importable() -> bool:
    try:
        import torch.profiler  # type: ignore  # noqa: F401

        return True
    except Exception:
        return False


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Profile the public race_tests/moe sample without modifying it.")
    parser.add_argument("--dry-run", action="store_true", help="Inspect inputs and write SKIP records without GPU execution.")
    parser.add_argument("--mode", choices=["whole-call", "diagnostic-stage"], default="whole-call")
    parser.add_argument("--config-file", default="race_tests/moe/moe_test_configs.json")
    parser.add_argument("--case-type", choices=["functional", "performance"], default="performance")
    parser.add_argument("--case-index", type=int, help="Only run one case index from the selected case type.")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--output-dir", default="artifacts/moe_perf/sample_profile")
    parser.add_argument("--jsonl-name", default="profile_sample.jsonl")
    parser.add_argument("--csv-name", default="profile_sample.csv")
    parser.add_argument("--use-torch-profiler", action="store_true", help="Detect and optionally use torch.profiler if available.")
    parser.add_argument("--tilelang-cache-cleared", action="store_true", help="Record that the caller explicitly cleared TileLang cache before this run.")
    parser.add_argument("--observed-compile-log", action="store_true", help="Record that the caller observed TileLang compile logs for this run.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    root = repo_root()
    output_dir = root / args.output_dir

    try:
        _validate_timing_args(args)
        config_path = root / args.config_file
        cases = load_configs(config_path, args.case_type)
        if args.case_index is not None:
            if args.case_index < 0 or args.case_index >= len(cases):
                raise ValueError(f"--case-index {args.case_index} is out of range for {args.case_type}")
            selected = [(args.case_index, cases[args.case_index])]
        else:
            selected = list(enumerate(cases))

        benchmark_info = inspect_official_benchmark(root)
        env = env_check.collect_environment()
        common = {
            "tool": "profile_sample",
            "mode": args.mode,
            "benchmark_kind": "official" if args.mode == "whole-call" else "diagnostic",
            "diagnostic_only": args.mode == "diagnostic-stage",
            "dry_run": args.dry_run,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "repeat": args.repeat,
            "config_file": args.config_file,
            "config_path": str(config_path),
            "sample_working_directory": str(root / "race_tests/moe"),
            "torch_profiler_importable": _torch_profiler_importable(),
            "device_profiler_working": None,
            "mcprofiler_path": shutil.which("mcprofiler"),
            "git_branch": env["git"].get("branch"),
            "git_commit": env["git"].get("head"),
            "git_dirty": env["git"].get("dirty"),
            "repo_root": str(root),
        }
        records: list[dict] = [
            {
                "record_type": "environment",
                **common,
                "environment": env,
                "benchmark": benchmark_info,
            }
        ]

        for index, cfg in selected:
            cid = case_id(args.case_type, index, cfg)
            records.append({"record_type": "case_plan", **common, "case_id": cid, "case": cfg})
            if args.dry_run:
                records.append(
                    {
                        "record_type": "summary",
                        **common,
                        "case_id": cid,
                        "case": cfg,
                        "status": "SKIP",
                        "reason": "dry-run: no GPU kernel, TileLang compile, or sample execution was performed",
                    }
                )
                continue

            if args.mode == "whole-call":
                case_records = run_whole_call(root, cfg, args)
            else:
                case_records = run_diagnostic_stage(root, cfg, args)
            for record in case_records:
                record.update(common)
                record["case_id"] = cid
                record["case"] = cfg
                records.append(record)

        jsonl_path, csv_path = _write_records(output_dir, args.jsonl_name, args.csv_name, records)
        md_path = _write_markdown(output_dir, args.mode, records)
        print(f"PASS wrote {jsonl_path}")
        print(f"PASS wrote {csv_path}")
        print(f"PASS wrote {md_path}")
        print(f"INFO config_path={config_path}")
        print(f"INFO sample_working_directory={root / 'race_tests/moe'}")
        print(f"INFO warmup={args.warmup} iterations={args.iterations} repeat={args.repeat} source=cli/default")
        if args.dry_run:
            print("SKIP dry-run only; no C500 kernel or GPU benchmark was executed")
            print(f"SKIP planned_cases={len(selected)} reason=dry-run")
        return 0
    except Exception as exc:
        print(f"ERROR: profile_sample failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

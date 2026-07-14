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


def _compute_case_metrics(cfg: dict, latency_ms: float) -> dict:
    valid_tokens = int(cfg["bs"]) * int(cfg["seqlen"]) * int(cfg["nexpertspertoken"])
    padded_tokens = metrics.align_up(valid_tokens, 128)
    useful = metrics.useful_flops(valid_tokens, int(cfg["dhidden"]), int(cfg["dexpert"]))
    padded = metrics.padded_flops(padded_tokens, int(cfg["dhidden"]), int(cfg["dexpert"]))
    return {
        "valid_tokens": valid_tokens,
        "padded_tokens": padded_tokens,
        "useful_flops": useful,
        "padded_flops": padded,
        "useful_tflops": metrics.useful_tflops(useful, latency_ms),
        "padded_tflops": metrics.useful_tflops(padded, latency_ms),
        "padding_ratio": metrics.padding_ratio(valid_tokens, padded_tokens),
        "padding_waste_ratio": metrics.padding_waste_ratio(valid_tokens, padded_tokens),
    }


def _validate_timing_args(args: argparse.Namespace) -> None:
    if args.warmup < 0:
        raise ValueError("--warmup must be >= 0")
    if args.iterations <= 0:
        raise ValueError("--iterations must be > 0")
    if args.repeat <= 0:
        raise ValueError("--repeat must be > 0")


def run_whole_call(root: Path, cfg: dict, args: argparse.Namespace) -> list[dict]:
    torch = _require_torch_cuda()
    bench = _import_sample_module(root)
    records: list[dict] = []

    data = bench.generate_input(**cfg)

    torch.cuda.synchronize()
    cold_start = time.perf_counter()
    _ = bench.custom_kernel(bench.clone_data(data))
    torch.cuda.synchronize()
    cold_ms = (time.perf_counter() - cold_start) * 1000.0
    records.append({"record_type": "cold_call", "latency_ms": cold_ms, "official_benchmark_latency": False})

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
    summary.update(_compute_case_metrics(cfg, summary["median_ms"]))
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
    records: list[dict] = []

    data = bench.generate_input(**cfg)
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

    def router_stage():
        state["orig_shape"] = input_tensor.shape
        state["batch_size"], state["seq_len"], state["hidden_dim"] = input_tensor.shape
        state["expert_indices"], state["expert_scores"] = moe.gating_network(input_tensor)

    def sort_metadata_stage():
        flat_expert_indices = state["expert_indices"].view(-1)
        flat_expert_weights = state["expert_scores"].view(-1)
        state["flat_expert_indices"] = flat_expert_indices
        state["flat_expert_weights"] = flat_expert_weights
        state["x_flat"] = input_tensor.view(-1, state["hidden_dim"])
        state["idxs"] = flat_expert_indices.argsort()
        state["counts"] = flat_expert_indices.bincount().cpu().numpy()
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
        ("router", router_stage),
        ("sort_group_metadata", sort_metadata_stage),
        ("stack_tokens", stack_tokens_stage),
        ("metadata_tensors", metadata_tensors_stage),
        ("tilelang_kernel", tilelang_kernel_stage),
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


def _torch_profiler_available() -> bool:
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
            "torch_profiler_available": _torch_profiler_available(),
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
        print(f"PASS wrote {jsonl_path}")
        print(f"PASS wrote {csv_path}")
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

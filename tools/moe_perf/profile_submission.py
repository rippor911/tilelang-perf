#!/usr/bin/env python3
"""Profile OJ submission.run_kernel on C500 without instrumenting submission.py."""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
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


EXPECTED_ARGS = static_audit.EXPECTED_RUN_KERNEL_ARGS
DEFAULT_PROVIDER_CANDIDATES = [
    "race_tests/moe/test_submission.py",
    "race_tests/moe/testcase_config.py",
    "test_submission.py",
    "testcase_config.py",
]
PROVIDER_FUNCTION_NAMES = [
    "generate_oj_case",
    "generate_testcase",
    "generate_case",
    "make_testcase",
    "create_testcase",
]


def repo_root() -> Path:
    root = env_check.find_git_root(Path.cwd()) or env_check.find_git_root(Path(__file__).resolve())
    return root or Path.cwd()


def _load_module_from_path(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def inspect_submission(root: Path) -> dict:
    path = root / "race_tests/moe/submission.py"
    if not path.exists():
        return {"exists": False, "path": "race_tests/moe/submission.py", "run_kernel": False}
    tree_result = static_audit.audit(root)
    run_kernel_findings = [item for item in tree_result["findings"] if item["id"].startswith("run_kernel")]
    return {"exists": True, "path": "race_tests/moe/submission.py", "run_kernel_findings": run_kernel_findings}


def discover_input_providers(root: Path) -> list[dict]:
    providers: list[dict] = []
    for rel in DEFAULT_PROVIDER_CANDIDATES:
        path = root / rel
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for func_name in PROVIDER_FUNCTION_NAMES:
            if f"def {func_name}" in text:
                providers.append({"path": rel, "function": func_name})
    return providers


def _provider_from_arg(root: Path, raw: str | None) -> tuple[Path, str] | None:
    if not raw:
        return None
    if ":" not in raw:
        raise ValueError("--input-provider must be formatted as path.py:function_name")
    rel, func = raw.split(":", 1)
    path = root / rel
    if not path.exists():
        raise FileNotFoundError(f"input provider file does not exist: {rel}")
    return path, func


def _normalize_case(case) -> dict:
    if isinstance(case, dict):
        if all(name in case for name in EXPECTED_ARGS):
            return {"args": [case[name] for name in EXPECTED_ARGS], "raw": case}
        if "inputs" in case and isinstance(case["inputs"], dict) and all(name in case["inputs"] for name in EXPECTED_ARGS):
            return {"args": [case["inputs"][name] for name in EXPECTED_ARGS], "raw": case}
    if isinstance(case, (tuple, list)) and len(case) == len(EXPECTED_ARGS):
        return {"args": list(case), "raw": case}
    raise ValueError(
        "input provider must return a dict with OJ argument names or a tuple/list matching run_kernel argument order"
    )


def _load_cases_from_provider(root: Path, args: argparse.Namespace) -> list[dict]:
    provider = _provider_from_arg(root, args.input_provider)
    if provider is None:
        discovered = discover_input_providers(root)
        if not discovered:
            raise RuntimeError(
                "no reliable OJ input generator found. Expected test_submission.py/testcase_config.py with one of: "
                + ", ".join(PROVIDER_FUNCTION_NAMES)
            )
        provider = (root / discovered[0]["path"], discovered[0]["function"])

    path, func_name = provider
    module = _load_module_from_path(path, "moe_perf_input_provider")
    func = getattr(module, func_name, None)
    if func is None:
        raise AttributeError(f"{path}:{func_name} does not exist")
    signature = inspect.signature(func)
    if signature.parameters:
        raise RuntimeError(
            f"{path}:{func_name} requires parameters. Provide a zero-argument provider wrapper from an existing OJ generator."
        )
    cases = func()
    if isinstance(cases, dict) and "cases" in cases:
        cases = cases["cases"]
    if not isinstance(cases, list):
        cases = [cases]
    return [_normalize_case(case) for case in cases]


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


def _validate_timing_args(args: argparse.Namespace) -> None:
    if args.warmup < 0:
        raise ValueError("--warmup must be >= 0")
    if args.iterations <= 0:
        raise ValueError("--iterations must be > 0")
    if args.repeat <= 0:
        raise ValueError("--repeat must be > 0")


def _tensor_data_ptr(tensor) -> int | None:
    try:
        return int(tensor.data_ptr())
    except Exception:
        return None


def _group_sizes_to_list(group_sizes) -> list[int]:
    try:
        return [int(x) for x in group_sizes.detach().cpu().tolist()]
    except Exception:
        try:
            return [int(x) for x in list(group_sizes)]
        except Exception as exc:
            raise RuntimeError(f"unable to read group_sizes for metrics: {exc}") from exc


def _case_metric_from_args(case_args: list, latency_ms: float) -> dict:
    stacked_tokens = case_args[0]
    gate_w = case_args[1]
    group_sizes = case_args[5]
    valid_tokens = sum(_group_sizes_to_list(group_sizes))
    try:
        d_hidden = int(stacked_tokens.shape[-1])
        d_expert = int(gate_w.shape[-2])
    except Exception as exc:
        raise RuntimeError(f"unable to infer d_hidden/d_expert from OJ tensors: {exc}") from exc
    padded_tokens = metrics.expert_group_metrics(_group_sizes_to_list(group_sizes))["padded_tokens"]
    useful = metrics.useful_flops(valid_tokens, d_hidden, d_expert)
    padded = metrics.padded_flops(padded_tokens, d_hidden, d_expert)
    return {
        "valid_tokens": valid_tokens,
        "padded_tokens": padded_tokens,
        "d_hidden": d_hidden,
        "d_expert": d_expert,
        "useful_flops": useful,
        "padded_flops": padded,
        "useful_tflops": metrics.useful_tflops(useful, latency_ms),
        "padded_tflops": metrics.useful_tflops(padded, latency_ms),
        "padding_ratio": metrics.padding_ratio(valid_tokens, padded_tokens),
        "padding_waste_ratio": metrics.padding_waste_ratio(valid_tokens, padded_tokens),
    }


def _check_padded_rows_zero(torch, case_args: list) -> dict:
    out = case_args[-1]
    group_sizes = _group_sizes_to_list(case_args[5])
    group_offsets = [int(x) for x in case_args[6].detach().cpu().tolist()]
    padded_offsets = [int(x) for x in case_args[7].detach().cpu().tolist()]
    failures = []
    for size, group_offset, padded_offset in zip(group_sizes, group_offsets, padded_offsets):
        padded_end = padded_offset + metrics.align_up(size, 128)
        valid_end = group_offset + size
        if padded_end <= valid_end:
            continue
        padded_slice = out[valid_end:padded_end]
        if padded_slice.numel() and not bool(torch.all(padded_slice == 0).item()):
            failures.append({"group_offset": group_offset, "valid_end": valid_end, "padded_end": padded_end})
    return {"status": "PASS" if not failures else "FAIL", "failures": failures}


def _run_correctness(torch, run_kernel, case: dict) -> dict:
    raw = case["raw"]
    if not isinstance(raw, dict) or "reference_out" not in raw:
        raise RuntimeError("correctness test requires provider to include reference_out; refusing performance run")
    case_args = case["args"]
    out = case_args[-1]
    before_ptr = _tensor_data_ptr(out)
    start_wall = time.perf_counter()
    run_kernel(*case_args)
    torch.cuda.synchronize()
    correctness_call_wall_ms = (time.perf_counter() - start_wall) * 1000.0
    after_ptr = _tensor_data_ptr(case_args[-1])
    if before_ptr != after_ptr:
        raise RuntimeError("run_kernel replaced out instead of writing in-place")
    torch.testing.assert_close(case_args[-1], raw["reference_out"], atol=raw.get("atol", 1e-2), rtol=raw.get("rtol", 1e-2))
    padded_zero = _check_padded_rows_zero(torch, case_args)
    if padded_zero["status"] != "PASS":
        raise RuntimeError(f"padded rows are not zero: {padded_zero['failures']}")
    return {
        "out_in_place": True,
        "padded_rows_zero": padded_zero,
        "correctness_call_wall_ms": correctness_call_wall_ms,
        "may_include_compile": True,
    }


def run_profile(root: Path, args: argparse.Namespace) -> list[dict]:
    submission_path = root / "race_tests/moe/submission.py"
    if not submission_path.exists():
        raise RuntimeError("race_tests/moe/submission.py is missing")
    audit_result = static_audit.audit(root)
    signature_failures = [
        item for item in audit_result["findings"] if item["id"] in {"run_kernel_exists", "run_kernel_signature"} and item["status"] == "FAIL"
    ]
    if signature_failures:
        raise RuntimeError("static audit rejected submission run_kernel: " + "; ".join(item["message"] for item in signature_failures))
    torch = _require_torch_cuda()
    submission = _load_module_from_path(submission_path, "moe_perf_submission")
    run_kernel = getattr(submission, "run_kernel", None)
    if run_kernel is None:
        raise RuntimeError("submission.py does not define run_kernel")
    if list(inspect.signature(run_kernel).parameters) != EXPECTED_ARGS:
        raise RuntimeError("run_kernel signature does not match OJ interface")

    cases = _load_cases_from_provider(root, args)
    records: list[dict] = []
    for case_index, case in enumerate(cases):
        if args.case_index is not None and case_index != args.case_index:
            continue
        correctness = _run_correctness(torch, run_kernel, case)
        case_args = case["args"]
        records.append(
            {
                "record_type": "correctness_call",
                "case_index": case_index,
                "latency_ms": correctness["correctness_call_wall_ms"],
                "may_include_compile": True,
                "official_benchmark_latency": False,
            }
        )

        torch.cuda.synchronize()
        start_wall = time.perf_counter()
        run_kernel(*case_args)
        torch.cuda.synchronize()
        first_call_ms = (time.perf_counter() - start_wall) * 1000.0
        records.append(
            {
                "record_type": "first_call_after_correctness",
                "case_index": case_index,
                "latency_ms": first_call_ms,
                "official_benchmark_latency": False,
            }
        )

        for _ in range(args.warmup):
            run_kernel(*case_args)
        torch.cuda.synchronize()

        latencies = []
        for repeat_index in range(args.repeat):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(args.iterations):
                run_kernel(*case_args)
            end.record()
            torch.cuda.synchronize()
            latency_ms = start.elapsed_time(end) / args.iterations
            latencies.append(latency_ms)
            records.append(
                {
                    "record_type": "iteration",
                    "case_index": case_index,
                    "repeat": repeat_index,
                    "latency_ms": latency_ms,
                    "official_benchmark_latency": True,
                }
            )
        summary = metrics.latency_summary(latencies)
        summary.update(_case_metric_from_args(case_args, summary["median_ms"]))
        records.append({"record_type": "summary", "case_index": case_index, "correctness": correctness, **summary})
    return records


def _write_markdown(path: Path, records: list[dict]) -> None:
    lines = ["# Submission Profile Summary", ""]
    for record in records:
        if record.get("record_type") != "summary":
            continue
        if record.get("status") == "SKIP":
            lines.append("## SKIP")
            lines.append("")
            lines.append(f"- reason: {record.get('reason')}")
            lines.append("")
            continue
        lines.append(f"## Case {record.get('case_index')}")
        lines.append("")
        lines.append(f"- median_ms: {record.get('median_ms')}")
        lines.append(f"- mean_ms: {record.get('mean_ms')}")
        lines.append(f"- useful_tflops: {record.get('useful_tflops')}")
        lines.append(f"- padded_tflops: {record.get('padded_tflops')}")
        lines.append(f"- padding_ratio: {record.get('padding_ratio')}")
        lines.append(f"- cv: {record.get('cv')}")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Profile race_tests/moe/submission.py run_kernel on C500.")
    parser.add_argument("--dry-run", action="store_true", help="Inspect availability only; do not import submission or run GPU work.")
    parser.add_argument("--input-provider", help="Existing provider path formatted as path.py:function_name.")
    parser.add_argument("--case-index", type=int)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--output-dir", default="artifacts/moe_perf/submission_profile")
    parser.add_argument("--jsonl-name", default="profile_submission.jsonl")
    parser.add_argument("--csv-name", default="profile_submission.csv")
    parser.add_argument("--markdown-name", default="profile_submission.md")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    root = repo_root()
    output_dir = root / args.output_dir
    env = env_check.collect_environment()
    common = {
        "tool": "profile_submission",
        "dry_run": args.dry_run,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "repeat": args.repeat,
        "repo_root": str(root),
        "git_branch": env["git"].get("branch"),
        "git_commit": env["git"].get("head"),
        "git_dirty": env["git"].get("dirty"),
    }
    try:
        _validate_timing_args(args)
        submission_info = inspect_submission(root)
        provider_info = discover_input_providers(root)
        records: list[dict] = [
            {
                "record_type": "environment",
                **common,
                "environment": env,
                "submission": submission_info,
                "input_providers": provider_info,
            }
        ]
        if args.dry_run:
            if not submission_info["exists"]:
                reason = "dry-run: race_tests/moe/submission.py is not available; OJ run_kernel profiling is unavailable"
            elif not provider_info:
                reason = "dry-run: no trusted OJ input provider found; performance run would stop before benchmarking"
            else:
                reason = "dry-run: no submission import, OJ input generation, GPU kernel, or TileLang compile was performed"
            records.append(
                {
                    "record_type": "summary",
                    **common,
                    "status": "SKIP",
                    "reason": reason,
                }
            )
        else:
            profile_records = run_profile(root, args)
            for record in profile_records:
                record.update(common)
                records.append(record)

        output_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = output_dir / args.jsonl_name
        csv_path = output_dir / args.csv_name
        md_path = output_dir / args.markdown_name
        result_io.write_jsonl(jsonl_path, records)
        result_io.write_csv(csv_path, [result_io.flatten_record(record) for record in records])
        _write_markdown(md_path, records)
        print(f"PASS wrote {jsonl_path}")
        print(f"PASS wrote {csv_path}")
        print(f"PASS wrote {md_path}")
        print(f"INFO warmup={args.warmup} iterations={args.iterations} repeat={args.repeat} source=cli/default")
        print(f"INFO submission_path={root / 'race_tests/moe/submission.py'} exists={submission_info['exists']}")
        print(f"INFO input_providers={provider_info}")
        if args.dry_run:
            print(f"SKIP {records[-1]['reason']}")
        return 0
    except Exception as exc:
        print(f"ERROR: profile_submission failed: {exc}", file=sys.stderr)
        return 4


if __name__ == "__main__":
    raise SystemExit(main())

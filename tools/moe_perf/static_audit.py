#!/usr/bin/env python3
"""Static audit for the challenge MoE sample and OJ submission interface."""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path
from typing import Iterable, Sequence


EXPECTED_RUN_KERNEL_ARGS = [
    "stacked_expert_tokens",
    "gate_w",
    "up_w",
    "down_w",
    "routed_expert_weights",
    "group_sizes",
    "group_offsets",
    "group_padded_offsets",
    "group_idx_for_bx",
    "out",
]

OFFICIAL_FILES = [
    "race_tests/moe/custom_fusedmoe.py",
    "race_tests/moe/fusedmoe_benchmark.py",
    "race_tests/moe/ref_fusedmoe.py",
]

SUBMISSION_FILE = "race_tests/moe/submission.py"

STATUS_ORDER = {"PASS": 0, "SKIP": 1, "UNKNOWN": 2, "REVIEW": 3, "WARN": 4, "FAIL": 5}

ASYNC_COPY_RE = re.compile(
    r"(cp\.async|async_copy|copy_async|T\.copy_async|commit_group|wait_group|async\s+copy|asynchronous\s+copy)",
    re.IGNORECASE,
)


def _repo_root(start: Path | None = None) -> Path:
    cur = (start or Path.cwd()).resolve()
    for parent in [cur, *cur.parents]:
        if (parent / ".git").exists():
            return parent
    return cur


def _rel(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _finding(
    check_id: str,
    status: str,
    message: str,
    path: str | None = None,
    line: int | None = None,
    evidence: str | None = None,
) -> dict:
    return {
        "id": check_id,
        "status": status,
        "message": message,
        "path": path,
        "line": line,
        "evidence": evidence,
    }


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _parse_python(path: Path, root: Path, missing_status: str = "FAIL") -> tuple[ast.Module | None, dict]:
    rel = _rel(path, root)
    if not path.exists():
        return None, _finding("python_parse", missing_status, "Python file is missing", rel)
    try:
        tree = ast.parse(_read(path), filename=rel)
        return tree, _finding("python_parse", "PASS", "Python file parses", rel)
    except SyntaxError as exc:
        return None, _finding("python_parse", "FAIL", f"SyntaxError: {exc.msg}", rel, exc.lineno)


def _attr_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _attr_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    if isinstance(node, ast.Call):
        return _attr_name(node.func)
    return ""


def _source_segment(source: str, node: ast.AST) -> str | None:
    try:
        return ast.get_source_segment(source, node)
    except Exception:
        return None


def _function_by_name(tree: ast.Module, name: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    return None


def _iter_lines_matching(source: str, pattern: str | re.Pattern[str]) -> list[dict]:
    regex = re.compile(pattern) if isinstance(pattern, str) else pattern
    matches = []
    for line_no, line in enumerate(source.splitlines(), start=1):
        if regex.search(line):
            matches.append({"line": line_no, "text": line.rstrip()})
    return matches


def _scan_run_kernel(path: Path, root: Path, tree: ast.Module | None) -> list[dict]:
    rel = _rel(path, root)
    findings: list[dict] = []
    if tree is None:
        findings.append(_finding("run_kernel_exists", "UNKNOWN", "Cannot inspect run_kernel without parsed AST", rel))
        return findings

    source = _read(path)
    run_kernel = _function_by_name(tree, "run_kernel")
    if run_kernel is None:
        findings.append(_finding("run_kernel_exists", "FAIL", "submission.py does not define run_kernel", rel))
        return findings

    findings.append(_finding("run_kernel_exists", "PASS", "submission.py defines run_kernel", rel, run_kernel.lineno))

    arg_names = [arg.arg for arg in [*run_kernel.args.posonlyargs, *run_kernel.args.args]]
    if arg_names == EXPECTED_RUN_KERNEL_ARGS and not run_kernel.args.vararg and not run_kernel.args.kwarg:
        findings.append(_finding("run_kernel_signature", "PASS", "run_kernel signature matches OJ interface", rel, run_kernel.lineno))
    else:
        findings.append(
            _finding(
                "run_kernel_signature",
                "FAIL",
                "run_kernel signature does not match OJ interface",
                rel,
                run_kernel.lineno,
                f"found={arg_names} expected={EXPECTED_RUN_KERNEL_ARGS}",
            )
        )

    if arg_names[-1:] == ["out"]:
        findings.append(_finding("output_parameter_name", "PASS", "Output parameter is named out", rel, run_kernel.lineno))
    else:
        findings.append(
            _finding("output_parameter_name", "FAIL", "Last output parameter is not named out", rel, run_kernel.lineno)
        )

    compute_calls = {
        "torch.mm",
        "torch.matmul",
        "torch.bmm",
        "torch.addmm",
        "torch.einsum",
        "torch.topk",
        "torch.sort",
        "torch.argsort",
        "torch.bincount",
        "torch.scatter_reduce",
        "torch.softmax",
        "torch.nn.functional.linear",
        "torch.nn.functional.silu",
    }
    allocation_calls = {
        "torch.empty",
        "torch.empty_like",
        "torch.zeros",
        "torch.zeros_like",
        "torch.tensor",
        "torch.arange",
    }

    for node in ast.walk(run_kernel):
        if isinstance(node, ast.Call):
            name = _attr_name(node.func)
            evidence = _source_segment(source, node)
            if name == "print":
                findings.append(_finding("run_kernel_no_print", "FAIL", "print() appears inside run_kernel", rel, node.lineno, evidence))
            if name in {"open", "io.open"} or name.endswith(".open"):
                mode = ""
                if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
                    mode = str(node.args[1].value)
                for keyword in node.keywords:
                    if keyword.arg == "mode" and isinstance(keyword.value, ast.Constant):
                        mode = str(keyword.value.value)
                status = "FAIL" if any(flag in mode for flag in ("w", "a", "x", "+")) else "REVIEW"
                findings.append(_finding("run_kernel_no_file_io", status, "File open appears inside run_kernel", rel, node.lineno, evidence))
            if name.endswith(".write") or name.endswith(".write_text") or name.endswith(".write_bytes"):
                findings.append(_finding("run_kernel_no_file_io", "FAIL", "File write appears inside run_kernel", rel, node.lineno, evidence))
            if name in {"torch.cuda.synchronize", "cuda.synchronize"} or name.endswith(".synchronize"):
                findings.append(
                    _finding("run_kernel_no_synchronize", "FAIL", "Synchronize call appears inside run_kernel", rel, node.lineno, evidence)
                )
            if name.endswith(".cpu") or name.endswith(".numpy") or name.endswith(".item"):
                findings.append(
                    _finding("run_kernel_no_cpu_readback", "FAIL", "CPU readback call appears inside run_kernel", rel, node.lineno, evidence)
                )
            if name in {"time.time", "time.perf_counter", "perf_counter", "time_ns", "perf_counter_ns"}:
                findings.append(_finding("run_kernel_no_timing", "FAIL", "Timing call appears inside run_kernel", rel, node.lineno, evidence))
            if name in compute_calls:
                findings.append(
                    _finding("run_kernel_no_pytorch_gpu_compute", "FAIL", "Obvious PyTorch compute call appears inside run_kernel", rel, node.lineno, evidence)
                )
            if name in allocation_calls:
                findings.append(
                    _finding("run_kernel_no_pytorch_allocation", "REVIEW", "PyTorch allocation/helper call appears inside run_kernel", rel, node.lineno, evidence)
                )
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "out":
                    findings.append(_finding("run_kernel_no_replace_out", "FAIL", "run_kernel assigns to out name", rel, node.lineno, _source_segment(source, node)))
        elif isinstance(node, ast.AnnAssign):
            target = node.target
            if isinstance(target, ast.Name) and target.id == "out":
                findings.append(_finding("run_kernel_no_replace_out", "FAIL", "run_kernel annotates/replaces out name", rel, node.lineno, _source_segment(source, node)))
        elif isinstance(node, ast.NamedExpr):
            target = node.target
            if isinstance(target, ast.Name) and target.id == "out":
                findings.append(_finding("run_kernel_no_replace_out", "FAIL", "run_kernel walrus-assigns to out", rel, node.lineno, _source_segment(source, node)))
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            findings.append(_finding("run_kernel_no_pytorch_gpu_compute", "FAIL", "Matrix multiply operator appears inside run_kernel", rel, node.lineno, _source_segment(source, node)))

    for line in _iter_lines_matching(source, re.compile(r"group_offsets.*group_padded_offsets|group_padded_offsets.*group_offsets")):
        findings.append(
            _finding(
                "offset_mix_review",
                "REVIEW",
                "Both group_offsets and group_padded_offsets appear in the same expression; inspect indexing semantics",
                rel,
                line["line"],
                line["text"],
            )
        )

    if "actual_rows" in source or "group_padded_offsets" in source:
        if re.search(r"if\s+.*<\s*actual_rows", source):
            findings.append(
                _finding(
                    "padding_zero_review",
                    "REVIEW",
                    "Writes appear guarded by actual_rows; static audit cannot prove padded rows stay zero",
                    rel,
                )
            )
        else:
            findings.append(
                _finding(
                    "padding_zero_unknown",
                    "UNKNOWN",
                    "Static audit cannot prove padded row clearing behavior",
                    rel,
                )
            )

    async_matches = _iter_lines_matching(source, ASYNC_COPY_RE)
    for line in async_matches:
        findings.append(
            _finding(
                "async_copy_review",
                "REVIEW",
                "Possible async-copy implementation or comment found; inspect manually because async copy is disabled",
                rel,
                line["line"],
                line["text"],
            )
        )

    return findings


def _scan_custom_fusedmoe(path: Path, root: Path, tree: ast.Module | None) -> tuple[list[dict], dict]:
    rel = _rel(path, root)
    source = _read(path) if path.exists() else ""
    findings: list[dict] = []
    locations = {
        "tilelang_jit": _iter_lines_matching(source, r"@tilelang\.jit"),
        "prim_func": _iter_lines_matching(source, r"@T\.prim_func"),
        "t_kernel": _iter_lines_matching(source, r"T\.Kernel"),
        "t_gemm": _iter_lines_matching(source, r"T\.gemm"),
        "t_copy": _iter_lines_matching(source, r"T\.copy"),
        "workspace_or_intermediate": _iter_lines_matching(source, r"\b(up_logits|workspace|intermediate_shape)\b"),
        "threads": _iter_lines_matching(source, r"\bthreads\b"),
        "num_stages": _iter_lines_matching(source, r"\bnum_stages\b"),
        "block_or_tile_constants": _iter_lines_matching(source, r"\b(block_token|block_dhidden|block_dexpert|tile)\b"),
    }

    if tree is None:
        findings.append(_finding("custom_kernel_locations", "UNKNOWN", "Cannot inspect custom_fusedmoe locations without parsed AST", rel))
    else:
        for key, label in [
            ("tilelang_jit", "TileLang JIT decorator"),
            ("prim_func", "T.prim_func kernel"),
            ("t_kernel", "T.Kernel launch region"),
            ("t_gemm", "T.gemm call"),
            ("threads", "threads parameter/use"),
            ("num_stages", "num_stages parameter/use"),
            ("block_or_tile_constants", "block/tile constant"),
        ]:
            status = "PASS" if locations[key] else "UNKNOWN"
            findings.append(_finding(f"custom_{key}", status, f"{label} locations collected", rel, evidence=json.dumps(locations[key])))

    for line in _iter_lines_matching(source, re.compile(r"group_offsets.*group_padded_offsets|group_padded_offsets.*group_offsets")):
        findings.append(
            _finding(
                "custom_offset_mix_review",
                "REVIEW",
                "Custom kernel combines padded and unpadded offsets; inspect intended address formula",
                rel,
                line["line"],
                line["text"],
            )
        )

    if "T.clear" in source and "actual_rows" in source:
        findings.append(
            _finding(
                "custom_padding_zero_review",
                "REVIEW",
                "Kernel clears local accumulators and guards valid rows; static audit cannot prove destination padded rows are zero",
                rel,
            )
        )
    else:
        findings.append(
            _finding(
                "custom_padding_zero_unknown",
                "UNKNOWN",
                "Padding row zeroing cannot be proven statically",
                rel,
            )
        )

    for line in _iter_lines_matching(source, ASYNC_COPY_RE):
        findings.append(
            _finding(
                "custom_async_copy_review",
                "REVIEW",
                "Possible async-copy implementation or comment found; inspect manually because async copy is disabled",
                rel,
                line["line"],
                line["text"],
            )
        )

    return findings, locations


def _scan_benchmark(path: Path, root: Path, tree: ast.Module | None) -> tuple[list[dict], dict]:
    rel = _rel(path, root)
    source = _read(path) if path.exists() else ""
    locations = {
        "warmup": _iter_lines_matching(source, r"\b(warm_up|warmup)\b"),
        "iteration": _iter_lines_matching(source, r"\b(iteration|iterations)\b"),
        "timing": _iter_lines_matching(source, r"(torch\.cuda\.Event|elapsed_time|torch\.cuda\.synchronize|time\.)"),
        "custom_kernel_call": _iter_lines_matching(source, r"\bcustom_kernel\s*\("),
        "routed_kernel_call": _iter_lines_matching(source, r"\brouted_kernel\s*\("),
        "profiler": _iter_lines_matching(source, r"torch\.profiler|ProfilerActivity|record_function"),
    }
    findings: list[dict] = []
    if tree is None:
        findings.append(_finding("benchmark_locations", "UNKNOWN", "Cannot inspect benchmark locations without parsed AST", rel))
        return findings, locations

    for key, label in [
        ("warmup", "warmup configuration"),
        ("iteration", "iteration configuration"),
        ("timing", "timing method"),
        ("custom_kernel_call", "custom kernel call boundary"),
    ]:
        status = "PASS" if locations[key] else "UNKNOWN"
        findings.append(_finding(f"benchmark_{key}", status, f"{label} locations collected", rel, evidence=json.dumps(locations[key])))

    sync_lines = [line for line in locations["timing"] if "synchronize" in line["text"]]
    if sync_lines:
        findings.append(
            _finding(
                "benchmark_sync_review",
                "REVIEW",
                "Benchmark contains synchronization; inspect whether it is outside timed steady-state interval",
                rel,
                sync_lines[0]["line"],
                sync_lines[0]["text"],
            )
        )
    return findings, locations


def audit(root: Path | None = None) -> dict:
    repo = _repo_root(root)
    findings: list[dict] = []
    parse_results: dict[str, dict] = {}

    parsed: dict[str, ast.Module | None] = {}
    for rel in [*OFFICIAL_FILES, SUBMISSION_FILE]:
        path = repo / rel
        missing_status = "SKIP" if rel == SUBMISSION_FILE else "FAIL"
        tree, parse_finding = _parse_python(path, repo, missing_status=missing_status)
        parsed[rel] = tree
        parse_results[rel] = parse_finding
        findings.append(parse_finding)

    submission_path = repo / SUBMISSION_FILE
    if submission_path.exists():
        findings.extend(_scan_run_kernel(submission_path, repo, parsed[SUBMISSION_FILE]))
    else:
        findings.append(_finding("submission_exists", "SKIP", "race_tests/moe/submission.py is not available in this checkout", SUBMISSION_FILE))
        findings.append(_finding("run_kernel_exists", "SKIP", "Cannot inspect run_kernel because submission.py is not available", SUBMISSION_FILE))

    custom_findings, custom_locations = _scan_custom_fusedmoe(repo / OFFICIAL_FILES[0], repo, parsed[OFFICIAL_FILES[0]])
    benchmark_findings, benchmark_locations = _scan_benchmark(repo / OFFICIAL_FILES[1], repo, parsed[OFFICIAL_FILES[1]])
    findings.extend(custom_findings)
    findings.extend(benchmark_findings)

    counts = {status: 0 for status in STATUS_ORDER}
    for finding in findings:
        counts[finding["status"]] = counts.get(finding["status"], 0) + 1

    overall_status = max((finding["status"] for finding in findings), key=lambda status: STATUS_ORDER.get(status, 0))
    return {
        "repo_root": str(repo),
        "overall_status": overall_status,
        "counts": counts,
        "expected_run_kernel_args": EXPECTED_RUN_KERNEL_ARGS,
        "parse_results": parse_results,
        "locations": {
            "custom_fusedmoe": custom_locations,
            "fusedmoe_benchmark": benchmark_locations,
        },
        "findings": findings,
    }


def format_report(result: dict) -> str:
    lines = [
        "MoE Static Audit",
        f"Repo root: {result['repo_root']}",
        f"Overall: {result['overall_status']}",
        "Counts: " + ", ".join(f"{key}={value}" for key, value in result["counts"].items()),
        "",
        "Findings:",
    ]
    for item in result["findings"]:
        loc = ""
        if item.get("path"):
            loc = item["path"]
            if item.get("line"):
                loc += f":{item['line']}"
        evidence = f" | {item['evidence']}" if item.get("evidence") else ""
        lines.append(f"- {item['status']} {item['id']} {loc}: {item['message']}{evidence}")

    lines.append("")
    lines.append("Custom kernel location summary:")
    for key, matches in result["locations"]["custom_fusedmoe"].items():
        joined = ", ".join(str(match["line"]) for match in matches) if matches else "none"
        lines.append(f"- {key}: {joined}")

    lines.append("")
    lines.append("Benchmark location summary:")
    for key, matches in result["locations"]["fusedmoe_benchmark"].items():
        joined = ", ".join(str(match["line"]) for match in matches) if matches else "none"
        lines.append(f"- {key}: {joined}")
    return "\n".join(lines) + "\n"


def _write(path: str | None, payload: str) -> None:
    if path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run static checks for MoE sample and OJ submission.")
    parser.add_argument("--repo-root", default=None, help="Repository root. Defaults to nearest git root.")
    parser.add_argument("--format", choices=["text", "json", "both"], default="text")
    parser.add_argument("--json-output", help="Write machine-readable JSON to this path.")
    parser.add_argument("--report-output", help="Write human-readable report to this path.")
    parser.add_argument("--strict", action="store_true", help="Return non-zero if any FAIL finding is present.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        result = audit(Path(args.repo_root) if args.repo_root else None)
        json_payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
        text_payload = format_report(result)

        if args.format in {"json", "both"}:
            _write(args.json_output, json_payload)
            if not args.json_output:
                print()
        elif args.json_output:
            _write(args.json_output, json_payload)

        if args.format in {"text", "both"}:
            _write(args.report_output, text_payload)
        elif args.report_output:
            _write(args.report_output, text_payload)

        if args.strict and result["counts"].get("FAIL", 0):
            print("ERROR: static audit found FAIL items", file=sys.stderr)
            return 1
        return 0
    except Exception as exc:
        print(f"ERROR: static audit failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

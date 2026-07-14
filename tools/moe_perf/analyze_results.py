#!/usr/bin/env python3
"""Compare MoE profiling JSONL/CSV outputs and write a Markdown report."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import result_io  # type: ignore
else:
    from . import result_io


def _float(value, default: float = math.nan) -> float:
    try:
        if value in {None, ""}:
            return default
        return float(value)
    except Exception:
        return default


def _summaries(paths: Sequence[str]) -> list[dict]:
    summaries: list[dict] = []
    for path in paths:
        for record in result_io.records_from_file(path):
            if record.get("record_type") == "summary" and record.get("status") != "SKIP":
                record = dict(record)
                record["_source"] = path
                summaries.append(record)
    return summaries


def _case_key(record: dict) -> str:
    return str(record.get("case_id") or record.get("case_index") or "unknown")


def _env_signature(record: dict) -> tuple:
    return (
        record.get("environment.git.head")
        or record.get("environment", {}).get("git", {}).get("head")
        or record.get("git_commit"),
        record.get("environment.system.platform")
        or record.get("environment", {}).get("system", {}).get("platform"),
        record.get("mode"),
    )


def _compatible(base: dict, cand: dict) -> tuple[bool, list[str]]:
    reasons = []
    for key in ["warmup", "iterations", "repeat", "mode", "benchmark_kind", "diagnostic_only"]:
        if str(base.get(key)) != str(cand.get(key)):
            reasons.append(f"{key} differs: baseline={base.get(key)} candidate={cand.get(key)}")
    for key in ["case_id", "case_index", "case"]:
        if str(base.get(key)) != str(cand.get(key)):
            reasons.append(f"{key} differs")
    if _env_signature(base) != _env_signature(cand):
        reasons.append("environment, git commit, or mode signature differs")
    return not reasons, reasons


def compare(baseline_paths: Sequence[str], candidate_paths: Sequence[str]) -> dict:
    baseline = {_case_key(record): record for record in _summaries(baseline_paths)}
    candidate = {_case_key(record): record for record in _summaries(candidate_paths)}
    rows = []
    for key in sorted(set(baseline) | set(candidate)):
        base = baseline.get(key)
        cand = candidate.get(key)
        if not base or not cand:
            rows.append({"case": key, "status": "MISSING", "reason": "case missing from one side"})
            continue
        compatible, reasons = _compatible(base, cand)
        base_latency = _float(base.get("median_ms"))
        cand_latency = _float(cand.get("median_ms"))
        speedup = base_latency / cand_latency if cand_latency and not math.isnan(cand_latency) else math.nan
        noise = max(_float(base.get("cv"), 0.0), _float(cand.get("cv"), 0.0), 0.01)
        if not compatible:
            verdict = "REFUSE_CONCLUSION"
        elif math.isnan(speedup):
            verdict = "UNKNOWN"
        elif abs(speedup - 1.0) <= noise:
            verdict = "INCONCLUSIVE"
        elif speedup > 1.0:
            verdict = "CANDIDATE_FASTER"
        else:
            verdict = "CANDIDATE_SLOWER"
        rows.append(
            {
                "case": key,
                "status": verdict,
                "baseline_median_ms": base_latency,
                "candidate_median_ms": cand_latency,
                "speedup": speedup,
                "noise_cv_threshold": noise,
                "baseline_mean_ms": _float(base.get("mean_ms")),
                "candidate_mean_ms": _float(cand.get("mean_ms")),
                "baseline_cv": _float(base.get("cv")),
                "candidate_cv": _float(cand.get("cv")),
                "baseline_useful_tflops": _float(base.get("useful_tflops")),
                "candidate_useful_tflops": _float(cand.get("useful_tflops")),
                "baseline_padded_tflops": _float(base.get("padded_tflops")),
                "candidate_padded_tflops": _float(cand.get("padded_tflops")),
                "baseline_padding_ratio": _float(base.get("padding_ratio")),
                "candidate_padding_ratio": _float(cand.get("padding_ratio")),
                "compatibility_reasons": reasons,
            }
        )
    return {"rows": rows, "baseline_files": list(baseline_paths), "candidate_files": list(candidate_paths)}


def format_markdown(result: dict) -> str:
    lines = [
        "# MoE Profile Comparison",
        "",
        f"- Baseline files: {', '.join(result['baseline_files'])}",
        f"- Candidate files: {', '.join(result['candidate_files'])}",
        "",
        "| Case | Status | Baseline median ms | Candidate median ms | Speedup | Base CV | Cand CV | Useful TFLOPS base/cand | Padding ratio base/cand |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in result["rows"]:
        lines.append(
            "| {case} | {status} | {baseline_median_ms:.6g} | {candidate_median_ms:.6g} | {speedup:.6g} | "
            "{baseline_cv:.4g} | {candidate_cv:.4g} | {baseline_useful_tflops:.4g}/{candidate_useful_tflops:.4g} | "
            "{baseline_padding_ratio:.4g}/{candidate_padding_ratio:.4g} |".format(**row)
        )
        if row.get("compatibility_reasons"):
            lines.append("")
            lines.append(f"Compatibility notes for {row['case']}:")
            for reason in row["compatibility_reasons"]:
                lines.append(f"- {reason}")
            lines.append("")
    lines.append("")
    lines.append(
        "Conclusion rule: direct optimization claims are refused when environment, case, warmup, iterations, repeat, "
        "or mode differ. Speedups inside the measured CV/noise range are marked INCONCLUSIVE."
    )
    return "\n".join(lines) + "\n"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare baseline and candidate MoE profile results.")
    parser.add_argument("--baseline", nargs="+", required=True, help="Baseline JSONL/CSV files.")
    parser.add_argument("--candidate", nargs="+", required=True, help="Candidate JSONL/CSV files.")
    parser.add_argument("--output", required=True, help="Markdown report path.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        result = compare(args.baseline, args.candidate)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(format_markdown(result), encoding="utf-8")
        print(f"PASS wrote {output}")
        return 0
    except Exception as exc:
        print(f"ERROR: analyze_results failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

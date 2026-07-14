# MoE Performance Tools

This directory contains non-invasive tooling for the preliminary Fused MoE
GeMM task. The tools are intentionally separate from `race_tests/moe` and do
not add logging, synchronization, file I/O, CPU readback, or profiling logic to
`submission.py`.

## Scope

Public sample profiling and OJ `run_kernel` profiling are different:

- Sample profiling measures `race_tests/moe/fusedmoe_benchmark.py` and its
  public end-to-end call path. That path includes router, sorting/grouping,
  metadata creation, the TileLang routed kernel, and scatter-reduce.
- Submission profiling targets only the OJ interface:
  `race_tests/moe/submission.py:run_kernel(...)`. OJ already supplies routed
  tokens, Top-K routing weights, sorted groups, offsets, padding metadata, and
  an output tensor. The profiler must call `run_kernel` from the outside.

Accurate benchmark and diagnostic stage profiling are also different:

- Accurate whole-call benchmark excludes cold compile and first-call effects
  from steady-state latency. It uses GPU events and synchronizes only outside
  the timed interval.
- Diagnostic stage profiling is for attribution only. It may synchronize
  between router, sorting, metadata, TileLang kernel, and scatter-reduce stages,
  and every such result is marked as diagnostic-only.

## WSL Checks

On local WSL without C500, MACA, TileLang runtime, or a usable GPU, the tools
can still confirm:

- repository and git state
- key file existence and SHA256
- Python syntax of the tooling and official sample files
- static OJ interface checks when `submission.py` exists
- forbidden `run_kernel` patterns through AST/text scanning
- pure-Python FLOP, padding, byte-estimate, and result I/O behavior
- dry-run behavior for sample and submission profilers

WSL cannot confirm:

- C500 kernel correctness
- TileLang code generation
- MACA driver/runtime behavior
- real latency, TFLOP/s, or memory traffic
- mcprofiler traces

Missing MACA, C500 GPU, TileLang, or torch in WSL is reported as WARN/SKIP, not
as a local tooling failure.

## Standard C500 Order

Use one entry point on C500:

```bash
bash tools/moe_perf/run_c500_profile.sh
```

The script runs:

1. `env_check.py --require c500`
2. `static_audit.py`
3. public sample profiling
4. submission correctness checks
5. submission steady-state profiling

It does not install dependencies, modify source, clear TileLang cache, or edit
official files. Cache clearing only happens when `--clear-tilelang-cache` is
passed explicitly.

## Tool Summary

- `env_check.py`: writes text or JSON environment reports.
- `static_audit.py`: parses files and reports PASS/SKIP/WARN/REVIEW/UNKNOWN/FAIL
  findings without importing TileLang kernels.
- `metrics.py`: pure-Python FLOP, padding, group, latency, and byte metrics.
- `result_io.py`: JSONL/CSV helpers and validation CLI.
- `profile_sample.py`: C500 profiler for the public sample; `--dry-run` works
  on WSL.
- `profile_submission.py`: C500 profiler for OJ `run_kernel`; `--dry-run`
  works on WSL and real mode refuses to fabricate OJ inputs.
- `analyze_results.py`: compares baseline and candidate JSONL/CSV outputs and
  writes a Markdown report.
- `run_wsl_checks.sh`: runs all local checks possible in WSL.
- `run_c500_profile.sh`: organizes the C500 profiling sequence.

## Output Files

WSL checks write under:

```bash
artifacts/moe_perf/wsl_check/
```

C500 runs write under a timestamped directory:

```bash
artifacts/moe_perf/c500_profile/<timestamp>_<git_commit>/
```

Profilers write JSONL for machine processing, CSV for spreadsheets, and
Markdown summaries where applicable.

## Comparing Baseline and Candidate

After collecting two result sets:

```bash
python tools/moe_perf/analyze_results.py \
  --baseline artifacts/moe_perf/c500_profile/base/sample/profile_sample.jsonl \
  --candidate artifacts/moe_perf/c500_profile/candidate/sample/profile_sample.jsonl \
  --output artifacts/moe_perf/compare.md
```

The analyzer refuses a direct "optimization worked" conclusion when case,
environment, git commit, warmup, iterations, repeat, or mode differ. Speedups
inside the measured CV/noise range are marked `INCONCLUSIVE`.

## Why `run_kernel` Must Stay Clean

OJ measures the submitted kernel path. Synchronizing, printing, opening files,
reading tensors back to CPU, or inserting profiler hooks inside `run_kernel`
changes the measured workload and can hide race/latency issues. The official
compute path must only do the required in-place TileLang work.

First-call and compile time must not be mixed into steady-state latency because
they measure one-time setup costs, not the kernel performance that repeated OJ
calls exercise.

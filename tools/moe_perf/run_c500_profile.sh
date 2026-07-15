#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: tools/moe_perf/run_c500_profile.sh [options]

Options:
  --dry-run                 Print the commands that would run.
  --output-root DIR         Output root. Default: artifacts/moe_perf/c500_profile.
  --warmup N                Warmup iterations. Default: 20.
  --iterations N            Timed iterations. Default: 200.
  --repeat N                Repeats. Default: 5.
  --sample-mode MODE        whole-call or diagnostic-stage. Default: whole-call.
  --config-file PATH        Official sample config file.
  --clear-tilelang-cache    Explicitly remove ~/.tilelang/cache before profiling.
  --help                    Show this help.

This script does not install dependencies, modify source, or run performance
profiling when the C500 environment check fails.
EOF
}

DRY_RUN=0
OUTPUT_ROOT="artifacts/moe_perf/c500_profile"
WARMUP=20
ITERATIONS=200
REPEAT=5
SAMPLE_MODE="whole-call"
CONFIG_FILE="race_tests/moe/moe_test_configs.json"
CLEAR_CACHE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --iterations) ITERATIONS="$2"; shift 2 ;;
    --repeat) REPEAT="$2"; shift 2 ;;
    --sample-mode) SAMPLE_MODE="$2"; shift 2 ;;
    --config-file) CONFIG_FILE="$2"; shift 2 ;;
    --clear-tilelang-cache) CLEAR_CACHE=1; shift ;;
    --help) usage; exit 0 ;;
    *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

SCRIPT_SOURCE="${BASH_SOURCE[0]}"
if [[ "$SCRIPT_SOURCE" != /* ]]; then
  SCRIPT_SOURCE="$PWD/$SCRIPT_SOURCE"
fi
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_SOURCE")" && pwd)"
ROOT="$(git -C "$SCRIPT_DIR/../.." rev-parse --show-toplevel 2>/dev/null || git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$ROOT"

GIT_COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="$OUTPUT_ROOT/${STAMP}_${GIT_COMMIT}"
mkdir -p "$OUT_DIR"
if [[ "$CONFIG_FILE" = /* ]]; then
  CONFIG_PATH="$CONFIG_FILE"
else
  CONFIG_PATH="$ROOT/$CONFIG_FILE"
fi
BENCHMARK_PATH="$ROOT/race_tests/moe/fusedmoe_benchmark.py"
SUBMISSION_PATH="$ROOT/race_tests/moe/submission.py"

run_or_print() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf 'DRY-RUN:'
    printf ' %q' "$@"
    printf '\n'
  else
    "$@"
  fi
}

run_logged() {
  local name="$1"
  shift
  local log="$OUT_DIR/${name}.log"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "DRY-RUN step=$name log=$log"
    run_or_print "$@"
  else
    "$@" >"$log" 2>&1
    echo "PASS $name log=$log"
  fi
}

echo "Output directory: $OUT_DIR"
echo "Repo root: $ROOT"
echo "Git commit: $GIT_COMMIT"
echo "Benchmark path: $BENCHMARK_PATH"
echo "Config path: $CONFIG_PATH"
echo "Sample mode: $SAMPLE_MODE"
echo "Warmup/iterations/repeat: $WARMUP/$ITERATIONS/$REPEAT (source: cli/default)"
if [[ "$SAMPLE_MODE" == "diagnostic-stage" ]]; then
  echo "REVIEW diagnostic-stage output is diagnostic-only and must not be compared as official whole-call benchmark latency"
fi

run_logged env_check_json \
  python tools/moe_perf/env_check.py \
    --format json \
    --output "$OUT_DIR/env_check.json" \
    --require c500

run_logged env_check_text \
  python tools/moe_perf/env_check.py \
    --format text \
    --output "$OUT_DIR/env_check.txt" \
    --require c500

if [[ "$CLEAR_CACHE" -eq 1 ]]; then
  run_or_print rm -rf "$HOME/.tilelang/cache"
else
  echo "SKIP tilelang_cache_clear reason=--clear-tilelang-cache not provided"
fi

run_logged static_audit \
  python tools/moe_perf/static_audit.py \
    --format both \
    --json-output "$OUT_DIR/static_audit.json" \
    --report-output "$OUT_DIR/static_audit.txt"

SAMPLE_CMD=(
  python tools/moe_perf/profile_sample.py
  --mode "$SAMPLE_MODE"
  --config-file "$CONFIG_FILE"
  --warmup "$WARMUP"
  --iterations "$ITERATIONS"
  --repeat "$REPEAT"
  --output-dir "$OUT_DIR/sample"
)
if [[ "$CLEAR_CACHE" -eq 1 ]]; then
  SAMPLE_CMD+=(--tilelang-cache-cleared)
fi
run_logged sample_profile "${SAMPLE_CMD[@]}"
if [[ "$SAMPLE_MODE" == "diagnostic-stage" ]]; then
  echo "INFO diagnostic_report=$OUT_DIR/sample/diagnostic_report.md"
else
  echo "INFO sample_report=$OUT_DIR/sample/sample_report.md"
fi

if [[ ! -f "$SUBMISSION_PATH" ]]; then
  echo "SKIP submission_profile reason=race_tests/moe/submission.py is not available"
  printf 'SKIP submission_profile reason=race_tests/moe/submission.py is not available\n' >"$OUT_DIR/submission_profile.log"
else
  run_logged submission_profile \
    python tools/moe_perf/profile_submission.py \
      --warmup "$WARMUP" \
      --iterations "$ITERATIONS" \
      --repeat "$REPEAT" \
      --output-dir "$OUT_DIR/submission"
fi

SAMPLE_JSONL="$OUT_DIR/sample/profile_sample.jsonl"
SUBMISSION_JSONL="$OUT_DIR/submission/profile_submission.jsonl"
REPORT_PATH="$OUT_DIR/report.md"
if [[ "$SAMPLE_MODE" == "diagnostic-stage" ]]; then
  echo "SKIP analyze_report reason=diagnostic-stage output is not an official whole-call benchmark"
elif [[ ! -f "$SUBMISSION_JSONL" ]]; then
  echo "SKIP analyze_report reason=submission profile JSONL is unavailable"
elif [[ ! -f "$SAMPLE_JSONL" ]]; then
  echo "SKIP analyze_report reason=sample profile JSONL is unavailable"
else
  run_logged analyze_report \
    python tools/moe_perf/analyze_results.py \
      --baseline "$SAMPLE_JSONL" \
      --candidate "$SUBMISSION_JSONL" \
      --output "$REPORT_PATH"
fi

echo "Done. Outputs are under $OUT_DIR"

#!/usr/bin/env bash
set -euo pipefail

SCRIPT_SOURCE="${BASH_SOURCE[0]}"
if [[ "$SCRIPT_SOURCE" != /* ]]; then
  SCRIPT_SOURCE="$PWD/$SCRIPT_SOURCE"
fi
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_SOURCE")" && pwd)"
ROOT="$(git -C "$SCRIPT_DIR/../.." rev-parse --show-toplevel 2>/dev/null || git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$ROOT"

OUT_DIR="${MOE_PERF_WSL_OUT_DIR:-artifacts/moe_perf/wsl_check}"
mkdir -p "$OUT_DIR"
export PYTHONPYCACHEPREFIX="$OUT_DIR/pycache"
SUMMARY="$OUT_DIR/summary.txt"
REPORT="$OUT_DIR/../wsl_validation_report.md"
: > "$SUMMARY"

PASS_COUNT=0
WARN_COUNT=0
SKIP_COUNT=0
FAIL_COUNT=0

record() {
  local status="$1"
  local name="$2"
  local detail="$3"
  printf '%s %s %s\n' "$status" "$name" "$detail" | tee -a "$SUMMARY"
  case "$status" in
    PASS) PASS_COUNT=$((PASS_COUNT + 1)) ;;
    WARN) WARN_COUNT=$((WARN_COUNT + 1)) ;;
    SKIP) SKIP_COUNT=$((SKIP_COUNT + 1)) ;;
    FAIL) FAIL_COUNT=$((FAIL_COUNT + 1)) ;;
  esac
}

run_required() {
  local name="$1"
  shift
  local log="$OUT_DIR/${name}.log"
  set +e
  "$@" >"$log" 2>&1
  local code=$?
  set -e
  if [[ "$code" -eq 0 ]]; then
    record PASS "$name" "exit=0 log=$log"
  else
    record FAIL "$name" "exit=$code log=$log"
  fi
}

run_optional() {
  local name="$1"
  shift
  local log="$OUT_DIR/${name}.log"
  set +e
  "$@" >"$log" 2>&1
  local code=$?
  set -e
  if [[ "$code" -eq 0 ]]; then
    record PASS "$name" "exit=0 log=$log"
  else
    record WARN "$name" "exit=$code log=$log"
  fi
}

if git rev-parse --show-toplevel >/dev/null 2>&1; then
  record PASS git_repo "root=$ROOT"
else
  record FAIL git_repo "not inside a git repository"
fi

run_required compileall python -m compileall -q tools/moe_perf tests/moe_perf

run_optional static_audit \
  python tools/moe_perf/static_audit.py \
    --format both \
    --json-output "$OUT_DIR/static_audit.json" \
    --report-output "$OUT_DIR/static_audit.txt"

if grep -q '^Counts: .*SKIP=[1-9]' "$OUT_DIR/static_audit.txt"; then
  record SKIP static_audit_unavailable "one or more optional static targets are unavailable; see $OUT_DIR/static_audit.txt"
fi

run_required env_check_text \
  python tools/moe_perf/env_check.py \
    --format text \
    --output "$OUT_DIR/env_check.txt"

run_required env_check_json \
  python tools/moe_perf/env_check.py \
    --format json \
    --output "$OUT_DIR/env_check.json"

if grep -q '^C500 measurement environment: SKIP' "$OUT_DIR/env_check.txt"; then
  record SKIP c500_environment "C500/MACA/GPU environment is unavailable in this WSL run"
fi
if grep -q '^  WARN ' "$OUT_DIR/env_check.txt"; then
  record WARN env_optional_components "optional runtime components are missing; see $OUT_DIR/env_check.txt"
fi
if grep -q '^  SKIP race_tests/moe/submission.py' "$OUT_DIR/env_check.txt"; then
  record SKIP submission_py_unavailable "race_tests/moe/submission.py is not present in this checkout"
fi

run_required profile_sample_dry_run \
  python tools/moe_perf/profile_sample.py \
    --dry-run \
    --output-dir "$OUT_DIR/profile_sample"

run_required profile_submission_dry_run \
  python tools/moe_perf/profile_submission.py \
    --dry-run \
    --output-dir "$OUT_DIR/profile_submission"

set +e
python -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('pytest') else 1)" >/dev/null 2>&1
PYTEST_AVAILABLE=$?
set -e
if [[ "$PYTEST_AVAILABLE" -eq 0 ]]; then
  run_required pytest_moe_perf python -m pytest tests/moe_perf -q
else
  run_optional unittest_moe_perf python -m unittest discover -s tests/moe_perf
  record SKIP pytest_moe_perf "pytest is not importable; unittest fallback was used"
fi

run_required bash_n_run_wsl bash -n tools/moe_perf/run_wsl_checks.sh
run_required bash_n_run_c500 bash -n tools/moe_perf/run_c500_profile.sh

OFFICIAL_STATUS="$(git status --short -- race_tests/moe/custom_fusedmoe.py race_tests/moe/fusedmoe_benchmark.py race_tests/moe/ref_fusedmoe.py race_tests/moe/submission.py race_tests/moe/moe_test_configs.json)"
printf '%s\n' "$OFFICIAL_STATUS" >"$OUT_DIR/official_status.txt"
if [[ -z "$OFFICIAL_STATUS" ]]; then
  record PASS official_files_unmodified "no git status changes in official MoE files"
else
  record FAIL official_files_unmodified "changes detected; see $OUT_DIR/official_status.txt"
fi

{
  printf '\nTotals: PASS=%s WARN=%s SKIP=%s FAIL=%s\n' "$PASS_COUNT" "$WARN_COUNT" "$SKIP_COUNT" "$FAIL_COUNT"
  printf 'Artifacts: %s\n' "$OUT_DIR"
} | tee -a "$SUMMARY"

record PASS validation_report "target=$REPORT"
{
  printf 'Final Totals: PASS=%s WARN=%s SKIP=%s FAIL=%s\n' "$PASS_COUNT" "$WARN_COUNT" "$SKIP_COUNT" "$FAIL_COUNT"
} | tee -a "$SUMMARY"
{
  printf '# MoE WSL Validation Report\n\n'
  printf '## Status Summary\n\n'
  printf '```txt\n'
  cat "$SUMMARY"
  printf '```\n\n'
  printf '## Actual Commands\n\n'
  printf '```bash\n'
  printf 'git status --short\n'
  printf 'git diff --stat\n'
  printf 'git diff -- race_tests/moe/custom_fusedmoe.py\n'
  printf 'git diff -- race_tests/moe/fusedmoe_benchmark.py\n'
  printf 'git diff -- race_tests/moe/ref_fusedmoe.py\n'
  printf 'git diff -- race_tests/moe/submission.py\n'
  printf 'python -m compileall -q tools/moe_perf tests/moe_perf\n'
  printf 'python tools/moe_perf/static_audit.py --format both --json-output %s/static_audit.json --report-output %s/static_audit.txt\n' "$OUT_DIR" "$OUT_DIR"
  printf 'python tools/moe_perf/env_check.py --format text --output %s/env_check.txt\n' "$OUT_DIR"
  printf 'python tools/moe_perf/env_check.py --format json --output %s/env_check.json\n' "$OUT_DIR"
  printf 'python tools/moe_perf/profile_sample.py --dry-run --output-dir %s/profile_sample\n' "$OUT_DIR"
  printf 'python tools/moe_perf/profile_submission.py --dry-run --output-dir %s/profile_submission\n' "$OUT_DIR"
  if [[ "$PYTEST_AVAILABLE" -eq 0 ]]; then
    printf 'python -m pytest tests/moe_perf -q\n'
  else
    printf 'python -m unittest discover -s tests/moe_perf\n'
  fi
  printf 'bash -n tools/moe_perf/run_wsl_checks.sh\n'
  printf 'bash -n tools/moe_perf/run_c500_profile.sh\n'
  printf 'bash tools/moe_perf/run_wsl_checks.sh\n'
  printf '```\n\n'
  printf '## Output Summary\n\n'
  printf '%s\n' "- Full logs are under \`$OUT_DIR\`."
  printf '%s\n' '- `profile_sample.py --dry-run` and `profile_submission.py --dry-run` did not run GPU kernels or TileLang compilation.'
  printf '%s\n\n' '- `pytest` availability is reflected in the status summary; unittest is used as fallback.'
  printf '## Unverified C500 Items\n\n'
  printf '%s\n' '- TileLang code generation and C500 execution.'
  printf '%s\n' '- Kernel correctness against OJ data.'
  printf '%s\n' '- Real latency, TFLOPS, memory behavior, and mcprofiler traces.'
  printf '%s\n\n' '- MACA runtime/driver behavior.'
  printf '## C500 Entry Command\n\n'
  printf '```bash\nbash tools/moe_perf/run_c500_profile.sh\n```\n\n'
  printf '## Git Status\n\n'
  printf '```txt\n'
  git status --short
  printf '```\n\n'
  printf '## Git Diff Stat\n\n'
  printf '```txt\n'
  git diff --stat
  printf '```\n\n'
  printf '## New Files and Line Counts\n\n'
  printf '```txt\n'
  find tools/moe_perf tests/moe_perf -maxdepth 2 -type f | sort | xargs wc -l
  printf '```\n\n'
  printf '## Official Core File Diffs\n\n'
  for file in \
    race_tests/moe/custom_fusedmoe.py \
    race_tests/moe/fusedmoe_benchmark.py \
    race_tests/moe/ref_fusedmoe.py \
    race_tests/moe/submission.py
  do
    printf '### `%s`\n\n' "$file"
    printf '```diff\n'
    git diff -- "$file"
    printf '```\n\n'
  done
} >"$REPORT"

if [[ "$FAIL_COUNT" -ne 0 ]]; then
  exit 1
fi

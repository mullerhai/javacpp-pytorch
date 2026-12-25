#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Runs the whole distributed-parallel numerical-parity suite and prints a
# consolidated report.
#
#   bash scripts/run_parallel_suite.sh [worldSize]
#
# Every check compares a multi-rank parallel implementation against the
# equivalent single-process reference. A non-zero exit code means at least
# one check failed.
# ---------------------------------------------------------------------------
set -uo pipefail
cd "$(dirname "$0")/.."

N="${1:-2}"
CP="target/classes:target/samples-classes"
for d in target/dependency/*.jar; do CP="$CP:$d"; done
JAVA="$HOME/Library/Java/JavaVirtualMachines/openjdk-27.0.1.0.3/Contents/Home/bin/java"

REPORT_DIR="target/parallel-suite-report"
mkdir -p "$REPORT_DIR"

MULTI=(
  "org.bytedeco.pytorch.samples.VerifyTensorParallelParity"
  "org.bytedeco.pytorch.samples.VerifyPipelineParallelParity"
  "org.bytedeco.pytorch.samples.VerifyMoEParity"
  "org.bytedeco.pytorch.samples.VerifySequenceParallelParity"
)
SINGLE=(
  "org.bytedeco.pytorch.samples.VerifyMemoryPlanner"
)

overall=0
summary=""

run_multi () {
  local cls="$1"
  local log="$REPORT_DIR/${cls##*.}.log"
  echo "▶ $cls (worldSize=$N)"
  if bash scripts/run_multi_rank.sh "$cls" "$N" > "$log" 2>&1; then
    local ok; ok=$(grep -c "✓" "$log" || true)
    local bad; bad=$(grep -c "✗" "$log" || true)
    echo "  PASS  ($ok checks ok, $bad failed)"
    summary="${summary}PASS  ${cls##*.}  ($ok ok / $bad failed)\n"
  else
    echo "  FAIL  (see $log)"
    grep "✗" "$log" | sed 's/^/    /' || true
    summary="${summary}FAIL  ${cls##*.}\n"
    overall=1
  fi
}

run_single () {
  local cls="$1"
  local log="$REPORT_DIR/${cls##*.}.log"
  echo "▶ $cls"
  if "$JAVA" -cp "$CP" "$cls" > "$log" 2>&1; then
    local ok; ok=$(grep -c "✓" "$log" || true)
    local bad; bad=$(grep -c "✗" "$log" || true)
    echo "  PASS  ($ok checks ok, $bad failed)"
    summary="${summary}PASS  ${cls##*.}  ($ok ok / $bad failed)\n"
  else
    echo "  FAIL  (see $log)"
    grep "✗" "$log" | sed 's/^/    /' || true
    summary="${summary}FAIL  ${cls##*.}\n"
    overall=1
  fi
}

echo "════════════════════════════════════════════════════════════════════"
echo "  DISTRIBUTED PARALLEL NUMERICAL-PARITY SUITE  (worldSize=$N)"
echo "════════════════════════════════════════════════════════════════════"
for c in "${MULTI[@]}"; do run_multi "$c"; done
for c in "${SINGLE[@]}"; do run_single "$c"; done

echo
echo "════════════════════════════════════════════════════════════════════"
echo "  SUMMARY"
echo "════════════════════════════════════════════════════════════════════"
printf "%b" "$summary"
echo "Logs: $REPORT_DIR"
exit $overall

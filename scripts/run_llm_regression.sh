#!/usr/bin/env bash
# =============================================================================
# run_llm_regression.sh — the full LLM/RL regression suite.
#
# It compiles every alignment/acceptance test in the LLM + RL trees and runs
# them, reporting a per-suite pass/fail table and a global verdict.
#
# Usage:
#   bash scripts/run_llm_regression.sh            # compile + run
#   bash scripts/run_llm_regression.sh --compile  # compile only
# =============================================================================
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CP="target/classes"
for j in target/dependency/*.jar; do
  [ -e "$j" ] && CP="$CP:$j"
done
OUT=/tmp/llm_regression
mkdir -p "$OUT"

COMPILE_ONLY=0
[ "${1:-}" = "--compile" ] && COMPILE_ONLY=1

# -----------------------------------------------------------------------------
# The suites. Each entry is "class|group".
# -----------------------------------------------------------------------------
SUITES=(
  "org.bytedeco.pytorch.llm.peft.PeftVariantMathTest|peft"
  "org.bytedeco.pytorch.llm.peft.PeftVariantFamiliesTest|peft"
  "org.bytedeco.pytorch.llm.peft.PeftInjectionTest|peft"
  "org.bytedeco.pytorch.llm.trl.loss.kernel.LossKernelAlignmentTest|loss"
  "org.bytedeco.pytorch.llm.trl.loss.kernel.M3M4AlignmentTest|loss"
  "org.bytedeco.pytorch.llm.trl.loss.kernel.M6AlignmentTest|loss"
  "org.bytedeco.pytorch.llm.trl.loss.kernel.LossDelegationTest|loss"
  "org.bytedeco.pytorch.llm.trl.loss.kernel.DpoContrastiveDivergenceTest|loss"
  "org.bytedeco.pytorch.llm.trl.loss.kernel.LF1LossKernelTest|loss"
  "org.bytedeco.pytorch.llm.trl.trainer.TrainerAlignmentTest|trainer"
  "org.bytedeco.pytorch.llm.trl.trainer.SftOverfitAcceptanceTest|trainer"
  "org.bytedeco.pytorch.llm.rlhf.RewardPipelineAlignmentTest|reward"
  "org.bytedeco.pytorch.llm.rlhf.RewardSuiteAlignmentTest|reward"
  "org.bytedeco.pytorch.llm.data.pretrain.DataEngineeringAlignmentTest|data"
  "org.bytedeco.pytorch.llm.data.pretrain.PretrainPipelineAlignmentTest|data"
  "org.bytedeco.pytorch.llm.trl.data.SftDataPipelineAlignmentTest|data"
  "org.bytedeco.pytorch.llm.data.preference.PreferenceCollatorTest|data"
  "org.bytedeco.pytorch.llm.enterprise.TrainingGuardAlignmentTest|guard"
  "org.bytedeco.pytorch.llm.enterprise.GuardrailsIntegrationTest|guard"
  "org.bytedeco.pytorch.llm.evaluation.EvaluationAlignmentTest|eval"
  "org.bytedeco.pytorch.llm.llamafactory.hparams.FactoryCapabilityTest|factory"
  "org.bytedeco.pytorch.llm.llamafactory.hparams.FactoryArgsRoundTripTest|factory"
  "org.bytedeco.pytorch.llm.llamafactory.train.StageRouterTest|factory"
  "org.bytedeco.pytorch.llm.llamafactory.model.TunerDispatchTest|factory"
  "org.bytedeco.pytorch.nn.RegisterParameterLifetimeTest|nn"
)

# -----------------------------------------------------------------------------
# 1. Compile
# -----------------------------------------------------------------------------
echo "=== compiling the regression suites ==="
SOURCES=$(find src/main/java/org/bytedeco/pytorch/llm \
               src/main/java/org/bytedeco/pytorch/rl \
               src/main/java/org/bytedeco/pytorch/nn \
               -name "*.java" 2>/dev/null)

javac -nowarn -proc:none -encoding UTF-8 -cp "$CP" -d target/classes \
      -sourcepath "src/gen/java:src/main/java" $SOURCES \
      > "$OUT/compile.log" 2>&1
RC=$?
if grep -qE "error|错误" "$OUT/compile.log"; then
  echo "COMPILE = FAILED"
  grep -E "error|错误" "$OUT/compile.log" | head -40
  exit 1
fi
echo "COMPILE = OK (rc=$RC)"
[ $COMPILE_ONLY -eq 1 ] && exit 0

# -----------------------------------------------------------------------------
# 2. Run
# -----------------------------------------------------------------------------
PASS=0
FAIL=0
declare -a FAILED_SUITES
echo
printf "%-62s %-8s %s\n" "SUITE" "RESULT" "DETAIL"
printf "%-62s %-8s %s\n" "--------------------------------------------------------------" "------" "------"

for entry in "${SUITES[@]}"; do
  CLS="${entry%%|*}"
  LOG="$OUT/${CLS##*.}.log"
  # Portable watchdog: `timeout` is not present on macOS by default.
  # The suite is launched in the background and killed after the deadline.
  java -cp "$CP" "$CLS" > "$LOG" 2>&1 &
  PID=$!
  ( sleep 900; kill -9 "$PID" 2>/dev/null ) &
  WATCHDOG=$!
  wait "$PID"
  RC=$?
  kill -9 "$WATCHDOG" 2>/dev/null
  wait "$WATCHDOG" 2>/dev/null
  if [ $RC -eq 0 ]; then
    DETAIL=$(grep -E "^[0-9]+ checks|checks, [0-9]+ failures" "$LOG" | tail -1)
    [ -z "$DETAIL" ] && DETAIL=$(grep -E "OK|PASS" "$LOG" | tail -1)
    printf "%-62s %-8s %s\n" "${CLS##*.}" "PASS" "$DETAIL"
    PASS=$((PASS+1))
  else
    DETAIL=$(grep -E "FAIL|Exception|error" "$LOG" | head -2 | tr '\n' ' ')
    printf "%-62s %-8s %s\n" "${CLS##*.}" "FAIL" "${DETAIL:0:70}"
    FAILED_SUITES+=("$CLS")
    FAIL=$((FAIL+1))
  fi
done

echo
echo "============================================================"
echo "  PASSED: $PASS    FAILED: $FAIL"
if [ $FAIL -gt 0 ]; then
  echo "  the failing suites:"
  for s in "${FAILED_SUITES[@]}"; do
    echo "    - $s  (log: $OUT/${s##*.}.log)"
  done
fi
echo "============================================================"
[ $FAIL -eq 0 ] && echo "  FULL REGRESSION = OK" || { echo "  FULL REGRESSION = FAILED"; exit 1; }

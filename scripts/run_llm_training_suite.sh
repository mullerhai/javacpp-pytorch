#!/usr/bin/env bash
# Run the whole LLM/RL training regression suite.
#
# Every test is a plain `main` that exits non-zero on failure, so the runner
# just aggregates the exit codes.
set -uo pipefail

ROOT="/Users/muller/Downloads/javacpp-mini-torch-master/pytorch"
OUT="$ROOT/target/classes"
CP="$OUT:$(cat "$ROOT/target/cp.txt")"

TESTS=(
  "org.bytedeco.pytorch.llm.trl.loss.kernel.LossKernelAlignmentTest"
  "org.bytedeco.pytorch.llm.trl.loss.kernel.LossDelegationTest"
  "org.bytedeco.pytorch.llm.trl.loss.kernel.M6AlignmentTest"
  "org.bytedeco.pytorch.llm.trl.loss.kernel.DpoContrastiveDivergenceTest"
  "org.bytedeco.pytorch.llm.data.preference.PreferenceCollatorTest"
  "org.bytedeco.pytorch.llm.trl.data.SftDataPipelineAlignmentTest"
  "org.bytedeco.pytorch.llm.peft.PeftVariantMathTest"
  "org.bytedeco.pytorch.llm.rlhf.RewardSuiteAlignmentTest"
  "org.bytedeco.pytorch.llm.data.pretrain.PretrainPipelineAlignmentTest"
  "org.bytedeco.pytorch.llm.evaluation.EvaluationAlignmentTest"
  "org.bytedeco.pytorch.llm.trl.loss.kernel.TrainingKernelLoadTest"
  "org.bytedeco.pytorch.llm.trl.trainer.SftOverfitAcceptanceTest"
  "org.bytedeco.pytorch.nn.RegisterParameterLifetimeTest"
  "org.bytedeco.pytorch.llm.llamafactory.hparams.FactoryCapabilityTest"
  "org.bytedeco.pytorch.llm.llamafactory.train.StageRouterTest"
)

PASS=0
FAIL=0
FAILED_LIST=()

for t in "${TESTS[@]}"; do
  echo "──────────────────────────────────────────────────────────────"
  echo "▶ $t"
  OUTFILE="$(mktemp)"
  if java -cp "$CP" "$t" >"$OUTFILE" 2>&1; then
    # Print the summary lines only — the stack traces of the native loader
    # warnings are noise.
    grep -E "checks,|OK$|FAILED|=" "$OUTFILE" | grep -v "^WARNING" | tail -20
    echo "  ✅ PASS"
    PASS=$((PASS+1))
  else
    grep -v "^WARNING\|^Warning\|restricted method\|enable-native-access\|Restricted methods\|^frame #\|^	at \|^Caused by" "$OUTFILE" | tail -40
    echo "  ❌ FAIL"
    FAIL=$((FAIL+1))
    FAILED_LIST+=("$t")
  fi
  rm -f "$OUTFILE"
done

echo "══════════════════════════════════════════════════════════════"
echo "SUITE: $PASS passed, $FAIL failed"
if [ "$FAIL" -gt 0 ]; then
  for t in "${FAILED_LIST[@]}"; do echo "  failed: $t"; done
  exit 1
fi
echo "ALL GREEN"

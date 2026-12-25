#!/bin/bash
# Run the 12 transformer examples (J01–J12 equivalents) on GPU.
# Usage: ./run_examples.sh [01_Inference ...]   (defaults to all 12)
set -e
ROOT=/home/muller/图片/javacpp-mini-torch-aws/javacpp-mini-torch/pytorch
EX="$ROOT/src/main/java/org/bytedeco/pytorch/llm/transformers/examples"
OUT=/home/muller/图片/javacpp-mini-torch-aws/parity-benchmark/results
CLASSES="$ROOT/target/classes"
CP="$CLASSES:$(cat /tmp/parity_cp.txt)"
L=/home/muller/.javacpp/cache/pytorch-2.16.0-1.5.14-linux-x86_64-gpu.jar/org/bytedeco/pytorch/linux-x86_64-gpu
[ -f "$L/libcupti.so.13" ] && export LD_PRELOAD="$L/libcupti.so.13:/usr/lib/x86_64-linux-gnu/libmpi.so.40"
export LD_LIBRARY_PATH=$L:/usr/lib/x86_64-linux-gnu/openmpi/lib:\
/home/muller/.javacpp/cache/tokenizers-0.22.1-1.5.14-linux-x86_64.jar/org/bytedeco/tokenizers/linux-x86_64:\
/home/muller/trt_libs:\
/home/muller/miniconda3/lib/python3.13/site-packages/nvidia/cublas/lib:\
/home/muller/miniconda3/lib/python3.13/site-packages/nvidia/cudnn/lib:\
/home/muller/miniconda3/lib/python3.13/site-packages/nvidia/cusparse/lib:\
/home/muller/miniconda3/lib/python3.13/site-packages/nvidia/nccl/lib
mkdir -p "$OUT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ZOOM=${ZOOM:-8192}
if [ "$#" -eq 0 ]; then
  set -- 01_Inference 02_Pretraining 03_PostTraining 04_Peft 05_SFT 06_LoRA \
         07_DPO 08_GRPO 09_RLHF 10_AudioFinetune 11_ImageFinetune 12_VLMFinetune
fi
for cls in "$@"; do
  main="org.bytedeco.pytorch.llm.transformers.examples.Example${cls}"
  echo "=== $main ==="
  /usr/bin/time -f "WALL=%e MAXRSS=%MKB" timeout 600 java --enable-native-access=ALL-UNNAMED \
    -cp "$CP" -Xmx$ZOOM"m" -Djava.library.path="$LD_LIBRARY_PATH" "$main" \
    > "$OUT/example_${cls}.log" 2>&1 || { tail -30 "$OUT/example_${cls}.log"; exit 1; }
  grep -E "^RESULT|WALL=|MAXRSS=" "$OUT/example_${cls}.log" | tail -5
done

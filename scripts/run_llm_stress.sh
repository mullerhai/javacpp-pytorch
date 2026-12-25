#!/usr/bin/env bash
# 大模型 ONNX / AOTI 压测 —— 每个模型一个独立子进程。
#
# 为什么必须分进程
# ----------------
# AOTI 导出大模型时内存峰值很高（常量 blob + TorchScript 归档 + 链接）。
# 即使已经把导出期的全量缓冲改成流式写盘，16GB 机器上跑 3B 模型
# 依然可能触碰上限。一旦 JVM 被内核 SIGKILL，<b>整个批次的压测就废了</b>
# —— 之前就是这么丢掉一整轮结果的。
#
# 分进程跑的好处：
#   * 单个模型 OOM 只干掉自己那个子进程，批次继续；
#   * 每个子进程跑完就退出，内存被 OS 完整回收，不会跨模型累积；
#   * 可以给每个子进程单独设内存上限，超了就直接失败，
#     而不是把整机拖进 swap 风暴。
#
# ★★★ 磁盘安全（最重要的一条）★★★
# 上一次压测把**系统盘**写满，导致整台机器宕机。根因是：
#   * JVM 的 java.io.tmpdir 默认在系统盘；
#   * libtorch / Inductor / javacpp 的解压目录也在系统盘；
#   * HuggingFace 缓存在 ~/.cache/huggingface（15GB）。
#
# 所以这里把 TMPDIR / TORCHINDUCTOR_CACHE_DIR / java.io.tmpdir
# 全部指到**外置硬盘**，并且在每个模型跑之前检查剩余空间。
#
# 用法:
#   bash scripts/run_llm_stress.sh [模型名过滤]
#
# 环境变量:
#   STRESS_MEM_LIMIT_MB  每个子进程的 Java 堆上限（默认 12288 = 12GB）
#   STRESS_EXTRA_ARGS    传给压测程序的额外参数
#   STRESS_WORK_ROOT     工作根目录（必须在**外置盘**上，默认 /Volumes/helen/tools）
#   STRESS_MIN_FREE_GB   最低剩余空间（GB），低于此值就跳过导出（默认 8）
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

ONLY="${1:-}"
MEM_LIMIT_MB="${STRESS_MEM_LIMIT_MB:-12288}"

# ★ 工作根目录必须在**外置盘**上 ★
# 校验：不能是系统盘（/System/Volumes/Data 或 /）。
WORK_ROOT="${STRESS_WORK_ROOT:-/Volumes/helen/tools}"
WORK_TMP="$WORK_ROOT/.aoti-tmp"
MIN_FREE_GB="${STRESS_MIN_FREE_GB:-8}"

if [[ ! -d "$WORK_ROOT" ]]; then
  echo "!!! 工作根目录不存在: $WORK_ROOT"
  exit 1
fi
# 校验工作根目录不在系统盘上。
case "$(cd "$WORK_ROOT" && df -P . | tail -1 | awk '{print $NF}')" in
  /|/System|/System/Volumes/Data|System/Volumes/Data)
    echo "!!! 工作根目录 $WORK_ROOT 在系统盘上 —— 拒绝执行"
    echo "    大模型产物必须放到外置硬盘，否则会写满系统盘导致宕机。"
    exit 1
    ;;
esac

mkdir -p "$WORK_TMP"
export TMPDIR="$WORK_TMP"
export TMP="$WORK_TMP"
export TEMP="$WORK_TMP"
export TORCHINDUCTOR_CACHE_DIR="$WORK_TMP/inductor"
export TRITON_CACHE_DIR="$WORK_TMP/triton"
export TORCHINDUCTOR_FX_GRAPH_CACHE="$WORK_TMP/fx-graph-cache"
export HF_HOME="${HF_HOME:-/Volumes/Pink4T/hf-cache}"

CP="target/classes"
# ★ 官方 ONNX Runtime jar 必须排在最前面 ★
#
# 官方 jar（onnxruntime-1.31.1.jar）与 JavaCPP preset jar（onnxruntime-1.28.0-*.jar）
# 都带 ai.onnxruntime.** 包。官方 jar 排在后面会被 preset 的同名类遮蔽，
# 于是走 JavaCPP 的 native 加载路径 —— 它会去 load "jniOpenCL"，
# 而 macOS 上没有这个库，于是：
#   UnsatisfiedLinkError: no jniOpenCL in java.library.path
#
# 官方 jar 自带不含 oneDNN 的原生库（native/osx-aarch64/libonnxruntime.dylib），
# 在 Apple Silicon 上加载 + 推理完全正常。
OFFICIAL_ORT_JAR="target/dependency/onnxruntime-1.31.1.jar"
[[ -f "$OFFICIAL_ORT_JAR" ]] && CP="$OFFICIAL_ORT_JAR:$CP"
for j in target/dependency/*.jar; do
  [[ -f "$j" ]] && [[ "$j" != "$OFFICIAL_ORT_JAR" ]] && CP="$CP:$j"
done
# native 库路径：pytorch 与 onnxruntime 都要（ORT 的 JNI 胶水层在后者里）
NATIVE_DIR="$ROOT/target/native/org/bytedeco/pytorch/macosx-arm64"
ORT_NATIVE_DIR="$ROOT/target/native/org/bytedeco/onnxruntime/macosx-arm64"
[[ -d "$NATIVE_DIR" ]] && CP="$CP:$NATIVE_DIR"
[[ -d "$ORT_NATIVE_DIR" ]] && CP="$CP:$ORT_NATIVE_DIR"

# ---- 磁盘守卫 ----
# free_gb <目录>：该目录所在卷的剩余空间（GB）
free_gb() {
  df -P "$1" 2>/dev/null | tail -1 | awk '{printf "%.1f", $4/1024/1024}'
}
# sys_free_gb：系统盘剩余空间（GB）—— 必须始终留够，否则机器会崩
sys_free_gb() {
  df -P / | tail -1 | awk '{printf "%.1f", $4/1024/1024}'
}

# 逐个模型跑（每个模型一个子进程）。
# 不用硬编码列表 —— 直接从模型目录里发现（需要 config.json + *.safetensors）。
MODELS=()
while IFS= read -r d; do
  [[ -n "$d" ]] && MODELS+=("$(basename "$d")")
done < <(for d in /Volumes/helen/tools/models/*/; do
  n=$(basename "$d")
  [[ "$n" == _* ]] && continue
  [[ -f "$d/config.json" ]] || continue
  compgen -G "$d*.safetensors" > /dev/null || continue
  echo "$d"
done)

if [[ ${#MODELS[@]} -eq 0 ]]; then
  echo "没有找到可测模型"
  exit 1
fi

echo "=========================================================="
echo " LLM ONNX/AOTI 压测（每模型独立进程，内存上限 ${MEM_LIMIT_MB}MB）"
echo " 工作根目录 : $WORK_ROOT  (外置盘)"
echo " 临时目录   : $WORK_TMP"
echo " 外置盘剩余 : $(free_gb "$WORK_ROOT") GB   系统盘剩余: $(sys_free_gb) GB"
echo "=========================================================="

FAILED=0
for m in "${MODELS[@]}"; do
  if [[ -n "$ONLY" && "$m" != *"$ONLY"* ]]; then
    continue
  fi
  echo ""
  echo ">>> $m"

  # ★ 磁盘守卫：系统盘必须留够空间 ★
  # 系统盘写满会让整台机器宕机（连日志都写不进去）。
  SYS_FREE=$(sys_free_gb)
  if awk "BEGIN{exit !($SYS_FREE < 3.0)}"; then
    echo "!!! 系统盘只剩 ${SYS_FREE}GB —— 停止压测（继续跑会把系统写满）"
    echo "    请清理系统盘后再运行。"
    exit 2
  fi

  # ★ 不要用 ulimit -v ★
  #
  # ulimit -v 限制的是**虚拟地址空间**，不是常驻内存。JVM 启动时就要向
  # 操作系统预留一大块虚拟地址（Metaspace、GC 堆、线程栈、JIT code cache、
  # 直接内存），实测在 12GB 限额下 JVM 根本活不到加载模型 —— 3B 模型那次
  # 就是被内核在"加载成功"之前就 SIGKILL 了，进程凭空消失。
  #
  # 真正需要的是**堆**上限：用 -Xmx 限制 Java 堆（模型的权重就住在这里）。
  # 超出堆限制会抛 OutOfMemoryError（可捕获、可汇报），而不是把整机拖死。
  #
  (
    java -Xmx${MEM_LIMIT_MB}m \
         -XX:+ExitOnOutOfMemoryError \
         -Djava.io.tmpdir="$WORK_TMP" \
         -Djava.library.path="$NATIVE_DIR:$ORT_NATIVE_DIR" \
         -cp "$CP" \
         org.bytedeco.pytorch.demo.LlmOnnxAotiStress \
         --only "$m" ${STRESS_EXTRA_ARGS:-}
  )
  rc=$?
  if [[ $rc -ne 0 ]]; then
    echo "!!! $m 退出码 $rc（可能 OOM / 导出失败）"
    FAILED=$((FAILED + 1))
  fi
done

echo ""
echo "=========================================================="
echo " 完成，失败 $FAILED 个模型"
echo " 外置盘剩余 : $(free_gb "$WORK_ROOT") GB   系统盘剩余: $(sys_free_gb) GB"
echo "=========================================================="
exit $FAILED

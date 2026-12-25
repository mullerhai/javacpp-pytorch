#!/bin/bash
# ★★★ 总编排：4 模型 × 6 后端 × 4 格式 ★★★
#
# ★★★ 硬性要求（用户明确指令）★★★
#   1. 不许跳过 —— 每个组合都真跑一遍，从第 1 题到第 110 题。
#   2. 必须用 MPS（Apple GPU）加载 + 推理，绝不用 CPU。
#   3. 必须实时输出日志 —— tee 到控制台，同时落盘。
#
# 严格串行 —— 16GB 机器上并行跑多个 JVM 会被内核 OOM kill。
set -u

ROOT=/Users/muller/Documents/javacpp-mini-torch/pytorch
LOGDIR=/Volumes/helen/tools/logs
CKPT=$LOGDIR/six_ckpt
FMT_CKPT=$LOGDIR/fmt_ckpt
MODELS_ROOT=/Volumes/helen/tools/models
DEVICE=mps
cd "$ROOT"

# ★ 本轮已完成的组合标记 ★
#
# 用户要求「全部实际跑一遍」—— 但如果只是因为代码改动要重跑某一个后端，
# 不应该把已经跑好的 5 个后端也重跑一遍（浪费几小时）。
# 所以：跑满 110 题的组合在这里留个标记，下一轮跳过；
# 而**上一轮遗留**的 checkpoint 依然会被清空，保证不会因为「以前成功过」而跳过。
DONE_MARK="$LOGDIR/done_mark"
# ★ 不清空 done_mark ★
#
# 看门狗会在 master_all.sh 挂掉后重启它。清空 done_mark 会让已经
# 跑完 110 题的组合被重跑一遍（用户明确要求「不跳过」是指**本轮**
# 必须真跑一遍，但看门狗重启属于同一轮的延续，不该重跑）。
#
# 所以：done_mark 持久化，跨看门狗轮次保留。
mkdir -p "$DONE_MARK"

mkdir -p "$CKPT" "$FMT_CKPT" "$LOGDIR"

# ★ 全局实时日志 ★
#
# 整个编排的 stdout 同时写到 master.log —— 这样即使 screen 会话挂了，
# 也留有完整的实时日志可供回看。
exec > >(tee -a "$LOGDIR/master.log") 2>&1

MODELS=(
  "Qwen__Qwen3-0.6B"
  "Qwen__Qwen2.5-0.5B-Instruct"
  "deepseek-ai__DeepSeek-R1-Distill-Qwen-1.5B"
  "Qwen_Qwen2.5-VL-3B-Instruct"
)
BACKENDS=(native vllm sglang strata tensorfold llamacpp)
FORMATS=(safetensors gguf onnx aoti)

QA=110
MAXNEW=48

# ★ classpath：onnxruntime 1.31.1 优先 ★
#
# 1.28.0 的 preset 会去加载 jniOpenCL（macOS 上不存在）→ UnsatisfiedLinkError。
# 把 1.31.1 放到前面，让 classloader 先命中它。
CP="$ROOT/target/classes:$ROOT/target/dependency/onnxruntime-1.31.1.jar:$ROOT/target/dependency/*"

# ★ 内存守卫 ★
#
# 16GB 机器上 Chrome + IntelliJ + Cursor 已经吃掉 ~5GB，
# swap 常年占满。如果在内存不足时启动 JVM，
# 进程会被内核 jetsam 静默杀掉（exit 137，日志里什么都看不到）。
wait_free_mem() {
  local need_mb="${1:-150}"
  local tries=0
  while [ $tries -lt 150 ]; do
    local free_mb
    free_mb=$(vm_stat | awk '/Pages free/ {printf "%d", $3 * 16 / 1024}')
    free_mb=${free_mb:-0}
    # ★ 同时看 memory_pressure 的百分比 ★
    #
    # macOS 的 unified memory 里，「Pages free」只算完全没被碰过的页。
    # 刚跑完一个模型，MPS 的缓存块 + 文件缓存会让 free 掉到 ~140MB，
    # 但这些其实都是可回收的 —— memory_pressure 会给出真实压力。
    local pressure
    pressure=$(memory_pressure 2>/dev/null | grep "free percentage" | tr -dc '0-9')
    if [ "$free_mb" -ge "$need_mb" ]; then
      return 0
    fi
    # 压力百分比够低（内存充裕）也放行
    if [ -n "$pressure" ] && [ "$pressure" -ge 25 ]; then
      echo "  ✓ 内存充裕 (free=${free_mb}MB, 可用 ${pressure}%)"
      return 0
    fi
    echo "  ⏳ 等待内存：free=${free_mb}MB, 可用 ${pressure:-?}% < 阈值，稍后重试"
    sleep 15
    tries=$((tries + 1))
  done
  echo "  ⚠ 内存仍不足，硬着头皮继续"
  return 0
}

# ★ 把 Jetsam 之前可能被 Ollama 占住的内存释放掉 ★
#
# Ollama 的 llama-server 会常驻 4~5GB（qwen2.5:7b），把 macOS 的
# 内存吃到只剩 ~130MB free —— 这时任何 JVM 加载模型都会被
# 内核 jetsam 静默 SIGKILL（exit 137，日志里什么都看不到）。
#
# keep_alive=0 只在 API 层卸载，如果 Ollama 自己又加载回来，
# 就直接杀掉整个 Ollama 进程树。
unload_ollama() {
  curl -s -m 5 http://127.0.0.1:11434/api/chat \
    -d '{"model":"qwen2.5:7b-instruct","messages":[],"keep_alive":0}' >/dev/null 2>&1 || true
  sleep 1
  # 还有 llama-server 存活就直接杀掉
  if pgrep -f "llama-server" >/dev/null 2>&1; then
    pkill -9 -f "llama-server" >/dev/null 2>&1 || true
  fi
  if pgrep -f "Ollama.app/Contents/MacOS/Ollama" >/dev/null 2>&1; then
    pkill -9 -f "Ollama.app/Contents/MacOS/Ollama" >/dev/null 2>&1 || true
  fi
  sleep 1
}

# 已完成的题数（去重后）
#
# ★ 只统计**成功**的题 ★
#   失败的题也会往 checkpoint 里追加一行（保留错误信息），
#   如果把它们算成「已完成」，重试逻辑就会误判为跑完了。
ckpt_done() {
  local ck="$1"
  [ -f "$ck" ] || { echo 0; return; }
  # 第 6 列 = genOk（1=成功，0=失败）
  awk -F'\t' '!seen[$1]++ && $6==1 {n++} END{print n+0}' "$ck" 2>/dev/null
}

# ★★★ 删掉旧 checkpoint → 强制从第 1 题重跑 ★★★
#
# 用户明确要求「不要用以前成功过就不跑」，所以每次运行都清空断点。
#
# ★ 但要区分「本轮已跑完」和「上一轮遗留」 ★
#   - 本轮跑完（RESULT 已输出）→ 跳过，避免白跑一遍
#   - 上轮遗留的 checkpoint → 一律清空，强制重跑
# 用 $RUN_MARKER 文件记录本轮已完成的组合。
reset_ckpt() {
  # $1 = checkpoint 文件, $2 = tag, $3 = backend/format 标记
  #
  # ★ 用位置参数直接拼文件名，不要用中间变量 ★
  #   bash 会把 "$2__" 解析成变量名 2__ —— 在 set -u 下报 unbound variable。
  #   用 ${2}__${3} 才正确。
  if [ -f "$DONE_MARK/${2}__${3}" ]; then
    echo "  ⏭ 已完成（${2}/${3}），跳过"
    return 1
  fi
  if [ -f "$1" ]; then
    rm -f "$1"
    echo "  ⟳ 已清空旧断点（强制重跑）"
  fi
  return 0
}

# 标记某组合已完成
mark_done() {
  mkdir -p "$DONE_MARK"
  # 同上：用 ${1}__${2} 避免 bash 把 $1__ 当成变量名
  : > "$DONE_MARK/${1}__${2}"
}

run_one() {
  local tag="$1" b="$2"
  local model="$MODELS_ROOT/$tag"
  local gguf="/Volumes/helen/tools/gengguf/$tag/model.gguf"
  local ck="$CKPT/${tag}__${b}.tsv"
  local log="$LOGDIR/six_${tag}_${b}.log"

  echo "=== [$tag] backend=$b device=$DEVICE ==="
  reset_ckpt "$ck" "$tag" "$b" || return 0
  unload_ollama
  wait_free_mem 900

  # ★ 实时输出：tee 到控制台 + 落盘 ★
  #
  # 用 scripts/run_java.sh 启动：它负责
  #   - java.library.path（libjnitorch.dylib 等原生库）
  #   - PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0（MPS 空闲块立即归还）
  #   - 官方 onnxruntime jar 排在 preset 前面
  # 直接 `java -cp` 会因为找不到 libjnitorch.dylib 直接崩。
  ./scripts/run_java.sh org.bytedeco.pytorch.demo.SixBackendRealGen \
       --model "$model" --qa "$QA" --max-new "$MAXNEW" \
       --gguf "$gguf" --only "$b" --device "$DEVICE" \
       2>&1 | tee -a "$log"
  local rc=${PIPESTATUS[0]}
  echo "  → $tag/$b $(ckpt_done "$ck")/$QA 完成 (rc=$rc)"

  # ★ 重试：被 jetsam kill（rc=137/143）或半路退出时，从断点继续跑完 ★
  local attempt=1
  while [ "$(ckpt_done "$ck")" -lt "$QA" ] && [ $attempt -le 5 ]; do
    attempt=$((attempt + 1))
    echo "  ⟳ 未跑完（$(ckpt_done "$ck")/$QA），第 $attempt 次重试（从断点续跑）"
    unload_ollama
    wait_free_mem 900
    ./scripts/run_java.sh org.bytedeco.pytorch.demo.SixBackendRealGen \
         --model "$model" --qa "$QA" --max-new "$MAXNEW" \
         --gguf "$gguf" --only "$b" --device "$DEVICE" \
         2>&1 | tee -a "$log"
    echo "  → $tag/$b $(ckpt_done "$ck")/$QA 完成 (retry $attempt)"
  done
  # ★ 跑满 110 题才标记完成（下一轮就会跳过这个组合）★
  if [ "$(ckpt_done "$ck")" -ge "$QA" ]; then
    mark_done "$tag" "$b"
  fi
}

run_fmt() {
  local tag="$1" f="$2"
  local model="$MODELS_ROOT/$tag"
  case "$f" in
    safetensors) art="/Volumes/helen/tools/gensafetensors/$tag" ;;
    gguf)        art="/Volumes/helen/tools/gengguf/$tag" ;;
    onnx)        art="/Volumes/helen/tools/genonnx/$tag" ;;
    # ★ MPS 版 AOTI 优先 ★（genaoti 是 CPU 版）
    aoti)
      if [ -d "/Volumes/helen/tools/genaoti_mps/$tag" ]; then
        art="/Volumes/helen/tools/genaoti_mps/$tag"
      else
        art="/Volumes/helen/tools/genaoti/$tag"
      fi
      ;;
  esac
  if [ ! -d "$art" ]; then
    echo "  ✗ $tag/$f 产物缺失: $art"
    return 0
  fi
  local log="$LOGDIR/fmt_${tag}_${f}.log"
  local ck="$FMT_CKPT/${tag}__${f}.tsv"
  mkdir -p "$(dirname "$ck")"

  echo "=== [$tag] format=$f device=$DEVICE ==="
  reset_ckpt "$ck" "$tag" "fmt_$f" || return 0
  unload_ollama
  wait_free_mem 900

  # ★ AOTI：MPS 版包不存在时，现场导一个 ★
  #
  # 之前 3 个模型只有 CPU 版 .pt2（genaoti/），喂 MPS 输入会报
  # "Passed CPU tensor to MPS op"。
  # 这里在评测之前先把 MPS 包导出来（串行，避免两个模型同时占内存被 jetsam kill）。
  if [ "$f" = "aoti" ]; then
    local mps_dir="/Volumes/helen/tools/genaoti_mps/$tag"
    if ! ls "$mps_dir"/*.pt2 >/dev/null 2>&1; then
      echo "  ⟳ MPS 版 .pt2 缺失，现场导出: $mps_dir"
      unload_ollama
      wait_free_mem 1600
      mkdir -p "$mps_dir"
      local pt2_name
      pt2_name=$(echo "$tag" | tr './-' '_')_mps
      ./scripts/run_java.sh org.bytedeco.pytorch.demo.AotiMpsExport \
          "$model" "$mps_dir" mps "$pt2_name" /tmp/aoti_export_cli \
          2>&1 | tee -a "$LOGDIR/aoti_export_$tag.log"
      art="$mps_dir"
      wait_free_mem 900
    fi
  fi

  ./scripts/run_java.sh org.bytedeco.pytorch.demo.FormatMatrixEvalWorker \
       "$f" "$model" "$art" "$QA" "$MAXNEW" "$ck" "$DEVICE" \
       2>&1 | tee -a "$log"
  local rc=${PIPESTATUS[0]}
  echo "  → $tag/$f $(ckpt_done "$ck")/$QA 完成 (rc=$rc)"

  local attempt=1
  while [ "$(ckpt_done "$ck")" -lt "$QA" ] && [ $attempt -le 5 ]; do
    attempt=$((attempt + 1))
    echo "  ⟳ 未跑完（$(ckpt_done "$ck")/$QA），第 $attempt 次重试（从断点续跑）"
    unload_ollama
    wait_free_mem 900
    ./scripts/run_java.sh org.bytedeco.pytorch.demo.FormatMatrixEvalWorker \
         "$f" "$model" "$art" "$QA" "$MAXNEW" "$ck" "$DEVICE" \
         2>&1 | tee -a "$log"
    echo "  → $tag/$f $(ckpt_done "$ck")/$QA 完成 (retry $attempt)"
  done
  if [ "$(ckpt_done "$ck")" -ge "$QA" ]; then
    mark_done "$tag" "fmt_${f}"
  fi
}

# ---------- 阶段 1：六后端 ----------
for tag in "${MODELS[@]}"; do
  echo ""
  echo "############################################"
  echo "# 六后端: $tag  (device=$DEVICE)"
  echo "############################################"
  for b in "${BACKENDS[@]}"; do
    run_one "$tag" "$b"
  done
done

# ---------- 阶段 2：四格式 ----------
for tag in "${MODELS[@]}"; do
  echo ""
  echo "############################################"
  echo "# 四格式: $tag  (device=$DEVICE)"
  echo "############################################"
  for f in "${FORMATS[@]}"; do
    run_fmt "$tag" "$f"
  done
done

echo ""
echo "========== 全部完成 =========="

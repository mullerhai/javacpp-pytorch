#!/usr/bin/env bash
# Download small models from ModelScope (modelscope.cn) into pytorch/models/.
#
# ModelScope is used as the primary source because huggingface.co is unreachable
# from this network and hf-mirror.com rate-limits aggressively (HTTP 429).
#
# Usage:
#   ./scripts/download_modelscope.sh                      # all models below
#   ./scripts/download_modelscope.sh --only qwen          # substring match
#   ./scripts/download_modelscope.sh --models-dir DIR
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODELS_DIR="${MODELS_DIR:-$ROOT/models}"
ONLY=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --only) ONLY="$2"; shift 2 ;;
    --models-dir) MODELS_DIR="$2"; shift 2 ;;
    -h|--help) sed -n '1,10p' "$0"; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$MODELS_DIR"

MS_API="https://modelscope.cn/api/v1/models"

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }

# fetch_repo <repo> <dest_dir_name>
# Fetches the standard HF-style companion files + model.safetensors.
fetch_repo() {
  local repo="$1" dest_name="$2"
  if [[ -n "$ONLY" && "$repo" != *"$ONLY"* && "$dest_name" != *"$ONLY"* ]]; then
    log "skip $repo (--only=$ONLY)"
    return 0
  fi
  local dest="$MODELS_DIR/$dest_name"
  mkdir -p "$dest"
  log "======== $repo -> $dest_name ========"

  # 1) list files in the repo
  local listing
  listing=$(curl -fsSL --max-time 60 \
    "${MS_API}/${repo}/repo/files?Revision=master" 2>/dev/null)
  if [[ -z "$listing" ]]; then
    log "FAIL list $repo"
    return 1
  fi

  # 2) small companion files
  for f in config.json generation_config.json tokenizer.json tokenizer_config.json \
           special_tokens_map.json chat_template.jinja vocab.json merges.txt \
           tokenizer.model; do
    if echo "$listing" | grep -q "\"Path\":\"$f\""; then
      if [[ -s "$dest/$f" ]]; then continue; fi
      curl -fsSL --max-time 120 -o "$dest/$f" \
        "${MS_API}/${repo}/repo?Revision=master&FilePath=${f}" 2>/dev/null \
        && log "  OK $f" || log "  skip $f"
    fi
  done

  # 3) weights (model.safetensors) — large, stream to disk
  local w="$dest/model.safetensors"
  if [[ -s "$w" ]]; then
    log "  SKIP weights (present)"
  elif echo "$listing" | grep -q '"Path":"model.safetensors"'; then
    log "  GET model.safetensors (this may take a while)"
    if curl -fL --max-time 3600 --retry 3 -o "$w.partial" \
        "${MS_API}/${repo}/repo?Revision=master&FilePath=model.safetensors" \
        -w "    http=%{http_code} size=%{size_download}\n"; then
      mv "$w.partial" "$w"
      log "  OK model.safetensors $(ls -lh "$w" | awk '{print $5}')"
    else
      rm -f "$w.partial"
      log "  FAIL model.safetensors"
      return 1
    fi
  else
    log "  no model.safetensors in repo"
  fi
  return 0
}

# Qwen2.5 0.5B — qwen2 architecture, smallest instruct model
fetch_repo "Qwen/Qwen2.5-0.5B-Instruct" "Qwen__Qwen2.5-0.5B-Instruct"
# Qwen3 0.6B — qwen3 architecture (GQA + qk-norm)
fetch_repo "Qwen/Qwen3-0.6B" "Qwen__Qwen3-0.6B"
# DeepSeek-R1-Distill-Qwen-1.5B — qwen2 arch, reasoning traces
fetch_repo "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B" "deepseek-ai__DeepSeek-R1-Distill-Qwen-1.5B"

log "======== SUMMARY ========"
du -sh "$MODELS_DIR"/* 2>/dev/null || true
find "$MODELS_DIR" -name 'model.safetensors' 2>/dev/null | while read -r f; do ls -lh "$f"; done
log "done"

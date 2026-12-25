#!/bin/bash
# Download Qwen3.5-0.8B (0.8B, qwen3_5 multimodal arch) from the HF mirror.
# The mirror is reached through an unstable DNS path in this environment, so every
# fetch retries with exponential backoff instead of failing on the first hiccup.
set -u
BASE="${HF_BASE:-https://hf-mirror.com}"
REPO="${HF_REPO:-Qwen/Qwen3.5-0.8B}"
DEST="${1:-/Users/muller/Downloads/javacpp-mini-torch-master/pytorch/models/Qwen__Qwen3.5-0.8B}"
RETRIES="${RETRIES:-8}"
mkdir -p "$DEST"

# fetch <remote-name> <dest-name>
fetch() {
  local remote="$1" dest="$DEST/$2"
  if [ -s "$dest" ]; then echo "skip $2 (exists, $(wc -c < "$dest") bytes)"; return 0; fi
  local delay=2
  for attempt in $(seq 1 "$RETRIES"); do
    if curl -sS -f -m 300 -L "$BASE/$REPO/resolve/main/$remote" -o "$dest" 2>/dev/null; then
      echo "ok   $2 ($(wc -c < "$dest") bytes)"
      return 0
    fi
    echo "retry $attempt/$RETRIES $2 (sleep ${delay}s)"
    sleep "$delay"
    delay=$(( delay < 20 ? delay * 2 : 20 ))
  done
  echo "FAIL $2"
  rm -f "$dest"
  return 1
}

SMALL="config.json generation_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt chat_template.jinja preprocessor_config.json video_preprocessor_config.json model.safetensors.index.json"
for f in $SMALL; do fetch "$f" "$f"; done

# Weight shard (single file, ~1.6 GB)
fetch "model.safetensors-00001-of-00001.safetensors" "model.safetensors-00001-of-00001.safetensors"

echo "--- result ---"
ls -la "$DEST"

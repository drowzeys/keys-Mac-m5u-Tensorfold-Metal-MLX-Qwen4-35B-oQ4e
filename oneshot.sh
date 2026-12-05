#!/usr/bin/env bash
# One shot on an Apple Silicon Mac (measured on a Mac Studio M5 Ultra, 256 GB, macOS 27.2):
#   1. download mlx-community/Qwen4-35B-A3B-oQ4e-mtp (33 GiB)
#   2. fetch tokenizer.json, tokenizer_config.json and chat_template.jinja from mlx-community/Qwen4-35B-A3B-6bit (the
#      oQ4e-mtp repo ships the tokenizer as Python code; the server reads a tokenizer.json) and make the serve folder
#   3. install the prebuilt server binary from this repo's release (or --build to compile it)
#   4. start the server with the checkpoint's MTP head as the draft source
# Usage: ./oneshot.sh [--build] [--no-download] [--no-start] [--loop] [--models DIR]
#   --no-download  the checkpoints are already under MODELS; only the tokenizer files are fetched if missing
#   --loop         also fetch the Looped-Qwen4 adapter (two 23 MB bundles) and start with it at depth 3
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO=drowzeys/keys-Mac-m5u-Tensorfold-Metal-MLX-Qwen4-35B-oQ4e
TAG=v1.2
BUNDLE=tf-qwen4-35b-oq4e-macos-arm64-v1.2.tar.gz
BUNDLE_SHA256=dead6765f88b847c0a36b4d08ba9ca253287c636f6874726b3e740f9e25b88d1
BUILD=0; START=1; DOWNLOAD=1; LOOP=0; MODELS="${MODELS:-$HERE/models}"
while [ $# -gt 0 ]; do case "$1" in
  --build) BUILD=1 ;; --no-start) START=0 ;; --no-download) DOWNLOAD=0 ;; --loop) LOOP=1 ;;
  --models) MODELS="$2"; shift ;;
  *) sed -n 2,10p "$0"; exit 1 ;; esac; shift; done
[ "$(uname -sm)" = "Darwin arm64" ] || { echo "this recipe is for macOS on Apple Silicon"; exit 1; }
command -v hf > /dev/null || { echo "the Hugging Face CLI is needed: pip install -U huggingface_hub"; exit 1; }
mkdir -p "$MODELS"
M="$MODELS/Qwen4-35B-A3B-oQ4e-mtp"
if [ "$DOWNLOAD" = 1 ]; then
  hf download mlx-community/Qwen4-35B-A3B-oQ4e-mtp --local-dir "$M"
fi
[ -f "$M/config.json" ] || { echo "no checkpoint at $M"; exit 1; }
T="$MODELS/Qwen4-35B-A3B-6bit-tokenizer"
if [ ! -f "$T/tokenizer.json" ] || [ ! -f "$T/tokenizer_config.json" ] || [ ! -f "$T/chat_template.jinja" ]; then
  hf download mlx-community/Qwen4-35B-A3B-6bit tokenizer.json tokenizer_config.json chat_template.jinja --local-dir "$T"
fi
if [ "$LOOP" = 1 ]; then
  A="$MODELS/Looped-Qwen4-35B-A3B"
  if [ ! -f "$A/mlx/default_t3/loop_adapter_mlx.safetensors" ] || [ ! -f "$A/mlx/default_t2/loop_adapter_mlx.safetensors" ]; then
    hf download sliderforthewin/Looped-Qwen4-35B-A3B --include "mlx/default_t2/*" --include "mlx/default_t3/*" --local-dir "$A"
  fi
fi
# the folder the server reads: the shards and configs, plus a standard tokenizer.json and the chat template
S="$MODELS/serve"; mkdir -p "$S"
for f in "$M"/*.safetensors "$M"/config.json "$M"/generation_config.json "$M"/model.safetensors.index.json; do
  ln -sfn "$f" "$S/$(basename "$f")"
done
for f in tokenizer.json tokenizer_config.json chat_template.jinja; do ln -sfn "$T/$f" "$S/$f"; done
if [ "$BUILD" = 1 ]; then
  "$HERE/scripts/build.sh"
else
  W="$(mktemp -d)"
  curl -fL -o "$W/$BUNDLE" "https://github.com/$REPO/releases/download/$TAG/$BUNDLE"
  echo "$BUNDLE_SHA256  $W/$BUNDLE" | shasum -a 256 -c -
  tar -xzf "$W/$BUNDLE" -C "$W"
  mkdir -p "$HERE/bin"
  cp "$W"/tf-qwen4-35b-oq4e-macos-arm64-v1.2/bin/tensorfold-native "$HERE/bin/tensorfold-native.new"
  mv -f "$HERE/bin/tensorfold-native.new" "$HERE/bin/tensorfold-native"
  rm -rf "$W"
fi
"$HERE/bin/tensorfold-native" --version
if [ "$START" = 1 ]; then
  if [ "$LOOP" = 1 ]; then MODELS="$MODELS" "$HERE/scripts/serve.sh" start --loop; else MODELS="$MODELS" "$HERE/scripts/serve.sh" start; fi
fi
exit 0

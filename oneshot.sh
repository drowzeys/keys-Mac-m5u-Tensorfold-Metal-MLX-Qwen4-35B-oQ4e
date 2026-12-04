#!/usr/bin/env bash
# One shot on an Apple Silicon Mac (measured on a Mac Studio M5 Ultra, 256 GB, macOS 27.2):
#   1. download mlx-community/Qwen4-35B-A3B-oQ4e-mtp (33 GiB)
#   2. fetch tokenizer.json, tokenizer_config.json and chat_template.jinja from mlx-community/Qwen4-35B-A3B-6bit (the
#      oQ4e-mtp repo ships the tokenizer as Python code; the server reads a tokenizer.json) and make the serve folder
#   3. install the prebuilt server binary from this repo's release (or --build to compile it)
#   4. start the server with the checkpoint's MTP head as the draft source
# Usage: ./oneshot.sh [--build] [--dflash2] [--no-download] [--no-start] [--models DIR]
#   --dflash2      also download RadixArk/Qwen4-35B-A3B-Dflash2 (0.75 GiB) for scripts/serve.sh start --dflash2
#   --no-download  the checkpoints are already under MODELS; only the tokenizer files are fetched if missing
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO=drowzeys/keys-Mac-m5u-Tensorfold-Metal-MLX-Qwen4-35B-oQ4e
TAG=v1.0
BUNDLE=tf-qwen4-35b-oq4e-macos-arm64-v1.0.tar.gz
BUNDLE_SHA256=104ce5408cc906b3f80f337ff69bab4ba1e736c01af6251f5150d2a84c1db199
BUILD=0; START=1; DFLASH=0; DOWNLOAD=1; MODELS="${MODELS:-$HERE/models}"
while [ $# -gt 0 ]; do case "$1" in
  --build) BUILD=1 ;; --no-start) START=0 ;; --dflash2) DFLASH=1 ;; --no-download) DOWNLOAD=0 ;;
  --models) MODELS="$2"; shift ;;
  *) sed -n 2,10p "$0"; exit 1 ;; esac; shift; done
[ "$(uname -sm)" = "Darwin arm64" ] || { echo "this recipe is for macOS on Apple Silicon"; exit 1; }
command -v hf > /dev/null || { echo "the Hugging Face CLI is needed: pip install -U huggingface_hub"; exit 1; }
mkdir -p "$MODELS"
M="$MODELS/Qwen4-35B-A3B-oQ4e-mtp"
if [ "$DOWNLOAD" = 1 ]; then
  hf download mlx-community/Qwen4-35B-A3B-oQ4e-mtp --local-dir "$M"
  [ "$DFLASH" = 1 ] && hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir "$MODELS/Qwen4-35B-A3B-Dflash2"
fi
[ -f "$M/config.json" ] || { echo "no checkpoint at $M"; exit 1; }
T="$MODELS/Qwen4-35B-A3B-6bit-tokenizer"
if [ ! -f "$T/tokenizer.json" ] || [ ! -f "$T/tokenizer_config.json" ] || [ ! -f "$T/chat_template.jinja" ]; then
  hf download mlx-community/Qwen4-35B-A3B-6bit tokenizer.json tokenizer_config.json chat_template.jinja --local-dir "$T"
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
  cp "$W"/tf-qwen4-35b-oq4e-macos-arm64-v1.0/bin/tensorfold-native "$HERE/bin/tensorfold-native.new"
  mv -f "$HERE/bin/tensorfold-native.new" "$HERE/bin/tensorfold-native"
  rm -rf "$W"
fi
"$HERE/bin/tensorfold-native" --version
[ "$START" = 1 ] && MODELS="$MODELS" "$HERE/scripts/serve.sh" start
exit 0

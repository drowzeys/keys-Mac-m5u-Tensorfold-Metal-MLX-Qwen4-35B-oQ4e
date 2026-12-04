#!/usr/bin/env bash
# Build the TensorFold Metal server from source: upstream TensorFold at the pinned commit + this repo's patches.
# Needs macOS on Apple Silicon, Zig 0.17.0, git, and Xcode with the Metal Toolchain component. Without the
# component the build stops at the first shader; it installs without sudo:
#   xcodebuild -downloadComponent MetalToolchain
# Usage: scripts/build.sh [WORKDIR]   (default: ./build)
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${1:-$HERE/build}"
BASE=c05d9ff3
ZIG="${ZIG:-zig}"
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
"$ZIG" version | grep -q '^0\.17\.' || { echo "Zig 0.17.x is required (found: $("$ZIG" version))"; exit 1; }
[ -d "$DEVELOPER_DIR" ] || { echo "Xcode not found at $DEVELOPER_DIR (set DEVELOPER_DIR=...)"; exit 1; }
xcrun -sdk macosx metal --version > /dev/null 2>&1 || { echo "the Metal Toolchain is missing: xcodebuild -downloadComponent MetalToolchain"; exit 1; }
if [ ! -d "$WORK/TensorFold/.git" ]; then
  mkdir -p "$WORK"
  git clone https://github.com/ashhart/TensorFold.git "$WORK/TensorFold"
fi
cd "$WORK/TensorFold"
LAST="$(sed -n 's/^Subject: \[PATCH[^]]*\] //p' "$(ls "$HERE"/patches/*.patch | tail -1)" | head -1)"
case "$(git log -1 --format=%s)" in
  "$LAST"*) ;;   # the last patch is already on top
  *) git checkout -q "$BASE"
     git -c user.name=recipe -c user.email=recipe@localhost am "$HERE"/patches/*.patch ;;
esac
"$ZIG" build native -Doptimize=fast
mkdir -p "$HERE/bin"
cp zig-out/native/bin/tensorfold-native "$HERE/bin/tensorfold-native.new"
mv -f "$HERE/bin/tensorfold-native.new" "$HERE/bin/tensorfold-native"
echo "built: $HERE/bin/tensorfold-native"

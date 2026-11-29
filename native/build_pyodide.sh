#!/usr/bin/env bash
# Builds the manimlib_native wheel for the browser (Pyodide), into native/dist.
#
# Needs, on Linux (WSL works): pyodide-build in an active Python of the same minor version
# as the Pyodide release, its cross-build environment, and the Emscripten it pins:
#
#     pip install pyodide-build
#     pyodide xbuildenv install <pyodide version>
#     pyodide xbuildenv install-emscripten
#
# plus rustup, from which the Rust toolchain Pyodide asks for is installed below.
#
# NATIVE_VERSION, where set, is the version the wheel is built as (a fresh one per build keeps
# micropip from reusing an older wheel cached under the same URL).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

if [[ -n "${NATIVE_VERSION:-}" ]]; then
    cp pyproject.toml pyproject.toml.version-backup
    trap 'mv pyproject.toml.version-backup pyproject.toml' EXIT
    sed -i -E "s/^version = .*/version = \"$NATIVE_VERSION\"/" pyproject.toml
fi
rm -f "$HERE"/dist/manimlib_native-*wasm32.whl

command -v pyodide >/dev/null 2>&1 || { echo "error: pyodide-build not found" >&2; exit 1; }

XBUILDENV_EMSDK="$(ls -d "$HOME"/.cache/pyodide-build/.pyodide-xbuildenv-*/*/emsdk 2>/dev/null | head -1)"
if ! command -v emcc >/dev/null 2>&1 && [[ -n "$XBUILDENV_EMSDK" ]]; then
    # shellcheck disable=SC1091
    source "$XBUILDENV_EMSDK/emsdk_env.sh" >/dev/null
fi
command -v emcc >/dev/null 2>&1 || { echo "error: emcc not found, run pyodide xbuildenv install-emscripten" >&2; exit 1; }

TOOLCHAIN="$(pyodide config get rust_toolchain)"
echo "==> Pyodide wants Emscripten $(pyodide config get emscripten_version), Rust $TOOLCHAIN"
rustup toolchain install "$TOOLCHAIN" --profile minimal
rustup target add --toolchain "$TOOLCHAIN" wasm32-unknown-emscripten
rustup component add --toolchain "$TOOLCHAIN" rust-src || true
export RUSTUP_TOOLCHAIN="$TOOLCHAIN"
# Kept apart from the native build's target directory, which may belong to another OS
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/.cache/manimlib-native-target}"

pyodide build --outdir "$HERE/dist"
ls -1 "$HERE"/dist/*emscripten*.whl

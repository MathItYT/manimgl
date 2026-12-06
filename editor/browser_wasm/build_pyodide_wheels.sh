#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$ROOT/editor/browser_wasm/dist/wheels"
CACHE="$ROOT/.cache"
WGPU_DIR="$CACHE/wgpu-py"
WGPU_REF="${WGPU_REF:-feature/pyodide-webgpu-backend}"

die() {
    echo "error: $*" >&2
    exit 1
}

command -v python >/dev/null 2>&1 || die "python was not found"
command -v git >/dev/null 2>&1 || die "git was not found"
python -m pip --version >/dev/null 2>&1 || die "python pip is required"

mkdir -p "$OUT" "$CACHE"

# Give every development wheel a random PEP 440 version. This changes the
# wheel filename on every build and prevents micropip from reusing an older
# wheel downloaded from the same URL.
BUILD_ID="$(python - <<'PY'
import secrets
print(secrets.randbelow(10**18))
PY
)"
# The release in setup.cfg, as a dev build of it
BASE_VERSION="$(sed -n -E 's/^version = ([0-9.]+).*/\1/p' "$ROOT/setup.cfg")"
[[ -n "$BASE_VERSION" ]] || die "no version in setup.cfg"
DATACUT_VERSION="${BASE_VERSION}.dev${BUILD_ID}"
WGPU_VERSION="0.32.0.dev${BUILD_ID}"

echo "==> Browser build id: $BUILD_ID"
echo "    DataCut version: $DATACUT_VERSION"
echo "    wgpu version:    $WGPU_VERSION"


verify_wheel_version() {
    local wheel="$1"
    local expected="$2"
    WHEEL_PATH="$wheel" EXPECTED_VERSION="$expected" python - <<'PY'
import os
import zipfile

wheel = os.environ["WHEEL_PATH"]
expected = os.environ["EXPECTED_VERSION"]

with zipfile.ZipFile(wheel) as zf:
    metadata = next(
        name for name in zf.namelist()
        if name.endswith(".dist-info/METADATA")
    )
    text = zf.read(metadata).decode("utf-8")

actual = next(
    line.split(":", 1)[1].strip()
    for line in text.splitlines()
    if line.startswith("Version:")
)

if actual != expected:
    raise SystemExit(
        f"wheel version mismatch: expected {expected}, got {actual} ({wheel})"
    )
PY
}

echo "==> Building DataCut wheel"
rm -rf -- "$ROOT/build" "$ROOT/datacut.egg-info" "$ROOT/src/datacut.egg-info"
find "$OUT" -maxdepth 1 -type f -name "datacut-*.whl" -delete
SETUP_CFG_BACKUP="$CACHE/setup.cfg.pyodide-wheel-backup"
cp "$ROOT/setup.cfg" "$SETUP_CFG_BACKUP"
trap 'cp "$SETUP_CFG_BACKUP" "$ROOT/setup.cfg"; rm -f "$SETUP_CFG_BACKUP"' EXIT
sed -i -E "s/^version = .*/version = $DATACUT_VERSION/" "$ROOT/setup.cfg"
python -m pip wheel "$ROOT" --no-deps --no-cache-dir --no-build-isolation --wheel-dir "$OUT"

DATACUT_WHEEL="$(find "$OUT" -maxdepth 1 -type f -name 'datacut-*.whl' -print -quit)"
[[ -n "$DATACUT_WHEEL" ]] || die "DataCut wheel was not produced"
verify_wheel_version "$DATACUT_WHEEL" "$DATACUT_VERSION"

echo "==> Preparing wgpu-py checkout"
if [[ ! -d "$WGPU_DIR/.git" ]]; then
    git clone https://github.com/MathItYT/wgpu-py.git "$WGPU_DIR"
fi

git -C "$WGPU_DIR" fetch origin "$WGPU_REF"
git -C "$WGPU_DIR" checkout "$WGPU_REF"
git -C "$WGPU_DIR" reset --hard "origin/$WGPU_REF"

echo "==> Building browser wgpu wheel"
find "$OUT" -maxdepth 1 -type f -name "wgpu-*.whl" -delete
WGPU_VERSION_FILE="$WGPU_DIR/wgpu/_version.py"
WGPU_VERSION_BACKUP="$CACHE/wgpu-version.pyodide-wheel-backup"
cp "$WGPU_VERSION_FILE" "$WGPU_VERSION_BACKUP"
trap 'cp "$WGPU_VERSION_BACKUP" "$WGPU_VERSION_FILE"; rm -f "$WGPU_VERSION_BACKUP"; cp "$SETUP_CFG_BACKUP" "$ROOT/setup.cfg" 2>/dev/null || true; rm -f "$SETUP_CFG_BACKUP"' EXIT
sed -i -E "s/^__version__ = .*/__version__ = \"$WGPU_VERSION\"/" "$WGPU_VERSION_FILE"

(
    cd "$WGPU_DIR"
    rm -rf -- build wgpu.egg-info
    WGPU_PY_BUILD_NOARCH=1 python -m pip wheel . --no-deps --no-cache-dir --no-build-isolation --wheel-dir "$OUT"
)

WGPU_WHEEL="$(find "$OUT" -maxdepth 1 -type f -name 'wgpu-*.whl' -print -quit)"
[[ -n "$WGPU_WHEEL" ]] || die "wgpu wheel was not produced"
verify_wheel_version "$WGPU_WHEEL" "$WGPU_VERSION"

echo "==> Building the native helpers wheel"
# datacut's SVG parsing and per-frame geometry, in Rust (native/), which datacut needs: built
# here where pyodide-build is installed (see native/build_pyodide.sh), and otherwise taken
# from native/dist as last built there
find "$OUT" -maxdepth 1 -type f -name "datacut_native-*.whl" -delete
if command -v pyodide >/dev/null 2>&1; then
    NATIVE_VERSION="0.1.0.dev${BUILD_ID}" bash "$ROOT/native/build_pyodide.sh"
fi
NATIVE_SRC="$(ls -t "$ROOT"/native/dist/datacut_native-*wasm32.whl 2>/dev/null | head -1 || true)"
[[ -n "$NATIVE_SRC" ]] || die "no datacut_native wheel for Pyodide: install pyodide-build (see native/build_pyodide.sh)"
cp "$NATIVE_SRC" "$OUT/"
NATIVE_ENTRY=",
  \"native\": \"$(basename "$NATIVE_SRC")\""
echo "    using $(basename "$NATIVE_SRC")"

echo "==> Writing wheel manifest"
DATACUT_NAME="$(basename "$DATACUT_WHEEL")"
WGPU_NAME="$(basename "$WGPU_WHEEL")"

cat > "$OUT/wheels.json" <<EOF
{
  "datacut": "$DATACUT_NAME",
  "wgpu": "$WGPU_NAME"$NATIVE_ENTRY
}
EOF

echo
echo "Wheels ready:"
echo "  $DATACUT_NAME"
echo "  $WGPU_NAME"
echo "  $(basename "$NATIVE_SRC")"
echo "  wheels.json"

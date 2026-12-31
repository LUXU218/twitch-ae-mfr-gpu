#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="$ROOT/build/macos"
DIST_DIR="$ROOT/dist"
BUNDLE_NAME="Twitch"
BUNDLE_DIR="$DIST_DIR/${BUNDLE_NAME}.plugin"

ARCH_MODE="universal"
DO_INSTALL=0
DO_SIGN=1
DEPLOY_TARGET="${MACOS_DEPLOYMENT_TARGET:-11.0}"
X86_SIMD_FLAGS="${X86_SIMD_FLAGS:--mavx2 -mfma}"
CODESIGN_IDENTITY="${CODESIGN_IDENTITY:--}"
AE_PLUGINS_DIR="${AE_PLUGINS_DIR:-/Library/Application Support/Adobe/Common/Plug-ins/7.0/MediaCore}"

usage() {
    cat <<'EOF'
Usage: ./build_mac.sh [options]

Options:
  --arch <universal|native|arm64|x86_64>  Target architecture (default: universal)
  --install                               Copy built Twitch.plugin to AE MediaCore Plug-ins folder
  --no-sign                               Skip codesign step
  -h, --help                              Show this help message

Environment variables:
  MACOS_DEPLOYMENT_TARGET  Minimum macOS version (default: 11.0)
  X86_SIMD_FLAGS           Extra SIMD flags for x86_64 (default: "-mavx2 -mfma"; set empty for legacy CPUs)
  CODESIGN_IDENTITY        Signing identity (default: "-" ad-hoc signing for local Apple Silicon loading)
  AE_PLUGINS_DIR           Target install path when --install is passed
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --arch)
            [[ $# -ge 2 ]] || { echo "[ERROR] --arch requires a value" >&2; exit 1; }
            ARCH_MODE="$2"
            shift 2
            ;;
        --install)
            DO_INSTALL=1
            shift
            ;;
        --no-sign)
            DO_SIGN=0
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown option: $1" >&2
            usage
            exit 1
            ;;
    esac
done

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "[ERROR] build_mac.sh must be run on macOS (Darwin)." >&2
    exit 1
fi

if ! command -v clang++ >/dev/null 2>&1; then
    echo "[ERROR] clang++ not found. Run: xcode-select --install" >&2
    exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
    echo "[ERROR] python3 not found. Please install Xcode Command Line Tools or Python 3." >&2
    exit 1
fi

case "$ARCH_MODE" in
    universal) ARCHS=("arm64" "x86_64") ;;
    native)    ARCHS=("$(uname -m)") ;;
    arm64)     ARCHS=("arm64") ;;
    x86_64)    ARCHS=("x86_64") ;;
    *)
        echo "[ERROR] Unsupported --arch: $ARCH_MODE (expected: universal, native, arm64, x86_64)" >&2
        exit 1
        ;;
esac

mkdir -p "$BUILD_DIR" "$DIST_DIR"

compile_arch() {
    local arch="$1"
    local out_dir="$BUILD_DIR/$arch"
    mkdir -p "$out_dir"

    local common_flags=(
        -arch "$arch"
        -mmacosx-version-min="$DEPLOY_TARGET"
        -std=c++17
        -O3
        -DNDEBUG
        -Wall
        -Wextra
        -Wno-unused-parameter
        -fvisibility=hidden
        -fvisibility-inlines-hidden
    )

    if [[ "$arch" == "x86_64" && -n "$X86_SIMD_FLAGS" ]]; then
        # shellcheck disable=SC2206
        local simd_arr=($X86_SIMD_FLAGS)
        common_flags+=("${simd_arr[@]}")
    fi

    echo "[1/4] Compiling ($arch): src/twitch_main.cpp & src/twitch_gpu_metal.mm..."
    clang++ "${common_flags[@]}" \
        -c "$ROOT/src/twitch_main.cpp" \
        -o "$out_dir/twitch_main.o"

    clang++ "${common_flags[@]}" \
        -ObjC++ -fobjc-arc \
        -c "$ROOT/src/twitch_gpu_metal.mm" \
        -o "$out_dir/twitch_gpu_metal.o"

    echo "[2/4] Linking ($arch) Mach-O AE bundle..."
    clang++ \
        -arch "$arch" \
        -mmacosx-version-min="$DEPLOY_TARGET" \
        -bundle \
        -Wl,-dead_strip \
        -framework Metal \
        -framework Foundation \
        "$out_dir/twitch_main.o" \
        "$out_dir/twitch_gpu_metal.o" \
        -o "$out_dir/$BUNDLE_NAME"
}

for arch in "${ARCHS[@]}"; do
    compile_arch "$arch"
done

echo "[3/4] Generating macOS PiPL .rsrc (eSVR=13.25, mi64+ma64) & assembling ${BUNDLE_NAME}.plugin..."
rm -rf "$BUNDLE_DIR"
mkdir -p "$BUNDLE_DIR/Contents/MacOS" "$BUNDLE_DIR/Contents/Resources"

if [[ "${#ARCHS[@]}" -gt 1 ]]; then
    lipo -create \
        "$BUILD_DIR/arm64/$BUNDLE_NAME" \
        "$BUILD_DIR/x86_64/$BUNDLE_NAME" \
        -output "$BUNDLE_DIR/Contents/MacOS/$BUNDLE_NAME"
else
    cp "$BUILD_DIR/${ARCHS[0]}/$BUNDLE_NAME" "$BUNDLE_DIR/Contents/MacOS/$BUNDLE_NAME"
fi

python3 "$ROOT/src/gen_pipl.py" --mac 25 "$BUNDLE_DIR/Contents/Resources/${BUNDLE_NAME}.rsrc"

# 8-byte Classic Mac Bundle Type + Creator (eFKT + FXTC, no trailing newline)
printf 'eFKTFXTC' > "$BUNDLE_DIR/Contents/PkgInfo"

cat > "$BUNDLE_DIR/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleExecutable</key>
    <string>${BUNDLE_NAME}</string>
    <key>CFBundleIdentifier</key>
    <string>com.luxu218.ae.twitch</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>${BUNDLE_NAME}</string>
    <key>CFBundlePackageType</key>
    <string>eFKT</string>
    <key>CFBundleShortVersionString</key>
    <string>2.0.0</string>
    <key>CFBundleSignature</key>
    <string>FXTC</string>
    <key>CFBundleVersion</key>
    <string>2.0.0</string>
    <key>CSResourcesFileMapped</key>
    <true/>
    <key>LSMinimumSystemVersion</key>
    <string>${DEPLOY_TARGET}</string>
</dict>
</plist>
EOF

# Verify EntryPointFunc export
if ! nm -gU "$BUNDLE_DIR/Contents/MacOS/$BUNDLE_NAME" | grep -q "_EntryPointFunc"; then
    echo "[ERROR] Exported symbol _EntryPointFunc not found in built binary!" >&2
    exit 1
fi

if [[ "$DO_SIGN" -eq 1 ]]; then
    echo "[4/4] Signing ${BUNDLE_NAME}.plugin (identity: $CODESIGN_IDENTITY)..."
    if [[ "$CODESIGN_IDENTITY" == "-" ]]; then
        codesign --force --deep --sign - "$BUNDLE_DIR"
    else
        codesign --force --deep --options runtime --timestamp --sign "$CODESIGN_IDENTITY" "$BUNDLE_DIR"
    fi
else
    echo "[4/4] Skipping codesign (--no-sign)."
fi

echo "[DONE] Built: $BUNDLE_DIR"
file "$BUNDLE_DIR/Contents/MacOS/$BUNDLE_NAME"

if [[ "$DO_INSTALL" -eq 1 ]]; then
    echo "[INSTALL] Installing to: $AE_PLUGINS_DIR/${BUNDLE_NAME}.plugin"
    if [[ -w "$AE_PLUGINS_DIR" ]]; then
        rm -rf "$AE_PLUGINS_DIR/${BUNDLE_NAME}.plugin"
        cp -R "$BUNDLE_DIR" "$AE_PLUGINS_DIR/"
    else
        sudo mkdir -p "$AE_PLUGINS_DIR"
        sudo rm -rf "$AE_PLUGINS_DIR/${BUNDLE_NAME}.plugin"
        sudo cp -R "$BUNDLE_DIR" "$AE_PLUGINS_DIR/"
    fi
    echo "[INSTALL] Done. Restart After Effects to load Video Copilot -> Twitch."
fi

#!/usr/bin/env bash
# Run a python script with Metal GPU frame capture ENABLED, reusably.
#
# PyTorch's torch.mps.profiler.metal_capture needs the Metal capture layer inserted
# into the process. A plain unsigned CLI python can't do that even with
# MTL_CAPTURE_ENABLED=1 ("Capture layer is not inserted"). This wrapper:
#   1. makes a codesigned copy of the venv python with the debug + dyld entitlements,
#   2. force-inserts the system GPUToolsCapture dylib via DYLD_INSERT_LIBRARIES,
#   3. launches the target script with MTL_CAPTURE_ENABLED=1 and the venv on PYTHONPATH.
# After this, torch._C._mps_isCaptureEnabled() is True.
#
# IMPORTANT CAVEAT — writing a .gputrace FILE needs FULL XCODE.
#   MTLCaptureManager.supportsDestination(.gpuTraceDocument) is False with only the
#   Command Line Tools installed, so metal_capture(fname) starts/stops but writes no
#   file. With full Xcode.app installed it writes the .gputrace; without it, the only
#   supported destination is live capture into a running Xcode. The wrapper prints
#   which case you're in. (The TTFT investigation used the quantitative method in
#   PREFILL-FINDINGS.md instead, which needs none of this.)
#
# Usage:
#   VENV=~/Dev/transformers/.venv bench/mps-gputrace.sh bench/capture_gputrace.py [args...]
set -euo pipefail

VENV="${VENV:-$HOME/Dev/transformers/.venv}"
REAL="$(readlink -f "$VENV/bin/python")"
SP="$(echo "$VENV"/lib/python*/site-packages)"
CAP="/System/Library/PrivateFrameworks/GPUToolsCapture.framework/Versions/A/GPUToolsCapture"
HERE="$(cd "$(dirname "$0")" && pwd)"
PYBIN="$HERE/.capture-python"            # signed copy (git-ignored)
ENT="$HERE/.capture.entitlements"

if [[ ! -f "$CAP" ]]; then
  echo "GPUToolsCapture framework not found at $CAP — can't enable Metal capture." >&2
  exit 1
fi

# (Re)build the signed capture-python if missing or older than the real interpreter.
if [[ ! -x "$PYBIN" || "$REAL" -nt "$PYBIN" ]]; then
  cat > "$ENT" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>com.apple.security.get-task-allow</key><true/>
<key>com.apple.security.cs.allow-dyld-environment-variables</key><true/>
<key>com.apple.security.cs.disable-library-validation</key><true/>
</dict></plist>
EOF
  cp "$REAL" "$PYBIN"
  codesign -s - -f --entitlements "$ENT" "$PYBIN" >/dev/null 2>&1
  echo "built signed capture-python: $PYBIN" >&2
fi

exec env MTL_CAPTURE_ENABLED=1 DYLD_INSERT_LIBRARIES="$CAP" PYTHONPATH="$SP${PYTHONPATH:+:$PYTHONPATH}" \
  "$PYBIN" "$@"

#!/usr/bin/env bash
# qtgmc_hip VapourSynth plugin validation suite (VS-3)
#
#   tests/vs/run_vs_tests.sh [PLUGIN.so] [CLI] [-- extra test_vs_plugin.py options]
#
#   PLUGIN.so  default: build/libqtgmc_hip.so      CLI  default: build/qtgmc-hip
#   Options passed through, e.g.:  --bench (full gate-8 throughput table), --only G1,G5,
#   --clip <interlaced video>, --weights <nnedi3_weights.bin>, --jobs <N>
#
# Needs: python3 + numpy + VapourSynth (R55+, Python module), vspipe; ffmpeg is optional (without
# it a synthetic clip replaces the Jellyfish test clip). All scratch files live in a mktemp -d
# directory that is removed on exit.
#
# Thin wrapper: the cross-platform entry point is `python3 tests/vs/test_vs_plugin.py [options]`
# (build-tree defaults, temporary --workdir); on Windows use tests/vs/run_vs_tests.ps1.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"

PLUGIN="$REPO/build/libqtgmc_hip.so"
CLI="$REPO/build/qtgmc-hip"
if [[ $# -gt 0 && "$1" != -* ]]; then PLUGIN="$1"; shift; fi
if [[ $# -gt 0 && "$1" != -* ]]; then CLI="$1"; shift; fi
[[ "${1:-}" == "--" ]] && shift

fail() { echo "[FAIL] $1" >&2; exit 1; }
[[ -f "$PLUGIN" ]] || fail "plugin not found: $PLUGIN (build it or pass the path as the first argument)"
[[ -x "$CLI" ]]    || fail "CLI not found: $CLI (pass the path as the second argument)"
command -v python3 >/dev/null || fail "python3 not found"
command -v vspipe  >/dev/null || fail "vspipe not found"
python3 -c 'import numpy, vapoursynth' 2>/dev/null || fail "python3 modules numpy and vapoursynth are required"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/qtgmc_vs_tests.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT INT TERM
SECONDS=0

echo "=== qtgmc_hip VapourSynth tests: plugin $PLUGIN | CLI $CLI ==="
# -B: no __pycache__ inside the source tree
if python3 -B "$HERE/test_vs_plugin.py" --plugin "$PLUGIN" --cli "$CLI" --workdir "$WORK" "$@"; then
    echo "=== ALL VS TESTS PASSED (${SECONDS} s) ==="
else
    echo "=== VS TESTS FAILED (${SECONDS} s) ===" >&2
    exit 1
fi

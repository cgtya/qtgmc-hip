#!/usr/bin/env bash
set -euo pipefail

BIN="${1:-./build/qtgmc-hip}"
TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT

pass() { echo "[PASS] $1"; }
fail() { echo "[FAIL] $1" >&2; exit 1; }

echo "=== Testing binary: $BIN ==="

# 1. Input validation checks (must reject invalid arguments with non-zero exit)
for bad in "--block-size 7" "--block-size 64" "--subpel 3" "--luma-amp 0" "--luma-amp -1" "--fps-divisor 0"; do
    if "$BIN" --benchmark --bench-frames 2 $bad >/dev/null 2>&1; then
        fail "Expected failure for invalid args: $bad"
    fi
done
pass "CLI/config argument validation"

# 2. Synthetic benchmarks across presets, odd dimensions, border, fusion, denoisers
"$BIN" --benchmark --bench-frames 4 --bench-size 641x361 --border --preset Fast >/dev/null 2>&1
pass "Odd dimensions (641x361) + --border"

"$BIN" --benchmark --bench-frames 4 --bench-size 320x180 --preset Slower --refine-motion --subpel 4 >/dev/null 2>&1
pass "RefineMotion + QPEL"

"$BIN" --benchmark --bench-frames 4 --bench-size 320x180 --preset Fast --me-fusion high --fusion-mode adaptive >/dev/null 2>&1
pass "ME Fusion High + Adaptive"

"$BIN" --benchmark --bench-frames 4 --bench-size 320x180 --preset Fast --ez-denoise 2.0 --noise-preset Slow --stabilize-noise >/dev/null 2>&1
pass "DenoiseMC + StabilizeNoise"

"$BIN" --benchmark --bench-frames 4 --bench-size 320x180 --preset Fast --ez-denoise 2.0 --denoiser nlmeans --noise-tr 1 >/dev/null 2>&1
pass "3D NLMeans denoiser"

# 3. Real video quality & metadata regression checks (if sibling testvid_outputs exists)
IN="../testvid_outputs/interlaced_inputs/360p_Jellyfish_interlaced_tff.mkv"
GT="../testvid_outputs/ground_truth_clips/360p_Jellyfish_gt.mkv"
if [[ -f "$IN" && -f "$GT" ]] && command -v ffmpeg >/dev/null && command -v ffprobe >/dev/null; then
    check_psnr() {
        local label="$1"; local min_psnr="$2"; shift 2
        local out="$TMPDIR/out.mkv"
        "$BIN" -i "$IN" -o "$out" "$@" >/dev/null 2>&1
        local frames
        frames="$(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 "$out")"
        [[ "$frames" == "300" ]] || fail "$label: expected 300 frames, got $frames"
        local avg
        avg="$(ffmpeg -i "$out" -i "$GT" -lavfi psnr -f null - 2>&1 | grep -oE 'average:[0-9.]+' | tail -1 | cut -d: -f2)"
        awk -v a="$avg" -v m="$min_psnr" 'BEGIN{ exit !(a + 0 >= m + 0) }' || fail "$label: PSNR $avg < $min_psnr"
        pass "$label (300 frames, PSNR avg=${avg} dB >= ${min_psnr} dB)"
    }

    check_psnr "Slower default" 38.0 --preset Slower
    check_psnr "BWDIF+NNEDI3 + SourceMatch2 + Lossless1" 38.8 --preset Slower --edi BWDIF+NNEDI3 --source-match 2 --lossless 1
    check_psnr "DenoiseMC (NoiseProcess=1, Slow)" 37.0 --preset Fast --ez-denoise 2.0 --noise-preset Slow
    check_psnr "ME Fusion Low Median" 38.5 --preset Fast --me-fusion low --fusion-mode median

    # Verify color_range, SAR, and progressive field_order metadata preserved
    OUT_META="$TMPDIR/meta.mkv"
    "$BIN" -i "$IN" -o "$OUT_META" --preset Fast --fps-divisor 2 >/dev/null 2>&1
    META="$(ffprobe -v error -select_streams v:0 -show_entries stream=sample_aspect_ratio,color_range,field_order,r_frame_rate -of default=nw=1 "$OUT_META")"
    echo "$META" | grep -q "color_range=tv"           || fail "color_range not preserved: $META"
    echo "$META" | grep -q "sample_aspect_ratio=1:1"  || fail "SAR not preserved: $META"
    echo "$META" | grep -q "field_order=progressive"  || fail "field_order not progressive: $META"
    echo "$META" | grep -q "r_frame_rate=15/1"        || fail "fps-divisor=2 rate wrong: $META"
    pass "Metadata preservation & same-rate fps-divisor=2"

    # Verify 10-bit Y4M pipe round-trip
    OUT_Y4M="$TMPDIR/out10.y4m"
    ffmpeg -v error -i "$IN" -frames:v 4 -pix_fmt yuv420p10le -strict -1 -f yuv4mpegpipe - \
        | "$BIN" -i - -o "$OUT_Y4M" --preset Fast >/dev/null 2>&1
    head -c 64 "$OUT_Y4M" | grep -q "C420p10" || fail "10-bit Y4M header mismatch"
    pass "10-bit Y4M pipe round-trip"
fi

echo "=== ALL TESTS PASSED ==="

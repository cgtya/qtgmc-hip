#!/usr/bin/env bash
set -euo pipefail

BIN="${1:-./build/qtgmc-hip}"
TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT
SECONDS=0

pass() { echo "[PASS] $1"; }
fail() { echo "[FAIL] $1" >&2; exit 1; }

# Effective configuration line ("[Config] ...") printed by a tiny synthetic benchmark run
# (stderr is captured whole, so a failing run is reported instead of being masked by a pipe)
config_of() {
    local out
    out="$("$BIN" --benchmark --bench-frames 2 --bench-size 160x96 "$@" 2>&1 >/dev/null)" \
        || fail "benchmark run failed for: $* :: $(tail -n 3 <<<"$out")"
    grep -m1 '^\[Config\]' <<<"$out" || true
}
# expect_cfg <label> <fixed substring that must appear in [Config]> <args...>
expect_cfg() {
    local label="$1" pat="$2"; shift 2
    local cfg; cfg="$(config_of "$@")"
    [[ -n "$cfg" ]] || fail "$label: no [Config] line for: $*"
    grep -qF -- "$pat" <<<"$cfg" || fail "$label: expected '$pat' in: $cfg"
}
# a >= b (floating point; 'inf' compares as +infinity)
ge() { awk -v a="$1" -v b="$2" 'BEGIN{ if (a == "inf") exit 0; if (b == "inf") exit 1; exit !(a + 0 >= b + 0) }'; }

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

CFG="$("$BIN" --benchmark --bench-frames 4 --bench-size 320x180 --preset Fast --ez-denoise 2.0 --noise-preset Slow 2>&1 >/dev/null)" \
    || fail "DenoiseMC benchmark failed"
grep -qF "Noise=1(DFTTest" <<<"$CFG" && grep -qF ",MC=1," <<<"$CFG" || fail "DenoiseMC: unexpected config: $CFG"
pass "DenoiseMC (NoiseProcess=1, MC=1)"

# H4: StabilizeNoise stays on while NoiseProcess > 0 and GrainRestore + NoiseRestore > 0 (e.g. EZKeepGrain);
#     a bare EZDenoise zeroes both restore weights, so the old EZDenoise variant ran with Stab=0
CFG="$("$BIN" --benchmark --bench-frames 4 --bench-size 320x180 --preset Fast --ez-keep-grain 1.0 --noise-preset Slow --stabilize-noise 2>&1 >/dev/null)" \
    || fail "StabilizeNoise benchmark failed"
grep -qF "Noise=2(" <<<"$CFG" && grep -qF ",Stab=1," <<<"$CFG" || fail "StabilizeNoise: expected Noise=2 + Stab=1: $CFG"
pass "EZKeepGrain + StabilizeNoise (NoiseProcess=2, Stab=1)"

"$BIN" --benchmark --bench-frames 4 --bench-size 320x180 --preset Fast --ez-denoise 2.0 --denoiser nlmeans --noise-tr 1 >/dev/null 2>&1
pass "3D NLMeans denoiser"

# 3. Effective [Config] regressions (preset defaults & explicit overrides)
# H3: RepYadif is a distinct EDI mode (UltraFast default); Yadif stays plain Yadif
expect_cfg "UltraFast default EDI"      "EdiMode=RepYadif " --preset UltraFast
expect_cfg "UltraFast --edi Yadif"      "EdiMode=Yadif "    --preset UltraFast --edi Yadif
expect_cfg "Slower --edi RepYadif"      "EdiMode=RepYadif " --preset Slower --edi RepYadif
pass "EDI modes: UltraFast=RepYadif, --edi Yadif=Yadif, Slower --edi RepYadif=RepYadif"

# D-2: Placebo / VerySlow default to NoiseProcess=2 (QTGMC), --noise-process 0 turns it off
expect_cfg "Placebo NoiseProcess"  "| Noise=2(" --preset Placebo
expect_cfg "VerySlow NoiseProcess" "| Noise=2(" --preset VerySlow
CFG="$(config_of --preset Placebo --noise-process 0)"
[[ -n "$CFG" ]] && ! grep -qE "Noise=[12]" <<<"$CFG" || fail "Placebo --noise-process 0: noise still on: $CFG"
pass "Placebo/VerySlow NoiseProcess=2 default, --noise-process 0 disables"

# H5: SourceMatch>=1 raises TR2 to >=1 unless --tr2 was given explicitly
expect_cfg "Slower SM1 --tr2 0" "TR0/1/2=2/2/0 " --preset Slower --source-match 1 --tr2 0
expect_cfg "Fast SM1 (auto TR2)" "TR0/1/2=2/1/1 " --preset Fast --source-match 1
pass "SourceMatch keeps explicit --tr2 0 (2/2/0), auto TR2=1 otherwise"

# 4. D-4: TR0 frame-level scene-change detection (28/255) on a synthetic hard cut.
# Static progressive content (8 dark + 8 bright frames, flagged TFF) -> the ideal output is the
# source frame doubled. Without TR0 SCD the binomial-smoothed search clip blends the bright scene
# into the last dark fields and the frames next to the cut lose ~1.5-2.7 dB against the stable part.
if command -v ffmpeg >/dev/null; then
    CUT="$TMPDIR/cut.y4m"; CUT_REF="$TMPDIR/cut_ref.y4m"; CUT_OUT="$TMPDIR/cut_out.y4m"
    ffmpeg -v error -y \
        -f lavfi -i "testsrc2=s=320x176:r=15,format=yuv420p,trim=end_frame=1,loop=7:1:0,lutyuv=y=val*0.35+16" \
        -f lavfi -i "testsrc2=s=320x176:r=15,format=yuv420p,trim=start_frame=40:end_frame=41,setpts=PTS-STARTPTS,loop=7:1:0,lutyuv=y=val*0.5+110" \
        -filter_complex "[0][1]concat=n=2:v=1,setfield=tff" -f yuv4mpegpipe "$CUT"
    ffmpeg -v error -y -i "$CUT" -vf "setfield=prog,fps=30" -f yuv4mpegpipe "$CUT_REF"
    # Luma PSNR of output frames [s, e) against the doubled source
    win_psnr() {
        ffmpeg -i "$CUT_OUT" -i "$CUT_REF" -lavfi \
            "[0:v]trim=start_frame=${1}:end_frame=${2},setpts=N/TB[a];[1:v]trim=start_frame=${1}:end_frame=${2},setpts=N/TB[b];[a][b]psnr" \
            -f null - 2>&1 | grep -oE ' y:[0-9.inf]+' | tail -1 | cut -d: -f2
    }
    for p in Slower Fast; do
        "$BIN" -i "$CUT" -o "$CUT_OUT" --preset "$p" >/dev/null 2>&1 || fail "D-4 $p: run failed"
        stable="$(win_psnr 2 12)"; pre="$(win_psnr 13 16)"; post="$(win_psnr 16 19)"
        drop="$(awk -v s="$stable" -v p="$pre" 'BEGIN{ printf "%.2f", s - p }')"
        ge 1.1 "$drop"   || fail "D-4 $p: last pre-cut frames lost ${drop} dB (stable ${stable}, pre-cut ${pre}) > 1.1 dB"
        ge "$post" 41.5  || fail "D-4 $p: first post-cut frames PSNR ${post} < 41.5 dB"
        pass "D-4 TR0 scene cut ($p): stable=${stable} pre-cut=${pre} (drop ${drop} <= 1.1 dB) post-cut=${post} >= 41.5 dB"
    done
fi

# 5. Real video quality & metadata regression checks (if sibling testvid_outputs exists)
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
    check_psnr "BWDIF+NNEDI3 + SourceMatch2 + Lossless1" 39.3 --preset Slower --edi BWDIF+NNEDI3 --source-match 2 --lossless 1
    check_psnr "DenoiseMC (NoiseProcess=1, Slow)" 37.0 --preset Fast --ez-denoise 2.0 --noise-preset Slow
    check_psnr "ME Fusion Low Median" 38.5 --preset Fast --me-fusion low --fusion-mode median

    # Short clean clip (first 16 interlaced frames) shared by the H1 / H3 / D-1 checks
    CLIP="$TMPDIR/clip16.y4m"; NOISY="$TMPDIR/noisy16.y4m"; OUT_C="$TMPDIR/clip_out.y4m"
    ffmpeg -v error -y -i "$IN" -frames:v 16 -f yuv4mpegpipe "$CLIP"

    # Luma PSNR of the output's original-parity lines (frame 2k top field, 2k+1 bottom field, TFF)
    # against the clean source fields; prints the lower of the two parities
    field_psnr() {
        local out="$1" t b
        t="$(ffmpeg -i "$out" -i "$CLIP" -lavfi "[0:v]select='not(mod(n\,2))',field=top,setpts=N/TB[a];[1:v]field=top,setpts=N/TB[b];[a][b]psnr" -f null - 2>&1 | grep -oE ' y:[0-9.inf]+' | tail -1 | cut -d: -f2)"
        b="$(ffmpeg -i "$out" -i "$CLIP" -lavfi "[0:v]select='mod(n\,2)',field=bottom,setpts=N/TB[a];[1:v]field=bottom,setpts=N/TB[b];[a][b]psnr" -f null - 2>&1 | grep -oE ' y:[0-9.inf]+' | tail -1 | cut -d: -f2)"
        [[ -n "$t" && -n "$b" ]] || fail "field_psnr: could not measure $out"
        if ge "$t" "$b"; then echo "$b"; else echo "$t"; fi
    }

    # Sanity: Lossless=1 on the clean clip re-inserts the source lines bit-exactly
    "$BIN" -i "$CLIP" -o "$OUT_C" --preset Slower --lossless 1 >/dev/null 2>&1
    [[ "$(field_psnr "$OUT_C")" == "inf" ]] || fail "Lossless=1: source lines not bit-exact on clean clip"
    pass "Lossless=1 re-inserts source lines bit-exactly"

    # H1: NoiseProcess=1 + Lossless / SourceMatch must use the denoised source, not re-insert the noise
    ffmpeg -v error -y -i "$CLIP" -vf "noise=c0s=7:c0f=t:c0_seed=12345" -f yuv4mpegpipe "$NOISY"
    raw="$(ffmpeg -i "$NOISY" -i "$CLIP" -lavfi psnr -f null - 2>&1 | grep -oE ' y:[0-9.inf]+' | tail -1 | cut -d: -f2)"
    "$BIN" -i "$NOISY" -o "$OUT_C" --preset Slower --ez-denoise 3 --lossless 1 >/dev/null 2>&1
    ll="$(field_psnr "$OUT_C")"
    ge "$ll" "$(awk -v r="$raw" 'BEGIN{ print r + 1.0 }')" \
        || fail "H1 Lossless=1: denoised source lines ${ll} dB not >= raw noisy ${raw} dB + 1.0"
    pass "H1 EZDenoise 3 + Lossless=1: source lines ${ll} dB vs raw noisy ${raw} dB (>= +1.0 dB)"
    "$BIN" -i "$NOISY" -o "$OUT_C" --preset Slower --ez-denoise 3 --source-match 1 >/dev/null 2>&1
    sm="$(field_psnr "$OUT_C")"
    ge "$sm" "$(awk -v r="$raw" 'BEGIN{ print r + 0.8 }')" \
        || fail "H1 SourceMatch=1: source lines ${sm} dB not >= raw noisy ${raw} dB + 0.8"
    pass "H1 EZDenoise 3 + SourceMatch=1: source lines ${sm} dB vs raw noisy ${raw} dB (>= +0.8 dB)"

    # H3 / D-1: RepYadif (Yadif + luma-only Repair mode 2) vs plain Yadif
    plane_md5() { ffmpeg -v error -i "$1" -vf "extractplanes=$2" -f md5 - ; }
    "$BIN" -i "$CLIP" -o "$TMPDIR/sl_rep.y4m" --preset Slower --edi RepYadif >/dev/null 2>&1
    "$BIN" -i "$CLIP" -o "$TMPDIR/sl_yad.y4m" --preset Slower --edi Yadif    >/dev/null 2>&1
    [[ "$(md5sum < "$TMPDIR/sl_rep.y4m")" != "$(md5sum < "$TMPDIR/sl_yad.y4m")" ]] \
        || fail "H3: Slower --edi RepYadif output identical to --edi Yadif"
    pass "H3 Slower: --edi RepYadif output differs from --edi Yadif"
    "$BIN" -i "$CLIP" -o "$TMPDIR/uf_rep.y4m" --preset UltraFast            >/dev/null 2>&1
    "$BIN" -i "$CLIP" -o "$TMPDIR/uf_yad.y4m" --preset UltraFast --edi Yadif >/dev/null 2>&1
    [[ "$(plane_md5 "$TMPDIR/uf_rep.y4m" y)" != "$(plane_md5 "$TMPDIR/uf_yad.y4m" y)" ]] \
        || fail "D-1: UltraFast RepYadif luma identical to Yadif"
    for pl in u v; do
        [[ "$(plane_md5 "$TMPDIR/uf_rep.y4m" $pl)" == "$(plane_md5 "$TMPDIR/uf_yad.y4m" $pl)" ]] \
            || fail "D-1: UltraFast RepYadif changed chroma plane $pl (Repair must be luma-only)"
    done
    pass "D-1 UltraFast: RepYadif vs Yadif luma differs, U/V bit-identical (luma-only Repair)"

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

echo "=== ALL TESTS PASSED (${SECONDS} s) ==="

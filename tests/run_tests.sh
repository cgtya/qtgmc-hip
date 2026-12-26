#!/usr/bin/env bash
set -euo pipefail

BIN="${1:-./build/qtgmc-hip}"
TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT
SECONDS=0

pass() { echo "[PASS] $1"; }
skip() { echo "[SKIP] $1"; }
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
"$BIN" --benchmark --bench-frames 2 --bench-size 160x96 --preset Draft --order Bff >/dev/null 2>&1 \
    || fail "Expected case-insensitive --order Bff to succeed"
pass "CLI/config argument validation and case-insensitive --order"

# Values that used to be clamped, replaced by a default, or half-parsed: [Error] naming the option, rc != 0
while read -r opt val; do
    if err="$("$BIN" --benchmark --bench-frames 2 --bench-size 160x96 "$opt" "$val" 2>&1 >/dev/null)"; then
        fail "Expected failure for: $opt $val"
    fi
    grep -q -- "^\[Error\].*$opt" <<<"$err" || fail "$opt $val: no [Error] naming the option: $err"
done <<'EOF'
--tr0 3
--tr1 -2
--tr2 4
--tr2 2abc
--rep0 8
--rep2 80
--nsize 7
--nns -2
--qual 3
--pscrn 5
--etype 2
--source-match 4
--lossless 3
--noise-process 3
--noise-tr 3
--sharpness nan
--sharpness 1.5foo
--svthin inf
--svthin -1
--sigma nan
--ez-denoise nan
--show-noise nan
--match-enhance nan
--luma-str nan
--crf abc
--order foo
--bench-size 0x0
--bench-size -64x96
--bench-size 64x1
--bench-size 64xabc
--bench-frames 0
EOF
pass "Out-of-range, NaN/Inf and malformed option values are rejected"

for size in 1x2 2x2 16x2 17x5 31x33; do
    "$BIN" --benchmark --bench-frames 3 --bench-size "$size" --preset Slower >/dev/null 2>&1 || fail "tiny size $size"
done
pass "Tiny frame sizes (1x2 .. 31x33)"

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
expect_cfg "--no-stabilize-noise" ",Stab=0," --preset Fast --ez-keep-grain 1.0 --noise-preset Slow --no-stabilize-noise
pass "EZKeepGrain + StabilizeNoise (NoiseProcess=2, Stab=1), --no-stabilize-noise overrides the preset"

"$BIN" --benchmark --bench-frames 4 --bench-size 320x180 --preset Fast --ez-denoise 2.0 --denoiser nlmeans --noise-tr 1 >/dev/null 2>&1
pass "3D NLMeans denoiser"

"$BIN" --benchmark --bench-frames 4 --bench-size 320x180 --preset Placebo --rep0 14 --rep2 21 --svthin 0.7 >/dev/null 2>&1
pass "Placebo (SLRad=3, Sbb=3) + Rep0=14 + Rep2=21 + SVThin"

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

# 3b. Phase 3 SourceMatch configuration & validation
# run_bench <args...>: tiny synthetic benchmark; sets BENCH_RC and BENCH_ERR (stderr)
run_bench() {
    BENCH_RC=0
    BENCH_ERR="$("$BIN" --benchmark --bench-frames 2 --bench-size 160x96 "$@" 2>&1 >/dev/null)" || BENCH_RC=$?
}
expect_reject() {
    local label="$1"; shift
    run_bench "$@"
    [[ "$BENCH_RC" -ne 0 ]] || fail "$label: expected rejection (rc != 0) for: $*"
    grep -q '^\[Error\]' <<<"$BENCH_ERR" || fail "$label: no [Error] line for: $*"
}
expect_reject "Draft + SourceMatch"            --preset Draft --source-match 1
expect_reject "MatchPreset slower than Preset" --preset Fast --source-match 1 --match-preset Slower
expect_reject "D3-c ME Fusion + SourceMatch"   --preset Slower --me-fusion low --source-match 1
pass "SourceMatch rejects Draft, MatchPreset < Preset and --me-fusion (D3-c)"

expect_cfg "Slower SM2 MatchEdi2" "MatchEdi2=NNEDI3(" --preset Slower --source-match 2
expect_cfg "Slower SM2 MatchTR2"  "MatchTR2=1 "       --preset Slower --source-match 2
expect_cfg "Medium SM2 MatchEdi2" "MatchEdi2=Bob "    --preset Medium --source-match 2
expect_cfg "Fast SM2 --match-tr2 2 (B5)" "MatchTR2=2 " --preset Fast --source-match 2 --match-tr2 2
pass "SourceMatch [Config]: Slower MatchEdi2=NNEDI3/MatchTR2=1, Medium MatchEdi2=Bob, B5 MatchTR2=2"

# Main EDI = NNEDI3 without weights: a hard [Error] only, no redundant MatchEdi2 [Warning]
run_bench --edi NNEDI3 --nnedi3-weights /nonexistent --source-match 2
[[ "$BENCH_RC" -ne 0 ]] && grep -q '^\[Error\]' <<<"$BENCH_ERR" \
    || fail "NNEDI3 w/o weights + SM2: expected [Error] and rc != 0 (rc=$BENCH_RC)"
! grep -q '^\[Warning\]' <<<"$BENCH_ERR" || fail "NNEDI3 w/o weights + SM2: unexpected [Warning]: $BENCH_ERR"
# T2: main EDI needs no weights -> MatchEdi2 NNEDI3 falls back to EDI with a [Warning], run succeeds
run_bench --edi EDI --nnedi3-weights /nonexistent --source-match 2 --preset Slower
[[ "$BENCH_RC" -eq 0 ]] || fail "T2 EDI + SM2 w/o weights: rc=$BENCH_RC :: $BENCH_ERR"
grep -q '^\[Config\].*MatchEdi2=EDI' <<<"$BENCH_ERR" || fail "T2: [Config] must show the MatchEdi2 in use: $BENCH_ERR"
grep -q '^\[Warning\].*MatchEdi2 falls back from NNEDI3 to EDI' <<<"$BENCH_ERR" \
    || fail "T2 EDI + SM2 w/o weights: missing MatchEdi2 -> EDI [Warning]: $BENCH_ERR"
pass "Missing NNEDI3 weights: main NNEDI3 -> [Error] only; T2 --edi EDI -> MatchEdi2 EDI fallback [Warning], rc=0"

# SM0 zero-cost ring (no SourceMatch sub-rings) and SM1/2/3 sub-ring sizes (Slower: L1=TR1=2, MatchTR2=1)
for spec in "0:ring=11 src=8 sm=0/0/0" "1:sm=6/0/0" "2:sm=6/4/0" "3:sm=6/4/4"; do
    sm="${spec%%:*}"; want="${spec#*:}"
    run_bench --preset Slower --source-match "$sm"
    [[ "$BENCH_RC" -eq 0 ]] || fail "Ring SM$sm: benchmark failed (rc=$BENCH_RC)"
    ring="$(grep -m1 '^\[Ring\]' <<<"$BENCH_ERR" || true)"
    grep -qF -- "$want" <<<"$ring" || fail "Ring SM$sm: expected '$want' in: ${ring:-<no [Ring] line>}"
done
pass "[Ring] Slower: SM0 ring=11 src=8 sm=0/0/0 (zero cost), SM1 6/0/0, SM2 6/4/0, SM3 6/4/4"

# B1 (TR1=0) and H5 + SM3 (explicit --tr2 0) edge configurations run cleanly
for args in "--preset Slower --source-match 1 --tr1 0" "--preset Slower --source-match 3 --tr2 0"; do
    run_bench $args
    [[ "$BENCH_RC" -eq 0 ]] || fail "SourceMatch edge config failed: $args :: $(tail -n 3 <<<"$BENCH_ERR")"
done
pass "SourceMatch B1 (SM1 --tr1 0) and H5+SM3 (--tr2 0) run cleanly"

# 3c. CLI I/O safety & Y4M metadata regression tests (no ffmpeg or external clips required)
make_synth_y4m() {
    local dst="$1" hdr="$2" nframes="$3"
    python3 - "$dst" "$hdr" "$nframes" <<'PY'
import sys
dst, hdr, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
w, h = 64, 64
with open(dst, "wb") as fp:
    fp.write((hdr + "\n").encode("ascii"))
    for f in range(n):
        fp.write(b"FRAME\n")
        y = bytes([((x + y + f * 7) % 200) + 20 for y in range(h) for x in range(w)])
        uv = bytes([128] * ((w // 2) * (h // 2)))
        fp.write(y + uv + uv)
PY
}

M2_IN="$TMPDIR/m2_in.y4m"
make_synth_y4m "$M2_IN" "YUV4MPEG2 W64 H64 F25:1 It A1:1 C420mpeg2" 2
M2_MD5="$(md5sum < "$M2_IN")"

# M2a: Same input and output path (direct + symlink) must fail without truncating source
if "$BIN" -i "$M2_IN" -o "$M2_IN" --preset Draft >/dev/null 2>&1; then
    fail "M2: same input/output path unexpectedly succeeded"
fi
[[ "$(md5sum < "$M2_IN")" == "$M2_MD5" ]] || fail "M2: direct same-path run modified input file!"
ln -s "$M2_IN" "$TMPDIR/m2_link.y4m"
if "$BIN" -i "$M2_IN" -o "$TMPDIR/m2_link.y4m" --preset Draft >/dev/null 2>&1; then
    fail "M2: symlinked same input/output path unexpectedly succeeded"
fi
[[ "$(md5sum < "$M2_IN")" == "$M2_MD5" ]] || fail "M2: symlink same-path run modified input file!"

# M2b: Pipeline validation failure must not create or truncate the output path
M2_NOOUT="$TMPDIR/m2_must_not_exist.y4m"
if "$BIN" -i "$M2_IN" -o "$M2_NOOUT" --edi NNEDI3 --nnedi3-weights /nonexistent >/dev/null 2>&1; then
    fail "M2: missing weights run unexpectedly succeeded"
fi
[[ ! -e "$M2_NOOUT" ]] || fail "M2: output file was created despite pipeline initialization failure"
pass "M2: same input/output path rejected (direct + symlink) and output not opened before pipeline init"

# L1 & L5: Y4M XCOLORRANGE=FULL/LIMITED and 420jpeg/420paldv chroma siting preserved on round-trip
L1_FULL="$TMPDIR/l1_full.y4m"; L1_LIM="$TMPDIR/l1_lim.y4m"; L5_PAL="$TMPDIR/l5_pal.y4m"
make_synth_y4m "$L1_FULL" "YUV4MPEG2 W64 H64 F25:1 It A1:1 C420jpeg XCOLORRANGE=FULL" 3
make_synth_y4m "$L1_LIM"  "YUV4MPEG2 W64 H64 F25:1 It A1:1 C420jpeg XCOLORRANGE=LIMITED" 3
make_synth_y4m "$L5_PAL"  "YUV4MPEG2 W64 H64 F25:1 It A1:1 C420paldv" 2
"$BIN" -i "$L1_FULL" -o "$TMPDIR/l1_full_out.y4m" --preset Fast >/dev/null 2>&1 || fail "L1 full run failed"
"$BIN" -i "$L1_LIM"  -o "$TMPDIR/l1_lim_out.y4m"  --preset Fast >/dev/null 2>&1 || fail "L1 limited run failed"
"$BIN" -i "$L5_PAL"  -o "$TMPDIR/l5_pal_out.y4m"  --preset Draft >/dev/null 2>&1 || fail "L5 paldv run failed"
HDR_FULL="$(head -n 1 "$TMPDIR/l1_full_out.y4m")"
HDR_LIM="$(head -n 1 "$TMPDIR/l1_lim_out.y4m")"
HDR_PAL="$(head -n 1 "$TMPDIR/l5_pal_out.y4m")"
grep -q "XCOLORRANGE=FULL"    <<<"$HDR_FULL" || fail "L1: missing XCOLORRANGE=FULL in: $HDR_FULL"
grep -q "XCOLORRANGE=LIMITED" <<<"$HDR_LIM"  || fail "L1: missing XCOLORRANGE=LIMITED in: $HDR_LIM"
grep -q "C420jpeg"            <<<"$HDR_FULL" || fail "L5: C420jpeg not preserved in: $HDR_FULL"
grep -q "C420paldv"           <<<"$HDR_PAL"  || fail "L5: C420paldv not preserved in: $HDR_PAL"
pass "L1 & L5: Y4M XCOLORRANGE=FULL/LIMITED and C420jpeg/C420paldv chroma siting preserved"

# 3b. Auto-Tune (accuracy gates: tests/autotune/validate_autotune.py)
# make_moving_y4m <path> <tff|bff|prog> <frames> <I tag>: smooth random texture panning 2 pixels per field
make_moving_y4m() {
    python3 - "$@" <<'PY'
import random, sys
path, kind, n, tag = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
w, h, tw = 192, 128, 192 + 4 * int(sys.argv[3]) + 16
rnd = random.Random(7)
cells = [[rnd.randrange(40, 216) for _ in range(tw // 6 + 2)] for _ in range(h // 6 + 2)]
def px(x, y):
    i, j, fx, fy = x // 6, y // 6, x % 6, y % 6
    a, b = cells[j], cells[j + 1]
    return ((a[i] * (6 - fx) + a[i + 1] * fx) * (6 - fy) + (b[i] * (6 - fx) + b[i + 1] * fx) * fy) // 36
tex = [bytes(px(x, y) for x in range(tw)) for y in range(h)]
uv = bytes([128]) * (w // 2 * (h // 2) * 2)
with open(path, "wb") as fp:
    fp.write(f"YUV4MPEG2 W{w} H{h} F25:1 I{tag} A1:1 C420mpeg2\n".encode())
    for k in range(n):
        t = {"tff": (2 * k, 2 * k + 1), "bff": (2 * k + 1, 2 * k), "prog": (2 * k, 2 * k)}[kind]
        fp.write(b"FRAME\n" + b"".join(tex[y][2 * t[y & 1]:2 * t[y & 1] + w] for y in range(h)) + uv)
PY
}
# expect_auto <label> <expected exit code> <args...>: stderr is left in $AUTO_ERR
expect_auto() {
    local label="$1" want="$2" rc=0; shift 2
    AUTO_ERR="$("$BIN" "$@" 2>&1 >/dev/null)" || rc=$?
    [[ "$rc" == "$want" ]] || fail "$label: expected exit code $want, got $rc :: $(tail -n 3 <<<"$AUTO_ERR")"
}
# at_line <CLI: line>: the options behind -i and -o as $at_args. Paths may be quoted, and contain spaces
at_line() {
    mapfile -d '' -t at_args < <(python3 -c 'import shlex, sys
a = shlex.split(sys.argv[1][5:])
i = a.index("-o")
sys.stdout.write("".join(x + "\0" for x in a[i + 2:]))' "$1")
}
AT_BFF="$TMPDIR/at_bff.y4m"; AT_PROG="$TMPDIR/at_prog.y4m"
make_moving_y4m "$AT_BFF"  bff  100 t      # flagged TFF: the measured order must win
make_moving_y4m "$AT_PROG" prog 100 t

# The source analysis alone, without a GPU
HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 expect_auto "Auto dry-run without a GPU" 0 -i "$AT_BFF" --auto-dry-run
at_line "$(grep '^CLI: ' <<<"$AUTO_ERR")"
grep -qF "$AT_BFF" <<<"$(grep '^CLI: qtgmc-hip -i .* -o output.mkv ' <<<"$AUTO_ERR")" && [[ "${at_args[*]}" == "--preset Slower --order bff" ]] \
    || fail "Auto dry-run: no CLI line: $AUTO_ERR"
grep -qF 'VS:  clip = core.qtgmc_hip.QTGMC(clip, Preset="Slower", TFF=False)' <<<"$AUTO_ERR" || fail "Auto dry-run: no VS line: $AUTO_ERR"
grep -q "flagged TFF, but its motion is BFF" <<<"$AUTO_ERR" || fail "Auto dry-run: no warning about the wrong flag: $AUTO_ERR"
grep -q "^\[Auto\] Warning: no trial runs, .*no usable GPU" <<<"$AUTO_ERR" || fail "Auto dry-run without a GPU: no warning: $AUTO_ERR"
pass "Auto-Tune: --auto-dry-run needs neither -o nor a GPU and prints the CLI and VS lines"

"$BIN" -i "$AT_BFF" --auto-dry-run --auto-json - --preset Fast --tr2 1 2>/dev/null >"$TMPDIR/at.json" || fail "Auto --auto-json - failed"
expect_auto "Auto --auto-json <file>" 0 -i "$AT_BFF" --auto-dry-run --auto-json "$TMPDIR/at_Ünï.json" --preset Fast --tr2 1
# All wall-clock times are in the line "timing"; everything else must repeat exactly
at_steady() { grep -v '^ *"timing"' "$1"; }
cmp -s <(at_steady "$TMPDIR/at.json") <(at_steady "$TMPDIR/at_Ünï.json") || fail "Auto --auto-json: stdout and file differ"
for opt in --stabilize-noise --no-stabilize-noise; do
    expect_auto "Auto $opt" 0 -i "$AT_BFF" --auto-dry-run "$opt"
    grep -q "^CLI: .* $opt\$" <<<"$AUTO_ERR" || fail "Auto $opt: not in the CLI line: $AUTO_ERR"
done
python3 - "$TMPDIR/at.json" <<'PY' || fail "Auto --auto-json: unexpected report: $(cat "$TMPDIR/at.json")"
import json, sys
r = json.load(open(sys.argv[1], encoding="utf-8"))
assert r["field_order"]["order"] == "BFF" and r["field_order"]["confidence"] == "high"
p, t = r["recommendation"]["params"], r["trials"]
assert (p["Preset"], p["TFF"], p["TR2"]) == ("Fast", False, 1)
assert t["status"] == "scored" and len(t["candidates"]) == 5, t["reason"]
assert next(c["params"] for c in t["candidates"] if c["id"] == t["winner"]) == p
assert all(c["params"]["TR2"] == 1 and "EZDenoise" not in c["params"] for c in t["candidates"])
assert all(c["verdict"] and len(c["scores"]) >= 1 for c in t["candidates"]) and "trials_ms" in r["timing"]
assert r["recommendation"]["exit_code"] == 0 and r["content"]["type"] == "interlaced"
PY
pass "Auto-Tune: --auto-json to stdout and to a UTF-8 path, explicit options are kept, trial runs repeat exactly"

expect_auto "Auto progressive dry-run" 3 -i "$AT_PROG" --auto-dry-run
echo "keep me" > "$TMPDIR/at_keep.y4m"
expect_auto "Auto progressive" 3 --auto -i "$AT_PROG" -o "$TMPDIR/at_keep.y4m"
grep -q "The source is progressive" <<<"$AUTO_ERR" || fail "Auto progressive: no guidance: $AUTO_ERR"
[[ "$(cat "$TMPDIR/at_keep.y4m")" == "keep me" ]] || fail "Auto progressive: the existing output was touched"
expect_auto "Auto --auto-force" 0 --auto --auto-force -i "$AT_PROG" -o "$TMPDIR/at_out.y4m" --preset Draft
pass "Auto-Tune: progressive input stops with exit code 3 and leaves the output alone, --auto-force continues"

for n in 20 100; do   # shorter and longer than the buffered opening frames
    make_moving_y4m "$TMPDIR/at_in.y4m" bff "$n" t
    cat "$TMPDIR/at_in.y4m" | "$BIN" --auto -i - -o "$TMPDIR/at_pipe.y4m" --preset Fast 2>"$TMPDIR/at_err" >/dev/null \
        || fail "Auto stdin ($n frames): $(tail -n 3 "$TMPDIR/at_err")"
    grep -q "prefix only" "$TMPDIR/at_err" || fail "Auto stdin ($n frames): 'prefix only' missing"
    at_line "$(grep '^CLI: ' "$TMPDIR/at_err")"     # what the trial runs picked
    [[ "${at_args[*]}" == "--preset Fast --order bff"* ]] || fail "Auto stdin ($n frames): settings '${at_args[*]}'"
    "$BIN" -i "$TMPDIR/at_in.y4m" -o "$TMPDIR/at_direct.y4m" "${at_args[@]}" >/dev/null 2>&1
    cmp -s "$TMPDIR/at_pipe.y4m" "$TMPDIR/at_direct.y4m" || fail "Auto stdin ($n frames): output differs from a direct run"
    got="$(( ($(wc -c < "$TMPDIR/at_pipe.y4m") - $(head -n 1 "$TMPDIR/at_pipe.y4m" | wc -c)) / (6 + 192 * 128 * 3 / 2) ))"
    [[ "$got" == "$((2 * n))" ]] || fail "Auto stdin ($n frames): expected $((2 * n)) frames, got $got"
done
pass "Auto-Tune: stdin Y4M replay is bit-identical to a direct run (20 and 100 frames)"

expect_auto "--preset auto" 1 -i "$AT_BFF" -o "$TMPDIR/at_no.y4m" --preset auto
grep -q "^\[Error\].*--auto" <<<"$AUTO_ERR" || fail "--preset auto: no hint at --auto: $AUTO_ERR"
expect_auto "--auto-force alone" 1 -i "$AT_BFF" -o "$TMPDIR/at_no.y4m" --auto-force
expect_auto "--auto-json over the input" 1 -i "$AT_BFF" --auto-dry-run --auto-json "$AT_BFF"
expect_auto "empty --auto-json" 1 -i "$AT_BFF" --auto-dry-run --auto-json ""
grep -q "^\[Error\] --auto-json" <<<"$AUTO_ERR" || fail "empty --auto-json: unexpected message: $AUTO_ERR"
ln -s "$AT_BFF" "$TMPDIR/at_link.y4m"
expect_auto "--auto-json over the input by another name" 1 -i "$AT_BFF" --auto-dry-run --auto-json "$TMPDIR/at_link.y4m"
expect_auto "--auto-json onto the output" 1 --auto -i "$AT_BFF" -o "$TMPDIR/at_no.y4m" --auto-json "$TMPDIR/./at_no.y4m"
expect_auto "--auto-challenge on an encode" 1 --auto -i "$AT_BFF" -o "$TMPDIR/at_no.y4m" --auto-challenge
grep -q "^\[Error\] --auto-challenge.*--auto-dry-run" <<<"$AUTO_ERR" || fail "--auto --auto-challenge: unexpected message: $AUTO_ERR"
expect_auto "--auto-challenge alone" 1 -i "$AT_BFF" -o "$TMPDIR/at_no.y4m" --auto-challenge
expect_auto "--auto-dry-run --device -1" 1 -i "$AT_BFF" --auto-dry-run --device -1
grep -q "^\[Error\].*--device" <<<"$AUTO_ERR" || fail "--auto-dry-run --device -1: unexpected message: $AUTO_ERR"
expect_auto "--auto onto the input" 1 --auto -i "$AT_BFF" -o "$AT_BFF"
expect_auto "bad --auto-grain" 1 -i "$AT_BFF" --auto-dry-run --auto-grain some
[[ ! -e "$TMPDIR/at_no.y4m" && "$(head -c 9 "$AT_BFF")" == "YUV4MPEG2" ]] || fail "Auto: a rejected run touched a file"
pass "Auto-Tune: invalid option combinations are rejected before anything is written"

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
else
    skip "D-4 TR0 scene cut (ffmpeg not found)"
fi

# 4b. Damaged input and encoder selection
if command -v ffmpeg >/dev/null && command -v ffprobe >/dev/null; then
    GOOD="$TMPDIR/good.y4m"; BAD="$TMPDIR/bad.y4m"; BAD_OUT="$TMPDIR/bad_out.y4m"
    ffmpeg -v error -y -f lavfi -i "testsrc2=s=160x96:r=25,format=yuv420p" -frames:v 6 -f yuv4mpegpipe "$GOOD"
    count_frames() { ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 "$1"; }
    # expect_input_error <label> <input> <message>: rc != 0 and an [Error] with the message
    expect_input_error() {
        local err
        if err="$("$BIN" -i "$2" -o "$BAD_OUT" --preset Fast 2>&1 >/dev/null)"; then fail "$1: rc=0"; fi
        grep -q "^\[Error\].*$3" <<<"$err" || fail "$1: expected '$3' in: $err"
    }
    head -c "$(( $(stat -c %s "$GOOD") - 5000 ))" "$GOOD" > "$BAD"
    expect_input_error "Truncated Y4M" "$BAD" "truncated inside frame 6"
    [[ "$(count_frames "$BAD_OUT")" == 10 ]] || fail "Truncated Y4M: the 5 complete frames were not delivered"
    { cat "$GOOD"; echo "GARBAGE"; } > "$BAD"
    expect_input_error "Corrupt Y4M frame marker" "$BAD" "no FRAME marker after frame 6"
    head -c 100000 /dev/zero > "$BAD"
    expect_input_error "Oversized Y4M header" "$BAD" "header line longer"
    pass "Damaged Y4M: truncated frame, bad marker and oversized header -> [Error], complete frames kept"

    if "$BIN" -i "$GOOD" -o "$TMPDIR/enc8.mkv" --preset Draft >/dev/null 2>&1; then
        ffmpeg -v error -y -f lavfi -i "testsrc2=s=160x96:r=25,format=yuv420p12le" -frames:v 3 -strict -1 -f yuv4mpegpipe "$BAD"
        "$BIN" -i "$BAD" -o "$TMPDIR/enc12.mkv" --preset Draft >/dev/null 2>&1 || fail "12-bit input: default encoder failed"
        got="$(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,pix_fmt -of csv=p=0 "$TMPDIR/enc12.mkv")"
        [[ "$got" == "ffv1,yuv420p12le" ]] || fail "12-bit default encoder: expected ffv1,yuv420p12le, got $got"
        if err="$("$BIN" -i "$BAD" -o "$TMPDIR/enc12b.mkv" --codec libx264 --preset Draft 2>&1 >/dev/null)"; then
            fail "12-bit --codec libx264: expected rejection"
        fi
        grep -q "^\[Error\].*does not support yuv420p12le" <<<"$err" || fail "12-bit --codec libx264: $err"
        ffmpeg -v error -y -f lavfi -i "testsrc2=s=160x96:r=25,format=yuv420p16le" -frames:v 3 -strict -1 -f yuv4mpegpipe "$BAD"
        "$BIN" -i "$BAD" -o "$TMPDIR/enc16.mkv" --preset Draft >/dev/null 2>&1 || fail "16-bit input: default encoder failed"
        got="$(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,pix_fmt -of csv=p=0 "$TMPDIR/enc16.mkv")"
        [[ "$got" == "ffv1,yuv420p16le" ]] || fail "16-bit default encoder: expected ffv1,yuv420p16le, got $got"
        pass "Encoder pixel formats: 12-bit and 16-bit fall back to ffv1, explicit libx264 is rejected by name"

        # Corrupt packets in the middle of a stream: skipped with a warning, the rest is still processed
        ffmpeg -v error -y -f lavfi -i "testsrc2=s=160x96:r=25,format=yuv420p" -frames:v 48 -c:v libx264 -g 6 \
            -bsf:v "noise=amount=if(between(n\,20\,27)\,3\,0)" "$TMPDIR/cut.mkv"
        err="$("$BIN" -i "$TMPDIR/cut.mkv" -o "$BAD_OUT" --preset Draft 2>&1 >/dev/null)" || fail "Damaged FFmpeg input: rc != 0: $err"
        grep -q "^\[Warning\] FFmpeg:" <<<"$err" || fail "Damaged FFmpeg input: no [Warning] in: $err"
        got="$(count_frames "$BAD_OUT")"
        (( got > 48 && got < 96 )) || fail "Damaged FFmpeg input: expected 49..95 of 96 frames, got $got"
        pass "Damaged FFmpeg input: corrupt packets skipped with a [Warning] ($got of 96 frames)"

        # M1: damaged packets mid-file (frame 20) and near EOF (frame 56 of 0..59, reported while the
        # frame-threaded decoder drains). Every frame ffmpeg recovers must arrive, including the ones
        # queued behind the last damaged packet. ProRes rejects packets with codes other than
        # AVERROR_INVALIDDATA, Ut Video with AVERROR_INVALIDDATA.
        for spec in "prores_ks|yuv422p10le|15|mov" "utvideo|yuv420p|20|mkv"; do
            IFS='|' read -r codec pix amount ext <<<"$spec"
            CORRUPT="$TMPDIR/corrupt_$codec.$ext"
            ffmpeg -v error -y -f lavfi -i "testsrc2=s=160x96:r=25,format=$pix" -frames:v 60 -c:v "$codec" \
                -bsf:v "noise=amount=if(eq(n\,20)+eq(n\,56)\,$amount\,0)" "$CORRUPT"
            want="$({ ffmpeg -v error -i "$CORRUPT" -map 0:v -fps_mode passthrough -f framecrc - 2>/dev/null || true; } | grep -c '^0,')"
            (( want > 56 && want < 60 )) || fail "M1 $codec: unsuitable test clip, ffmpeg decodes $want of 60 frames"
            err="$("$BIN" -i "$CORRUPT" -o "$BAD_OUT" --preset Draft --fps-divisor 2 2>&1 >/dev/null)" || fail "M1 $codec: rc != 0: $err"
            got="$(count_frames "$BAD_OUT")"
            [[ "$got" == "$want" ]] || fail "M1 $codec: got $got frames, ffmpeg recovers $want"
            grep -q "skipped $(( 60 - want )) corrupt video packet" <<<"$err" || fail "M1 $codec: no skipped total in: $err"
            pass "M1 $codec: damage mid-file and near EOF skipped, all $got frames ffmpeg recovers are kept"
        done

        # M2: FFmpeg opens "file:x" as x, so the prefix must not bypass the same-file check
        cp "$CORRUPT" "$TMPDIR/uri.mkv"
        for io in "file:$TMPDIR/uri.mkv|$TMPDIR/uri.mkv" "$TMPDIR/uri.mkv|file:$TMPDIR/uri.mkv"; do
            if err="$("$BIN" -i "${io%%|*}" -o "${io#*|}" --preset Draft 2>&1 >/dev/null)"; then fail "M2: accepted $io"; fi
            grep -q "^\[Error\].*same file" <<<"$err" || fail "M2: expected a same-file error for $io: $err"
            cmp -s "$CORRUPT" "$TMPDIR/uri.mkv" || fail "M2: source modified by $io"
        done
        pass "M2: file: prefix on either path does not bypass the same-file check"
    else
        skip "Encoder selection and damaged FFmpeg input (CLI built without FFmpeg)"
    fi
else
    skip "Damaged input and encoder selection (ffmpeg or ffprobe not found)"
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
        LAST_PSNR="$avg"
        pass "$label (300 frames, PSNR avg=${avg} dB >= ${min_psnr} dB)"
    }
    # md5 of the decoded video stream (PSNR / md5 checks use .mkv: .y4m fps metadata breaks psnr pairing)
    video_md5() { ffmpeg -v error -i "$1" -map 0:v -f md5 - ; }

    check_psnr "Slower default" 38.0 --preset Slower
    SM0_PSNR="$LAST_PSNR"
    check_psnr "BWDIF+NNEDI3 + SourceMatch2 + Lossless1" 39.3 --preset Slower --edi BWDIF+NNEDI3 --source-match 2 --lossless 1
    check_psnr "DenoiseMC (NoiseProcess=1, Slow)" 37.0 --preset Fast --ez-denoise 2.0 --noise-preset Slow
    check_psnr "ME Fusion Low Median" 38.5 --preset Fast --me-fusion low --fusion-mode median

    # Phase 3: full SourceMatch 1/2/3 (Slower). Each level must beat SM0 and produce a distinct output;
    # SM2 >= SM1 is deliberately not required in general (Medium uses MatchEdi2=Bob, 3C note (a))
    declare -A SM_MD5=()
    for spec in "1:38.7" "2:39.0" "3:39.0"; do
        sm="${spec%%:*}"
        check_psnr "Slower SourceMatch=$sm" "${spec#*:}" --preset Slower --source-match "$sm"
        ge "$LAST_PSNR" "$SM0_PSNR" && [[ "$LAST_PSNR" != "$SM0_PSNR" ]] \
            || fail "Slower SourceMatch=$sm: PSNR $LAST_PSNR not above SM0 $SM0_PSNR"
        SM_MD5[$sm]="$(video_md5 "$TMPDIR/out.mkv")"
    done
    [[ "${SM_MD5[1]}" != "${SM_MD5[2]}" && "${SM_MD5[2]}" != "${SM_MD5[3]}" && "${SM_MD5[1]}" != "${SM_MD5[3]}" ]] \
        || fail "Slower SourceMatch 1/2/3 outputs not pairwise distinct: ${SM_MD5[*]}"
    pass "Slower SourceMatch 1/2/3: all above SM0 (${SM0_PSNR} dB), outputs pairwise distinct"
    check_psnr "Medium SourceMatch=2 (MatchEdi2=Bob)" 38.3 --preset Medium --source-match 2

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
    for lvl in 2 3; do
        "$BIN" -i "$NOISY" -o "$OUT_C" --preset Slower --ez-denoise 3 --source-match "$lvl" >/dev/null 2>&1 \
            || fail "H1 SourceMatch=$lvl: run failed"
        sm="$(field_psnr "$OUT_C")"
        ge "$sm" "$(awk -v r="$raw" 'BEGIN{ print r + 0.8 }')" \
            || fail "H1 SourceMatch=$lvl: source lines ${sm} dB not >= raw noisy ${raw} dB + 0.8"
        pass "H1 EZDenoise 3 + SourceMatch=$lvl: source lines ${sm} dB vs raw noisy ${raw} dB (>= +0.8 dB)"
    done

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

    # Phase 3 short clips: 1 / 3 interlaced frames x SM {1,2,3} x MatchTR2 {0,1,2} x FPSDiv {1,2},
    # plus B1 (SM1 --tr1 0) and H5+SM3 (--tr2 0): exact frame count, no crash, no SmRing / [Error]
    for n in 1 3; do
        SHORT="$TMPDIR/short$n.y4m"
        ffmpeg -v error -y -i "$IN" -frames:v "$n" -f yuv4mpegpipe "$SHORT"
        cases=()
        for lvl in 1 2 3; do for t in 0 1 2; do for fd in 1 2; do
            cases+=("$fd|--source-match $lvl --match-tr2 $t --fps-divisor $fd")
        done; done; done
        cases+=("1|--source-match 1 --tr1 0" "1|--source-match 3 --tr2 0")
        for c in "${cases[@]}"; do
            fd="${c%%|*}"; args="${c#*|}"
            err="$("$BIN" -i "$SHORT" -o "$TMPDIR/short_out.y4m" --preset Slower $args 2>&1 >/dev/null)" \
                || fail "Short clip ($n fr) $args: run failed :: $(tail -n 3 <<<"$err")"
            ! grep -qE 'SmRing|^\[Error\]' <<<"$err" || fail "Short clip ($n fr) $args: $err"
            got="$(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 "$TMPDIR/short_out.y4m")"
            [[ "$got" == "$(( 2 * n / fd ))" ]] || fail "Short clip ($n fr) $args: expected $(( 2 * n / fd )) frames, got $got"
        done
    done
    pass "Short clips (1/3 frames) x SM 1-3 x MatchTR2 0-2 x FPSDiv 1/2 + B1 + H5/SM3: exact frame counts, no errors"

    # Verify color_range, SAR, and progressive field_order metadata preserved
    OUT_META="$TMPDIR/meta.mkv"
    "$BIN" -i "$IN" -o "$OUT_META" --preset Fast --fps-divisor 2 >/dev/null 2>&1
    META="$(ffprobe -v error -select_streams v:0 -show_entries stream=sample_aspect_ratio,color_range,field_order,r_frame_rate -of default=nw=1 "$OUT_META")"
    echo "$META" | grep -q "color_range=tv"           || fail "color_range not preserved: $META"
    echo "$META" | grep -q "sample_aspect_ratio=1:1"  || fail "SAR not preserved: $META"
    echo "$META" | grep -q "field_order=progressive"  || fail "field_order not progressive: $META"
    echo "$META" | grep -q "r_frame_rate=15/1"        || fail "fps-divisor=2 rate wrong: $META"
    pass "Metadata preservation & same-rate fps-divisor=2"

    # Verify 10-bit Y4M pipe round-trip (header + exact frame count + pixel format)
    OUT_Y4M="$TMPDIR/out10.y4m"
    ffmpeg -v error -i "$IN" -frames:v 4 -pix_fmt yuv420p10le -strict -1 -f yuv4mpegpipe - \
        | "$BIN" -i - -o "$OUT_Y4M" --preset Fast >/dev/null 2>&1
    head -n 1 "$OUT_Y4M" | grep -q "C420p10" || fail "10-bit Y4M header mismatch"
    Y4M10_INFO="$(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=pix_fmt,nb_read_frames -of csv=p=0 "$OUT_Y4M")"
    grep -q "yuv420p10le,8" <<<"$Y4M10_INFO" || fail "10-bit Y4M round-trip expected yuv420p10le,8 got: $Y4M10_INFO"
    pass "10-bit Y4M pipe round-trip ($Y4M10_INFO)"
else
    skip "Real-clip PSNR & metadata regression checks (missing $IN, $GT, ffmpeg, or ffprobe)"
fi

echo "=== ALL TESTS PASSED (${SECONDS} s) ==="

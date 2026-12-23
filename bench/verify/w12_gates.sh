#!/usr/bin/env bash
# Wave 12 gates on a built tree, one command: kernels defined once, unit tests, matvec and check-n bit equality, the two-card
# fit against g9-server's number, then speed. Run it on the GPU host, from the repo root, after the build.
#
#   QWEN4=/models/Qwen4-..-00001-of-00002.gguf MTP=/models/mtp-..Q8_0.gguf bench/verify/w12_gates.sh [out.txt]
#
# Optional: QWEN27=file GLIMMER=file (their --fit lines), BIN=build/bin, IMAGE=ruby-gfx900-build:latest ("" = no container),
# MOUNT="-v /models:/models" (more docker volumes), PROMPTS="a.txt b.py" (check-n prompts), SPEED=0 (skip the timed runs).
# Every GPU step holds /tmp/bench.lock, starts below 50 C edge and runs under mi25-kit/mi25-thermal.sh (junction 85, HBM 80).
# Exit code: the number of failed gates.
# It ends early if the kernel log shows a GPU or IOMMU error: a card in that state can take the host down (w12-track4.txt).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$PWD
: "${QWEN4:?set QWEN4 to file 1 of the Qwen4-35B-A3B GGUF}" "${MTP:?set MTP to the MTP head GGUF}"
BIN=${BIN:-build/bin} IMAGE=${IMAGE-ruby-gfx900-build:latest} OUT=${1:-bench/verification/w12-gates.txt}
PROMPTS=${PROMPTS:-tests/longprompt.txt} SPEED=${SPEED:-1}
THERMAL=$ROOT/mi25-kit/mi25-thermal.sh
NAME=w12gates-$$
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT; trap "exit 100" TERM
fails=0
: > "$OUT"
say() { echo "$*" | tee -a "$OUT"; }
verdict() { if (($1 == 0)); then say "PASS  $2"; else say "FAIL  $2"; fails=$((fails + 1)); fi; }

vols=(-v "$ROOT:$ROOT")
mapfile -t dirs < <(for f in "$QWEN4" "$MTP" "${QWEN27:-}" "${GLIMMER:-}"; do
  [[ -n $f ]] && { dirname "$f"; dirname "$(readlink -f "$f")"; }; done | sort -u)   # the files' folders, and those a link leads to
for d in "${dirs[@]}"; do vols+=(-v "$d:$d:ro"); done
# in the build container if there is one, with VAR=value words before the command as its environment
box() {
  local env=()
  while [[ "$1" == *=* ]]; do env+=("$1"); shift; done
  if [[ -z $IMAGE ]]; then env "${env[@]}" "$@"; return; fi
  local e=(); for v in "${env[@]}"; do e+=(-e "$v"); done
  # shellcheck disable=SC2086
  docker run --rm --init --name "$NAME" --device=/dev/kfd --device=/dev/dri --ulimit memlock=-1 -u "$(id -u):$(id -g)" \
    $(for g in video render; do getent group $g | awk -F: '{print "--group-add " $3}'; done) \
    -e HOME=/tmp "${e[@]}" "${vols[@]}" ${MOUNT:-} -w "$ROOT" "$IMAGE" "$@"
}
kernel_bad() {
  (sudo -n dmesg --since "@$since" 2>/dev/null || journalctl -k --since "@$since" 2>/dev/null) | grep -ciE 'page fault|ring .* timeout|gpu reset|VM_L2|Invalidation Time-out|DMA (Read|Write).*fault|LOCKUP'
}
gpu() {   # box, under the lock and the watchdog
  export -f box; export IMAGE NAME ROOT MOUNT
  exec 9> /tmp/bench.lock; flock 9
  "$THERMAL" cool 50
  local lines; lines=$(declare -p vols)
  "$THERMAL" run --on-stop "docker kill $NAME" -- bash -c "$lines; box \"\$@\"" _ "$@" 2> >(tee "$TMP/err" >&2)
  local rc=$?
  exec 9>&-
  local bad; bad=$(kernel_bad)
  ((bad == 0)) || { echo "FAIL  $bad GPU or IOMMU errors in the kernel log after: $*; stopped" | tee -a "$OUT" >&2; kill -TERM $$; }
  return $rc
}

say "Wave 12 gates, $(git rev-parse --short HEAD 2>/dev/null || echo '?'), $(date -u +%FT%TZ)"
since=$(date +%s)

say ""; say "=== kernels: each defined in one object ==="
if [[ -d ${BIN%/bin}/CMakeFiles/g9core.dir/src/kernels ]]; then
  find "${BIN%/bin}/CMakeFiles/g9core.dir/src/kernels" -name '*.hip.o' > "$TMP/objs"
  # shellcheck disable=SC2046
  box nm --defined-only -A $(cat "$TMP/objs") 2>/dev/null | grep '__device_stub__' | grep -v k_unit | awk '{print $NF}' | sort > "$TMP/stubs"
  dup=$(uniq -d < "$TMP/stubs" | wc -l)
  [[ -s $TMP/stubs ]] && ((dup == 0)); verdict $? "$(wc -l < "$TMP/stubs") kernels in $(wc -l < "$TMP/objs") objects, $dup defined twice"
else say "SKIP  no object files beside $BIN"; fi

say ""; say "=== unit tests ==="
box "$BIN/g9-loader-test" "$QWEN4" "$MTP" > "$TMP/o" 2>&1; rc=$?; verdict $rc "g9-loader-test: $(tail -1 "$TMP/o")"
mi25-kit/test-mi25-thermal.sh > "$TMP/o" 2>&1; rc=$?; verdict $rc "$(tail -1 "$TMP/o")"
# one tensor of every (type, shape), 1 and 4 columns, against ggml's CPU dequant and the generic kernels ("blk.": the Qwen4
# n-gram table does not fit a 16 GB card); then the prefill dequant and GEMMs
for nt in 1 4; do
  gpu "$BIN/g9-mvtest" "$QWEN4" --match blk. --nt $nt > "$TMP/o" 2>&1; rc=$?; verdict $rc "g9-mvtest, $nt column(s): $(grep MVTEST "$TMP/o" | tail -1)"
done
gpu G9_DQ_SKIP_BIG=1 "$BIN/g9-dqtest" "$QWEN4" > "$TMP/o" 2>&1; rc=$?; verdict $rc "g9-dqtest: $(grep -v mi25-thermal "$TMP/o" | tail -1)"

say ""; say "=== check-n, row split ==="
for p in $PROMPTS; do
  for kv in 1 0; do
    gpu G9_RSPLIT=0,1 G9_KV_HOST=$kv G9_PROMPT_MAX=2800 "$BIN/g9-gen" "$QWEN4" --mtp-file "$MTP" -f "$p" --check-n > "$TMP/o" 2>&1; rc=$?
    line=$(grep 'columns differ' "$TMP/o" | tail -1)
    [[ $rc == 0 && $line == *"check-n: 0 of"* ]]; verdict $? "KV_HOST=$kv $(basename "$p"): ${line:-rc $rc, no result line}"
  done
done

say ""; say "=== g9-info --fit gpu (the cards' free memory now) ==="
fit() { say "-- $*"; gpu "$@" 2>&1 | sed -n '/^ *fit (/,$p' | grep -v mi25-thermal | tee -a "$OUT"; }
fit G9_RSPLIT=0,1 G9_KV_HOST=1 "$BIN/g9-info" "$QWEN4" --fit gpu --mtp-file "$MTP"
[[ -n ${QWEN27:-} ]] && fit G9_TSPLIT=0,1 "$BIN/g9-info" "$QWEN27" --fit gpu
[[ -n ${GLIMMER:-} ]] && fit G9_TSPLIT=0,1 "$BIN/g9-info" "$GLIMMER" --fit gpu

if ((SPEED)); then
  say ""; say "=== speed (one run each: compare against the last wave's file, same prompt) ==="
  p=${PROMPTS%% *}
  for a in "--mtp 0 -n 400 -f $p" "--mtp auto -n 400 -f $p" "--pp 8192"; do
    # shellcheck disable=SC2086
    gpu G9_RSPLIT=0,1 G9_KV_HOST=1 "$BIN/g9-gen" "$QWEN4" --mtp-file "$MTP" --ctx 16384 $a > "$TMP/o" 2>&1; rc=$?
    verdict $rc "g9-gen $a"; grep -E 'tok/s|mi25-thermal|exceeds|what\(\)' "$TMP/o" | sed 's/^/      /' | tee -a "$OUT"
  done
fi

say ""; say "=== kernel log since the start ==="
bad=$(kernel_bad)
((bad == 0)); verdict $? "$bad page faults, ring timeouts, GPU resets or IOMMU errors"
"$THERMAL" status | tee -a "$OUT"
say ""; say "$fails gate(s) failed"
exit $((fails > 99 ? 99 : fails))

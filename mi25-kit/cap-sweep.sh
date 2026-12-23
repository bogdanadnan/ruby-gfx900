#!/usr/bin/env bash
# Decode and prefill speed, power and peak temperatures at several power caps, with g9-gen in the build container. Root
# (sudo) for the caps. Each run is its own mi25-thermal.sh run: the cap is set for that run only and put back after it. The
# lock is taken for the three runs of a cap (about 5 minutes) and is held whenever the cap is lowered.
#
#   MODEL=/models/x.gguf MTP=/models/mtp.gguf PROMPT=/path/prompt.txt mi25-kit/cap-sweep.sh OUTDIR [caps]
#
# caps: default "250 220 200 200 220 250" (there and back, so that drift falls on every cap alike). Optional: IMAGE, BIN
# (build/bin), LOCK (/tmp/bench.lock), COOL (start below this edge temperature, 50), N (tokens to decode, 800).
# The sweep ends at the first run that fails or leaves a GPU or IOMMU error in the kernel log: a card in that state can take the
# host down with it. OUTDIR gets a log and a CSV of the samples a run; the table goes to stdout and OUTDIR/summary.txt.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 2
ROOT=$PWD
: "${MODEL:?}" "${PROMPT:?}"
OUT=${1:?OUTDIR}; CAPS=${2:-250 220 200 200 220 250}
IMAGE=${IMAGE:-ruby-gfx900-build:latest} BIN=${BIN:-build/bin} LOCK=${LOCK:-/tmp/bench.lock} COOL=${COOL:-50} N=${N:-800}
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
T=$ROOT/mi25-kit/mi25-thermal.sh
NAME=capsweep-$$
trap 'docker kill $NAME >/dev/null 2>&1; exit 130' INT TERM HUP
# the files' folders, and those a link leads to
mapfile -t dirs < <(for f in "$MODEL" "${MTP:-$MODEL}" "$PROMPT"; do dirname "$f"; dirname "$(readlink -f "$f")"; done | sort -u)
vols=(); for d in "${dirs[@]}"; do vols+=(-v "$d:$d:ro"); done
mtp=(); [[ -n ${MTP:-} ]] && mtp=(--mtp-file "$MTP")
grp=(); for g in video render; do id=$(getent group $g | cut -d: -f3); [[ -n $id ]] && grp+=(--group-add "$id"); done

KERNEL_BAD='page fault|ring .* timeout|gpu reset|VM_L2|Invalidation Time-out|DMA (Read|Write).*fault|LOCKUP'
one() {   # label, cap, g9-gen arguments
  local tag=$1 cap=$2 since; shift 2
  "$T" cool "$COOL"
  since=$(date +%s)
  sudo "$T" run --cap "$cap" --log "$OUT/$tag.csv" --on-stop "docker kill $NAME" -- \
    docker run --rm --init --name "$NAME" --device=/dev/kfd --device=/dev/dri --ulimit memlock=-1 -u "$(id -u):$(id -g)" "${grp[@]}" \
    -e HOME=/tmp -e G9_RSPLIT="${G9_RSPLIT-0,1}" -e G9_KV_HOST="${G9_KV_HOST-1}" "${vols[@]}" -v "$ROOT:$ROOT" -w "$ROOT" "$IMAGE" \
    "$BIN/g9-gen" "$MODEL" "${mtp[@]}" "$@" > "$OUT/$tag.log" 2>&1
  local rc=$?
  "$T" status >> "$OUT/$tag.log"
  ((rc == 99)) && echo "$tag: STOPPED BY THE WATCHDOG"
  grep -q "another writer changed a cap" "$OUT/$tag.log" && echo "$tag: the cap moved during the run: not a $cap W result"
  local bad; bad=$(sudo dmesg --since "@$since" | grep -ciE "$KERNEL_BAD")
  ((bad)) && { echo "$tag: $bad GPU or IOMMU errors in the kernel log"; rc=1; }
  ((rc)) && echo "$tag: failed ($rc), the sweep ends here: see $OUT/$tag.log"
  return $rc
}
i=0
for cap in $CAPS; do
  i=$((i + 1))
  exec 9> "$LOCK"; flock 9
  one "$i-$cap-auto" "$cap" -f "$PROMPT" -n "$N" --mtp auto || exit 1
  one "$i-$cap-mtp0" "$cap" -f "$PROMPT" -n "$N" --mtp 0 || exit 1
  one "$i-$cap-pp" "$cap" --pp 8192 --ctx 16384 || exit 1
  exec 9>&-
done 2>&1 | tee "$OUT/notes.txt"
rc=${PIPESTATUS[0]}
python3 - "$OUT" <<'P' | tee "$OUT/summary.txt"
import csv, glob, os, re, sys
rows = {}
for f in glob.glob(sys.argv[1] + '/*-*-*.csv'):
    i, cap, what = os.path.basename(f)[:-4].split('-')
    log = open(f[:-4] + '.log', errors='replace').read()
    nums = [float(x) for x in re.findall(r'([0-9.]+) tok/s', log)]
    s = list(csv.DictReader(open(f)))
    t = {}
    for r in s: t.setdefault(r['s'], []).append(r)
    both = [sum(float(x['watts']) for x in v) * len({x['card'] for x in v}) / len(v) for v in t.values()]
    busy = sorted(b for b in both if b > 0.6 * max(both))
    rows.setdefault((what, int(cap)), []).append((int(i), nums, max(int(r['edge']) for r in s), max(int(r['junction']) for r in s),
        max(int(r['hbm']) for r in s), max(both), sum(busy) / len(busy)))
print('run   cap W  pass  tok/s in the log            edge  junction  HBM  peak W (all cards)  mean W while busy')
for (what, cap), v in sorted(rows.items(), key=lambda x: (x[0][0], -x[0][1])):
    for i, n, e, j, m, p, b in sorted(v):
        print(f'{what:5} {cap:5}  {i:4}  {" ".join(map(str, n)):27} {e:4}  {j:8}  {m:3}  {p:18.0f}  {b:17.0f}')
P
exit "$rc"

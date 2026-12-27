# Upstream v0.17 Muse Glimmer 1.5 on this rig — what it offers, what breaks

Survey of `~/vega-bench/ruby-gfx900` at `6ac7b63` (v0.17, `ninja -C build`; the checkout needs the
`omp` link fix in `CMakeLists.txt` that is already applied there). Measured Dec 27 on the 12× V340 rig.
Read with `docs/multi-gpu.md` §Muse Glimmer (our fork's numbers).

## The layout that fits

Upstream's 2-rank tensor split (`G9_TSPLIT=0,1`, the README's dual-16-GiB mode) does **not** fit our
8.56 GB dies — `g9-info --fit` at `--ctx 0`:

    card 0 (rank 0): weights 8.67 GB + buffers 2.02 GB = 10.69 of 8.56 GB free
    card 1 (rank 1): weights 8.31 GB + buffers 2.09 GB = 10.40 of 8.56 GB free

So upstream Glimmer runs here only as a 4-rank tensor split. Two dies a PSU group (a PSU feeds cards
0-3 / 4-7 / 8-11 and does not hold four dies at full power, `docs/nemochonk-optimizations.md` P1):

    G9_TSPLIT=0,1,4,5      # card 0 8.56 of 8.56 GB at --ctx 145408; 1/4, 4/5 fit to --ctx 453632

`CommN` reports `4 ranks, butterfly all-reduce, 4 of 8 mailboxes in the reader's VRAM, the rest in host
memory` — it handles a box whose cards only reach inside a pair (0-1, 4-5), unlike Glimmer's own
drafter path (below).

## Numbers on the 4-rank tensor split (cards 0,1,4,5)

| what | tok/s |
|---|---|
| plain decode (`--mtp 0`, `-p "The capital of France is" -n 100 --temp 0 --no-think`) | **32.7** |
| `--lookup` (copies only, no drafter) | **63.7** (84/84 drafts, 6.25 tokens a pass) |
| prefill `--pp 512` / `--pp 1024` | **70.7 / 70.5** |
| `test_glimmer_state` 1 slot / 2 / 3 / 4 (its own bench) | 34.1 / 42.4 / 48.1 / 54.1 |

Prefill is the tell: upstream's README `pp1024 560 tok/s` is a **2-rank all-P2P** tensor split on dual
16 GiB MI25. On this box the 4-rank butterfly puts half its mailboxes in host memory and a tensor split
all-reduces on every layer, so it lands on our own 4-die numbers (2-pair hybrid `G9_SPLIT="0,1;2,3"`:
71 tok/s). Our 4-pair hybrid (8 dies, layers 13 per side, hop only at the cuts) does 371 tok/s at
`--pp 8192`.

## DFlash-2 is broken on 4 real ranks

`--dflash-file` segfaults right after the first token (`dmesg: segfault at 18 ... in libamdhip64`).
Root cause: `Glimmer::lm_head_raw` (`src/models/muse-glimmer/glimmer.hip:3498`).

- with `ranks_ > 2` the constructor forces `G9_DFL_TS=0` (the drafter is not tensor-split; it runs whole
  on the home card), so the drafter's lm head goes through `lm_head_raw`'s ">2 ranks fallback", which does
  `hipMemcpyPeerAsync(p.lmq8_.p, p.dev_, hq8, dev_, qbytes, p.st_)` for **every** rank r>0 — card 0 →
  cards 1, 4, 5
- probe on this rig (`/tmp/peerq.hip` pattern): `hipDeviceCanAccessPeer(0,4)` = 0,
  `hipDeviceEnablePeerAccess(4,0)` = 101, `hipMemcpyPeerAsync(0 -> 4)` **segfaults inside libamdhip64**;
  `0 -> 1` (same pair) works without an enable
- the same fallback waits a card-0 event on another card's stream and vice versa
  (`hipStreamWaitEvent(p.st_, ev[0], 0)`), the cross-card event wait that wedges the CP on this driver and
  that our fork's `hop`/`hop_taps` replaced with `hipEventSynchronize` (docs/multi-gpu.md §Muse Glimmer)

Upstream never saw it: their 4-card Glimmer verification ran **virtual ranks on two cards**
(`G9_ALLOW_DUP_DEVS=1 G9_TSPLIT=0,1,0,1`), where every rank is on one P2P-capable pair.

A host-staged `lm_head_raw` would make it run but not be worth timing: the drafter's lm head is 16 rows ×
~50 K vocab a rank = ~3.2 MB a rank a cycle through the host link.

## What is worth taking from v0.17 (single slot, one user)

1. **`G9_GL_DFL_ADAPT` / `GlDflCtl` (`src/core/dfl_ctl.h`)** — pick the verify width from `{3,5,7,11,15}`
   drafts by the drafter confidences and measured verify/draft times, instead of always 15. Their
   combined measurement: cold code 82.0 -> 104.7 (+27.6-32.9 %), cold chat 49.4 -> 70.1 (+41.9 %).
   This is exactly our own sweep's hole (docs/handoff 25 Dec, `g9-gen --dflash-n-max`): code from
   scratch 53.5 (n=4) / 42.5 (8) / 30.7 (15); "capital of France" 95.5 / 125.6 / 141.8; rewrite of a
   30-line function 96.1 / 129.7 / 157.8. Not ported yet: our `dfl_ctl.h` is 77 lines (DflCtl, Qwen4
   only), upstream's 178 (adds GlDflCtl); the wiring in their `g9-gen` loop is ~6 lines
   (`ctl.pick(conf, min(room, nd))`, `ctl.observe(t_draft, t_verify, nd, a, conf)`, one stats fprintf).
2. **`G9_DFL_COMPACT_HEAD`** — the drafter's lm head and selector run 8 of the 15 rows when no more than
   8 drafts can be used: same drafts and confidences, bit for bit.
3. **`G9_GL_KV=rotor4|q8_0`** — global layers' KV as rotated 4-bit / q8_0 (3.56x / 1.88x smaller; the
   sliding-window layers stay fp16). Memory for long ctx, not decode speed.

Not worth it here (single user, this rig): `--slots` / `G9_GL_BATCH_SPEC` / `verify_batch` (multi-slot
speculation — a batched decode bench on 4 ranks: 4 slots 54.1 tok/s together), `G9_TSPLIT` N-way with
CommN (our hybrid is faster on this rig: 371 vs 70.6 prefill, 8 vs 4 dies), KV-head replication,
`G9_DFL_LOAD_SCALE` / `G9_GL_SLOT_SPEC` (both only with two or more replies).

## Re-running

    cd ~/vega-bench/ruby-gfx900
    G9_TSPLIT=0,1,4,5 build/bin/g9-gen ~/llm_models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
        --mtp 0 -p "The capital of France is" -n 100 --temp 0 --no-think      # plain decode
    G9_TSPLIT=0,1,4,5 build/bin/g9-gen ... --lookup ...                       # copies only (no drafter)
    G9_TSPLIT=0,1,4,5 build/bin/g9-gen ... --pp 1024                          # prefill
    G9_TSPLIT=0,1,4,5 build/bin/test_glimmer_state MODEL DFLASH --n 256       # state suite (see below)

`test_glimmer_state ... --n 64` passed the multi-slot / verify_batch / tap suites and then threw
`embed: token out of range` (uncaught) in a later suite — try `--n 256` before reading anything into it.

# NemoChonk hybrid (card pairs): gap review against Qwen4's row split

The Nemochonk engine (`src/models/nemochonk/`) runs the model as a layer split over *sides*; with
`G9_SPLIT=d0,d1;e0,e1;...:cuts` every side is a **pair of cards** that splits each block's weights the way
Qwen4's row split does (`G9_RSPLIT`, `qwen4_rsplit.inc` / `qwen4_rsplit_kern.inc`):

* row matrices (attention q/k/v, FFN / shared-expert / expert *up*) are cut by **rows** - a head, or half the
  hidden width - at load time through `Weights::load`'s `TensorSlice{dim, chunk}` + `part`;
* their consumers (attention output, FFN / shared-expert / expert *down*, `latent_down`, `latent_up`,
  `ffn_gate_inp`) are cut by the **same half of K**;
* the block's output vector is one all-reduce over the pair's P2P link (`NmComm`, from glimmer's `GlTsComm`).

Status of the comparison with Qwen4 is tracked below. Status: **[x]** done, **[~]** partial, **[ ]** open.

## 1. FFN / MoE block structure

| id | status | Qwen4 | Nemochonk | plan |
|----|--------|-------|-----------|------|
| G1 | [x] | **1 launch a block**: `k_ffn` = router + routed experts + shared expert + their sum, both exchanges inside (`xswap`); `k_ffm` variant (an expert picked by several columns is read once), `dcol` (column-cut down), `ord` | **1 launch a MoE block** now (`k_nm_ffn`, 8 phases, 7 grid barriers, 3 exchanges inside): reads -> shared up | router | latent down -> route + shared down -> expert up -> expert down -> weighted sum -> routed rmsnorm -> latent up + hc write. `G9_NM_NOFUSE=1` keeps the old 12-launch path | done (49.0 tok/s, KLD 0.097767) |
| G2 | [x] | exchange lives **inside** the fused kernels: `xswap(A, src, n, cap, seq)` - per block symmetric swap into `TsComm`'s P2P slots, `__hip_atomic_store/load(... SCOPE_SYSTEM)` with RELEASE/ACQUIRE, `__threadfence_system`, deadline | `k_nm_ffn`'s `nm_xchg` / phase 5 / phase 7: the same swap on `NmComm`'s xswap planes (uncached P2P, `__hip_atomic_store/load` with RELEASE/ACQUIRE at system scope, `__threadfence_system`, 2 s deadline on `bar_ + 1`), 3 kinds x 2 sequence slots; a layer takes 3 numbers (kind 0/1/2 at `+0/+1/+2` of a stride-3 base), so a plane alternates between layers | done |
| G3 | [x] | - | router is **column-split + reduced** (qwen4 mirrors it); the reduce is merged with `latent_down`'s (one 1280-float message) | **keep the split**: mirroring doubles the router's bytes (a rank reads 196 KB of BF16 rows a layer, 393 KB mirrored = the biggest unit of phase 1, whose critical path is the 32 shared-up blocks at 221 KB), and the exchange it would remove is hidden behind them (the phase-1 barrier waits 1.2 us). Measured reasoning, not a run |
| G4 | [x] | fp32 router rows copied to **BF16 once per (device, layer)** (`k_bf16_pack`), half the bytes read | `k_nm_rbf16` packs each layer's fp32 router rows into a BF16 v4 copy once at construction (`NmSlot::rt`; both layouts are W=32 dwords / 8192 B a superblock, so the quads map 2:1); `k_nm_ffn` phase 1 reads it through `nm_rg_mvf<BF16>` | done (49.0 -> 49.4 tok/s, KLD 0.0978 -> 0.1003: a rounding copy, `G9_NM_RB16=0` keeps the fp32 rows) |
| G5 | [~] | column counts up to `CM` (`k_ffm`, `k_q4_router`, `mv_wide`, `mv_q8_ids2`) | decode only, one column | out of scope (no prefill in Nemochonk) |

## 2. Exchange mechanism

| id | status | Qwen4 | Nemochonk | plan |
|----|--------|-------|-----------|------|
| G6 | [x] | `TsComm::sum` / `sum_own` (a card's own columns) / `join` (gather of two halves) / `TsComm::f16` (halves cross as fp16) / `G9_RS_DMA` (copy engine for >= 128 KiB) | `NmComm::sum` (in place, fp32, uncached P2P), 2 slots, own sequence counter, 30 s watchdog + `check()` a pass | `join` / fp16 / DMA are not needed: reduces are <= 24 KiB and fp32 |
| G7 | [x] | flags per **block**, 2 sequence slots; the sequence counter is `TsComm::seq`, shared with the other users of the same buffers | `NmComm`'s xswap flags: a flag a block for kind 0 (`NMX_FS = 16` ints apart), one flag a rank for kinds 1 and 2 (block 0's, the 48-55 per-block pollers flooded the P2P link), in each of the 3 kinds x 2 sequence slots, its own counter (`xseq_next`); the host hands both ranks the same number | done |
| G8 | [x] | split-K partials (`mv_splits`) summed by the **same** `ts_sum` that does the cross-card sum (`T*E` rows) | `k_nm_ts_sum` takes the partials (`const float * part, int ks`): `NmComm::sum(r, x, n, s, part, ks)` combines them into `x` and the peer's plane at once, so a column-cut matrix with few row groups (`latent_down`, 12) is one launch, not `k_nm_combine` then the sum; row-cut ones (attention `attn_q`, 24) still use `k_nm_combine` | done |

## 3. What is split

| id | status | Qwen4 | Nemochonk | plan |
|----|--------|-------|-----------|------|
| G9 | [x] | `rs_config`: `n_head`, `n_head_kv`, `ssm_k_heads`, `ssm_v_heads`, `ssm_inner` all halved -> **KV heads split too** | attention q rows halved; **k/v mirrored** (one 256-dim KV head cannot halve); GDP groups 24 -> 12, k/v split per step | keep (mirrored k/v costs 2 x 21 us a layer) |
| G10 | [x] | GDN/attention outputs: `rs_kcut` (column half) -> `mv` + `rs_ksum`, else `join` + full-width `mv`; `rs_out_i8` (int8 exchange in prefill) | column half -> `mv` + `sum` | keep |
| G11 | [x] | per-head vectors sliced in the loader | GDP per-head vectors (conv, alpha/beta rows, dt bias, ssm_a, per-head norm) gathered per rank by **host memcpy at load** | keep (load-time only, 6 vectors a GDP layer) |
| G12 | [x] | head whole | head **row-split** (131072 rows a card), each rank copies its half into the pinned stage | keep |

## 4. Launch / host orchestration

| id | status | Qwen4 | Nemochonk | plan |
|----|--------|-------|-----------|------|
| G13 | [x] | rank 1's work on a **worker thread** (`TsWorker`), a complete per-rank object (`TsRankArg` / peer instance) | rank 1's enqueue on a `std::thread`, the live state (stream, pinned stage, 36 scratch buffers, the current card) per slot in `NmLive` and the current slot a `thread_local` pointer (`LV()` / `set_live()`), so both ranks enqueue at once; `pass()` hands out the pass's exchange sequences before the split | done: bit-identical (KLD 0.100246 / 96.08 %), 56.8 -> 57.1 tok/s |
| G14 | [x] | `q4_graph.inc`: the forward replayed as a recorded graph with integer arguments (`QInt<...>`, `Q4Step`), `pf_reset()` / `PF_CLOSED` handshake so a rank that throws never leaves the peer waiting | a graph a card (its side's layers and the head), replayed by `DGraphs`; the step's per-token values on the card (`k_nm_step`: the position, the barrier and sequence bases) and the kernels' `DInt` offsets; `G9_NM_GRAPH=0` keeps every kernel launched one by one | done: 61.0 tok/s, bit-identical to the plain path (KLD 0.100098, same top 96.47 %) |

## 5. Robustness / telemetry

| id | status | Qwen4 | Nemochonk | plan |
|----|--------|-------|-----------|------|
| G15 | [x] | `gbar` with a deadline + `A.err`, grid size from the card's **CU count** (`rgn[]`, an MI25 has 64, a V340 die 56), `__builtin_amdgcn_buffer_wbinvl1()` after the barrier | same now: `nm_grid_barrier` deadline 2 s, `__builtin_amdgcn_buffer_wbinvl1()` after it, G = min(64, the card's CU count) (V340 die: 56, was 48); barrier word + error per slot, zeroed at construction and in `reset()` | done (G9_NM_FUSED_G still overrides) |
| G20 | [x] | the sum is inside `k_ffn` | `k_nm_experts` has a third phase now (a barrier, then `lat[j] = sum_z w[z] dn[z][j]`): the `k_nm_moe_sum` launch is gone | done: a MoE block is 9 launches / 3 reduces |
| G19 | [x] | the same read is one cheap kernel in its fused block | `k_nm_read` / `k_nm_read2` vectorised: float4 loads (4 values a lane), q8 via `nm_q8_store4` (a width-8 shfl group a block); the strided scalar loop cost 25 us a call, 68 calls a token | done (-0.9 ms) |
| G18 | [x] | shared expert inside `k_ffn` | shared expert up + relu^2 + down in **one** launch now (`k_nm_shexp<GGML_TYPE_Q8_0>`: up rows -> relu^2 + q8 -> grid barrier -> down columns), same skeleton as `k_nm_experts`; `G9_NM_NOFUSE=1` keeps the 3-launch path | done: a MoE block is 10 launches (was 12) |
| G17 | [x] | the kernels are block-fused, so there is no such pair | 5 launches a token group removed: the two hyper-connection reads of a MoE block in one launch (`k_nm_read2`, grid 2), the two `l2norm` in one (`k_nm_l2norm`, q then the steps of k), alpha+beta in one (`k_nm_dot_rows`), the per-head norm now writes its q8 (`k_nm_gdn_norm`), the router now quantises the latent (`k_nm_route`) | done; KLD unchanged |
| G16 | [x] | `G9_FFN_TS`: per-phase ticks (router, gbar, route, gu, xswap, down, shared, ...) printed per block | `G9_NM_FTS=<pos>` + `G9_NM_FTS_IL=<layer>`: `NM_TS` ticks into `NmSlot::tsb` (16 a block: 0 start, 2p+1 the work of phase p, 2p+2 its barrier, 15 end); `nm_fts_print()` at the end of the profiled `pass()` prints per phase the work (slowest block) and the barrier after it, in us, per slot and rank, plus `k_nm_ffn`'s regs/lds | done |

## 6. Measurements (all: `g9-kld`, c=512, `nemochonk.kldbase`, mean KLD / same top)

| build | tok/s | mean KLD | same-top |
|-------|-------|----------|----------|
| layer split, 10 dies (before) | 35.1 | 0.1001 | 96.08 % |
| + kernel rewrites (attention 606 -> ~70 us for 512 keys, route, read) | 38.9 | 0.0991 | 96.47 % |
| hybrid, 6 pairs (`0,1;2,3;4,5;6,7;8,9;10,11:8,14,20,26,32`) | 40.7 | 0.0986 | 96.08 % |
| + `k_nm_experts` (fused up/relu^2/down) + merged reduces + split-K | 41.8 | 0.0987 | 96.47 % |
| + G15 (L1 invalidate, G = CU count) + G17 (5 launch pairs fused) | 43.2 | 0.0987 | 96.47 % |
| + G18 (shared expert fused: up+relu^2+down one launch) | 43.1 | 0.0995 | 96.47 % |
| + G19 (float4 reads, group-of-8 q8 store) | 44.9 | 0.0996 | 96.08 % |
| + G20 (`moe_sum` folded into `k_nm_experts`, a third phase) | 45.1 | 0.0996 | 96.08 % |
| + G1/G2 (`k_nm_ffn`: a MoE block in one launch, 3 exchanges inside) | **49.0** | 0.0978 | 96.47 % |
| same build, layer split (10 dies), `mffn_ok` also applies there | 35.3 | 0.0992 | 96.08 % |
| + G4 (BF16 router copy, `k_nm_rbf16`) | 49.4 | 0.1003 | 96.08 % |
| + G16 phase ticks + every `nm_rg_mv`/`nm_rg_mvf` activation staged in shared memory | 49.9 | 0.1003 | 96.08 % |
| + `k_nm_ffn` rework: a wave a row group in phase 3, the route with the whole block, code prefetch, one flag a rank in the pair exchanges | 53.1 | 0.0990 | 96.08 % |
| + the top-k of the route on one wave (64 lanes x 8 scores, fully unrolled) | 52.8-53.1 | 0.0999 | 96.47 % |
| + the hyper-connection reads one pass (`k_nm_read` 512 threads, the mixed values kept in registers; `k_nm_ffn` phase 0 the same) | 53.8 | 0.1007 | 96.47 % |
| + `write_hc` folded into the pair's all-reduce (`k_nm_ts_sum`) after the mixer's last matvec | **53.9** | 0.1002 | 96.47 % |
| same build, `G9_NM_NOMV=1` (every matvec skipped): the floor | 117.9 | - | - |
| + `mv_q8_quad` for the GDP layer's four matvecs (q, k, v, gate) and `mv_q8_pair` for attention k + v | 54.8 | 0.1008 | 96.08 % |
| + the GDP mixer's six small kernels in one launch (`k_nm_gdp_mix`: conv + dot rows | l2norm + gates | delta steps | head norm + q8) | **56.9** | 0.1002 | 96.08 % |
| + `k_nm_wo_hc` behind `G9_NM_WOHC=1` (output projection + pair sum + hc write in one launch): faster, less accurate | 57.6 | 0.1196 | 95.29 % |
| + G13 (per-rank live state, rank 1 enqueued by a worker thread) | 57.1 | 0.1002 | 96.08 % |
| + G14 (a recorded decode graph a card, the step's values read on the card) | 61.0 | 0.1001 | 96.47 % |
| + the fused attention kernel (`k_nm_attn`: cache row + attention + the head's q8_1), G8 (split-K partials inside the pair sum), `k_nm_ffn` phase 4's tail split in half over K | **61.5** | 0.1001 | 96.47 % |

## 7. Progress log

* hybrid landed: cut table (`nm_cut_kind` / `nm_tslice`, and the fix that the attention blocks carry MoE too),
  per-rank GDP vector gather, `NmComm` all-reduce (uncached P2P + host fallback), head row split.
* `k_nm_experts`: up + relu^2 + q8_1 -> grid barrier -> down in one launch; the barrier word is zeroed at
  construction and in `reset()` (it was uninitialised hipMalloc memory, caught by the 2 s watchdog).
* reduces: 5 -> 3 a MoE block (router + `latent_down` in one 1280-float message; shared-expert down + routed
  `latent_up` in one 6144-float message; the add folded into `k_nm_write`).
* logits: the **async** D2H into the pinned stage is 6 tok/s faster than a blocking copy (blocking copy inside
  `pass()` measured 34.2 vs 40.7 tok/s): keep the async form.
* G15 closed: `nm_grid_barrier` now invalidates L1 (`__builtin_amdgcn_buffer_wbinvl1`) and the grid is the card's
  CU count (56), as Qwen4's `gbar`/`rgn[]` do.
* G17 closed: `k_nm_read2` (both MoE reads), `k_nm_l2norm` (q + the steps of k), `k_nm_dot_rows` (alpha + beta),
  `k_nm_gdn_norm` (writes the q8), `k_nm_route` (quantises the latent): 5 launches a token group fewer, KLD
  bit-identical to the previous build (0.098693 / 96.47 %).
* G18 closed: `k_nm_shexp<Q8_0>` fuses the shared expert into one launch (its sums use 8 waves instead of
  `waves_for`, which is why the KLD moves 0.0987 -> 0.0995 with the same 96.47 % top). MoE block: 10 launches,
  3 reduces. Still to fold into a `k_nm_ffn`: router (fp32), `latent_down`, route, moe_sum, rmsnorm, `latent_up`,
  the write, and the three exchanges.
* G19 closed: the hyper-connection read is vectorised (float4 loads, `nm_q8_store4`); 43.1 -> 44.9 tok/s, KLD
  unchanged in character (sum order of the rms moved, 0.0995 -> 0.0996).
* G20 closed: the experts weighted sum moved into `k_nm_experts` (phase 3 after a barrier); bit-identical KLD to
  the separate kernel, 44.9 -> 45.1 tok/s. Committed with the engine as 3256b42.
* G1/G2 closed: `k_nm_ffn` runs a whole MoE block in one launch (8 phases, 7 grid barriers, `G = ffn_g_`, the least
  CU count of the slots, `G9_NM_FFN_G` caps it): the two hyper-connection reads, shared up | router | latent down
  (a row group a block, the router/latent partials exchanged by their block), route (block 0) + shared down (the
  rest), routed up, routed down, weighted sum + latent exchange, routed rmsnorm (block 0), latent up + exchange
  with the shared half + the hc write. The exchanges are Qwen4's `xswap`: per-block planes in the pair's uncached
  P2P memory (`NmComm` xswap buffers/flags, 3 kinds x 2 sequence slots, a layer one sequence number from
  `xseq_next`), volatile flag + `__threadfence_system`, 2 s deadline into `bar_ + 1`. `G9_NM_NOFUSE=1` keeps the
  old path; `G9_NM_NOMV=1` skips it. 45.1 -> 49.0 tok/s (mean KLD 0.0996 -> 0.0978, same top 96.47 %); layer split
  35.1 -> 35.3 tok/s (KLD 0.0992 / 96.08 %). A block's second exchange alternates its sequence slot by giving each
  exchange kind its own planes (a shared counter made a block that skips phase 1 reuse a slot).
* NOMV floor (hybrid): 112 tok/s = 8.9 ms/token without matvecs, so the hybrid is still launch-bound (~900
  launches a token at ~10-12 us of host time): the next big win is fusing the mixer blocks / the hc read and
  write, or G13/G14.
* G4 closed: `k_nm_rbf16` packs the router (fp32) into a per-(slot, layer) BF16 v4 copy at construction
  (`NmSlot::rt`); phase 1 reads it with `nm_rg_mvf<GGML_TYPE_BF16>`. A v4 fp32 superblock holds 32 values in
  8192 B and a v4 BF16 one 64 values in 8192 B, so the quads map 2:1. The copy rounds (the router's fp32 values
  are not BF16-exact), so mean KLD 0.0978 -> 0.1003 at the same 96.08 % top; 49.0 -> 49.4 tok/s. `G9_NM_RB16=0`:
  the fp32 rows.
* G16 closed: `G9_NM_FTS=<pos>` (and `G9_NM_FTS_IL`) records 16 wall clocks a block in `k_nm_ffn` (start, each
  phase's work end, each barrier end) into `NmSlot::tsb`; `nm_fts_print()` at the end of the profiled `pass()`
  prints per phase the slowest block's work and the barrier after it. Profile (il=10, regs=93, kern 234 us a MoE
  layer): p0 8.1 | p1 35.0 | p2 36.6 | p3 46.1 | p4 41.3 | p5 19.9 | p6 4.6 | p7 35.7, barriers 1.2-1.8 us each.
  The per-rank weight bytes a phase reads against that: p1 8.7 MB (249 GB/s a die), p2 6.7 MB (180), p3 4.2 MB
  (90), p4 8.3 MB (202), p7 0.6 MB; the whole kernel runs at 122 GB/s a die, so p3 then p2 are the phases with
  headroom while p1/p4 are at the die's read bandwidth.
* the activation staged in shared memory: every `nm_rg_mv` / `nm_rg_mvf` copies its q8 (or fp32) activation into a
  ybuf behind `dst` in the dynamic shared memory (`yneed = max(K1, E/32*9)` floats) and reads it from LDS. The
  global activation loads had been interleaved with the weight loads, so every `s_waitcnt vmcnt(0)` in the decode
  waited for both (`global_load_dwordx4` 121 -> 55, `vmcnt(0)` 229 -> 168, regs 102 -> 93). 49.4 -> 49.9 tok/s,
  KLD bit-identical. A duplicated `nm_grid_barrier` in `k_nm_ffn` (8 barriers where the host accounts 7, so the
  extra one collided with the next layer's first) turned up on the way: KLD 1.21 while looking 2 tok/s faster.
* G16 profile, second pass: 28 ticks a block instead of 16, so the sub-phases show: p1's three unit groups
  (32 shared up, 8 router, 12 latent down) + the 8 units that idle; p2's route select / route q8 against the shared
  down; p5+6's sum / exchange; p7's latent up, its two barriers and the hc write; plus the 8 slowest p7 blocks.
* `k_nm_ffn` phase 3 a wave a row group (`nm_rg_mv1`): 320 row groups over 448 wave slots, a wave a unit instead of
  a block a unit. The block version had only 3 of 8 waves busy (the expert-up K is 768 = 6 superblocks, so a
  block a unit used 6 waves for its 6 units one after the other, draining the pipeline each time): 46.5 -> 40 us
  (29 work + 11 the block's other waves finishing at the barrier), 204 GB/s a die, the same as phase 4.
* the route with the whole block: `nm_route_sel` (a thread an expert, coalesced logits, `g9_max64` + `__ballot`'s
  lowest lane for the top-k, one barrier a round by alternating the wave buffers, the weights from the winner's own
  sigmoid and one division) and `nm_route_q8` (`nm_q8_store` over the block). The warp version was one warp's
  serial work with a second read of the logits and 11 divisions: 39 -> 17 us. `k_nm_ffn` keeps only the block
  version (the warp one stays for `k_nm_route`).
* code prefetch: Vega 10 fetches every instruction-cache miss from HBM (0.14 us a 64-byte line) and `k_nm_ffn` is
  66 KB; `g9_code_pf<78>` at the top pulls it into L2 (the 56 blocks' lanes cover every line).
* the pair exchanges: the per-block flags were the problem. With 48-55 blocks a rank polling their own flag line on
  the peer, the flags took 28-36 us to be seen while the data took 2.7 us (`G9_NM_NOSPIN=1` measures that). Now
  one flag a rank: all blocks write their part of the plane, a grid barrier, block 0's thread 0 sets the flag and
  waits for the peer's, a second grid barrier releases the readers. Phase 5+6 is one block-0 phase (weighted sum,
  the latent's exchange, the rmsnorm and its q8). The plane itself is in the **peer's** VRAM (`xb[r][q]` is buffer
  q on card q^1): writes are posted and cheap, reads are uncached - reading our own partial back from `mine` cost
  18 us for 12 KB, so the hyper-connection write takes this rank's value from `dst` (still in shared) and reads
  only the peer's plane, which is local. MoE layer: 234 -> 195 us (p3 46 -> 29+11, p2 38 -> 20, p7 43 -> 20-25,
  p5+p6 26 -> 15). Mean KLD 0.0990, same top 96.08 %, 49.9 -> 53.1 tok/s.
* phase 4 tried with a wave a row group too: slower (42 -> 48-51 us). 120 row groups over 448 wave slots leave 2-3
  waves a block busy, so the 8-way split-K of a block a unit (2 superblocks a wave) hides latency better; phase 3
  (320 row groups, 6 waves a block) is the one that wins with a wave a unit. Reverted. The 8 blocks with a third
  unit are phase 4's tail; balancing them needs a cross-block partial (the split-K partials summed by phase 5's
  weighted sum).
* route top-k on one wave: the block-wide rounds ran the same loop on all 8 waves (17 us). The scores still come from
  the whole block (a thread an expert, coalesced), then one wave holds 8 scores a lane, `g9_max64` + `__ballot` for
  the lowest lane, one `__shfl` for its id, and the weights from the winners' own sigmoids with `g9_sum64`:
  17 -> 7.3-8.0 us. The 8-way loops must be fully unrolled (`#pragma unroll 1` over a register array with a
  dynamic index spills it: 33 us).
* the hyper-connection reads were two passes over the three streams (the second pass re-read 3 x E floats from one
  block): `k_nm_read` is 512 threads now and keeps the mixed float4s in registers (two chunks a thread), and so does
  `k_nm_ffn`'s phase 0. 52.8 -> 53.8 tok/s.
* `write_hc` folded into the pair's sum: the mixer's last matvec (`attn_output.weight`, a column cut) ends in
  `k_nm_ts_sum`, which now takes the hc mix/write vectors and updates the streams with the sum it just computed
  (`NmComm::sum_hc`; `mv` returns whether it wrote the hc). One launch a layer gone (a modest 0.1 tok/s: a launch
  is ~2-3 us of gap, not the ~10 us the event-based profiler suggested).
* `G9_NM_PROF` now pairs each event with the same device's previous one (the ranks of a pair interleave, every
  cross-device pair was dropped). With the profiler's own overhead the group split is not clean; the useful number
  is the NOMV floor: 117.9 tok/s = 8.5 ms/token with every matvec skipped, against 18.5 ms at 53.9 tok/s, so the
  matvecs are ~10 ms (the MoE kernel 5.5 ms at ~86 % of a die's read bandwidth, the mixer's + head ~4.5 ms) and
  ~8.5 ms is the small-kernel / launch-gap floor (~1100 launches a token, ~2-3 us of gap each).
* matvec launches merged with the kernels the repo already has (Qwen4 uses them): `mv_q8_quad` runs a GDP layer's
  four one-column matvecs (attn_q, attn_k, attn_v, attn_gate: one Q8_0 type, K = 3072, the row group shape) in one
  launch (`blockIdx.z` the matrix: 24 + 72 + 36 + 12 row groups at once, against 6 launches with the split-K
  combines); `mv_q8_pair` does attention k + v (both 256 rows). 53.9 -> 54.8 tok/s. Both fall back to `mv` when the
  shapes do not fit (G9_PAIR=0 turns them off).
* the GDP mixer's six kernels in one, `k_nm_gdp_mix` (grid = `ffn_g_` blocks of 256, the grid barrier between phases):
  conv (strided over the blocks) and the alpha/beta dot rows (a row a block) | l2norm of q and k (a row a block) and
  the gates (the first spare block, `n_dr + 1`) | the delta steps (a block a head) | the head norm + silu gate + q8_1
  (a block a head). Same arithmetic as the six; a GDP layer is 13 launches before the last round, 4 now (quad,
  this, `attn_output` + its sum with the hc write, the MoE kernel). `G9_NM_NOGDPMIX=1` keeps the six. 54.8 -> 56.9
  tok/s.
* the output projection + the pair sum + the hc write in one launch, `k_nm_wo_hc` (a row group a block with
  `nm_rg_mv`, the partial into the peer's plane, one flag a rank, then local `other` + the hc write): 56.8 -> 57.6
  tok/s, but the matvec there is `nm_rg_mv`'s ggml `vecdotq` accumulation rather than `mv_fast`'s `Fast<Q8_0>`, and
  over all 40 layers' output projections that rounding drifts the state: mean KLD 0.1002 -> 0.1196, same top
  96.08 -> 95.29 %. Opt-in (`G9_NM_WOHC=1`, off by default, verified default 56.8 tok/s / KLD 0.100245 / 96.08 %); to
  keep it the matvec would have to reproduce `Fast<Q8_0>::block`'s arithmetic bit for bit.
* G13 closed: the live state is per slot (`std::vector<NmLive> live_`: its stream, pinned stage, hop stage and its 36
  scratch buffers, allocated on its card) and the current slot is a `thread_local` pointer into it (`LV()`,
  `set_live(si)`, `hipSetDevice` only on a change), so `go_slot()`'s swapping and `NmSlot::reg/st/pin` are gone. The
  scratch sizes stay a list in `nm_live_regs`' order (checked at construction). `pass()` allocates the pass's exchange
  sequences first (`nm_seq_alloc()`: two a paired layer, the fused MoE kernel's then `k_nm_wo_hc`'s, both ranks the
  same numbers, no race on `NmComm::xseq_next`), then runs `pass_rank(token, 0)` on the calling thread and
  `pass_rank(token, 1)` on a worker thread, joining before `nm_fts_print`/`comms check`; an exception on the worker is
  rethrown after the join. Each rank hops with its own `xfer_` and writes its own half of `lpin_`; `NmComm::sum`'s
  `seq[r]` was already per rank. The profiler is per thread (`thread_local NmProf`, only rank 0 reports) and the
  debug prints take a mutex (`G9_NM_DBG` from both ranks). Results bit-identical (mean KLD 0.100246, same top
  96.08 %): 56.8 -> 57.1 tok/s. The gain is small because the host enqueue was never the bottleneck (~2 ms against
  17.6 ms of device time); what it buys is that the two ranks' launches no longer depend on one thread's order, which
  is the precondition for G14.
* G14 closed: a decode step is a hipGraph replay a card (`DGraphs`, one a slot in `NmGraphs`; the key mixes the slot,
  `ffn_g_` and the streams/bar/logits pointers). A card's graph holds its side's layers and (on the home side) the head;
  the embedding row and `k_nm_init` stay plain before it (a copy right before a replayed graph is not ordered, so the
  graph ends before the host's copy of the head's rows, which is now in `logits_to_host`). The per-token values are on
  the card: `k_nm_step` writes `NmStepD {pos, bar, seq, xseq}` before the side, and the kernels take `DInt` offsets
  from those bases (`nm_off`): the position for `k_nm_kv_store`/`k_nm_attn`, the barrier target of `k_nm_ffn` /
  `k_nm_gdp_mix` / `k_nm_wo_hc`, the all-reduce sequence of `k_nm_ts_sum` and the exchange sequence of the two pair
  kernels (`xbase_[side] + 2 * il`, the mixer's +1). A replay does not run the host's side of the pass, so
  `nm_run_side` advances `bar_next_` / `NmComm::seq[r]` by the amounts the recorded pass did (`NmGraphs::bar_d/seq_d`).
  Each read of the step is by thread 0 and broadcast through shared memory (`nm_step_1/2`), so it cannot come from a
  stale line of the card's cache. `G9_NM_GRAPH=0` (or `G9_GRAPH=0`, or any of the debug knobs, which read or record
  inside a pass) launches every kernel one by one; `G9_GRAPH_STAT=1` prints the captures and replays. 57.1 -> 61.0
  tok/s (the launch gaps: ~240 launches a card a token at 2.05 us each, 1.5 us inside a graph) and the replay is
  bit-identical to the plain path (KLD 0.100098, same top 96.47 %, 61.0 tok/s with graphs, 56.1 without).
* the race the first G14 build showed (mean KLD wandering 0.0999-0.1024 run to run while the plain path was
  deterministic) and what it was: `k_nm_ffn`'s merged phase 5+6 wrote `A.lat` as float4 (thread t: floats 4t..4t+3) in
  the pair exchange's read loop and read it back as floats (thread t: t, t + 512, ...) in the rmsnorm right after, with
  no `__syncthreads()` between: a cross-thread dependency inside block 0, hidden by the launch gaps, a race once the
  graph ran the block's phases back to back. Bisected with debug masks: graphs without pair communication
  (`G9_NM_NOSUM`) identical, without the fused kernel's exchanges (`G9_NM_NOXCH`) identical, with only the per-block
  exchange on (`G9_NM_XOFF=1`) varying, with the phase 5 latent exchange off (`G9_NM_XOFF=2`) identical. Fixed: one
  `__syncthreads()`. Two other things from the hunt that stayed: the hop's blocking `hipMemcpy` (the legacy stream)
  fails with "operation would make the legacy stream depend on a capturing stream" while the *other* rank's thread is
  inside `hipStreamBeginCapture` (now stream-relative `hipMemcpyAsync` + stream sync); the exchange flags are
  system-scope `__hip_atomic_store/load` with RELEASE/ACQUIRE (as qwen4's `xswap`, were volatile) and the exchange
  number advances per kind (`3 * il + 0/1/2`, the mixer after `3 * n_layer`) so a plane alternates between layers
  instead of being reused by the next one.
* three of the open items closed (KLD 0.100106, same top 96.47 %, 61.5 tok/s):
  - the attention layers' three kernels are one launch: `k_nm_attn` writes the token's row into the f16 cache (every
    block the same bytes, so only a block barrier), runs the dense causal attention and quantises the head's output
    (a q8_1 block a warp, `nm_q8_store`'s math); `k_nm_kv_store` and the `quantize_q8_1` launch are gone (8 layers x 2).
  - G8: `k_nm_ts_sum` takes `part`/`ks` and combines the split-K partials into `x` and the peer's plane in the same
    launch (`NmComm::sum(r, x, n, s, part, ks)`), so `latent_down` (28 layers) loses `k_nm_combine`.
  - `k_nm_ffn` phase 4's tail: `n = NZ * drg = 120` row groups over 56 blocks left 8 blocks with a third unit; units past
    the last full round are split in half over K (the first half a block, the second the next block, meeting in block 0's
    phase 5 through `glat`, free after phase 2), so every block does 2 units and 16 blocks a half (2.5 vs 3). The K split
    changes the summation order: mean KLD 0.100098 -> 0.100106.
  - the phase profile of `k_nm_ffn` after these (layer 20, 168 us): p0 6.2 | p1 33.9 | p2 19.3 | p3 27.6 + barrier 11.3 |
    p4 40.1 | p56 13.0 | p7 12.7.
* `k_nm_ffn` phase 3's wave utilisation, tried and closed (both slower, the wave a row group kept):
  - a block a row group with the block's 8 waves splitting its K (the partials in `red` before the relu^2 + q8_1):
    59.9 tok/s against 61.6, mean KLD 0.099229 / 96.47 %. The expert-up K is 768 = 6 superblocks, so 2 of the 8 waves
    idle and the block's 5-6 row groups run one after the other: the same 6 round trips a warp, plus two barrier rounds
    a row group.
  - two superblocks in flight in the superblock loop (`nm_rg_sum`, shared by `nm_rg_mv` and `nm_rg_mv1`, two
    `load_sb`s before the dots): profiled `k_nm_ffn` 168.4 -> 175.7 us (p3 27.6+11.3 -> 30.4+9.2, p56 13.0 -> 19.6,
    p2 19.3 -> 21.5, regs 95 -> 94), 60.2 tok/s, mean KLD 0.098742 / 96.08 %. Reverted.
  - so the phase is not short of in-flight loads. `p3 27.6 b 11.3` is an artefact of the ticks: phase 3 has no
    trailing `__syncthreads()`, so thread 0's wave ends at 27.6 us and the block's slowest wave at 38.9 (the barrier
    proper is the 1.2-1.3 us it shows elsewhere). At 38.9 us the phase is ~210 GB/s a die, p4's 202, against p1's 249.
* noted, not done: `k_nm_wo_hc` (opt-in) has **no gain now**: G14 removed the launch it saved (60.3 vs 60.4 tok/s
  measured); its numbers also differ from the default path because `nm_rg_mv`'s Q8_0 rounding is `block_dot`'s (2
  roundings a block) and not `Fast<Q8_0>::block`'s (4) - making it match measured no change in KLD and no clear speed
  change, so the experiment was reverted and the path stays opt-in (or can be dropped).
* open, in order:
  1. `k_nm_ffn` phase 3's wave utilisation is closed (both tries slower, above): a K split of the row groups has to cut
     the block's slowest wave's 6 serial superblock round trips without adding one a row group, and the phase is already
     within 5 % of p4's bandwidth. Nothing else in the layer-20 profile is queueable inside one block a CU: p1/p3/p4
     are at the die's read bandwidth, p0/p7/p56 are exchange and barrier bound.
  2. G3 mirroring the router, only if the phase-1 critical path ever moves off the shared-up blocks.
  3. G5 (prefill columns) stays out of scope.

## 7. Roadmap: from a decode bench to an inference engine (against Qwen4)

The engine scores logits (`g9-kld`) and has never produced text: no tokenizer, template, sampler, prefill, slots or
server. A "real inference engine" in this repo means what Qwen4 has: `g9-gen` + `g9-server`, prefill, a context past
the dense limit, slots and the gates in `tests/full.sh`.

| area | Qwen4 (`qwen35`) | Nemochonk now |
|------|------------------|---------------|
| tools | `g9-gen` (plain, `--chat`, sampling, greedy chain, `--mtp`, `--check-pf`, `--check-n`), `g9-server` (OpenAI API, slots, streaming, tool grammar, vision), `g9-kld`, `g9-info` | `g9-kld`, `g9-info` only: `g9-gen` has no branch (unsupported architecture), `g9-server` whitelists qwen35/inkling/glimmer |
| prefill | chunked GEMM, 950-1250 tok/s (590 at 1M ctx), `forward_n` (CMAX 8 columns) for MTP verify | none, one token a step (`g9-kld --prefill` refuses): a prompt is N decode steps, 1k tokens ~16 s, 2k ~33 s |
| context | QSA indexer (block top-2048), dense <= 2051, VRAM or host KV, KV q8_0, measured to 1M | dense only, `n_past + 1 > idx_topk` (2048) throws - the model is trained to 1M; KV f16 sized `n_ctx` (8 KiB/token); never run past 512 positions (the KLD base is c=512) |
| slots / batch | `n_slots`, `use_slot`, park, `decode_batch` (B <= 8), begin/end two groups, server scheduler | one sequence an engine: `NmLive` is per card/rank; no batch decode. A sequence is 56.8 MB GDP state + KV, so slots are cheap state |
| MTP | built-in head, depth, verify via `forward_n`, DFlash2, n-gram lookup, `spec_ctl`, text-equality gates | none; the head file exists (`mtp-NemoChonk-...-Q8_0.gguf`: `blk.40` `nextn.eh_proj/enorm/hnorm/shared_head_norm` + a MoE block + indexer) and llama.cpp's `nemochonk.cpp` implements it |
| prompt cache | `CheckpointStore`, `state_regions` / `seq_regions`, chat resume | `reset()` only |
| logits | `topk_to_host` (K <= 64), `argmax_async` chain, MTP-aware sampling, `Sampler` + tool grammar | `logits_to_host` copies the full 262144-float row (1 MB) synchronously a token; no device top-K / argmax |
| chat | templates, tools, reasoning effort, vision, `nested_read` gate | the GGUF's template is Mistral v15 shaped (`[INST]`, `[SYSTEM_PROMPT]`, `[THINK]`, `[AVAILABLE_TOOLS]` / `[TOOL_CALLS]`, media markers); no reply parser for it in `src/text`, no mmproj for this model |
| fit / planner | `fit.cpp` plans cards/splits and VRAM, kv-host, rsplit / tsplit | hand-written `G9_SPLIT`; no planner entry, no VRAM accounting |
| gates | `tests/full.sh` + `gate.conf`: KLD bound, greedy text vs the previous release, short prompts, server nested-read, `--check-n`, `--mtp 3` text == greedy | one KLD chunk (255 scored positions), graph == plain bit for bit, determinism by hand; not in `gate.conf` / `full.sh`, no golden text, no unit tests |

Order:

1. the text path: a `g9-gen` branch (like Inkling's): `Text` tokenizer + template, `Sampler`, EOG, greedy; compare the
   greedy text with llama.cpp-latest's `nemochonk.cpp` (the reference the KLD base comes from). This is also the first
   test of the tokenizer / template / sampling path at all. **Started**: `g9-gen` runs NemoChonk now (plain decode, a
   prompt a decode, `--chat` through the GGUF's template, `Sampler`, EOG). The template is Mistral v15 shaped and the
   vendored minja parsed it only after a parser fix: a sign after a name (`set x = a if b else -1`) is lexed as
   `additive_binary_operator` (the lexer only makes a `unary_operator` of it after an operator or a bracket), so
   `parse_unary_expression` has to accept that too (`third_party/llama.cpp/common/jinja/parser.cpp`). Results: chat
   "What is the capital of France?" 22 prompt tokens (1.38 s, token at a time), 94 decode tokens at **62-63 tok/s**, a
   coherent thinking-then-answer reply, ended at the EOG token; a raw completion ("The capital of France is", no
   template) loops " Paris." in greedy as an instruct-tuned model does untemplated.
   - the reference text: llama.cpp-latest (`~/llama.cpp-latest/build-hip/bin/llama-cli`, `llama-completion`) runs the
     model on 10 dies with `--device ROCm0..ROCm9 -ngl 99 -sm layer -c 4096` (without `--device` / `-sm layer` it
     falls back to a 47 GB CPU_REPACK buffer that the 14 GB host cannot hold): prompt 13.5 tok/s, generation 31 tok/s.
     Its own renderer (`common_chat_templates_apply`, a small program against its libllama-common) gives the same
     22-token prompt we do, `[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]...[/INST]`, so the
     prompts match. Greedy replies: llama.cpp `I need respond to user simple question capital of France. I'll respond
     Paris. ... The capital of France is **Paris**.`, ours `I need respond to user "What is the capital of France?"
     Ambiguous capital city vs capital letter. Likely Paris. ... The capital of France is **Paris**.` - the same
     opening tokens, then a divergence at token 6-7, the same answer; the same with a plain 8-token
     `<s>[INST]The capital of France is[/INST]` prompt on both. That is what our mean KLD 0.1001 against their base
     predicts (top-1 96.47 %: a 6-step greedy path agrees 0.965^6 ~ 81 % of the time), so the text path is
     reference-consistent and the number to improve next is the KLD itself (Qwen4's gate is 0.0237, Inkling's 0.0064;
     G4's BF16 router copy alone moved it 0.0978 -> 0.1003).
   - the reply parser: `Text::mistral_chat()` (the template's source: `[MODEL_SETTINGS]`, `[THINK]`,
     `[TOOL_CALLS]`) and `Text::mistral_parse()`: the optional `[THINK]` .. `[/THINK]` block into reasoning, the content,
     then `[TOOL_CALLS]NAME[ARGS]{json}` calls (a JSON object only; without tools a call block stays in the content;
     partial as `inkling_parse`: a cut-off control token waits, a call shows once its `[ARGS]` is read and its arguments
     grow). `tools/g9-mvtools-test` (CPU only, no weights) checks the samples and that streaming every byte prefix gives
     diffs that add up to the final message; `g9-server`'s reply path uses it for this family. `--no-think` now maps to
     the template's `reasoning_effort` `"low"` (the template accepts low / high / max: no off), verified in the
     rendered prompt. Note: llama.cpp's own `common_chat_parse` returns these replies as content only (both the Nov-23
     fork and the vendored Dec-20 tree: `chat_format` PEG_NATIVE, no reasoning, no calls).
   - the logits path: `Nemochonk::topk_to_host(K, ids, vals)` (K 1..64, largest first, the lower id on ties): two passes
     of `k_nm_topk` (Qwen35's / Inkling's two-pass block argmax) over each home-side rank's half of the vocabulary, then
     the halves' tables merged on the host. `g9-gen` uses it when `Sampler::topk_needed() > 0` (greedy: 1) instead of
     copying the whole 262144-float row (1 MB a token: ~2 ms). Verified: the greedy chat text is byte-identical to the
     full-row path; decode **62.2 -> 71.5 tok/s** (94 tokens, 1.51 -> 1.32 s); sampled (`--temp 0.7 --top-k 40`) 69.6
     tok/s. `logits_to_host` and `topk_to_host` now leave the current device at `LV().dev_` (a one-card side would have
     left it on the other rank's card, and `set_live` would not have switched it back).
2. prefill: multi-token MoE kernels (an expert's tokens grouped, Qwen4's prefill items / `k_ffm`), attention over a
   chunk, and a shape-keyed launch path (`PF_CLOSED`-like: the decode graphs are fixed-shape). Until then no prompt is
   usable, and MTP verify cannot run either.
3. context past 2048: the lightning indexer's top-2048 selection (llama.cpp's, the same job as Qwen4's QSA work) and a
   KV policy (f16 in VRAM to 2048 is 16 MB; longer needs host KV like Qwen4's `--kv-host`).
4. slots + a batch decode + a `g9-server` engine class (as `InkEngine` / `InkSlots`), streaming, chat resume.
5. MTP: the nextn block (MoE + hc streams) and verify through `forward_n`, then n-gram drafts. Qwen4 gains 30-40 % on
   decode from it.
6. `fit.cpp` entry, a `gate.conf` row, golden greedy text, a long-context KLD base. Device top-K / argmax instead of
   the 1 MB logits copy (Qwen4 and Inkling both have it) belongs with step 1.

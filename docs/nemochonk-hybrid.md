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
| G2 | [x] | exchange lives **inside** the fused kernels: `xswap(A, src, n, cap, seq)` - per block symmetric swap into `TsComm`'s P2P slots, `__hip_atomic_store/load(... SCOPE_SYSTEM)` with RELEASE/ACQUIRE, `__threadfence_system`, deadline | `k_nm_ffn`'s `nm_xchg`: the same per-block swap on `NmComm`'s xswap planes (uncached P2P, volatile flag + `__threadfence_system`, 2 s deadline on `bar_ + 1`), 3 kinds x 2 sequence slots; a layer takes one sequence number | done |
| G3 | [ ] | - | router is **column-split + reduced** (qwen4 mirrors it); the reduce is merged with `latent_down`'s (one 1280-float message) | mirror it (needs a BF16/one-time copy to be a win, as qwen4's `k_bf16_pack`) or keep it split |
| G4 | [~] | fp32 router rows copied to **BF16 once per (device, layer)** (`k_bf16_pack`), half the bytes read | fp32 read every token: 6.3 MB a layer, 393 KB a row group: **the long pole of `k_nm_ffn` phase 1** (65 us vs 34 us shared-up, 17 us latent) - 8 blocks of 56 | one-time per-layer copy: BF16 (half the bytes; the router's fp32 rows are not BF16-exact -> KLD gate) or **q8_0** (104 KB a row group, reuses `bq8` + `nm_rg_mv<Q8_0>`; needs the KLD gate) |
| G5 | [~] | column counts up to `CM` (`k_ffm`, `k_q4_router`, `mv_wide`, `mv_q8_ids2`) | decode only, one column | - (prefill is out of scope here) |

## 2. Exchange mechanism

| id | status | Qwen4 | Nemochonk | plan |
|----|--------|-------|-----------|------|
| G6 | [x] | `TsComm::sum` / `sum_own` (a card's own columns) / `join` (gather of two halves) / `TsComm::f16` (halves cross as fp16) / `G9_RS_DMA` (copy engine for >= 128 KiB) | `NmComm::sum` (in place, fp32, uncached P2P), 2 slots, own sequence counter, 30 s watchdog + `check()` a pass | `join` / fp16 / DMA are not needed: reduces are <= 24 KiB and fp32 |
| G7 | [x] | flags per **block**, 2 sequence slots; the sequence counter is `TsComm::seq`, shared with the other users of the same buffers | `NmComm`'s xswap flags: a flag a block (`NMX_FS = 16` ints apart) in each of the 3 exchange kinds x 2 sequence slots, its own counter (`xseq_next`); the host hands both ranks the same number | done |
| G8 | [ ] | split-K partials (`mv_splits`) summed by the **same** `ts_sum` that does the cross-card sum (`T*E` rows) | `mv_splits` + a **separate** `k_nm_combine` launch (only hit by matrices with < 30 row groups) | let `NmComm::sum` take a partial count, or keep the combine (small: only `latent_down` hits both) |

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
| G13 | [ ] | rank 1's work on a **worker thread** (`TsWorker`), a complete per-rank object (`TsRankArg` / peer instance) | one host thread drives both ranks; `go_slot()` swaps the live buffers/stream/weights per layer and rank, `hipSetDevice` ~90 times a token | needs the engine state to become per rank (thread-local current slot, or one engine object a rank) before the enqueue can be split; ~2400 launches a token on one thread is 4-8 ms of CPU |
| G14 | [ ] | `q4_graph.inc`: the forward replayed as a recorded graph with integer arguments (`QInt<...>`, `Q4Step`), `pf_reset()` / `PF_CLOSED` handshake so a rank that throws never leaves the peer waiting | host loops a token at a time, no prefill, no graph | long term: a recorded graph is what makes prefill and long context viable |

## 5. Robustness / telemetry

| id | status | Qwen4 | Nemochonk | plan |
|----|--------|-------|-----------|------|
| G15 | [x] | `gbar` with a deadline + `A.err`, grid size from the card's **CU count** (`rgn[]`, an MI25 has 64, a V340 die 56), `__builtin_amdgcn_buffer_wbinvl1()` after the barrier | same now: `nm_grid_barrier` deadline 2 s, `__builtin_amdgcn_buffer_wbinvl1()` after it, G = min(64, the card's CU count) (V340 die: 56, was 48); barrier word + error per slot, zeroed at construction and in `reset()` | done (G9_NM_FUSED_G still overrides) |
| G20 | [x] | the sum is inside `k_ffn` | `k_nm_experts` has a third phase now (a barrier, then `lat[j] = sum_z w[z] dn[z][j]`): the `k_nm_moe_sum` launch is gone | done: a MoE block is 9 launches / 3 reduces |
| G19 | [x] | the same read is one cheap kernel in its fused block | `k_nm_read` / `k_nm_read2` vectorised: float4 loads (4 values a lane), q8 via `nm_q8_store4` (a width-8 shfl group a block); the strided scalar loop cost 25 us a call, 68 calls a token | done (-0.9 ms) |
| G18 | [x] | shared expert inside `k_ffn` | shared expert up + relu^2 + down in **one** launch now (`k_nm_shexp<GGML_TYPE_Q8_0>`: up rows -> relu^2 + q8 -> grid barrier -> down columns), same skeleton as `k_nm_experts`; `G9_NM_NOFUSE=1` keeps the 3-launch path | done: a MoE block is 10 launches (was 12) |
| G17 | [x] | the kernels are block-fused, so there is no such pair | 5 launches a token group removed: the two hyper-connection reads of a MoE block in one launch (`k_nm_read2`, grid 2), the two `l2norm` in one (`k_nm_l2norm`, q then the steps of k), alpha+beta in one (`k_nm_dot_rows`), the per-head norm now writes its q8 (`k_nm_gdn_norm`), the router now quantises the latent (`k_nm_route`) | done; KLD unchanged |
| G16 | [~] | `G9_FFN_TS`: per-phase ticks (router, gbar, route, gu, xswap, down, shared, ...) printed per block | `G9_NM_TRACE` / `G9_NM_SYNC` / `G9_NM_NOSUM` debug switches, KLD gate against the llama.cpp base | per-phase ticks inside `k_nm_experts` / `k_nm_ffn` when G1 lands |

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
* open, in order: G13 (per-rank engine state so rank 1 can be driven by a worker thread: today `go_slot()` swaps
  the one set of live buffers, so the enqueue cannot be split), G4 (router copy: the long pole of k_nm_ffn phase
  1), G3 (mirror the router), G8 (split-K partials summed by the same kernel as the cross-card sum), G14
  (recorded graph, prefill), fusing the attention/GDP mixer launches.

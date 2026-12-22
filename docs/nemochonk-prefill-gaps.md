# NemoChonk prefill vs Qwen4's: gaps, measurements, and what closes them

Scope: `Nemochonk::prefill` (chunked prompt processing) compared with Qwen4's (`Qwen35::q4_prefill` and its
callees), for both split layouts — the layer split (`cuts_`) and the rest-of-the-rig hybrid (a pair of cards sharing
every matrix, NemoChonk's `paired_` / Qwen4's `rs_`).

What already works: chunked prefill with `--check-pf` gating (22 tokens: mean KLD 0.0016, PASS) and the 511-token KLD
base (mean KLD 0.098–0.100, same top 96.1–96.5 %; the decode path's own number is 0.1001). All numbers below are the
6-pair hybrid rig (`G9_SPLIT="0,1;2,3;4,5;6,7;8,9;10,11:8,14,20,26,32"`), `c=512`, `nemochonk.kldbase`.

## 0.1 Outcome of this round (G0–G12 as implemented)

Warm 511-token prefill, chunk 512, 6-pair hybrid, rank 0's wall per chunk (`G9_NM_PROF=1 G9_NM_PF_STAT=1`):

| | start of this round | now (nmt38, final build) |
|---|---|---|
| prefill wall, 511 tokens | **4323 ms = 118 tok/s** | **1953.1 ms = 261.6 tok/s** |
| the same, minus the test-only `all_logits` head (757.6 ms) | — | **≈ 1195 ms = 428 tok/s** |
| `Gemm::run` host per call | 1.02 ms (1376 calls) | **0.06 ms (458 calls, both ranks)** |
| `Gemm::attn` host per call | 26.1 ms (32 calls) | **0.06 ms (16 calls, both ranks)** |
| GDP non-GEMM sections (gdp, pack, conv, l2norm, ab, gates), ms/token | 0.259 (66.0 per 256-token chunk) | **0.149** (76.2 per 511-token chunk) |
| `pf.xsum` (pair sums), ms/token | 0.385 (98.1 per 255) | **0.235** (119.9 per 511) |
| `pf.up` + `pf.dn` (MXFP4 experts), ms/token | 0.887 (226.3 per 255) | **0.688** (351.4 per 511) |
| `pf.head` (`all_logits`, harness only) | 384.5 (255 tokens) | **757.6** (511 tokens; 6 cards have a 0.85 GB/s host link, see G12) |
| KLD (`nemochonk.kldbase`, hybrid) | 0.1001 (decode) | **0.099365 ± 0.033, same top 96.47 %** |
| KLD, layer split (12 sides, NG_ = 1) | never run | **0.099134 ± 0.033, same top 96.078 %** |
| `g9-gen --check-pf` (decode vs batched prefill) | 22 tokens, 0.0016 | **hybrid: 16 positions, mean 0.005911, same top 100 %; layer split: 0.005733, same top 93.8 %** |

Section profile of the 511-token chunk (`G9_NM_PROF=1`, nmt38; 1624.0 ms = 3.18 ms/token, rank 0, the head included):

| section | ms | | section | ms |
|---|---|---|---|---|
| `pf.mix` (dense GEMMs) | 174.0 | | `pf.rt` | 12.0 |
| `pf.up` (MoE up) | 198.9 | | `pf.convk` (conv) | 11.5 |
| `pf.dn` (MoE down) | 152.5 | | `pf.wr` | 11.0 |
| `pf.xsum` (pair sums) | 119.9 | | `pf.l2n` (l2norm) | 5.6 |
| `pf.sh` (shared expert) | 61.7 | | `pf.attn` (`Gemm::attn`) | 4.7 |
| `pf.gdp` (scan) | 26.8 | | `pf.sum` | 3.3 |
| `pf.out` | 20.7 | | `pf.init` | 1.8 |
| `pf.ab` (alpha/beta) | 18.9 | | `pf.kvs`/`pf.q8` | 0.7 / 0.6 |
| `pf.lu` | 17.7 | | `pf.gate` | 0.6 |
| `pf.pack` (qkv pack) | 12.4 | | `pf.head` (harness) | 757.6 |
| `pf.rd` | 11.2 | | | |

(`nm prefill head host: gemm 0.5 ms, d2h+sync 1709.6 ms, copies 150.8 ms` both ranks — G12.)

Section numbers quoted in the gap **Outcome** notes are from the run right after that change (nmt19..nmt34); they agree
with nmt38 above to a few percent, except where a later gap changed that section.

Gap status: **G0** done (sub-tags honest: `pf.pack`/`pf.convk`/`pf.l2n`/`pf.ab`/`pf.gate`); **G1** done (fixed-width
chunks, `attn` `nk` tile, balanced split, `Gemm::reserve`, `nm_pf_warm`, `run_repeat`); **G2** analysed, **not** done
(the `xch` of the mixers' fp16 output costs as much as the own-token sums save — see G2); **G3** done (`k_nm_gdp_p2` +
`k_nm_ab_p` + conv prefetch); **G4/G5** done (device grouping, row-counted items, W=8); **G6** measured, small
(~55 ms of `dq` per rank per chunk incl. the head); **G7** done; **G8** done through G1; **G9** done (512); **G10**
partly (fp16 hop, no events); **G11** verified on both gates; **G12** analysed (the bottleneck is the rig's host link,
not the code); **G13/G14** unchanged.

## 0. How to measure

| tool / knob | what it gives |
|---|---|
| `g9-kld MODEL ~/nemochonk.kldbase --prefill` | correctness (mean KLD / same top vs the llama.cpp base) and the `nm prefill:` line |
| `G9_NM_PF_STAT=1` | `nm prefill: N tokens, chunk P: X ms (Y tok/s), alloc ...` and `nm prefill host: run N calls ..., attn N calls ...` (host time inside `Gemm::run` / `Gemm::attn`, both ranks) |
| `G9_NM_PROF=1` | per-chunk section marks (`nmpf chunk ... \| pf.rd 5.2 pf.mix ...`): HIP events on the card streams; a device's first mark of a chunk is skipped (per-epoch), so the sum is the chunk's own work |
| `g9-mvtest` | one tensor's matvec vs ggml's dequant (nmse_q8 ~1e-14), fast vs generic timing |
| `g9-itembench` | MoE items kernel: `mv_q8_items` vs `mv_q8_ids` vs `mv_q8` widths on real expert tensors (GB/s, GMAC/s) |
| `g9-gemmbench` | `Gemm::run` on one real matrix: ms, GMAC/s, TFLOPS; `G9_GB_HOST=1` prints host ms per call (first vs repeat) |
| `g9-attnbench` | `Gemm::attn` at the model's attention shape (nt, 8 q heads, 1 kv head, hd 256) |
| `G9_NM_NOGEMM`, `G9_NM_NOITEMS`, `G9_NM_ATTNP=0`, `G9_NM_PCHUNK`, `G9_NM_PF=0` | A/B off-switches for the GEMM tier, the MoE item grouping, `Gemm::attn`, the chunk size, and the whole prefill (decode prompt path) |

That telemetry defect (attention marks shifted by one) is fixed — see G0. `nm_prof_mark(tag)` starts the tag's own
section, so a mark goes *before* the work it names (`pf.kvs` = `k_nm_kv_store_p`, `pf.attn` = `Gemm::attn`,
`pf.q8` = `quantize_q8_1`); the GDP block's sub-tags are `pf.pack`/`pf.convk`/`pf.l2n`/`pf.ab`/`pf.gate`.

## 1. NemoChonk's prefill as it stands

`src/models/nemochonk/nemochonk.hip` (all line numbers as of this writing):

| piece | where |
|---|---|
| entry, chunk loop, stat print | `Nemochonk::prefill` 3569; `nm_pchunk` 3134 |
| per-chunk buffers (per card slot) | `nm_pf_alloc` 3139 (`NmPf` in `nemochonk.h`) |
| per-rank driver: embed → sides (hop) → layers → head | `prefill_rank` 3518 |
| dense matmul | `mv_pf` 3217 → `pf_gemm` 3205 (`Gemm::run`, `P > 8` and `N·K ≥ 2^18` and `ldo == N`) else `mv_q8`/`mv_f32` |
| attention | `run_attn_pf` 3254: `k_nm_kv_store_p` 324 + `PF().gemm->attn(...)` + `quantize_q8_1`; `G9_NM_ATTNP=0` falls back to `k_nm_attn_p` 334 |
| GDP (linear attention) | `run_gdp_pf` 3308: `mv_pf` q/k/v/gate → `k_nm_qkv_pack` 412 → `k_nm_conv_p` 395 → `k_nm_l2norm`/`k_nm_dot_rows`/`k_nm_gates` (grid.y = tokens) → `k_nm_gdp_p` 462 → `k_nm_gdn_norm` → `mv_pf` attn_output |
| MoE | `run_moe_pf` 3352: shared expert (dense) → router (`pf_gemm`/`mv_f32` + `k_nm_route_n` 667) → latent_down (K-sliced) → **host grouping** (ids D2H + `hipStreamSynchronize`) → `k_nm_rows_gather` 676 + `mv_q8_items` (up) → `k_nm_relu2` → `mv_q8_items` (down) → `k_nm_moe_sum_s` 684 → norm → latent_up → pair sum → hc write |
| dense FFN (layers 0–1) | `layer_pf` 3455 |
| head | `head_pf` 3486: last token 1 column + (`all_logits`) 64-token GEMM blocks with per-block D2H |
| splits | one code path for both: `nside_` sides, `NG_` ranks a side (`paired_ = NG_ == 2`); `paired_` gates the K-slice offsets and the `comm->sum` calls; the hop copies `P·3·E` floats through pinned host |

## 2. Qwen4's prefill for reference

| piece | where (`qwen3.8-27b/`, `qwen4-35b-a3b/`, `kernels/`) |
|---|---|
| entry, chunks, MTP pairs, drafter feed, `pf_yield` | `qwen4_host.inc:674` `q4_prefill` |
| per-layer body | `qwen4_host.inc:538` `q4_body(mode 2)` → `qwen4_hcpf.inc:69` `q4_body_pf` when the row split applies |
| dense | `qwen35.hip:3202` `mv` (`nt > mv_cols_ = NMAX = 24` → `gemm_->run`, else matvecs), `:3187` `mvm` (same-K group → `run_multi`), `:3224` `mvq8n`, `gemm.hip:1410` `run`, `:1456` `run_multi`, `:1556` `run_h` (fp16 in/out), `:1403` `begin` |
| attention | `qwen35.hip:3432` `layer_attn` → `k_attn_prep` (per-head norm + RoPE + **KV write**, grid `(n_head+n_head_kv, nt)`) → `gemm.hip:1731` `attn` when `nt > NMAX`, else `k_attn_splitq<6,NQ>` groups of `AQN=5`; `:3352` `out_attn` |
| GDN (linear attention) | `qwen35.hip:3868` `layer_gdn_pf`: `mvm(qkv+gate)` → conv window double-buffered by parity (`pin`/`pout`) → `k_gdn_pf_pre3<128,8>` (8 tokens a block × 4 blocks) → `k_gdn_pf_scan_c<128,256,8,true><<<(H,8),256>>>` → `k_gdn_pf_post<128><<<(H,nt),128>>>` → `out_gdn_f` |
| MoE | `qwen35.hip:3557` `layer_moe`: router (`k_router_gemm<32,32>`/`k_router_f32`) → `k_moe_route` → items; **host grouping or `k_moe_group<<<1,1024>>>`** (`qwen35.hip:2187`), `mrows_max_`-sized launches (`:2747`), items carry their row count (`e \| rows<<16`), `k_swiglu_q8` straight to q8_1, `mv_mmq_items` / `mmqk_pk_items` / `mv_q8_items` |
| layer split | `cuts_`, `hop()` (`qwen35.hip:2930`) with per-buffer events `ev_out_/ev_in_`; `gemm_->begin()` re-issued after each hop |
| row split (a pair) | `rs_` (`qwen4_rsplit.inc`): token-parallel hc mixers in `q4_body_pf` (card r mixes its half of the tokens; `TsComm::sum` with `spo/spt` own-token counts; `xch` of the mixers' outputs; `R` whole only at PLE / end), `out_attn` `rs_kcut`+`sum` or `join`, MoE `hjoin` (DMA above `G9_RS_DMA`=128 KiB) / `fcol`+`rs_ksum`, shared expert token halves (`G9_RS_SHX`), MTP head rows (`G9_RS_MTP`) |
| server | `pf_yield` (`qwen35.hip:3930`) lets other slots decode between layers |

## 3. Where a NemoChonk chunk's time went at the start of this round

The snapshot that drives the gap list (kept for reference; current numbers are in 0.1). Warm chunk, 255 tokens, rank 0's
wall (both ranks in parallel), `G9_NM_PCHUNK=256` — **1086 ms = 4.26 ms/token**:

| section | ms | what it is |
|---|---|---|
| `pf.up` + `pf.dn` | 126.4 + 99.9 | MXFP4 routed experts, `mv_q8_items` (generic kernel; the Fast/FastN experiment measured *slower*, see G14) |
| `pf.kvs` (label = attn) | 108.4 | `Gemm::attn`, 8 attention layers — almost all of it host stalls (see G1) |
| `pf.mix` | 100.4 | GDP q/k/v/gate + attention q/k/v GEMMs |
| `pf.xsum` | 98.1 | pair all-reduces of the `NM_COLS` matrices (`ou` 2·P·E, `lat` P·L, `glat` P·(NE+L), attn_output/ffn_down E·P) |
| `pf.gdp` | 41.9 | the GDP recurrence (`k_nm_gdp_p`) |
| `pf.sh` | 39.3 | shared expert up/down (GEMM) |
| `pf.lu` | 24.8 | `ffn_latent_up` (GEMM) |
| `pf.conv` | 24.1 | `k_nm_qkv_pack` + `k_nm_conv_p` |
| `pf.out` | 12.4 | attention output (GEMM) |
| `pf.rt` | 10.8 | router + `ffn_latent_down` + `k_nm_route_n` |
| `pf.wr`/`pf.rd`/`pf.sum`/`pf.attn`/`pf.q8` | 7.7/5.2/1.2/0.5/0.1 | hc writes/reads, MoE sum, KV store + q8_1 of `ao` |
| `pf.head` | 384.5 | **`all_logits` only** (KLD harness: GEMM blocks + D2H + host row writes + page faults); `g9-gen` uses the 1-column path |

Host time inside the GEMM calls (`nm prefill host:`, both ranks, 2 chunks = 511 tokens):
`run 1376 calls 1403.1 ms (1.02 a call)`, `attn 32 calls 836.2 ms (26.13 a call)`.

Microbenchmarks that bound the above:

| measurement | value |
|---|---|
| `Gemm::run`, one card, nt=256, matrix hot | `attn_q` 3072×3072 0.77 ms (3.1 T MAC/s, 6.2 TFLOPS), `attn_k` 9216×3072 3.48 ms (2.1 T), `ffn_up_shexp` 4096×3072 0.96 ms (3.4 T), `ffn_latent_up` 768×3072 0.26 ms (2.3 T), `output.weight` nt=256 57.4 ms (3.6 T), nt=64 25.0 ms (2.1 T) |
| `Gemm::run` **host** time per call | **first call of a new (M,N,K) shape 43.0–43.5 ms**; repeats 0.017–0.035 ms |
| `Gemm::attn` kernel, nt=256, 8 q / 1 kv heads, hd 256 | 170–193 µs at pbase 0, 261 µs at pbase 256 (1.4–2.1 T MAC/s) |
| MoE items, MXFP4 `ffn_up_exps` K=768 N=4096, 64 experts × 8 tokens | `mv_q8_items` 2188 µs (48.9 GB/s, 736 GMAC/s); `mv_q8_ids` same pairs 3126 µs (274 GB/s); `mv_q8` nt=1 149 GB/s, nt=4 62, nt=8 38.3 (generic nt=8: 43.8) |

## 4. Gaps

Each item: what Qwen4 does, what NemoChonk does, the measured cost, the work, the acceptance check.

### G0. Telemetry: the attention marks are mislabelled (5 min)

`run_attn_pf` records `NM_PF_ATTN` before the block and again after `Gemm::attn`, so `pf.kvs` reports `Gemm::attn` and
`pf.attn` reports the KV store + quantize. Also the `G9_GEMM_PROF` event pair puts an inline dequant inside `mm` when
`pipe_` is off, which made a warm GEMM look 16× slower than the bench.

Work: separate tags for kv-store / attn / q8; in `gemm.hip` record `e1` after the dequant kernel (or measure dq with its
own event on `st_`). Acceptance: `nmpf` labels match the work each mark brackets; `G9_GEMM_PROF` numbers agree with
`g9-gemmbench` within 2×.

**Outcome: done.** `NM_PF_KVS` before the cache store, `NM_PF_ATTN` before `Gemm::attn`, `NM_PF_Q8` before the
`quantize_q8_1`; the GDP block got its own tags (`NM_PF_PACK`, `NM_PF_CONVK`, `NM_PF_L2N`, `NM_PF_AB`, `NM_PF_GATE`,
names `pf.pack`/`pf.convk`/`pf.l2n`/`pf.ab`/`pf.gate` — the first attempt had the sub-tags one kernel off, fixed by
renaming so a label names what it measures). `gemm.hip` gained `G9_GEMM_HSTAT` (per-call host ms on `begin`/`prefetch`/
`take`/`run`) and `G9_GEMM_PROF` now records the post-dequant event.

### G1. rocBLAS per-shape setup cost — the largest single cost today

- Qwen4: `pm_` is a constant chunk (`prefill_chunk`, 512), so `nt` is the same for every chunk (only the tail differs);
  `chf()` rounds the key length to a multiple of 32; `Gemm::attn`'s `tb` comes from a byte budget over a fixed `nk`;
  `mvm` merges same-K matrices into one GEMM. The 43 ms-per-shape cost is paid once in the first chunk.
- NemoChonk: tail chunk is short and unbounded (`P = min(pm, n-s)` → 255, 63, …), `Gemm::attn` is called with
  `nk = pbase + P` (a new shape every chunk), and every matrix is its own `Gemm::run` (4 shapes per GDP layer where one
  `run_multi` would do). Measured: `run` host 1.02 ms/call (1376 calls), `attn` host **26 ms/call** (32 calls) — the
  second is two `rocblas_gemm_ex` lookups per layer per chunk per rank.
- Work:
  1. fixed-width chunks: run the GEMM columns at `nm_pchunk()` (pad the tail's `P` rows with zeros / ignore extra outputs);
  2. round `Gemm::attn`'s `nk` up to a fixed tile (e.g. 128) — `k_attn_softmax` already zeroes `P` beyond `nv`, so padded
     key columns are harmless; keep `pbase + nn` a multiple of the tile;
  3. same-K grouping (G7) so the GDP layer is one call of one shape;
  4. a warm-up pass at model construction: one dummy `Gemm::run` / `attn` per shape per card, so the 43 ms lands in load,
     not in the first chunk. (Whether the 43 ms is per process or per device/context is not yet measured — the
     cross-device bench segfaulted on a D2D copy; `hipSetDevice` + first call on card 1 is the test to write.)
- Acceptance: `nm prefill host: run` average ≤ 0.1 ms/call and `attn` ≤ 0.5 ms/call (i.e. only lookups for genuinely new
  shapes); warm chunk `pf.kvs` ≤ 5 ms; KLD unchanged (0.0983 ± 0.002).
- **Outcome: done, acceptance met.** `nm prefill host: run 458 calls 17.9 ms (0.04/call), attn 16 calls 0.6 ms` (rank 0,
  one 511-token chunk); `pf.attn` 4.7 ms (8 attention layers); KLD 0.099995 right after the change. What it took:
  - every `mv_pf`/`pf_gemm` runs its GEMM columns at `ng = std::max(P, PF().P)` = the chunk width, and `head_pf` always
    at `NM_HEAD_BLK = 128`; the extra rows are zeroed at alloc and their outputs never read;
  - `Gemm::attn(q, k, v, ..., nk_tile)`: `nkmax` and the per-block `nk` round up to a multiple of the tile (the chunk
    width); `k_attn_softmax` already masks keys ≥ `nv`, so padded key columns are harmless (KV cache sized `n_ctx+1536`
    rows, zeroed);
  - `Gemm::reserve(schedule)` in `begin()`: the two prefetch slots are sized for the schedule's largest matrix, so
    `grow`'s `hipStreamSynchronize` (the "slot 1's first `grow`" that cost 43 ms in chunk 0) never runs mid-chunk;
  - `nm_pf_warm()` at construction: one dummy chunk on both slots of every card plus each slot's attention `nk` tiles
    and a 128-block head, so all the rocBLAS lookups land in load (`G9_NM_NOWARM=1` disables);
  - `Gemm::run_repeat`: consecutive `run`s of the same matrix (the head's 128-row blocks) reuse the slot's fp16 weights
    instead of de-quantising again.

### G2. Pair split: token-parallel hyper-connection mixers and own-token sums

- Qwen4 (`q4_body_pf`, `TsComm::sum` with `spo/spt`, `xch`): card 0 mixes tokens `[0, n0)`, card 1 `[n0, nt)`; each holds
  only its own tokens' residual `R`; a block output's all-reduce carries only the receiving card's rows (half the bytes);
  the mixers' outputs *cross* (`xch`) instead of being recomputed; `R` is made whole only at the PLE layer and before the
  head. Mixer buffers are fp16, so `run_h` needs no conversions.
- NemoChonk: both ranks run `k_nm_read`/`k_nm_write` for **all P tokens** (`grid.y = P` on both cards), and every
  `NM_COLS` matrix does a full `comm->sum` of its whole output (`2·P·E` for `ou`, `P·E` for `attn_output`/`ffn_down`,
  `P·L` for the latent, `P·(NE+L)` for the router+latent). Measured `pf.xsum` **98.1 ms/chunk** (+ the mirrored mixer
  work inside `pf.rd`/`pf.wr`, 12.9 ms).
- Work: give `NmComm` Qwen4's `spo/spt` own-row window and an `xch` primitive (device→pinned host→peer, two-way, with
  events); split the chunk's tokens between the pair's ranks for the hc read/write and the mixers (NemoChonk's
  `hc_*_read/write` are tiny 3×E mixers — the same shape as Qwen4's); add a `whole()` step before `head_pf` and after the
  last side. Careful with the two GDP/attention outputs that stay per-rank partial (they follow the same `sum` path).
- Acceptance: `pf.xsum` ≤ 50 ms/chunk; `pf.rd`+`pf.wr` halved; KLD unchanged; also run the layer split (no pair) so the
  non-`paired_` path keeps working.
- **Outcome: analysed, not done.** The two halves of the gap do not pay for each other on this rig:
  - the sums: `pf.xsum` is 124.9 ms per 511-token chunk, already halved per byte by the fp16 pair sums
    (`k_nm_ts_sum<bool HH>`, `G9_NM_TS_F16=1` default; 176 → 121 ms at the time, KLD 0.099502). Own-row sums would
    save about 60 ms more;
  - the mixers: `xch` of the hyper-connection mixers' fp16 output (2 mixers a layer × P·E fp16 = 250 MB a chunk) over
    the pair's P2P link (4.3 GB/s measured) costs ≈ 58 ms — i.e. it cancels the saving. Splitting the tokens between
    the ranks also needs a `whole()` before the head and after the last side.
  Revisit only if the pair link gets faster (e.g. a hop through the pinned host in both directions at once, G10) or if
  the mixers go fp16 (G6), which would halve the `xch` bytes.

### G3. GDP (NemoChonk's GDN): port `pre3` + `scan_c` + `post`

- Qwen4 (`layer_gdn_pf`): conv window double-buffered by parity (`pin = n_past_&1`, read one half, write the other —
  no cross-block race, copy if `pout == pin`); `k_gdn_pf_pre3<128, 8>` does 8 tokens a block × 4 blocks per group
  (gates, conv with the window sliding in registers, l2norm, scale → `qs/ks/vs/gs`); `k_gdn_pf_scan_c<128, 256, 8, true>`
  runs the recurrence on **8 blocks a head, one per value-column slice** ("a value column's recurrence only reads its
  own state row"), state in registers, q/k/v/g staged through LDS in chunks of `TC` tokens with the next chunk prefetched
  into registers, sched barrier; `k_gdn_pf_post` `(H, nt)` does rmsnorm·w·silu(z) + q8_1 (optionally fp16 for `mv9`).
- NemoChonk: `k_nm_conv_p` keeps the 4-tap window state in registers with a thread a channel across the whole chunk
  (no parity buffer, which is fine: it writes the state back at the end); `k_nm_l2norm`/`k_nm_dot_rows`/`k_nm_gates` are
  already token-parallel (`grid.y = P`); `k_nm_gdp_p` is Qwen4's older form — **grid `(H, 8)` v-row slices with a serial
  token loop and a global load per step**; `k_nm_gdn_norm` is the post kernel (P in the grid).
  NemoChonk's k has `SR = 3` householders per token (Qwen's GDN has one), so the scan kernel loops `SR` steps inside the
  token step — same structure, one more loop.
- Measured: `pf.gdp` 41.9 ms + `pf.conv` 24.1 ms per chunk (32 GDP layers).
- Work: (a) stage `k/q/v/g` for a token chunk in LDS with prefetch (Qwen's `CodePf`/`TC` pattern) in `k_nm_gdp_p`;
  (b) consider Qwen's `pre3` shape for the conv+l2norm+gates (8 tokens a block, 4-way split) if `pf.conv` stays > 10 ms;
  (c) parity double-buffer for `S().convs[il]` if a chunk can be interrupted (Qwen needs it for `pf_yield`/drafts; we do
  not yet — keep the current write-back until G13).
- Acceptance: `pf.gdp` + `pf.conv` ≤ 20 ms/chunk; KLD unchanged; `--check-pf` still PASS.
- **Outcome: done** (`G9_NM_GDP_OLD=1` restores the old kernels). `k_nm_gdp_p2<128, 64, 256, 8, 3>` is Qwen4's `scan_c`
  shape: `dim3(H, 8)`, a warp per value column with `RPL = 4` state rows a lane, `LPC = 32` lanes over `VG = 64`, and
  the token chunk staged in LDS (`CPP = 8` tokens a block, the next chunk's q/k/v/g prefetched into registers, the
  `exp` factors computed while staging) — plus `nm_warp_sum` (4 DPP `row_ror` + one `__shfl_xor(..., 16)`) for the
  `SR = 3` householders' dot. `k_nm_ab_p` fuses the alpha/beta dots of a token (`x` in LDS once, 8 warps over the 48
  rows) and `k_nm_conv_p` prefetches the next token's channel.
  Standalone bench (`H = 6`, same shape): 0.842 → 0.566 ms; in the engine `pf.gdp` 83.8 → 26.9 ms, `pf.ab` 18.9,
  `pf.pack` 12.2, `pf.convk` 11.6, `pf.l2n` 5.7, `pf.gate` 0.6 (511 tokens, 32 GDP layers). KLD 0.098222.
  `pre3` (Qwen's fused conv+l2norm+gates shape) was not ported: `pf.pack`+`pf.convk`+`pf.l2n`+`pf.gate` are 30 ms of a
  1643 ms chunk; the parity double-buffer is not needed until `pf_yield` (G13).

### G4. MoE: grouping on the device (`k_moe_group`), fixed-size launches

- Qwen4 (`layer_moe`): with MMQ available and `G9_MOE_DEV` (default **on with a layer split**) `k_moe_group<<<1,1024>>>`
  builds the token rows and the (expert, row) item list on the card, and the kernels are launched for the *maximum* rows
  and items a chunk can have (`mrows_max_ = NB*K + 7*NE`) → **no ids readback, no stream sync per layer**, which is
  exactly what a layer split needs ("a layer split's two cards run different chunks at once", `qwen35.hip:3661`). The
  host path (D2H ids + sync) is the fallback.
- NemoChonk: host grouping per MoE layer — `moe_ids_` D2H + `hipStreamSynchronize`, host count/offsets/items, three
  `hipMemcpyAsync` H2D — 28 layers × 2 ranks per chunk (measured inside `pf.up`).
- Work: port `k_moe_group` (NemoChonk's routing writes `ids` in `k_nm_route_n`; the group kernel is the same counting +
  offset + fill as Qwen's) and launch `mv_q8_items`/`mv_q8_items_nt` for `imax` items with padding items that write
  nothing (Qwen pads rows with token 0 and ignores the outputs). `MoeItems` tables per layer (gate/up/down items) as in
  Qwen (`mi.it[3]`, `mi.imax[3]`).
- Acceptance: zero `hipStreamSynchronize` between layers in a prefill (grep the code path, or count them under a debug
  env); same KLD; the layer split's two cards can be enqueued independently (test: two different chunks on the two cards
  at once, or an enqueue-then-sync trace).
- **Outcome: done.** `k_nm_moe_group<<<1, 1024>>>` (`nemochonk.hip`, next to `k_nm_route_n`) builds the packed rows, the
  `(expert | rows << 16, first row)` items and the fillers up to `imax = min(nz, nz / nt_it + NE)` in one launch, with
  `rtok` (row → token) and `srow` (pair → row) tables; `run_moe_pf` then launches `mv_q8_items` for `imax` items on
  both ranks with no ids readback and no stream sync. The host grouping stays behind `G9_NM_MOE_HOST=1`, and
  `G9_NM_GRP_CHK=1` recomputes the grouping on the host and compares (bad = 0). KLD 0.099995 after the fix that the
  first version needed (the prefix counter `r` must be set to `c1`, not advanced by `ntmax`). See G5 for the item word.

### G5. Row-counted items (no padded rows computed) and item width

- Qwen4: MMQ items carry their row count in the item word (`e | min(step[j], off[e+1]-r) << 16`), so an expert's last
  item computes only the rows it has; `step[j]` is `mv_mmq_cols(W)` or `mv_q8_items_nt(W)`, chosen per matrix.
- NemoChonk: items are padded to the kernel's width (8 for the generic `mv_q8_items<MXFP4,8>`) and the kernel computes
  all 8 columns — for the model's average of ~5 tokens per expert (256 tokens × 10 of 512) that is ~1.7× the rows.
- Also measured: for MXFP4 the width matters — generic nt=8 43.8 GB/s, nt=4 62, nt=1 149; the items kernel is
  ALU-bound on gfx900's emulated int8 dot (736 GMAC/s), not memory-bound (274 GB/s on the same data via `mv_q8_ids`).
- Work: add a row count to `mv_q8_items`' item word and skip columns ≥ count (or dispatch a narrower kernel per item
  group), and pick the width from the count distribution (the model's ~5 → 4 is better than 8 on both padding and GB/s).
  This is a library change in `src/kernels/mv_ids.hip`; validate with `g9-itembench --tokens 5 --window 4|8` and the KLD.
- Acceptance: items kernel time for `--tokens 5` at or below the `--tokens 8` time; KLD unchanged.
- **Outcome: done, and the width question answered the other way.** The item word carries the row count: an item is
  `(expert | rows << 16, first row)`, `mv_q8_body` takes `int nr = NT` and guards `if (t < nr)`, `k_mv_q8_items`
  decodes `nr` from the high 16 bits (`nr <= 0` returns), `k_mv_fastn_items` decodes `e = it.x & 0xFFFF` and skips
  fillers. `g9-itembench` (5 tokens an expert): **W=8 856.9 µs, W=4 1140.7, W=2 1411** — with the row count the narrow
  widths do more launches and lose, so the width stays 8 (the count only removes the wasted rows inside it).
  Correctness vs `mv_q8_ids`: max diff 4.7e-7. `qwen35.hip` and `inkling.hip` were updated to the same item encoding
  (always encode the rows). `pf.up` + `pf.dn` are 348.3 ms per 511 tokens = 0.68 ms/token — the remaining cost is the
  gfx900 emulated-int8-dot ceiling (≈ 1.3 T MAC/s), not padding.

### G6. fp16 chains and `Gemm::run_h`

- Qwen4: `q4_body_pf` keeps `xh/li/lo/g` fp16 and calls `gemm_->run_h` (fp16 in and out, no conversion kernels); the MoE
  shared expert writes q8_1 directly (`k_swiglu_q8`), the GDN post can write fp16 (`yf`) for `mv9`.
- NemoChonk: `mv_pf` passes fp32 `x` into `Gemm::run`, which runs `k_f2h4` on `x` and `k_h2f4` on the output every call;
  `nm_pf` buffers are fp32 (plus the q8_1 copies the matvec fallback needs).
- Work: for the chains whose consumer is a GEMM (norm → q/k/v/gate; `ao` → `attn_output`; `mid`/`mids` → down), write
  fp16 buffers and call `Gemm::run_h`, keeping the q8_1 only for the matvec fallback; measure `pf.out`/`pf.sh`/`pf.mix`.
- Acceptance: no `k_f2h4`/`k_h2f4` in the chunk's steady state (NVTX-style count or `G9_GEMM_PROF`), KLD unchanged
  (fp16 rounding is already what `Gemm` does internally).
- **Outcome: measured, left as is.** `G9_GEMM_HSTAT`/`G9_GEMM_PROF` put the de-quantise (`k_f2h4` of the input +
  `k_h2f4` of the output) at ≈ 55 ms per rank per 511-token chunk — and most of that is the head's 805 MB of weights,
  which `run_repeat` already de-quantises once per slot. The chains are worth a few ms; `Gemm::run_h` (fp16 in/out, no
  conversions) is noted here for whoever needs those ms. The fp16 *hop* sums did get used (G2's note, G10).

### G7. `mvm`: same-K matrices in one GEMM (`Gemm::run_multi`)

- Qwen4: `mvm({attn_qkv, attn_gate}, xn_, E, nt)`, and `q4_body` groups alike; `run_multi` concatenates up to 4 matrices
  of the same K along N.
- NemoChonk: `run_gdp_pf` calls `mv_pf` four times (q, k, v, gate) with the same `x` and `xq`, each a separate
  `Gemm::run` and a separate shape (G1's cost per shape).
- Work: `mv_pf_multi(il, {names}, x, xq, {out, os}, P)`; for `NM_ROWS` matrices the concatenated N is each rank's halves;
  `NM_COLS` ones need their own reduce after the GEMM (attention output, ffn down) — those stay separate or are reduced
  together. Same for `attn` layers' q/k/v (2 of 3 are tiny).
- Acceptance: GDP layer = 1 `run_multi` + 1 attention-output GEMM; count of `Gemm::run` calls per chunk at least halved;
  KLD unchanged.
- **Outcome: done.** `mv_pf_multi` / `pf_gemm_multi` group the matrices of one layer into one `Gemm::run_multi` (the
  concatenated N, K fixed): GDP's q/k/v/gate = `N = 9216, K = 3072` in one call, the attention layers' q/k/v =
  `N = 2560`. `Gemm::run` host calls per chunk: 688 → **464** (per 511-token chunk, rank 0, from `nm prefill host:`),
  the 174 ms of `pf.mix` at 2.78 T MAC/s per card (the bench's own number). The `NM_COLS` matrices (`attn_output`,
  `ffn_down`) still do their own `comm->sum` afterwards.

### G8. Attention: keep `Gemm::attn`, stabilize the shapes (KV store is fine)

- Qwen4: `k_attn_prep` (per-head norm + RoPE + KV write, grid `(n_head+n_head_kv, nt)`) then `Gemm::attn` for
  `nt > NMAX`; groups of `AQN = 5` query tokens below that.
- NemoChonk: no per-head norm/RoPE (NoPE model), so `k_nm_kv_store_p` is the equivalent of `k_attn_prep`'s store and
  measured 0.5 ms/chunk; `Gemm::attn` then `quantize_q8_1` of `ao` (Qwen's `k_attn_gate` writes `ao` straight).
  The cost is G1: `nk` changes every chunk. My earlier per-token kernel (`k_nm_attn_p`, kept behind `G9_NM_ATTNP=0`) was
  7.5 ms/chunk — *slower* than `Gemm::attn` once the shape lookups are warm (0.19 ms × 8 = 1.5 ms).
- Work: G1 items 2 + 4; optionally fuse the `ao` q8_1 into a gate-less variant of `k_attn_gate`; for `nt ≤ 24`
  (small prompts, check-n) either call `Gemm::attn` or keep `k_nm_attn_p`.
- Acceptance: `pf.kvs` ≤ 5 ms/chunk at P = 256, and attention correct for a 2-chunk prompt with `G9_NM_ATTNP` both ways.
- **Outcome: done through G1.** `pf.attn` (`Gemm::attn`) is 4.7 ms and `pf.kvs` 0.6 ms for the 511-token chunk's 8
  attention layers, `pf.q8` 0.6 ms — the padded-`nk` tiles and the warm-up did it. `ao`'s `quantize_q8_1` was left
  alone (0.6 ms).

### G9. Chunk size 512 and a balanced chunk split

- Qwen4: `pm_` (512) and `P = (n - s + nch - ci - 1)/(nch - ci)` (equal chunks, no tiny tail).
- NemoChonk: `nm_pchunk()` default 64 used at 256, capped by the pair-sum plane (`NMTS_FLOATS = 1<<21` floats: `2·E·P`)
  and by `pf_` buffer sizes; the tail chunk is short (which feeds G1).
- Work: raise the plane to `1<<22` (16 MiB) and the buffer cap to 512; balanced split; check VRAM per card
  (`up10_` = `nsmax·FR·4` ≈ 512·10·2048·4·1.06 ≈ 45 MB, `mid_` 512·12288·4 = 25 MB, `logits_` 64·131072·4 = 34 MB, the
  `Gemm` weight slots for the largest matrix, KV) against the 8.6 GB card.
- Acceptance: 512-token chunk runs, KLD unchanged, warm ms/token unchanged or better.
- **Outcome: done.** `G9_NM_PCHUNK` default 512, `NMTS_FLOATS` `1 << 22`, `P = (n - s + nch - ci - 1) / (nch - ci)`
  (511 tokens = one chunk of 511, no short tail), the chunk width threaded through every `mv_pf`/`pf_gemm` call (G1)
  and both prefetch slots reserved for the schedule (`Gemm::reserve`). VRAM fits: the pair sum plane is 16 MiB a card,
  `up10_`/`mid_`/`logits_` 45/25/34 MB, the KV cache `n_ctx + 1536` rows. KLD 0.099995 at the time (chunk 512, G1
  only).

### G10. Hop through events, not stream syncs

- Qwen4: `hop(b, bytes)` with `ev_out_[side]` / `ev_in_[side]` (`hipStreamWaitEvent` on both ends).
- NemoChonk: `prefill_rank` does `hipStreamSynchronize` on the source card, a D2H copy, `hipStreamSynchronize` again,
  `set_live`, H2D — four serialising steps per side per chunk.
- Work: double-buffered pinned stage + the same two-event handshake; overlap the next side's first kernels with the
  previous side's tail.
- Acceptance: warm chunk's hop time (add a mark) down materially; no change to KLD.
- **Outcome: partly done — the bytes are halved, the syncs remain.** `G9_NM_HOP_F16=1` (default) hops the three `P·E`
  slabs as fp16 through a per-rank staged pinned buffer (`NmPf::hstreams_`, `k_nm_cvt_f2h`/`k_nm_cvt_h2f`, reusing the
  `xfer` pin), which took the chunk from 2165 to 2010 ms wall and KLD 0.099365. The two-event handshake was not done:
  the hop is a test-only path (`g9-kld --prefill`'s `all_logits`), and `pf_hop_ms` per rank (`nm prefill rank r chunk
  P: hop X ms`) shows its cost is the side's compute wait plus the copy. On this rig the copy dominates: cards 2..11
  move 0.85 GB/s to the host (cards 0,1 12.7/11.7), so the hop's 3 × 511 × 3072 × 2 B × 2 (out and back) per boundary is
  the floor until the link changes.

### G11. The layer split has never been exercised

Everything measured is the hybrid (`NG_ = 2`). The layer split (`G9_SPLIT="0,1,2,…:K…"`, `NG_ = 1`, `paired_ = false`)
takes the same code with the pair sums and K-slices compiled out and the hop paid per card.

Work: one `g9-kld --prefill` and one `g9-gen --check-pf` on a per-card split (the 12-layer / 6-card layout used for
decode KLD runs), record the profile; note the `G9_MOE_DEV`-style question (a layer split's cards run different chunks
at once only with `pf_yield`, which we do not have yet) and that the hop's per-chunk cost doubles when a card holds
fewer layers.

**Outcome: verified.** `G9_SPLIT='0,1,2,3,4,5,6,7,8,9,10,11:4,8,12,16,20,23,26,29,32,35,38'` (12 sides, `NG_ = 1`,
`paired_ = false`, ≤ 4 layers a card for the 8.6 GB VRAM) runs both gates:
- `g9-kld --prefill`: 511 tokens in 2494 ms (205 tok/s), **mean KLD 0.099134 ± 0.033, same top 96.078 %** — the same
  answer as the hybrid. The hop is 1348 ms of the wall (12 boundaries, one side at a time — the hop timer includes the
  side's compute wait, so this is not a copy cost alone).
- `g9-gen --check-pf`: 16 positions, mean KLD 0.005733, max 0.050, same top 93.8 % → PASS (the hybrid's is 0.005911,
  max 0.036, same top 100 %).
The layer split's per-card layer count is what sets the hop count: 40 layers / 12 sides = 4 or 3, so a chunk pays 11
hops against the hybrid's 5. Nothing in the numerics needed a change — the pair sums are compiled out, the K-slices too.

### G12. `all_logits` head path (test-only)

NemoChonk: 64-token GEMM blocks + D2H + per-row host copies into a freshly allocated `std::vector` → `pf.head`
384.5 ms/chunk in the KLD harness (mostly page faults + copies, not the GEMM: `output.weight` at nt=64 is 25 ms full-N).
Qwen4: rows in `NMAX`-sized `mv` calls.
Work: reuse a pre-faulted host buffer across chunks, copy in bigger blocks, or keep the logits on the device for the KLD
harness; confirm `g9-gen`'s real path (1 column) is unaffected. Acceptance: `pf.head` ≤ 60 ms/chunk for 256 tokens.

**Outcome: analysed — the harness's head is bounded by the rig's host link, not by the code.** `head_pf` now runs the
head at a fixed `NM_HEAD_BLK = 128` columns (`run_repeat`, so the slot's fp16 weights are de-quantised once), and
`g9-kld` pre-faults its `all_logits` buffer. Instrumented (`G9_NM_HEAD_TRACE=1`): the GEMM is only **11–14 ms** a block;
the D2H is the rest — **cards 2..11 move 0.8–0.9 GB/s to host memory** (cards 0,1: 12.7 GB/s; pageable vs pinned makes
no difference), and one 67 MB block on card 10 or 11 takes 98–152 ms. `pf.head` 757.6 ms for 511 tokens ≈ 805 MB over
those links. Cross-pair P2P does not exist (`hipDeviceCanAccessPeer` 0), a pair's own P2P is 4.3 GB/s, so there is no
faster route off those six cards. This is why the table above reports the prefill both with and without the head: the
real path (`g9-gen`) uses the 1-column head and does not pay it.

### G13. Server-side hooks Qwen4 has and NemoChonk does not

- `pf_yield(bool)` between chunks/layers: swap the live buffers for decode-sized ones and let another slot's decode step
  run (needed for slots/batch, roadmap step 4);
- multiple slots' prefills in flight, `decode_batch`;
- MTP: `q4_mtp(hcat, toks, k, p0, ...)` trains/verifies the nextn head over each chunk's pairs (roadmap step 5);
- PLE / drafter feed: not applicable to NemoChonk (no PLE, no drafter).

Not in scope for "bringing prefill in line" but they are the reason Qwen4's `layer_gdn_pf` has parity conv windows and
`save=false` scan modes — do not copy those without the feature.

### G14. What is already equal to Qwen4, and negative results not to repeat

Equal (keep): `Gemm::run` for dense above the `mv_cols_`-style threshold, `Gemm::begin()` per chunk, `Gemm::attn` for
attention, `mv_q8_items` with (token, expert) rows padded to the item width grouped per expert, token-parallel
pre-steps for GDP (`l2norm`/`dot_rows`/`gates`/`gdn_norm` with `grid.y = P`), `k_nm_relu2` + q8_1 straight into the down
matmul (Qwen's `k_swiglu_q8`), fp32-accumulated KLD gates (`--check-pf`, `g9-kld --prefill`).

Negative results (measured, do not redo):
- `Fast<GGML_TYPE_MXFP4>` / `FastN<...>` in `mv_fast.inc`: correct (nmse_q8 3e-15) but *slower* than the generic
  `vec_dot_mxfp4_q8_1` at 8 columns (28.9 vs 43.8 GB/s) and no better at 1 column (152 vs 153); reverted, `pf.up`
  went 232 → 126 ms.
- `mv_q8_items_nt` returns 8 whenever `Fast<T>::ok`; with the generic mask it can be 4 (faster per byte) — see G5.
- `G9_NM_NOGEMM=1` / `G9_NM_NOITEMS=1` A/B: both slow the chunk (the GEMM tier and the item grouping are wins).
- Per-token attention (`k_nm_attn_p`, grid `(heads, tokens)`): correct but 5× slower than `Gemm::attn` once shapes are
  warm; keep it only as the `G9_NM_ATTNP=0` fallback.
- `k_nm_gdp_p` with `blockIdx.y` over 4 blocks of 16 v-rows: 52.5 → 42.5 ms of `pf.gdp` (kept), but the remaining cost
  is the serial per-token global load — G3's LDS staging is the fix, not more blocks.

## 5. Order of work (as executed)

Done this round, in this order: **G0** → **G1** (with G7 and the warm-up) → **G9** → **G4+G5** → **G3** → the fp16
pair sums and the fp16 hop (G2's cheap half, G10's cheap half) → **G11** (both gates) → the head instrumentation
(G12's diagnosis). The list below is the original plan, kept for the reasoning; statuses are in 0.1 and in each gap's
**Outcome**.


1. **G0** (telemetry) — so every later number is unambiguous.
2. **G1** (shape stability + grouping + warm-up) — largest measured cost (host 1.4 s + 0.8 s over 2 chunks; `pf.kvs`
   108 ms/chunk), purely mechanical, no numerics. Includes G7 (one call per GDP layer).
3. **G9** (chunk 512, balanced) — a prerequisite for G1's stable shapes to be worth the most and for cheaper hops.
4. **G2** (pair-split mixers / own-token sums) — 98 ms of `pf.xsum` + half the mixer work; needs `NmComm` work
   (`spo/spt`, `xch`).
5. **G3** (GDP `scan` staging) — 42 + 24 ms.
6. **G4** + **G5** (device grouping, row-counted items, width) — removes the per-layer sync and the 1.7× padded rows;
   the remaining expert cost is the gfx900 int8-dot ceiling (≈ 0.74 T MAC/s per card).
7. **G6** + **G8** (fp16 chains, `ao` q8 fusion) — small, incremental.
8. **G10** (event hops), **G11** (verify the layer split), **G12** (harness head path).
9. Then the roadmap's step 3 (indexer), 4 (slots/batch, `pf_yield`), 5 (MTP).

## 6. Open questions (answered where this round could)

- **Answered.** rocBLAS's 43 ms per-shape cost is per (handle = card slot) first call of a shape, plus the
  `hipStreamSynchronize` that `Gemm`'s slot `grow` does when the prefetch slots alternate. The 43 ms therefore lands in
  load with `nm_pf_warm()` (one dummy chunk per slot per card + the attention `nk` tiles + a 128-block head) and the
  chunk itself only pays shapes it has already seen; `G9_GEMM_HSTAT` separates a first shape from a repeat.
- **Answered.** `G9_GEMM_F16=0` is not worth a look: the dense GEMM tier runs at 2.8 T MAC/s in fp16
  (`pf.mix` 174 ms for the chunk's dense matrices) and is no longer the bottleneck; the experts are.
- MXFP4 expert floor: the items kernel is ALU-bound (736–1300 GMAC/s; the emulated `v_mul_i32_i24` dot). Options if the
  expert time must fall further: an fp16-FMA item kernel (decode MXFP4 to half2, `v_pk_fma_f16` or `v_mad_mix_f32`) —
  the only path past ~0.7 T MAC/s per card on gfx900; measure with `g9-itembench` before touching the engine. With
  row-counted items the width question is settled (8, G5), so the next lever there is the arithmetic, not the layout.
- **Open.** The pair split's mirrored `hc_*` mixers: G2's own-token split needs the `xch` of the mixers' outputs (fp16
  or fp32) and the rig's pair P2P is 4.3 GB/s, which costs the saving back. Revisit with the hop's event handshake
  (G10) or after G6's fp16 chains halve those bytes.
- **Open.** `pf.head`'s remaining 758 ms is the harness's `all_logits` over six 0.85 GB/s host links; the only fix would
  be keeping the logits on the card (or the head on cards 0/1), and the real path does not have the problem.

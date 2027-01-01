# NemoChonk prefill vs Qwen4's: gaps, measurements, and what closes them

Scope: `Nemochonk::prefill` (chunked prompt processing) compared with Qwen4's (`Qwen35::q4_prefill` and its
callees), for both split layouts — the layer split (`cuts_`) and the rest-of-the-rig hybrid (a pair of cards sharing
every matrix, NemoChonk's `paired_` / Qwen4's `rs_`).

What already works: chunked prefill with `--check-pf` gating (22 tokens: mean KLD 0.0016, PASS) and the 511-token KLD
base (mean KLD 0.098–0.100, same top 96.1–96.5 %; the decode path's own number is 0.1001). All numbers below are the
6-pair hybrid rig (`G9_SPLIT="0,1;2,3;4,5;6,7;8,9;10,11:8,14,20,26,32"`), `c=512`, `nemochonk.kldbase`.

## 0.1 Outcome of this round (G0–G12 as implemented)

Two numbers matter, and they differ by a factor of two: `Nemochonk::prefill` as the *server* runs it (the last
token's logits from the 1-column head — `G9_KLD_PF_BENCH=1 g9-kld MODEL base --prefill`), and the *KLD harness*'s run
of the same prefill with `all_logits` (511 vocab rows a chunk) — that head is 1.2 s of the harness's wall on this rig
(G12: six cards' 0.85 GB/s host link), not prefill work.

| 511 tokens, chunk 512, 6-pair hybrid | start of this round | G0–G12 (commit 617e4e2) | + G15 (fp16 MXFP4 experts) | + G16 (own fp16 GEMM) |
|---|---|---|---|---|
| prefill, real path (1-column head) | ~2.6 s = ~195 tok/s | 863 ms = 592 tok/s | 792 ms = 645 tok/s | **727–745 ms = 686–702 tok/s** |
| short prompts (64 / 128 / 256) | — | — | 379 / 439 / 563 ms | **323 / 379 / 499 ms** (G17) |
| prefill, KLD harness (`all_logits`) | 4323 ms = 118 tok/s | 1953 ms = 262 tok/s | (not re-run: the head dominates) | — |
| the harness's own head (GPU part, `pf.head`) | 384.5 (255 tokens) | 757.6 | 757.6 | 757.6 |
| `pf.mix` (dense GEMMs), ms per 511-token chunk | — | 174.0 | 173.7 | **119.2** |
| `Gemm::run` / `Gemm::attn` host per call | 1.02 / 26.1 ms | **0.06 / 0.06 ms** | same |
| `pf.up` + `pf.dn` (MXFP4 experts), ms/token | 0.887 | 0.688 (351.4 ms) | **0.509 (260 ms)** |
| `pf.xsum` (pair sums), ms/token | 0.385 | 0.235 (119.9 ms) | 0.229 (116.9 ms) |
| GDP non-GEMM sections (gdp, pack, convk, l2n, ab, gate), ms/token | 0.259 | 0.149 | 0.147 |
| KLD (`nemochonk.kldbase`, hybrid) | 0.1001 (decode) | 0.099365 ± 0.033, top 96.47 % | 0.098244 ± 0.033, top 96.47 % | **0.098819 ± 0.033, top 96.47 %** |
| KLD, layer split (12 sides, NG_ = 1) | never run | 0.099134 ± 0.033, top 96.078 % | (same code path; prefill bench 1265 ms = 404 tok/s) | — |
| `g9-gen --check-pf` (decode vs prefill) | 22 tokens, 0.0016 | hybrid 0.005911 / 100 %; layer split 0.005733 / 93.8 % | hybrid 0.004457 / 100 % | **hybrid 0.003541 / 100 %** |

After G17 (the last row), **G18 + G19** land the same place: prefill **729.5–733 ms** at 511 tokens (medians of 3 runs,
~700 tok/s), short prompts 315 / 492 ms at 64 / 256 (`G9_DQ_CACHE_MB` default: +7–10 ms from G18's weight cache; G19's
16-row items are a wash), KLD 0.098808 / top 96.08 %, `--check-pf` **0.003913 / max 0.0178 / 100 %** (the 0.003541 →
0.003913 move is G19's k-block stride, not an accuracy loss: `G9_MX4_IT8=1` reproduces 0.003541 exactly).

Section profile of the real path (511-token chunk, `G9_NM_PROF=1 G9_KLD_PF_BENCH=1`, 697.7 ms = 1.37 ms/token, rank 0,
G16 on; with `G9_NM_PROF` the CUDA-graph path is off, so the wall there is higher than the 727–745 ms with graphs):

| section | ms | | section | ms |
|---|---|---|---|---|
| `pf.up` (MoE up) | 156.7 | | `pf.convk` (conv) | 10.2 |
| `pf.mix` (dense GEMMs) | 119.2 | | `pf.rd` | 9.7 |
| `pf.xsum` (pair sums) | 114.1 | | `pf.pack` (qkv pack) | 7.4 |
| `pf.dn` (MoE down) | 103.3 | | `pf.l2n` (l2norm) | 4.9 |
| `pf.sh` (shared expert) | 56.2 | | `pf.attn` (`Gemm::attn`) | 4.8 |
| `pf.gdp` (scan) | 25.8 | | `pf.sum` | 3.2 |
| `pf.out` | 20.7 | | `pf.head` (1 column) | 1.5 |
| `pf.ab` (alpha/beta) | 17.5 | | `pf.init` | 1.3 |
| `pf.lu` | 16.2 | | `pf.kvs`/`pf.q8`/`pf.gate` | 0.6 / 0.6 / 0.6 |
| `pf.rt` | 12.2 | | | |
| `pf.wr` | 11.1 | | | |

Where ~730 ms stands now: **experts 260 ms (36 %)** at ~1.8–2.1 T MAC/s, **dense GEMMs 224 ms (31 %)** (after G16:
`pf.mix` 174 → 119), **pair sums 114 ms (16 %)** on the 4.3 GB/s pair P2P link, **GDP non-GEMM 66 ms (9 %)**,
hc read/write 21 ms, attention 5 ms.

Prefill by prompt length (`G9_KLD_PF_BENCH_N=64,128,256,511`, second pass, graphs on): **64 tokens 323 ms (198 tok/s),
128 → 379 ms (338), 256 → 499 ms (514), 511 → 736 ms (694)**. The fit is **≈ 275 ms fixed + 0.90 ms/token**: the fixed
part is the per-chunk weight traffic (the dense weights' fp16 dequantisation — 164 ms of `pf.mix` at P=64, the same as
at P=512, until G17 halved it — plus the expert weight reads), the pair sums (86–104 ms, also P-independent) and the
hops.

Gap status: **G0** done (sub-tags honest: `pf.pack`/`pf.convk`/`pf.l2n`/`pf.ab`/`pf.gate`); **G1** done (fixed-width
chunks, `attn` `nk` tile, balanced split, `Gemm::reserve`, `nm_pf_warm`, `run_repeat`); **G2** analysed, **not** done
(the `xch` of the mixers' fp16 output costs as much as the own-token sums save — see G2); **G3** done (`k_nm_gdp_p2` +
`k_nm_ab_p` + conv prefetch); **G4/G5** done (device grouping, row-counted items, W=8); **G6** measured, small
(~55 ms of `dq` per rank per chunk incl. the head); **G7** done; **G8** done through G1; **G9** done (512); **G10**
partly (fp16 hop, no events); **G11** verified on both gates; **G12** analysed (the bottleneck is the rig's host link,
not the code); **G13/G14** unchanged; **G15** done (fp16 MXFP4 expert kernel, +9 %); **G16** done (own fp16 GEMM for
the wide groups, +9 %: `pf.mix` 174 → 119 ms); **G17** done (tiled transposed dequant, pair-sum width); **G18** done
(fp16 dense-weight cache, ~1 %); **G19** done (16-row expert items: 1.26× on the kernel, a wash in the chunk).

## 0. How to measure

| tool / knob | what it gives |
|---|---|
| `g9-kld MODEL ~/nemochonk.kldbase --prefill` | correctness (mean KLD / same top vs the llama.cpp base) and the `nm prefill:` line |
| `G9_KLD_PF_BENCH=1 g9-kld MODEL base --prefill` | the **real** prefill path (1-column head, no `all_logits`): three timed prefills of `n_ctx - 1` tokens and exit |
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

### G15. MXFP4 experts in fp16: `v_pk_fma_f16` instead of the emulated `dp4a` (done, +9 %)

Facts measured on this card (gfx900, Radeon Pro V340, 56 CU):
- **There is no dot instruction.** `v_dot2_f32_f16`, `v_dot2_i32_i16`, `v_dot4_i32_i8` do not assemble for gfx900
  ("instruction not supported on this GPU"); `ggml_cuda_dp4a` therefore emulates a 4-element int dot with four
  `v_mul_i32_i24` + two `v_add3_u32`, and `vec_dot_mxfp4_q8_1` expands each nibble through
  `get_int_from_table_16` (six `v_perm_b32` a 8 nibbles) — redone for every column of an item unless the compiler
  hoists it.
- **Every VALU op is the same rate** here: `v_mul_i32_i24` 4.60, `v_pk_fma_f16` 4.16, `v_mad_mix_f32` 4.07,
  `v_fma_f32` 4.19, `v_perm_b32` 4.15, `v_add3_u32` 3.99 T lane-instructions/s (16 independent accumulators, 2048
  threads a CU). The int8 multiply is *not* quarter rate; the only lever is instructions per MAC: `v_pk_fma_f16`
  does two.

What was built (`mv_prelude.inc`, `mv_ids.hip`, `mv.h`):
- `k_q8_to_f16_x4`: once per quantized activation row (`mv_q8_to_f16_x4(y, ys, y16, ys16, rows, K, s)`), the q8_1
  blocks' int8 values as fp16 halves — exact integers, no scale folded in — in the pairing the weight expansion
  produces (`(y_i[j], y_{i+4}[j])` for the 4 qs dwords i of a superblock).
- `mv_q8_body_x4f16<NT>`: each 17-byte MXFP4 block's 16 qs bytes → 16 half2 from a 256-entry shared table of half2
  (`x4tab[byte]`), once per block per lane; then per column 16 `v_pk_fma_f16` on the precomputed `y16` (loaded as
  `uint4`, uniform → the compiler issues scalar loads), the 4 blocks' fp16 sums added (`__hadd2`), converted once
  and scaled by `e8m0(e) * 0.5 * y_d` into the fp32 accumulator.
- Entry points: `mv_q8_items(..., const void * y16 = nullptr, int64_t ys16 = 0)` and `mv_q8_ids(...)` — the kernel is
  used only for `GGML_TYPE_MXFP4` with `rem == 0` (the expert matrices: K 768 / 2048 are whole superblocks).
  `G9_MX4_F16=0` (or `mv_x4f16()`) reverts to the int8 path; `nemochonk.hip` converts only when that returns true.
  NmPf gained `y16_` (nzmax × max(FR, L) halves = 21 MB at chunk 512) for the prefill's two expert matmuls.
- Decode is untouched: it runs the fused `k_nm_experts` kernel (`G9_NM_NOFUSE` off), not `mv_q8_ids`.

Measured (`g9-itembench` on `blk.3.ffn_up_exps`, W=8):

| tokens an expert | `mv_q8_items` (int8) | `mv_q8_items x4f16` | ratio | max diff vs `mv_q8_ids` (|v| ≤ 4.3) |
|---|---|---|---|---|
| 5 | 823.7 µs (1955 GMAC/s) | 716.3 µs (2248) | 1.15× | 6.9e-4 |
| 8 | 1190.8 µs (1353) | 910.9 µs (1768) | 1.31× | 9.4e-4 |

In the engine (511 tokens): `pf.up` 198.9 → 156.2 ms, `pf.dn` 152.5 → 103.4 ms; prefill 863 → **792 ms**
(592 → **645 tok/s**); `nemochonk.kldbase` **0.098244 ± 0.033, same top 96.47 %** (was 0.099365);
`g9-gen --check-pf` **0.004457, max 0.019, same top 100 %** (was 0.005911).

Not done, and why: the conversion (~10 instructions a qs dword: byte select + `ds_read_b32`) and the per-block
epilogue are what keep the kernel at ~1.1 instructions a MAC instead of the 0.5 the FMAs alone need; the 2136-
instruction loop is branch-heavy (`if (t < nr)` per column), and a `nr == NT` specialization made it *slower*
(register pressure). Decode's fused kernel would need the same treatment in `nm_prefix2.inc`.

### G16. The dense GEMM tier: our own fp16 GEMM for the wide groups (done, +9 %)

`Gemm::run` already asks rocBLAS for fp16 compute on this arch (`GEMM_F16 = 4096`), so K 3072 runs fp16-in/fp16-out
with fp16 accumulation. Measured per shape (`G9_GEMM_PROF=2`, aggregated over a 511-token prefill, plus the
standalone `/tmp/hg*.hip` benches):

| shape (N, K, nt 512) | share of the dense time | rocBLAS | this kernel |
|---|---|---|---|
| 9216 × 3072 (the GDP q/k/v/gate group) | **65 %** | **2.49 TMAC/s** | **3.90 (1.56×)** |
| 3072 × 2048 | 7.5 % | 4.21 | 3.21 |
| 2048 × 3072 | 6.2 % | 4.01 | 2.72 |
| 2560 × 3072 (attention q/k/v) | 5.6 % | 4.65 | 3.48 |
| 3072 × 768 | 3.6 % | 3.42 | 3.75 |
| 6144 × 3072 | 2.5 % | 5.01 | 3.79 |
| head 131072 × 3072 nt 128 | 0.8 % | 5.87 | (not used) |
| 9216 × 3072 nt 64 | — | 2.72 | (not used) |

rocBLAS's gfx900 kernel is anomalously slow on N 9216 (2.3–2.6 TMAC/s at nt 512/256/128) and fine (4–5) elsewhere,
so the kernel is used where it wins: `G9_HGEMM` 0 off, 1 force, 2 (default) when `N` ∈ [8192, 32768] and nt ≥ 96
and every group's N_j is a multiple of 128 (forcing it on all shapes measured *slower*, 752 vs 727 ms).

The kernel (`gemm.hip`: `k_gemm_hg`): `v_pk_fma_f16` (2 MACs an instruction), 8 tokens × 8 rows a thread (4 × 8 half2
accumulators), 128 tokens × 128 rows a block, 256 threads (2 blocks a CU, 114 VGPRs), BK 16 double-buffered in LDS
(`xs` = half2 of token pairs, `ws` = each weight half duplicated so a `v_pk_fma_f16` needs no broadcast), the next
tile prefetched into registers and byte-permuted into place with `v_perm_b32`, the output written straight as fp32
(no fp16 round trip, no `k_h2f4`), rows past `nt` zeroed in `xh_` (16-byte loads need the tile full) and their
outputs dropped. Accumulation is fp16 like rocBLAS's: against an fp64 reference both are 8.1e-3 rms relative
(`hgacc.hip`), so no accuracy change; the KLD moved 0.098244 → 0.098819 (±0.033, top 96.47 %) and `--check-pf`
0.004457 → 0.003541.

What limited it, measured by ablation on the 3072×3072 shape: the same kernel with the global loads replaced by
constants runs at **5.17 TMAC/s**, without the LDS reads 6.47 → the global load path (one tile of latency hiding,
~160 GB/s of tile traffic) is what costs 30–40 %; a 2-tile-deep prefetch did not help (3.17 vs 3.47), a 256-row
block tile (TM 256) was slower (3.00, 64 accumulators a thread), and the small-N shapes lose to rocBLAS because the
block count drops below the 56 CUs (N 2048 → 64 blocks). Split-K or a persistent swizzled schedule would be the
next step there.

One bug worth recording: the first version read the weights at the *group-local* column offset instead of the
concatenated one — innocent for a single matrix, catastrophic for the 4-matrix GDP group (KLD 16.3), caught by the
gates immediately.

### G17. Short prompts: the transposed dequant re-read its block 8x; the pair-sum vector width (done, +12 % at 64 tokens)

Two small items measured after G16:

1. **`k_dq` with `trans` on a v4 matrix.** Every thread decoded one 32-value sub-block but loaded the whole ggml block
   for it (`lb[(BS+3)/4+1]`, an array indexed by a runtime word counter -> spilled to scratch): for Q4_K 37 dwords read
   per 32 values (8× the block's bytes), for Q6_K 53 dwords, plus the scratch traffic. The whole dense set is
   dequantised again every chunk (the `Gemm` slots hold one matrix), so at small P this *is* the prefill: `pf.mix`
   164 ms at P=64 against 119 ms at P=512.
   `k_dqt4<T>`: a block takes 64 rows (one row group) and one superblock, stages its `W × 64` words in LDS with the
   quad layout's coalesced 16-byte loads, then each thread decodes the sub-blocks of one row and writes `[k][N]` (a
   wave writes 64 rows of one k = 128 contiguous bytes). `G9_DQ_TILED_V4=0` keeps the old kernel; v4 only, `rem == 0`,
   `N % 64 == 0`, `W <= 128`.
   Result: **64 tokens 379 -> 323 ms, 128 → 439 → 379, 256 → 563 → 499, 511 unchanged** (736 ms — the dequant is
   overlapped with the GEMM there). KLD 0.098819 and `--check-pf` 0.003541 unchanged, bit for bit.
2. **The fp16 pair sums were 4-byte transactions** (`half2`) into the *uncached* peer VRAM; vectorised to 16 bytes
   (`uint4`): **3 ms of 742** — the link, not the transaction size, is the limit (4.3 GB/s). Two more facts from the
   same bench: `G9_RS_P2P=0` (the pair sums through host memory) drops the prefill to **295 tok/s** (vs 690), so the P2P
   path is worth 2.3×, and `G9_NM_FG=1` (fine-grained peer memory instead of uncached) hangs.

### G18. The dense fp16 weights kept across chunks (done, ~1 %)

The dense matrices are dequantised to fp16 on every chunk: `Gemm`'s two prefetch slots hold the current and the next
matrix, and the chunk's set is the same set every time (460 MB a card of the 3.8–5.1 GB resident). With G17 the
dequantisation itself is cheap, but at P=64 it is still 164 ms of `pf.mix` and it competes with the GEMMs at P=512.
`Gemm::cache_` keeps a group's fp16 buffer (`cache_get` dequantises it once on the compute stream, `take` returns the
cached pointer with no slot, `prefetch` skips a cached group, `held_p_` gives `run_repeat` its pointer). Budget:
`G9_DQ_CACHE_MB`, default **15 % of the card's VRAM**, and a group is only cached if 512 MB stay free for the chunk's
activations — on a rig where the model is 4.5 GB of 8.6 GB that is self-limiting.
A/B (`G9_DQ_CACHE_MB=0` vs default), second pass, graphs on: **64 tokens 322 → 315 ms, 256 → 497 → 492, 511 → 739 →
729** (7–10 ms, 1.3 %). Kept: it is bounded, and it removes the last per-chunk fixed cost that is not a bandwidth wall.
KLD 0.098808 / top 96.08 % and `--check-pf` unchanged → the cache is numerically a no-op (the same fp16 bits and the
same GEMM; the check-pf moved 0.003541 → 0.003913 from G19 alone, see below).

### G19. Expert items 16 rows wide (done: 1.26× on the kernel, a wash in the engine)

A 511-token chunk has 5110 (token, expert) pairs over 512 experts — ~10 rows an expert, and with 8-row items 640–1024
of them. `k_mv_q8_items_x4<NT>` is now templated on the width and `mv_q8_items_nt_y16()` returns **16** for an fp16
MXFP4 matrix with `rem == 0` (`G9_MX4_IT8=1`: 8, the A/B knob): one item an expert for most experts, the expert's
weights read once instead of 1.25×, and the per-block expansion of the 17-byte blocks amortised over twice the
columns. 16 partials a lane in LDS means 4 waves a block (`S16 = min(S, 4)`, 16 KB smem, 3 blocks a CU).
`g9-itembench` (x4f16, 10 tokens an expert): window 8 → 16 gives **1595 → 1263 µs** (2.02 → 2.55 TMAC/s) at 64
experts, and **12752 → 9878 µs** (2.02 → 2.61) at 512 experts — the same ratio at the engine's scale. Checked against
the int8 items kernel: 0 bad, max diff 9.4e-4.
In the engine it is a **tie**: three A/B runs each, graphs on, 511 tokens — 8-row 733.0 / 732.2 / 728.9 ms (median
732.2) against 16-row 729.7 / 729.5 / 732.2 (median 729.7), i.e. 2.5 ms inside the ±3 ms run-to-run spread (an earlier
single A/B that read 766 vs 732 was a bad run: `G9_NM_PROF=1` shows the two identical, `pf.up` 157.9 vs 156.9 and
`pf.dn` 104.4 vs 104.5). That the kernel gains 1.26× on its own and reads 20 % fewer expert bytes yet the chunk does
not move is left open (candidates: the 16-row stride over the 21 MB `y16`, the partial items' `v_readlane_b32`
epilogue, the launch's fewer/z-blocks).
Kept at 16 (no cost, fewer items, less weight traffic) with `G9_MX4_IT8=1` to get the 8-row kernel back.
`--check-pf` moves 0.003541 → **0.003913** (max 0.0178, same top 100 %, PASS) because the wave stride over the k
blocks (`SG = S * gridDim.y`) is 4 instead of 8 → a different fp32 accumulation order; KLD unchanged.

### G20. `k_gemm_hg`'s global-load path: measured, the kernel is not load-bound (no change)

G16 left `k_gemm_hg` at 3.9 TMAC/s in the engine (4.5 standalone) on the wide group (N 9216, K 3072, nt 512), and two
ablations said "global loads cost 30–40 %" and "LDS reads cost 24 %". A standalone probe of the kernel (same code, the
real shape, 5 × 10 launches, best) says those two numbers are not reachable by retiling:

| variant | TMAC/s |
|---|---|
| as committed (8 tokens × 8 rows a thread, 128×128 tile, 256 threads, 12 `ds_read_b32` a k) | 4.52–4.70 |
| A fragment read as one `ds_read_b128` (xs index = tid, conflict-free broadcast) | 4.58–4.59 (bit-identical) |
| + W fragment as two `ds_read_b128` (bank-swizzled, 2-way) | 4.62–4.63 (bit-identical) |
| 16 tokens × 8 rows a thread, 128 threads (half the LDS bytes a MAC) | 4.52 (correct; 172 VGPR → 1 block a CU) |
| `#pragma unroll` the 16-k loop (or an explicit double-buffered LDS pipeline) | 0.26 (spills, 20× slower) |
| ablation: LDS read hoisted out of the k loop | 5.60 |
| ablation: global loads removed | 5.82 |

So the 24–28 % those ablations show is the *whole* operand-delivery instruction group (loads + perms + LDS stores +
sync), not something a different read width or micro-tile recovers: cutting the LDS instruction count 4× bought 2 %,
halving the LDS bytes a MAC bought nothing (occupancy fell with it). The kernel sits at ~82 % of the 5.6–5.8 ceiling of
its own loop body, and 14 % of the rest is wave quantisation on this shape (288 blocks over 56 CUs × 2 blocks = 2.57
rounds; 128×64 tiles give 5.14 rounds, the same 86 %). Kept as is; the wide group is 145 of the 224 ms dense time and
the other shapes stay on rocBLAS (4–5 TMAC/s).

### G21. The selected attention (the indexer's) read one key a row, and one launch a group (done)

The indexer's attention over the picked keys (`k_nm_attn_sel`, section 7) was 158 ms of a 4096-context chunk while the
same kernel isolated ran 8.6 ms for the same 512 queries. Two causes, both fixed:

- **One launch a group.** `nm_idx_sel_pf` launched score → picks → attention for each `gq_` (63-query) group, so the
  attention launch had `HQR_`/8 × 63 = 126 blocks on 56 CU (1–2 a CU) and paid the tail plus the host gap nine times a
  chunk. The picks now go to `idxsel_ + q0 * ldsel` (sized `P × (ITK + 1)`), and the attention is one launch for the
  whole selection range (`grid (HQR_/8, nq_all)` = 1024 blocks at 512 tokens).
- **A dependent load chain.** The rows are scattered by pick, and the loop loaded one key body, waited for it, dotted,
  then loaded its V. The keys are now taken 4 at a time: the 4 ids and all 8 rows are issued before any dot, and the
  online softmax takes one `expf` a key (the rescale is skipped while the score does not grow, one branch instead of
  two `expf`). Numerically this is the same softmax, in a different summation order.

| 8K prefill chunk (`--pp 8192 --ctx 65536`, 2 attention layers on the profiled side) | before | after |
|---|---|---|
| `pf.idx` (score + picks + attention) | ~170 ms | 92–95 ms |
| chunk | 940 ms | 856 ms |
| `--pp 8192` total | 14.47 s (566 tok/s) | 13.70 s (598 tok/s) |

Run-to-run on this box is ±20 % on the total (a second run gave 16.58 s); the per-chunk `pf.idx` is the evidence.
Gates: `--check-pf` 2502 positions mean 7.1e-5, max 0.025, top 100 % (PASS), KLD 512 0.098808 unchanged.

What is left in `pf.idx` (not done): the score kernel is a plain 32 × 64 tiled f16 dot at ~275 GMAC/s per card, an order
below what a GEMM-shaped version (4 heads × 128 dims as `k_gemm_hg` tiles) would give — at 64K the score is ~8 s of a
~2 min prefill, so it is worth a pass only if long prompts are a target; the decode side is worse (below).

### G22. The decode selected attention: 2 blocks of 256 threads on 56 CU (done)

Dense decode ran at 68 tok/s at 28 tokens and 31 tok/s at 2773, with the drop landing exactly at `idx_topk`: past it a
token's attention is the indexer's selection, and the only kernel for it was the prefill's (`k_nm_attn_sel`, grid
`(HQR_/8, 1)` = 2 blocks at 16 heads, a warp a head walking the 2048 picks one key at a time). A standalone probe of
the three decode kernels (ms a call, one card):

| n | score1 | topk | attn_sel | dense `k_nm_attn` |
|---|---|---|---|---|
| 2048 | 0.021 | 0.008 | 2.05 | 0.34 |
| 2773 | 0.021 | 0.023 | 2.05 | 0.46 |
| 8192 | 0.022 | 0.038 | 2.04 | 1.33 |
| 16384 | 0.039 | 0.065 | 2.04 | 2.65 |
| 32768 | 0.059 | 0.109 | 2.05 | 5.28 |
| 65536 | 0.161 | 0.110 | 2.05 | — |

The scores and the picks are negligible and grow with n as they should; the selected attention is constant (2048 picks)
and latency-bound. With 8 attention layers a token pays 8 × 2.05 = 16 ms — the whole of the 68 → 31 tok/s.

Fix: `k_nm_attn_sel_ds`, grid `(HQR_, NM_SEL_NS = 4)` = 64 blocks × 8 warps (512 warps): block (head, s) takes slice s
of the picks, warp w every 8th key of its slice, a lane 8 of the 256 dims (as the dense kernel does), the 8 warps'
online softmax states merged in LDS into the block's partial `(m, l, acc)` in the new `NmSlot::idxpart_`; then
`k_nm_attn_sel_dm` merges a head's 4 partials and writes its `q8_1`. The prefill kernel is untouched.

| decode, 60 tokens | before | after |
|---|---|---|
| 2502-token prompt | 30.9 tok/s | 64.4 tok/s |
| 11144-token prompt | — | 62.8 tok/s |
| 30K-token prompt | — | 59.8 tok/s |

Prefill across the same contexts: 597 tok/s at 2502, 571 at 11144, 572 at 29974 (the score kernel's quadratic term is
still small there). Gates: `--check-pf` 2502 positions mean 7.0e-5, max 0.024, top 100 % (PASS); KLD 512 0.098808
unchanged (the dense path is not touched).

Left: the dense decode attention is 0.16 µs a key a layer (5.3 ms at 32K) — harmless below 2048 keys, but it is the
ceiling if a dense long-context mode is ever wanted; the selected attention is now flat in n.

## 5. Order of work (as executed)

Done this round, in this order: **G0** → **G1** (with G7 and the warm-up) → **G9** → **G4+G5** → **G3** → the fp16
pair sums and the fp16 hop (G2's cheap half, G10's cheap half) → **G11** (both gates) → the head instrumentation
(G12's diagnosis) → **G15** (fp16 MXFP4 experts) → **G16** (own fp16 GEMM for the wide groups) → **G17** (the tiled v4
transposed dequant; pair-sum vector width). The list below is the original plan, kept for the reasoning; statuses are in 0.1 and in each gap's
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
  be keeping the logits on the card (or the head on cards 0/1), and the real path does not have the problem (1.5 ms).
- **Partly answered (G16).** The dense GEMM tier is now 224 ms of ~730 (31 %), with the wide groups at 3.9 TMAC/s
  (was 2.5). The rest is rocBLAS at 4–5 TMAC/s, which is 60 % of the packed-fp16 VALU rate (8.3 TMAC/s). Pushing
  our kernel past 5 needs the global-load path fixed (see G16: 5.17 without loads, 3.9 with) — a deeper L2 tile
  order (super-tiles / persistent blocks) and split-K for the small-N shapes; the shapes are listed in G16, and the
  head (131072 × 3072) stays with rocBLAS at 5.9.
- **Open.** `pf.xsum` 117 ms = 15 % of the real prefill, bound by the pair link (4.3 GB/s measured with `hipMemcpy`
  between pair mates; the sum path writes into the peer's VRAM with kernels and gets ~4.9 GB/s aggregate). Options:
  measure whether a kernel-driven P2P write can beat 4.3 GB/s (the P2P path uses uncached writes), or hop the pair
  sums as q8_1 (half the bytes again, ~58 ms, at the cost of quantizing the residuals each layer).

## 7. Context past 2048: the lightning indexer, checkpoints, the server

### 7.1 What the model asks for

Eight attention layers (3, 7, 12, 17, 22, 27, 32, 36), 16 query heads × 256 dims, 1 KV head, each with a *lightning
indexer*: `blk.N.indexer.{attn_k.weight (3072,128) q8_0, attn_q_b.weight (3072,512) q8_0, proj.weight (3072,4) f32,
k_norm.{weight,bias}, q_norm.{weight,bias}}`. llama.cpp's `build_indexer_mask`/`ggml_lightning_indexer` runs dense
attention while a query sees at most `indexer_top_k` = 2048 keys; past that only the 2048 best keys a query (by the
indexer's score) attend. The dense path is therefore exact up to a 2048-token context and wrong (unrestricted) past it.

### 7.2 The indexer as implemented

- `k = LayerNorm(W_k x)` (f32 → f16, 128 a token) stored per token per attention layer, per slot (`NmSlot::idxk`,
  256 B/token); `q = W_q_b · LayerNorm(x)` (512 = 4 × 128); `w = W_proj x` (4).
- `score(q, i) = Σ_h w_h · relu(q_h · k_i)`, `-inf` past the causal position. The `1/sqrt(512)` of the reference is
  dropped: it is a positive constant, the ranking is what matters.
- Picks: 3-pass radix select on an order-preserving key (`nm_idx_key`, float bits flipped), 1024 threads a query,
  `ITK_` = 2048 picks written ascending with the highest id on ties (so `idxsel_[ITK]` is the count actually found).
- Attention over the picks: `k_nm_attn_sel`, 8 heads to a block in 8 × 32-lane groups, f16 KV, online softmax, the
  head's `q8_1` written in the same launch.
- Kernels: `k_nm_idx_kln`/`_kln1` (LayerNorm + f16 store), `k_nm_idx_qln`, `k_nm_idx_score1<STEP>` (decode),
  `k_nm_idx_score` (prefill, 32 q × 64 keys, BK = 32 LDS), `k_nm_idx_topk<STEP>`, `k_nm_attn_sel`, `k_nm_kv_store1`.
- A chunk that straddles 2048 splits at `nd = ITK_ - pf_pos0_`: rows before it dense, the rest selected (one score
  group at a time, `gq_ = clamp(4 M / (n_ctx + P), 1, 64)` queries × the keys they see, `idxs_` = `gq_ × n_ctx`).
- `idx_on_` is on only when `n_ctx > 2048` and the tensors are present; below that the path is not taken at all, so a
  short-context run is bit-identical to before. `G9_NM_IDX=0`/`G9_NM_NOIDX` force dense, `G9_NM_PF_DENSE=1` forces a
  dense prefill past 2048 for A/B, `G9_NM_IDX_PART=1|2` splits score/picks/attention for timing, `G9_NM_IDX_DBG` dumps
  the intermediates for the numpy oracle (`nm_idx_check.py`).

### 7.3 Evidence

- Oracle from the GGUF in numpy: `kraw`/`q`/`w` rel err 1.8e-2 / 1.4e-2 / 2.3e-6 (the first two are the f16 store),
  scores 5.9e-7, **0 of 64 picks differ**, `attn_sel` max diff 3.7e-5.
- `--check-pf` 2502 positions, `--ctx 4096` (so the chunk straddles 2048): mean 7.1e-5, max 0.025, top 100 % (PASS).
  Bug it caught: the selection used the indexer queries of chunk rows `0..` instead of `r0..`.
- KLD 512 (context below the threshold): 0.098808 both before and after — the indexer is inert there, and that gap is
  the base's own older-vs-current-llama delta (`llama-perplexity -fa 1` vs `-fa 0` on the same text: 0.0029, so the
  engine matches the current base as closely as llama.cpp's own two attention paths do).
- VRAM: KV a card a token = attention layers on the side × (kvk 512 + kvv 512 + idxk 256) B = up to 2560 B/token →
  64K = 168 MB, 256K = 671 MB a card. The construction checks it and names the context that fits if it does not.
- Prefill: 8K 598 tok/s (G21); 2773 tokens 5.05 s (549 tok/s) through the server. Decode: 64 tok/s at 2502 tokens and
  60 at 30K once the selected attention is split (G22); it was 31 at 2773 before.
- The tick's remaining indexer cost at 8K is `pf.idx` 95 ms of 856 (G21); at 64K the score is quadratic (~8 s for a
  full 64K prefill), the picks ~linear, the attention constant.

### 7.4 Decode with the indexer on: 68 → 31 tok/s (closed by G22)

`k_nm_attn_sel` for one query was `HQR_`/8 = 2 blocks of 256 threads, i.e. 2 of 56 CU busy, each walking 2048
scattered rows (2 MB a layer): latency, not bandwidth. **G22** splits the picks over 4 blocks a head and 8 warps a
block (64 blocks) and merges them: 64 tok/s at 2502 tokens, 60 at 30K.

### 7.5 Checkpoints and prefix reuse

Only the recurrent state is *not* positional: per GDP layer `ssm` (`HR_ 64 × DL_ × 4` = 393 KB a card) and `convs`
(`conv_dim_r() × 3 × 4` = 101 KB a card). `Nemochonk::state_regions()` exposes them as `StateRegion`s on the slot's
stream, `set_n_past(n)` moves the position back, and the KV + `idxk` rows of the prefix are simply left in place (a
restored prompt re-reads them, nothing is copied). `g9-server` keeps a `CheckpointStore` of these regions (host RAM,
`~32 MB` a checkpoint because the regions have a stream), picks the longest stored prefix on a new request, restores
it, prefills the suffix and saves the new state: `timings.cache_n` is the reused token count.

Also fixed there: `Nemochonk::stream()` (it returned the thread-local device's stream, which is null on an HTTP thread
— the second request crashed). The last prompt token is always fed (it makes the logits), so a full match against the
state or a checkpoint restores at most `N - 1` tokens: without that a repeated prompt sampled stale logits (a token
stream continued from wherever the previous reply left the buffer, or an immediate EOG).

Checkpoints on a grid, as for Qwen (`G9_CKPT_EVERY`, default 4096): `NmEngine` saves one every 4096 tokens along a long
read (57 MB a checkpoint here: a full 256K context is 64 of them, 3.6 GB, inside the 4 GiB host budget) plus `--sys-checkpoint`
at the end of the system prompt and tools. Without them a prompt that diverged mid-history restored nothing: the only
checkpoints were the prompt ends, all deeper than the divergence, so the slot read from 0.

The grid is no longer cut into the read (29 Dec: a cut is a prefill boundary, and a fresh 5-side pipeline takes ~1 s
before its first chunk, so a 4096 grid cost 1.1 s of every 4096 tokens - a 52.8K cold read 1062 tok/s against 1285
with none of the cuts). `G9_CKPT_EVERY` is now the spacing of the states a read's own boundaries keep, see `docs/env.md`.

### 7.6 The server (`NmEngine` in `g9-server`)

One sequence, requests queued; Mistral v15 prompt template (reasoning in `reasoning_content`, answer in `content`),
streaming, stop strings, the sampler and grammar of the other engines, `warmup()`, the diagnostics arch name, and a
warning for the options it does not honour (`--slots`, `--mtp`, `--kv q8_0`, `--cards`, `--mmproj`). Started with
`--ctx 65536`: 5.6 of 8.6 GB a card, load 15.7 s, warm-up 0.67 s.

Sampling defaults for this model are the unsloth recommendation: **temperature 1.0, top_p 1.0, min_p 0.005** (top_k
off — `--temp` / `--top-p` / `--min-p` / `--top-k` on the command line still win), and **no reply cap**: a request
without `max_tokens` is bounded only by the context (`n_ctx - prompt - 8`; `max_tokens: null` is treated as absent).
With top_k off the sampler needs the whole row, 1 MB a token: ~57 tok/s. Since `min_p` keeps a token only when its
logit is at most `log(0.005) = -5.30` under the largest, the request reads the 64 largest logits from the card instead
and takes the whole row only when all 64 sit inside that window (`G9_NO_TOPK=1` forces the row): **66 tok/s**, and
three seeded replies came out byte-identical with the row path.

## 8. Handoff: NemoChonk MTP, state and how to pick it up (2026-12-24, updated after N4)

Where: rig `bogdanadnan@192.168.1.247`, repo `~/ruby-gfx900`, branch `feat/layersplit-nway`; the tree carried 2b
(N1) until it was committed (`nemochonk/mtp: nt columns inside the decode kernels`).
Model: `~/llm_models/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf` (53.38 GB, 40 layers: 8
attention, 32 GDP, 28 MoE, 512 experts top-10, embd 3072, vocab 262144) + MTP head
`~/llm_models/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (blk.40, 3.53 GB).

**Use the 5-board split**: `G9_SPLIT='0,1;2,3;4,5;6,7;8,9:8,16,24,32'` (layers 8 a board, a pair a board, the head and
the draft layer on 8+9). 10 dies carry ~5.4 GB of weights each; cards 2,3 and 8,9 keep 0.4-0.5 GB free at ctx 64K
(`--mtp 3 --draft-vocab 32768`), so ~200K ctx is this cut's ceiling. Boards 10,11 are the slow dual-die board (see
4.2 in `nemochonk-mtp-qwen4.md`): they are parked, and the 5-board split measured 44.0 tok/s against 42.8 on 6
boards. The 6-board split still loads (`:8,14,20,26,32`); a *rebalanced* one dies with
`HSA_STATUS_ERROR_MEMORY_FAULT` (its first side had no attention layer — 4.3 #10, lower priority by decision).

### What is done (all verified on the rig)

| commit | what |
|---|---|
| `0fddee9` | G20: the verify chunk defers the recurrent state, `commit(a)` replays its prefix (now dead code) |
| `57e063c` | the verify chunk's side bodies graphed (G21), the pair sums measured (68 ms of the chunk's 105) |
| `b0390f7` | **2a = N2**: the verify is the decode pass (`forward_n`), the state snapshot in VRAM, `ksav` rows written by the mixer (column off the step), `commit(a)` = restore + re-run its prefix, `logits_rows`, `h_n`/`logits_n`/`mtp_h_from_xf`, `nm_no_head_`, the server cycle |
| `0946e0d` | **4.3 #8**: `logits_rows_topk` (device top-K a row), the server takes it for a top-K sampler |
| `9ab8158` | docs only |
| — | `G9_NM_PROF`'s event pool made per card (it could not run on a multi-card split before) |
| `e9544a7`, `879f324` | **2b = N1**: `pass_n(toks, nt)` / `nm_nt_`, the column counts inside `k_nm_gdp_mix<NT>`, `k_nm_ffn<NT>`, the attention / indexer / head kernels, `mv` / `mv_q8_pair` / `mv_q8_quad`, `sum_nt` / `sum_hc_nt`, the `[nt][capacity]` buffers, graphs keyed on nt; `G9_NM_NT=0` = the per-column pass; `mv()` keeps decode's split-K a column (the indexer's small-N key projection); `g9-mtptest` gains `G9_FWDN_FLAKY`, `G9_FWDN_STRESS`, `G9_FWDN_CHAIN`, `G9_FWDN_WARM` |
| (this commit) | **N4**: `Nemochonk::mtp(hsrc, hrow, toks, n, pos0, want_logits, embd)` (the draft layer at nt = n, the fused MoE with `nohc` and a `thread_local` residual), `mtp_prime` a chunk of pairs, the server's consumed pairs (`pt[]`/`np`, `G9_MTP_PAIRS=0` back to the chained steps), the trace's `pairs n ms / steps ms` |

Tests that pass, and how: `G9_FWDN_TEST=1 g9-mtptest ...` — `forward_n`'s rows and the state after `commit(a)` are
**byte-identical to decode** for a = 1..4 (0 of 1,048,576 floats, 0 of 31.6 M state bytes) with `nt` = 4 columns
*inside* the decode kernels (2b); `G9_FWDN_FLAKY=3000` (the same verify 3000 times against itself) is
**deterministic** (0 of 3000), `G9_FWDN_CHAIN=1` (verify + `commit(1)` chained 4 times) matches decode's rows and
state; **past the selection threshold** (`G9_FWDN_WARM=2100` / `3000`, i.e. base 2103 / 3003) the rows and the state
are decode's too (the indexer's split-K key projection rounds one way, see N1 "as built" item 3); a 150-token greedy
reply (3 prompts) with `--mtp 3` is **byte-identical** to `--mtp 0`'s.

### The numbers to beat (5-board split, ctx 65536, `--mtp 3 --draft-vocab 32768`)

| | ms | tok/s |
|---|---|---|
| plain decode (`--mtp 0`) | 14.2 a token | **67.3 - 70.4** |
| MTP cycle before 2b (K = 3, 1.65 accepted → 2.65 tokens) | 52.8: draft 6.8, verify+rows 45.4 (4 columns = 4 decodes), accept 0.0, commit 0.4 | 50.1 |
| **MTP cycle now** (K = 3, 1.74 - 1.84 accepted → 2.74 - 2.84 tokens) | **35.7: draft 6.9, verify+rows 28.5 (the 4 columns 27.6, rows 5.3), accept 0.0, commit 0.3** | **76.4 - 78.2** |
| N4 in the tree: the same cycle with the pairs | the draft **6.6 - 7.4** = `pairs(n)` 2.5 for n = 1..4 + 2 chained steps 4.2; verify+rows 29.2 | 76.5 / 73.5 / 63.9 (unchanged) |
| + N4b/N4c (kv-only priming, 2 columns a block in the attention) | draft 7.0 - 7.5, verify+rows **30.6 at 5901 keys** (29.2 at 28 keys), commit 0.3 - 0.5; prompt 1705 tokens **3.08 s = 554 tok/s** (was 4.15), 5901 tokens **572 tok/s** | 75.7 / 73.1 / 63.2 short; **64.8** at 5900 keys |
| + N5: **the depth** (`--mtp 1`): draft 2.6, verify+rows 18.9 (enq 13.8), commit 0.3 = 21.8 ms for 1.8 tokens | K = 1 **79.4 / 82.0 / 79.8** short, **62.9** at 1705 tokens (K = 3: 75.7 / 73.1 / 63.2 and 54 - 57) | **82.0** short, **62.9** long |
| + N6b (the verify leaves the state alone, commit writes the accepted prefix) | commit **0.1** ms (was 0.3 - 0.4), verify+rows 18.5 (enq 13.5); the snapshot buffers gone | **82.3 / 84.8 / 82.5** short |

The MTP now **beats plain decode** by ~10 %. What is left of the cycle is the draft (6.6 - 7.4 ms: the pairs are
0.6 ms a column but the 2 extra drafts are still 2.1 ms `mtp_step`s, so **N4's pairs bought the prompt priming, not
the draft phase**) and the verify's rows (5.3 ms, 4.3 #8): both together ~29 ms -> ~95 tok/s. The 4 verify columns
cost 6.9 ms a column (against 11.1 for a decode): the weight traffic is shared, the grid barriers (6 a layer in the
MoE, 3 in the mixer) and the exchanges are not.

Prompt prefill with MTP on: **554 - 572 tok/s** with kv-only priming (N4b/N4c), against 566 - 580 for the trunk
alone — priming is 0.05 ms a prompt token (was 0.6: `mtp` with kv_only skips the attention and the MoE, the chunk's
embeddings are copied once, and the two ranks run on one host thread).

### What is left, in order (details in `docs/nemochonk-mtp-qwen4.md` §4-§5)

1. **2b = N1: `nt` columns inside the decode kernels — DONE** (27.6 ms for the 4 columns; see
   `docs/nemochonk-mtp-qwen4.md` §4 N1 "As built" for the kernel list and the two bugs it hit). The plan of it,
   kept for the record: two kernels carry almost all of it:
   - `k_nm_gdp_mix` (32 layers; 7.05 ms): every phase loops over the columns inside the same grid-barrier skeleton;
     the recurrence keeps `m[NC]` in registers across the columns (the `k_nm_gdp_p2` shape, but with the *mixer's*
     lane order so a column stays bit-identical); `ksav` rows per column; the commit's re-run becomes the same kernel
     with `nt = a` reading from `ksav`.
   - `k_nm_ffn` (28 layers; 6.14 ms): 8 phases, 6 grid barriers, per-block exchanges (`nm_xchg`, slots
     `NMX_NB x NMX_CAP` x kind x seq&1). At nt the router, the latent and the expert item lists are per column and
     the exchange needs a per-unit slot (sequence numbers reserved per unit, not 5 a layer).
   - plumbing: buffers to `NM_MTP_K` rows (`sz[]` in the constructor + `nm_live_regs`), `mv`/`mv_wo_hc`/`mv_q8_pair`
     at nt, `k_nm_read`/`k_nm_write`/`mv_q8`/`mv_q8_quad` already take nt, the attention (`k_nm_attn` grid
     `(HQR_, nt)` + a separate KV-store launch so column c+1 sees column c's row), the indexer, and the pair sums:
     `sum(r, x, N*nt)`: the fp16 crossing decision must stay per row (N), not per launch, or a column stops matching
     decode (that is exactly what broke `G9_MTP_DEFER_TEST` for a = 1, 2 — 4.3 #9).
   - graphs: `nm_graph_key` mixes nt, and `NmGraphs`' `bar_d`/`seq_d` must be per key (a pass alternates the head and
     no-head graphs).
2. **N4: the draft head over n pairs — DONE** (the pairs 2.5 ms for 1-4 columns; the consumed pairs keep the
   draft's KV rows on the trunk's h). **N4b/N4c** then made priming cost 0.05 ms a prompt token (kv-only priming:
   no attention, no MoE; the chunk's embeddings copied once; one host thread for both ranks) and cut the verify's
   attention traffic in half (two columns a block share the key / value rows: 30.6 ms at 5901 keys against 29.2 at
   28). What stayed: the draft phase 6.6 - 7.5 ms, because 2 of the 3 drafts are still chained `mtp_step`s of 2.1 ms
   for ~0.6 ms of work (4.3 #2) — see `docs/nemochonk-mtp-qwen4.md` N4 "as built".
3. **N5: the depth (K) is the lever — DONE.** A verify column costs ~6 ms and the marginal draft is accepted ~0.6
   times, so **`--mtp 1`** is the best depth: 79 - 82 tok/s on the short prompts (67 - 70 plain decode) and 62.9 at a
   1705-token prompt (K = 3: 73 / 64 and 54 - 57). The gap rule is in (`G9_MTP_GAP=<logit lead>`). The `mtp_ranks`
   spawns (4.3 #2) were measured and are *not* the cost: one host thread left the chained steps at 4.3 - 5.4 ms for
   2 — a step is its head (1.1 ms) + the layer.
4. **N6 removals — DONE**: the chunk-defer path (G20's `prefill(..., defer_state)`, `NmSlot::gsv`,
   `k_nm_gdp_p2<..., WST=false>`, `commit`'s chunk branch, the G21 prefill graphs `pf_step_`/`nm_pf_graph_key`/
   `pf_graph_side`, `G9_MTP_DEFER_TEST`), `mtp_rows`, `mtp_chunk_h`, `mtp_h_row`, `pf_head_` and prefill's `head`
   argument: 303 lines out, `G9_FWDN_TEST=1` PASS, the replies unchanged. `mtp_read_h` and `logits_rows`/`lrows_`
   stay (priming reads the chunk's h rows; a grammar / logprobs sampler takes the whole rows).
5. **4.3 #10**: a rebalanced split, after the MTP pays off.

### Running it

Model load is ~4.5-5.5 min (two GGUF files, 53 GB), so batch a change and its check; every `g9-mtptest` run pays it
too. `g9-mtptest` always ends with `free(): invalid size` (pre-existing, after its work).

```
# the server (5 boards, MTP)
cd ~/ruby-gfx900 && (G9_SPLIT='0,1;2,3;4,5;6,7;8,9:8,16,24,32' G9_MTP_TRACE=1 ./build/bin/g9-server \
  ~/llm_models/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --host 0.0.0.0 --port 8888 --ctx 65536 --mtp 3 --draft-vocab 32768 > /tmp/nm.log 2>&1 &)
# a reply with timings (temperature 0 = greedy = the text that must equal --mtp 0's)
curl -s localhost:8888/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"..."}],"temperature":0,"max_tokens":200}'   # timings.predicted_per_second
# bash /tmp/mtp_cmp.sh NAME: three greedy replies into $PWD/NAME.jsonl
# stop: pgrep -x g9-server | head -1 | xargs -r kill

# the bit-identity check (4.5 min); add G9_FWDN_FLAKY=3000 for the determinism sweep (the same verify 3k times),
# G9_FWDN_CHAIN=1 for verify + commit(1) chained 4 times, G9_NM_NT=0 for the per-column A/B
G9_SPLIT='0,1;2,3;4,5;6,7;8,9:8,16,24,32' G9_FWDN_TEST=1 ./build/bin/g9-mtptest \
  ~/llm_models/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  ~/llm_models/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf 1000,1001,1002,1003,1004,1005,1006,1007 --ctx 4096
# the decode phase split
G9_SPLIT=... G9_NM_PROF=1 ./build/bin/g9-server MODEL --ctx 4096 --mtp 0   # "nmprof after N tokens: ..." on stdout
```

Gotchas that cost time in this round (2b added two more): **(e)** a column loop inside a block must stay inside the
*exchange's* block partition: `k_nm_ts_sum`'s folded hc write looped the columns inside `e4 = E/4` a block while the
exchange wrote `mine` flat over `nt * E/4`, so a block read peer data whose flag it had not waited for — a ~1 %
flake in `G9_FWDN_FLAKY` (4 of 400 passes, corrupting a layer and everything after it) with no error and no barrier
timeout; **(g)** a column must be the decode's *kernels and split*, not just the same math: `mv()`'s `ks = 1` at nt > 1 made
`indexer.attn_k` (N = 128, split 12 ways by a decode) round differently, which swapped one near-tied key in the
top-k past 2048 (only the last column's row differed — 262 143 of 262 144 logits, max |d| 0.211, deterministic);
**(f)** a shared-memory staging size must be derived from the kernel's own loops — the fused kernel's
`yints` had dropped the original `yneed`'s `E/NG` term, so the `nt = 1` router staged 1536 floats into 864, writing
past the block's dynamic shared memory (deterministic, and invisible to any timing test), which made the *decode's*
router logits differ from the verify's. Also **(a)** a recorded graph freezes every host-side value its kernel arguments
and nodes carry — the verify's per-column rows must be written by a kernel that reads the column off `g_nm_step`,
not by a `hipMemcpyAsync` in the recorded body (that was the N1 bug: `commit(1)` matched, `commit(4)` was 29 M bytes
off); **(b)** the state must be advanced by the same *kernels* as decode — `k_nm_gdp_p2`'s DPP sums are not
`k_nm_gdp_mix`'s lane order, so the decode-path commit must not reuse it; **(c)** the fp16 pair-sum crossing is
decided per `N * P`: at nt columns decide it per row `N`; **(d)** `pass`/`mtp_ranks` run rank 1 on a worker
thread with its own thread-local live state, and `nm_live(si)` must be called in it before any slot buffer is
touched; **(h)** the same goes for anything a `pass`/`mtp_ranks` callback sets and reads across its own calls: the
draft layer's MoE residual `nm_ffn_res` was a member and rank 1 read it after rank 0 had cleared it (a throw, not a
bad number) -> `thread_local`.

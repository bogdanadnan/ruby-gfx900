# Qwen3.8-Flash-Next in Ruby: design

Status: design only. Nothing for this model is built yet. Branch `flash-next`, from rel 19026fd.

Labels used here:
- **measured**: a run on this server, with the source named.
- **estimate**: arithmetic or reasoning, not run.

Target: one complete model (decode, prefill, server slots) on 2x MI50 32 GB, scaling down to 2x16 GB and 1x16 GB.

## 1. The model (from the GGUF header)

**Architecture**
- Arch `qwen4exp`, the same as Ruby's Qwen4-35B-A3B.
- 176.9 B parameters in all:
  - 125.7 B in the trunk.
  - 51.2 B in a hashed n-gram PLE table (`per_layer_token_embd`, 320,001,536 x 160, IQ4_NL, 28.8 GB).
- Active parameters: ~6.0 B a token, 6.7 B with the LM head.
- 48 layers: 36 GDN and 12 full attention (every 4th layer).
- n_embd 2560.
- Attention: 24 q / 2 kv heads x 256, so GQA is 12.
- QSA indexer: 4 x 128, top 2048, pool 4.
- GDN: 48 v / 16 k heads, state 128, inner 6144.
- Hyper-connections: 4 streams, rank 320.
- PLE at blk.1: 16 heads x 160, 3-gram.
- MoE: 512 experts x 640 ff, top 10 plus 1 shared expert (640).

**MTP head:** none in the trunk file. Use the HF head `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` (2.60 GB). It borrows the embedding and the output head from the trunk.

**Layout differences from the 35B file.** The current HF files have them too:
- `hc_*_down` + F32 `hc_*_inject`, instead of `hc_*_down_inject`.
- `attn_qkv` + `attn_gate`, instead of `attn_qkv_gate`.
- F32 `ssm_alpha` / `ssm_beta`, instead of `ssm_beta_alpha`.
- No `recurrent_layers` key.

**Files**

| file | experts | dense | GPU part (PLE + token_embd on host) |
|---|---|---|--:|
| UD-IQ4_XS (have: NAS, 93.7 GB) | 59.5 GB, 2.42 MB an expert. Gate/up IQ3_S, down IQ4_NL (5 layers Q8_0). | Q8_0 4.68 GB | 64.2 GB |
| UD-IQ3_XXS (HF, 83.6 GB) | 50.4 GB, 2.05 MB an expert. Gate/up IQ2_S / IQ3_XXS, down IQ4_NL / Q2_0. | Q6_K 4.00 GB | 54.3 GB |

**Hardware**
- MI50: 34.34 GB a card, ~68.2 GB free across both.
- Host RAM 123 GB.
- Threadripper 2950X (AVX2).
- PCIe link: 14.2 GB/s a card (Strata's probe on this box).
- NAS reads: 43 MB/s. Loading the model from the NAS is unusable, so it needs a local copy (94.7 GB, not approved yet).

## 2. Code gap against `src/models/qwen4-35b-a3b/` + `G9_SPLIT`

**Reused as is:**
- qwen4exp config.
- hc mixers.
- PLE (host mmap).
- QSA structure.
- GDN.
- MoE prefill MMQ for IQ3_S / IQ3_XXS / IQ4_XS / K-quants / Q8_0.
- The layer split.
- `fit_qwen_ctx` (the PLE is already on the host).
- Multi-file GGUF.

**New:**
1. **Loader for the unfused layout.** Two matvecs (hc down, then inject) into one buffer; attn_qkv + attn_gate; F32 alpha/beta. Today config.cpp:140 demands the merged tensors.
2. **Router for 512 experts / top 10.** config.cpp:68 caps it at 256, and `k_moe_route2` runs 256 threads.
3. **QSA kernels for GQA 12.** qwen4_qsa.inc:417 hard-codes 8.
4. **Fused MoE decode (qwen4_dec.inc) for more types:** IQ3_S / IQ4_NL / Q8_0 for the IQ4_XS file; IQ2_S / IQ3_XXS / Q2_0 for the IQ3_XXS file.
5. **MMQ for IQ4_NL, IQ2_S and Q2_0** (`mv_mmq_cols` in `src/kernels/mv_mmq.inc` / `src/kernels/mv/mv_mmq_*.hip`). Without it they fall back to the items matvec.
6. **Dense Q6_K** (IQ3_XXS file only) runs on generic kernels.
7. **External shared MTP head.**
8. **Expert tiers** (section 4) and the **planner** (section 5): a new subsystem.

## 3. Numbers to beat

| system | setup | decode | prefill | source |
|---|---|--:|--:|---|
| Strata | 2x16 GB, IQ3_XXS, MTP | 66.9 | 352 | given, not re-measured |
| Strata on this box (when it had 2x16 GB) | Swift IQ3_XXS, MTP, pipeline-windows 2 | 45-59 | ~350-390 (agent prompts) | measured, Strata logs |
| Strata on this box | IQ4_XS, cold cache | 4.5-4.9 | | measured, Strata logs |
| expert-pool llama.cpp fork | 16 GB | 17-20 | | given; fork not found on the server or GitHub |
| llama.cpp upstream (15dd330) | supports qwen4exp | | | not measured: no local copy |

## 4. Architecture: expert tiers

Studied, read-only:
- **Strata** (969aab48).
- **llama.cpp `--moe-cache-mib`** (`src/llama-moe-cache.cpp`): a ClassLRU cache, with `--moe-cache-cpu-share`.

Ruby keeps the useful parts and fixes what those don't do.

**VRAM tier (hot).**
- Each card holds the dense weights of its own layers. `G9_SPLIT` already does this.
- Each card also holds an expert slot pool:
  - Slots are grouped by byte layout, because the expert types differ by layer.
  - A device slot map `[layer][expert] -> slot | -1` tells kernels where each expert lives.
  - The fused MoE decode kernel and the prefill MMQ read experts through the slot map.

**RAM tier (cold).**
- A pinned copy of every expert not held in VRAM, or of all experts when RAM allows, so swaps are DMA only.
- **Decode misses are computed by a CPU pool** (16 threads) into pinned memory, and the GPU adds them before the residual.
- The CPU kernel uses the same q8_1 activations, integer dots and summation order as the GPU kernel. So **output is bit-identical whatever the tier layout**. Strata does not do this: its text changes with cache contents. This keeps Ruby's "bit-exact vs one card" gate.

**SSD tier (optional).**
- Experts are mmapped from the GGUF when RAM is short (1x16 GB / low-RAM hosts only).
- The PLE table is read by pread workers: 16 rows of 90 B a token. With enough RAM it stays in RAM instead.

**No sync on all-hit layers.**
- The router runs on the GPU. A layer whose top-10 are all resident never waits on the host.
- A layer with a miss posts (x, ids) to pinned memory and spin-waits in a tiny kernel on a host flag.
- At 2x32 GB this is ~0 layers a token (estimate).

**Choosing the hot set.**
1. A routing trace with **per-pair counts**, saved as the profile. Strata stores only a ranking, and its own code comments that its planner predicted 94.9 % coverage where 69.2 % was measured.
2. Online decayed counters, ClassLRU-like (as in llama.cpp), updated from the device's routing ids.
3. Swaps between tokens on a copy stream, never during a layer.
4. The profile is saved on exit.

Coverage reference: Strata's fitted static curve is H(f) = 1 - (1 - f)^3. Ruby will measure its own curve from the counts.

**MTP head:** on the home card. A verify window's misses are a union, so the CPU computes each missed expert once for all the window's rows.

## 5. Planner (extends `fit_qwen_ctx`)

**Inputs:**
- Free VRAM per card.
- Per-layer dense and expert bytes.
- RAM.
- Context length and slots.
- MTP on/off.
- Profile counts.

**Outputs:**
- Split point K.
- Per-card slot counts, and which (layer, expert) pairs fill them.
- RAM-tier contents.
- PLE location.
- Chunk size.

K is chosen to maximise predicted routed mass held, minus card imbalance (Strata's `auto` does the same on a ranking).

At 2x32 GB with UD-IQ4_XS, about 93-96 % of experts fit (estimate):
- Today's ~2.3 GB of per-card buffers must shrink.
- The 2.6 GB MTP head costs ~1 point of coverage.

## 6. Prefill

**Measured this session** (rel 19026fd, one MI50, Qwen4-35B-A3B UD-IQ4_XS, `G9_PCHUNK` sweep, 2 interleaved rounds; files in `scratch/flash-next/pchunk/`):

| prompt | chunk 512 | 1024 | 2048 | 4096 |
|---|--:|--:|--:|--:|
| pp4096 | 1368-1369 | **1435-1472** | 1404-1430 | 1253-1278 |
| pp8192 | | **1303-1399** | 1291-1370 | |
| pp16384 | | **1217-1328** | 1194-1269 | |

Chunk 1024 is fastest at every prompt length measured. Throughput falls with prompt length (~1450 -> ~1350 -> ~1280 at 4K / 8K / 16K), which fits attention growing with context (P7). Round 2 ran ~5 % lower than round 1 across the board (the card was warmer); the ordering held in each round.

**rocprofv3, pp4096 x 3, chunk 1024 vs 4096** (GPU ms; total 8975 -> 10061):

| kernel | 1024 | 4096 |
|---|--:|--:|
| dense int8 GEMMs (`k_mmq<1,..>` x2) | 2271 (25 %) | 2310 |
| experts gate/up (`k_mmqk_items<IQ4_XS,16>`) | 1425 (16 %) | 1271 (-11 %) |
| experts down (`k_mmqk_items<Q4_K,16>`) | 643 | 597 (-7 %) |
| QSA attention (`k_attn_sel<8>` + `k_attn_combine`) | 1167 (13 %) | 2108 (+80 %) |
| `k_mmq3` | 404 | 1040 (+157 %) |
| `k_q8w<Q5_K>` | 561 | 605 |
| GDN (`k_gdn_pf_scan_c` + `pre2`) | 858 | 831 |

Conclusions (measured):
- **Expert MMQ is compute-bound.** Four times the rows an expert gains only ~10 %, so "bigger MoE row groups" is worth ~1.1x, not the 1.2-1.5x estimated before.
- **Bigger chunks lose** because QSA attention and `k_mmq3` grow with chunk size. Keep chunk 1024.
- Shares at chunk 1024:
  - Dense GEMMs: 25 %.
  - Experts: 23 %.
  - QSA attention: 13 %.
  - GDN: 10 %.
  - `k_q8w`: 6 %.

**Prefill levers for Flash-Next** (gains are estimates):

| # | lever | est. gain |
|---|---|--:|
| P1 | **Pipeline the layer split across chunks.** Card B runs chunk c while card A runs c+1. Needs P5. Tensor split is the wrong tool for MoE prefill: it measured -5 % on the 35B (`scratch/rel/ts1b.out`). | ~1.6-1.9x on prompts of 2+ chunks |
| P3 | **MMQ for IQ4_NL / IQ2_S / Q2_0 experts.** The IQ4_XS file's down experts are IQ4_NL. | MoE part ~1.3x |
| P4 | **Layer-major prefill for the 16 GB tiers.** Each cold expert is uploaded once a prompt, not once a chunk. Sub-chunks stay at 1024 for attention; the residual stays on the device. | removes per-chunk streaming (why Strata is ~370) |
| P5 | **Device-side MoE grouping.** Today the MoE prefill copies ids to the host and calls `hipStreamSynchronize` every layer. This is split-pipe's step 1 (section 8). | enables P1 |
| P6 | **DMA cold experts for layer l+1 during layer l** (16 GB tiers; both links in parallel). | hides most uploads |
| P7 | **QSA attention and `k_mmq3` at long context.** Both scale with chunk x context. Next profile target for 16K+ prompts. | to measure |
| P8 | **Dense GEMM share (25 %).** Its MMQ is shared with every model, so a gain here lifts every model. | to measure |

Prefill estimates (Flash-Next ~5.7 G MAC a token vs ~2.8 G for the 35B):
- 1 card, all resident: 1470 x 2.8 / 5.7 = **~720 tok/s**.
- 2x32 GB with P1 + P5: **~1100-1400**.
- 2x16 GB with P4 + P6: **~800-1200** on 8K+ prompts.
- 1x16 GB: **~450-650**.

## 7. Decode

Bytes a token:
- UD-IQ4_XS: ~5.84 GB, of which dense Q8_0 is 4.68 GB (80 %).
- UD-IQ3_XXS: ~5.0 GB.
- Qwen4-35B, for scale: ~2.6 GB, at 127 tok/s (measured).

Decode is bandwidth-bound, so the gains are ~1.5-2x in total, not prefill-sized.

| # | lever | est. gain |
|---|---|--:|
| D1 | **MTP**, shared Q8_0 head, depth 2-3. The 35B measured 1.27-1.30x at depth 1. | 1.3-1.5x |
| D2 | **Router at bandwidth.** It is F32 2560 x 512 = 5.2 MB a layer. On the 35B the router runs at ~120 GB/s (measured: 0.72 of 9.6 ms a token). | ~10 % |
| D3 | **Fused hc kernels.** Norm + down + silu + up per layer; 0.67 GB a token. The 35B's hc runs at ~210 GB/s (measured: 1.57 ms a token). | ~10-12 % |
| D4 | **Use both cards.** Pipelined decode groups (split-pipe step 2), or expert-parallel MoE plus tensor-split dense. | +10-25 % |
| D5 | **Fewer launches** (48 layers). | 5-10 % |
| D6 | (16 GB tiers) **Routing lookahead.** Apply layer l+1's router to layer l's output and prefetch the predicted cold experts. | turns misses into hits |
| D8 | (16 GB tiers) **MTP-window union of misses.** | CPU cost / window |

D2, D3 and D5 also apply to the 35B: router + hc are ~24 % of its decode time (measured profile).

## 8. Pipelining with split-pipe (`wt-split-pipe`, branch `split-pipe`)

The split-pipe session is making both cards work at once on `G9_SPLIT`, in two steps:
1. **MoE prefill rows and items on the device** (`k_moe_group`; `G9_MOE_DEV=0` keeps the old path). This removes the per-layer host sync. It is P5 above, and the prerequisite for P1.
2. **Pipelined decode:** `decode_batch_begin` / `_end` with two groups in flight, plus `pipe_step` in g9-server (`G9_SPLIT_PIPE=0` turns it off). This is D4 for the server's multi-slot case.

Flash-Next builds on both, and does not fork them:
- **Prefill.** Uses split-pipe's device grouping. Expert slot indirection goes into `k_moe_group`'s item lists (an item carries a slot id), so P1 pipelining and the tiers share one code path.
- **Decode.** The tier miss path must not block the other card. A miss is a per-layer wait on the *owning* card's stream only, so pipe_step's second group keeps running on the other card.
- **MTP verify windows.** These pipeline the same way: the next window starts on card A while card B finishes the current one. Strata measured +16 % with this on its 2 cards.

## 9. Per-tier estimates (all estimates)

| tier | quant | experts in VRAM | decode, no MTP | decode, MTP | prefill, long prompts |
|---|---|---|--:|--:|--:|
| 2x32 GB | UD-IQ4_XS (have) | ~93-96 % | 50-65 (70-90 with D2-D5) | 65-90 (95-125 with D2-D5) | 1100-1400 |
| 2x32 GB alt | UD-IQ3_XXS (download) | 100 % | 55-70 | 70-95 | 1100-1400 |
| 2x16 GB | UD-IQ3_XXS | ~47 %; hits 85 % static, ~90-97 % adapted | 40-55 | 55-75 | 800-1200 |
| 2x16 GB alt | UD-IQ4_XS | ~37 %; hits 75-90 % | 30-45 | 35-55 | 600-900 |
| 1x16 GB | UD-IQ3_XXS / IQ2_XS | ~17 %; hits ~55-65 % adapted | 18-28 | 20-35 | 450-650 |

Basis:
- Bytes a token, with the 35B's measured 127 tok/s at 2.6 GB a token as the GPU-time model.
- PCIe 14.2 GB/s.
- CPU expert throughput of 25-40 GB/s (estimate).

RAM needs for the 16 GB tiers:
- At least ~64 GB with the PLE on SSD.
- At least ~96 GB with the PLE in RAM.

## 10. Build order (64 GB first; tiers designed in from step 2)

0. **Local copy of UD-IQ4_XS** (94.7 GB). Needs the user's OK; not approved yet.
1. **Bring-up:**
   - Loader for the unfused layout.
   - Router 512 / top 10.
   - QSA GQA 12.
   - Fused MoE decode for IQ3_S / IQ4_NL / Q8_0.
   - IQ4_NL MMQ.
2. **Expert tiers:** slot pool + slot map in `k_moe_group` items and the decode kernel; RAM tier with the bit-exact CPU miss path; planner with counts.
3. **Gate:**
   - KLD vs upstream llama.cpp on 2 cards (llama.cpp needs `--n-cpu-moe` / `--moe-cache-mib` to fit; this also gives its speed baseline).
   - check-n.
   - Bit-exact across tier layouts: an all-VRAM forced subset vs tiered.
4. **Speed:** P1 on split-pipe's grouping, D2, D3, D5.
5. **MTP shared head** (2.6 GB download, needs OK); MTP windows pipelined.
6. **Server slots** through pipe_step; long-context check (P7).
7. **16 GB tiers** under `G9_VRAM_LIMIT_GB=16`: P4, P6, D6, D8.

Steps 1 (partly), 4 and P3 / P7 / P8 also speed up the 35B and 27B. They can be built and gated on those models before the local copy exists.

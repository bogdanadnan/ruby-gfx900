# NemoChonk: optimization backlog (tracking)

Tracking document for the prefill / decode / MTP analysis of the NemoChonk engine
(`src/models/nemochonk/`), 2026-12-27. It complements the measurement records in
`docs/nemochonk-hybrid.md`, `docs/nemochonk-mtp.md`, `docs/nemochonk-mtp-qwen4.md` and
`docs/nemochonk-prefill-gaps.md` (which hold the numbers behind every claim here).

Status: **[ ]** open, **[~]** in progress, **[x]** done (measured), **[–]** closed as not worth it.

## Baseline (as measured, tree `c66090b`)

| what | value | where |
|---|---|---|
| decode, plain, short ctx | 67-70 tok/s (14.2-14.8 ms a token) | bench, 5 boards, graphs on |
| decode, `--mtp 1`, short ctx | 83-86 tok/s (cycle ~21 ms for 1.8 tokens) | bench |
| decode, live server 17k-31k ctx | 55-66 tok/s, 0.62-0.8 drafts accepted a cycle | `~/g9-server-nemo.log` |
| plain decode at 30k ctx | 59.8 tok/s | G22, same build |
| prefill, 511 tokens | 730 ms = ~700 tok/s = **275 ms fixed + 0.90 ms a token** | `G9_KLD_PF_BENCH=1 g9-kld ... --prefill` |
| prefill, server 574 tokens | 461 tok/s (2 chunks: the fixed cost twice) | `~/g9-server-nemo.log` |
| prefill, server 25k ctx | ~500-520 tok/s | `~/g9-server-nemo.log` |

Current server config: `~/start-nemo-8888.sh` (5 boards `G9_SPLIT="0,1;2,3;4,5;6,7;8,9:8,16,24,32"`,
ctx 262144, `--mtp 1 --draft-vocab 32768`, `G9_DQ_CACHE_MB=512`, mmproj on card 10).

Decode: ~135-160 GB/s a rank average against the ~245 GB/s the fused expert phases reach
(the doc's measured figure) - so **~1.5-1.8x of the bandwidth is eaten by latency**, with
~320 grid barriers a token (28 MoE layers x 8 paired + 32 mixers x 3; `nemochonk.hip:4194`).
Prefill: a strict serial chain of sides, chunk after chunk - nothing overlaps.

How to measure (see `docs/nemochonk-prefill-gaps.md` §0 for the details):
`G9_KLD_PF_BENCH=1 g9-kld MODEL ~/nemochonk.kldbase --prefill` (prefill, real path),
`G9_NM_PROF=1` (per-chunk section marks; disables the graphs),
`G9_NM_FTS=<pos> G9_NM_FTS_IL=<layer>` (in-kernel phase ticks; prints `regs=`/`lds=` once),
`G9_NM_PF_TRACE=1` (per-layer chunk time), `G9_NM_PF_RANK=1` (the two ranks' chunk time),
`G9_MTP_TRACE=1` (the server cycle), `G9_NM_GRAPH_TRACE=1` (record/replay),
`G9_FWDN_TEST=1` (rows and state of a verify vs plain decode, bit-identical),
`g9-gen --check-pf` / `g9-kld` (KLD, `--check-pf`).
Every change must keep: `G9_FWDN_TEST=1` PASS, KLD 512 unchanged or better,
`--check-pf` PASS, and the greedy reply byte-identical where the path is meant to be exact.

---

## A. Decode path

Per-token profile (`G9_NM_PROF`, graphs off, 16.4 ms): mixer 7.05, ffn 6.14, **read 2.57**,
write 0.43, init 0.17, head 0.04. With graphs on: 14.2-14.8 ms.
Per GDP layer: 2 `k_nm_read` (`read_hc`), `mv_q8_quad`, `k_nm_gdp_mix` (3 grid barriers),
`mv_wo_hc` = `mv_q8` + `k_nm_ts_sum`, `k_nm_ffn` (whole MoE block, 8 grid barriers paired /
6 unpaired).

| id | item | status | expected |
|---|---|---|---|
| **D1** | Occupancy: 2 blocks a CU in the persistent kernels | [ ] | +30-50 % decode (and the verify) if regs/LDS allow |
| **D2** | Route in every block; drop one of the 8 MoE barriers | [ ] | ~0.4 ms a token + the route latency (-1 barrier x 28 layers) |
| **D3** | Fuse the hyper-connection reads into the mixer / MoE kernel | [ ] | ~1.5-2 ms a token (of the 2.57 ms read) |
| **D4** | Long context (>= 2048): indexer topk parallel, score coalesced, shared across columns | [ ] | +10-15 % at 2k+ ctx; also what restores MTP there (M2) |
| **D5** | The hop: reduce the two stream syncs per boundary | [ ] | ~0.1-0.2 ms of 0.4 ms a pass |
| **D6** | `G9_NM_WOHC` with decode's own summation order | [ ] | ~1-2 % (today it moves KLD 0.1002 -> 0.1196) |
| **D7** | Rebalanced 6-board cut (all 12 dies) | [ ] | +20 % capacity (blocked, see 4.3 #10) |

### D1. Occupancy: 2 blocks a CU in the persistent kernels

`ffn_g_ = min(CU count)` = 56 blocks x 512 threads = 8 waves a CU of ~40, one block a CU
(`nemochonk.hip:3629`). Every phase's matvec (`nm_rg_mv`, `nm_rg_mv_nt`, `nm_rg_mv_c`) is
memory-latency bound (the phases reach a fraction of the card's bandwidth).
- First measure: `G9_NM_FTS=40 G9_NM_FTS_IL=8` prints `nmts k_nm_ffn: regs=.. lds=..`
  (`nemochonk.hip:4216`); then `hipOccupancyMaxActiveBlocksPerMultiprocessor` for
  `k_nm_ffn<1>` / `k_nm_gdp_mix<1>`. Only if it returns >= 2 is the grid lift safe
  (all blocks must be **resident** for the grid barrier).
- Work: `G = blocks_a_cu * CUs`; the kernels' assumptions to audit: `NMX_NB = 64` exchange
  flag slots (`nemochonk.hip:1903`), the `bar_next_ += (two ? 8u : 6u) * G` advance (4194),
  the `A.ts` 64 x 28 FTS layout (4190), `nm_fts_print`'s `G = min(ffn_g_, 64)`, the phase
  unit loops (`unit = b; unit < n; unit += G`, `unit = wave * G + b; ... += G * S`).
- Acceptance: decode tok/s up with `G9_FWDN_TEST=1` PASS and KLD unchanged (the phases'
  arithmetic is per-unit; a different G must not change a block's unit order).

### D2. Route in every block; one fewer barrier a MoE layer

Phase 2 of `k_nm_ffn` (`nemochonk.hip:2726`) runs the route in **block 0** while blocks
1..G-1 do the shared down, then a grid barrier. `nm_route_sel` is already one wave
(64 lanes x 8 scores): every block can compute the ids/weights from `glat` itself (5 KB),
which removes the block-0 straggler and the barrier (phases 2 and 3 merge).
Measured reference: at nt = 2 a MoE layer is 184 us with 19 us of barrier wait
(`G9_NM_FTS=40 G9_NM_FTS_IL=8`), phases p1 36.6 / p2 21.9 / p3 30.4 / p4 41.3.
Acceptance: `G9_FWDN_TEST=1` PASS (bit-identical - the same route numbers per block),
KLD unchanged, decode tok/s.

### D3. Fuse the hyper-connection reads

`read_hc` (`nemochonk.hip:3851`) is a **1-block** kernel (`k_nm_read<<<dim3(1, nt)>>>`,
36 KB) launched twice a MoE layer from `layer()` (4428): `hc_attn_read` before the mixer
and `hc_moe_read` (the pre-mixer shortcut read) before it too. It measures 2.57 ms of
16.4 (16 %) with the graphs off - launch + latency, not bytes.
`k_nm_ffn` already has a phase 0 reading `hc_ffn` (`nemochonk.hip:2643`); the pattern to
copy: the `hc_attn` read as phase 0 of the mixer kernel, the `hc_moe` read folded into the
previous kernel's tail (Qwen4's `hc_pre(..., pend)` inside the next mixer).
Acceptance: same, plus `G9_NM_GRAPH_TRACE` shows the launch count drop.

### D4. Long context (>= 2048): the indexer path

Above `ITK_ = 2048` a token's attention is the lightning indexer's selection: ~1.5-2 ms a
token over the 8 attention layers (`k_nm_idx_score1` 0.059 ms a layer at 32k,
`k_nm_idx_topk` 0.109 ms). Two kernel issues:
- `k_nm_idx_topk` (`nemochonk.hip:1146`) is **one 1024-thread block** doing a 3-pass radix
  select over `pos + 1` keys - a two-stage select (per-block histogram, then a merge)
  would cut it several times;
- `k_nm_idx_score1` (`nemochonk.hip:916`) is thread-per-key with a 256 B stride between
  lanes (uncoalesced; 130 GB/s effective at 32k) - restructure to a key per wave-group as
  the prefill kernel does;
- and both are **per column**: `k_nm_idx_score1_m` (958) re-reads `idxk` for every column
  and `k_nm_idx_topk_m` (1163) repeats the select - at nt = 2 the same keys are read twice
  (share them: one key read, nt queries).
Acceptance: decode tok/s at 2502 / 30k ctx (`g9-kld`, or the server log),
`--check-pf 2502` (the picks must not move), KLD 512 unchanged.

### D5. The hop

`pass_rank_n` (`nemochonk.hip:4603`): per boundary `hipStreamSynchronize`, D2H,
`hipStreamSynchronize`, H2D. 0.4 ms a pass at nt = 1, 0.7 ms at nt = 2, on a host link that
is 0.85 GB/s for cards 2..11 (see P3). The second sync could become an event wait within
the same card pair (the copy is to the *host*); **do not** reintroduce cross-card
`hipStreamWaitEvent` - that is the hazard that wedges a card (docs/multi-gpu.md, Qwen4 hop).

### D6. `G9_NM_WOHC` with decode's own summation order

`mv_wo_hc` / `k_nm_wo_hc` (`nemochonk.hip:3747`, 2978) folds the output projection, the pair
sum and the hc write into one launch: faster (56.9 -> 57.6 tok/s at the time) but KLD
0.1002 -> 0.1196 (same top 96.08 -> 95.29 %) because it accumulates with `nm_rg_mv`'s
per-lane dot instead of `Fast<Q8_0>`'s. Re-doing it with decode's own order gives the
launch back for free. Acceptance: KLD 0.1002, `G9_FWDN_TEST=1` PASS.

### D7. The sixth board

The 5-board split parks cards 10-11 (the slow dual-die board, 4.2). A **rebalanced** 6-pair
cut failed with `HSA_STATUS_ERROR_MEMORY_FAULT` at the first chunk; its first side had
layers 0-2, i.e. **no attention layer at all** - the suspect is the KV / indexer allocation
or the fit check on a side without attention (`docs/nemochonk-mtp-qwen4.md` 4.3 #10).
A cut that keeps an attention layer every side (attention blocks 3 7 12 17 22 27 32 36; e.g.
`7,13,19,25,31,36` on 6 boards) has not been tried. Worth +20 % of everything.

---

## B. Prefill path

Section profile of a 511-token chunk (`G9_NM_PROF=1 G9_KLD_PF_BENCH=1`, 697.7 ms):
`pf.up` 156.7, `pf.mix` 119.2, **`pf.xsum` 114.1**, `pf.dn` 103.3, `pf.sh` 56.2, `pf.gdp`
25.8, `pf.out` 20.7, `pf.ab` 17.5, `pf.lu` 16.2, `pf.rt` 12.2, `pf.wr` 11.1, `pf.convk`
10.2, `pf.rd` 9.7, `pf.pack` 7.4, `pf.l2n` 4.9, `pf.attn` 4.8, `pf.sum` 3.2, `pf.head` 1.5.
By prompt length: 64 tokens 323 ms, 128 379, 256 499, 511 736 - **~275 ms fixed + 0.90 ms
a token**.

| id | item | status | expected |
|---|---|---|---|
| **P1** | Cross-side chunk pipeline (wavefront) | [x] | 2-5x on long prompts; the only item of this size |
| **P2** | Pair sums: routed+shared locally, one `P*E` sum; q8 crossing | [ ] | ~-40 ms of 730 (5 %) |
| **P3** | The host link: 0.85 GB/s on cards 2..11 (12.7 on 0,1) | [ ] | unknown; the fp16 hop is up to ~100 ms a chunk |
| **P4** | Experts: the G19 kernel-vs-engine contradiction | [ ] | up to -30 % of the experts (10 % of prefill) if real |
| **P5** | Dense GEMM tier 3.9 -> 5-6 TMAC/s | [ ] | +5-10 % of prefill |
| **P6** | Chunk cap 512 -> 682 (the literal), then 1024 (the plane) | [ ] | 1.6x for prompts 512-700 (460 -> ~770 tok/s in the server) |
| **P7** | Chunk graphs (G21 was removed with the verify) | [ ] | needed once P1 makes the host the bottleneck |
| **P8** | 6-pair layout (as D7) | [ ] | +20 % capacity |

### P1. Cross-side chunk pipeline (the big one)

`prefill_rank` (`nemochonk.hip:6054`) walks the sides with a host `hipStreamSynchronize` at
every hop; `prefill_rows` (6131) walks the chunks serially. But there is **no cross-side
dependency between chunk i and chunk i+1**: side s's chunk i+1 needs only side s-1's chunk
i+1 (the hop) and its own state (KV rows, GDP state - same card, same stream order). So
side s can run chunk i+1 while side s-1 runs chunk i:
`wall ~ (nchunks + nsides - 1) x T_side(P)` instead of `nchunks x nsides x T_side(P)`
- ~3.7x at 4096 tokens (8 chunks of 512), ~5x at 8k, 1x for a one-chunk prompt (use
256-wide chunks there to fill the pipe: ~1.7x).
Work: a host thread per (side, rank) (2 x nsides = 10-12), `LV()` is already thread_local;
the shared mutable members to make per-thread/per-side: `pf_pos0_`, `nm_dbg_cur`, `pf_ng_`,
`bar_base_`, `xbase_`, `nm_nt_`; the hop stays host-staged per side; the all-reduce
sequence is per comm (= per side, `xbase_` already); `mtp_prime` only on the home side
after its chunk; a `whole()` (as G2) before `head_pf`. The chunk stays the unit, so the
server's checkpoint / `pf_yield` logic is untouched.
Risks: the sides' T_side must be balanced (8 layers each now; attention / GDP / MoE differ);
the host link per side (P3) is per-card so it does not add up; VRAM is per slot already.
Acceptance: prefill tok/s at 512/1024/2048/4096/8192 prompts, KLD 512, `--check-pf`.

#### P1 as shipped (2026-12-27)

`G9_NM_PIPE` (default 1) in `prefill_rows`: a thread a side (`stage`), the rank 1 helper
thread a chunk as in the serial path, a `NmPfPipe {mutex, cv, produced, acked, stop}` a
side boundary; the hop is the same host-staged `xfer` (the receiver acks after its H2D is
drained, the sender waits for that ack before reusing the buffer). `nm_seq_alloc()` split
into `nm_seq_alloc_side(s)` so a side's sequence bases are set by its own thread (the MTP
path still allocates the home side only); `nm_pf_side` sets all four `NmStepD` fields
(`bar`, `seq`, `pos`, `xseq`); `G9_NM_PIPE_CHK=1` hashes every hop transfer send-side and
re-reads it receive-side (0 mismatches over a full run).

**The rig's PSU-group limit (2026-12-27).** A PSU feeds two boards (4 consecutive cards:
0-3, 4-7, 8-11). A dummy fp16-FMA probe (`~/g9stress`, no engine code at all: a register loop
of `v_pk_fma_f16`) kills all four dies of one group in seconds when they run at full power
(110 W cap), while 2 dies (one board) at 118 W and 4 dies split over the groups are fine
(30 s each). Three boards at once, one a group, hold for 30 s at 125 W a die. So the
ceiling is **per PSU group, ~400-440 W**, not per die - the rail does not hold 4 dies at
full tilt (it never trips; the SMU stops answering, the clock clamps to 272 MHz and the
power reads go to garbage, or an SQ EDC error takes the die to a page fault and a reset).
It is not the driver's ROCm mix (our own fp16 gemm crashes like rocBLAS's), not the AC
feed (rewiring PSU 1 did not help), not the code (`G9_NM_NOGEMM=1` at 896 W total is
clean). The power cap does not fix it either: it is an average the SMU enforces in a slow
loop - 60 W and 80 W caps were clean on a 3-chunk bench and both died on a 20 k-token
prompt, and `manual` SCLK pinning drops the cap altogether (1138 MHz still crashed).

**So the pipeline gates on the group.** `G9_NM_PIPE_W` (default 3) and `G9_NM_PIPE_GRP`
(default 1): a side is admitted to its chunk only while no other side of its PSU group is
computing (group = the side's rank 0 card / 4). With 3 groups that is at most three sides,
one a group - exactly the load the probe shows is safe - at full clock and no power cap.
Admission is "the oldest *eligible* waiter" (a ticket queue): a plain FIFO head-of-line
blocks (the head waits for its group while the sides behind it could run), and a free race
starves the side with no input dependency (side 0 re-took its own group's slot).
Two more things the gate needs: it is released right after the compute, *before* the hop
bookkeeping (the `acked` wait; holding the slot across it deadlocks the ring), and the
side's streams (both ranks) are drained before the release - `nm_pf_side` only enqueues,
so without the sync the *next* side of the group starts on its cards while the previous
one's kernels are still executing (the bench crashed on card 0 with no overlap visible in
the gate trace: the gate bounded the host, not the cards).

Measured (5 boards `2,3;4,5;6,7;8,9;0,1:8,16,24,32`, DPM high, no power cap):

| config | prefill |
|---|---|
| serial (`G9_NM_PIPE=0`), `--pp 1536` | 2.47 s = **622 tok/s** |
| gated pipeline, `--pp 1536` (3 chunks) | 1.68 s = **915 tok/s** (fill-dominated) |
| gated pipeline, `--pp 4096` (8 chunks) | 3.72 s = **1100 tok/s** |
| gated pipeline, `--pp 8192` (16 chunks) | 6.14 s = **1333 tok/s** |

Checks: `--check-pf` with the gate (multi-chunk prompt) PASS; the debug trace shows no
same-group overlap (`G9_NM_PIPE_DBG=1` prints every take/drop).

**The position bug (found 27 Dec, fixed `cd5ea68`).** The P1 branch passed each chunk's offset
*into the call* (`cpoff`, 0-based) as the position to `nm_pf_side` and `mtp_prime`, where the
serial branch passes `n_past_`. Every measurement above, `--check-pf` included, prefills from
position 0 in one call (`g9-gen` does not checkpoint), so the two agreed there. Anything that
prefills **twice** wrote its rows at the wrong positions:

- the server's checkpoint split (the 4096 grid `G9_CKPT_EVERY` cut into a read until 29 Dec: `feed(0, 4096)` right, then
  `feed(4096, 8192)` rewrote the prompt's positions 0..4095 with tokens 4096..8191, and so on -
  the model answered from a prompt whose first half was other text (it "forgot" the tools, looped
  `tool_search_tool`, rambled, or stopped inside its `[THINK]` block);
- a restored prefix's tail, a resumed chat, an MTP verify chunk, an image span's rows.

| request 29031 tokens (cold, seed 42, temp 0.1) | reply |
|---|---|
| before the fix | `tool_search_tool` loop, 446 tokens |
| after the fix | `openBrowserPage {"url": "https://www.google.ro/"}`, 180 tokens |
| after, one feed (`G9_CKPT_EVERY=0`) | `openBrowserPage {"url": "https://www.google.ro"}`, 126 tokens |

The last row differs because the chunk boundaries do: a 4096 feed ends in a 4454-token feed
(9 chunks), one 29031 feed splits into 57 chunks of 509. Same class as the fp16 GEMM against the
matvec path - close, not bit-identical. What the fix restores is that a checkpoint split is no
longer a different prompt: the 17-turn VS Code transcript replays with `openBrowserPage` from
turn 8 on, where before every turn was a `tool_search_tool` loop.

`G9_SRV_DUMP=FILE` (g9-server.cpp, `docs/env.md`) wrote the four requests and their replies out:
that is how it was found (`[THINK]` cut at 665 tokens with `finish "stop"`).

**Serial prefill is not a fallback on this rig**: it wedged the box at 20:00 on a cold 29k prompt
(two ranks of one side at full tilt on a board). The pipeline with the gate is the release path.

The server (`~/start-nemo-8888.sh`) runs the model on the first five boards
(`2,3;4,5;6,7;8,9;0,1:8,16,24,32`) and the vision tower on the sixth (dies 10,11,
root port 00:1d.0, `G9_VISION_DEV=10`): the BF16 projector is 3.2 GB and does not fit
beside a side, and the sixth board has the slowest PCIe bus. (0,1) stays the last side -
the home/head side - because its host link is 12.7 GB/s against 0.85 GB/s on cards 2-11
and the head's logits D2H is 537 MB a chunk.

### P2. The pair sums (114 ms, 16 %)

The biggest one is the MoE's `2*P*E` in `run_moe_pf` (`nemochonk.hip:5801`; the sum is
`S().comm->sum(rank, ou_, 2*P*E)` = 12.6 MB fp32 / 6.3 MB fp16 a rank a layer): `our`
(the `ffn_latent_up` partial) and `ous` (the `ffn_down_shexp` partial) are two partial
sums of the **same** output vector - add them locally and cross once (`P*E`), then
`write_hc_pf` on one buffer. A q8_1 crossing halves again. Same for the `attn_output` sums.
The `P*(NE+L)` router+latent sum (2.6 MB) is inherent while the router is column-split
(G3 in the prefill doc).
Numerics: another sum order (like `G9_RS_KO` in Qwen4) - KLD and `--check-pf` must be
re-baselined and recorded, not bit-identity.

### P3. The host link: 0.85 GB/s on cards 2..11

`G12`/`G10` in `docs/nemochonk-prefill-gaps.md`: D2H to host memory is **0.85 GB/s** on
cards 2..11 against **12.7 GB/s** on cards 0,1 (pageable vs pinned makes no difference).
Consequences: the fp16 hop (`3*P*E*2` bytes out and back per boundary = 18.9 MB) costs
~22 ms a boundary -> up to ~100 ms of a 511-token chunk; and the `all_logits` head.
All six boards are x16 Gen3 with clean AER (`aer_dev_*` all zero), so a 15x step between
board 0 and the rest points at the switch upstream / the DMA path / the BAR layout from
the v340l PCI window patch - or at the pinned buffer's NUMA node.
Investigate first: H2D as well as D2H, `hipMemcpy` vs a kernel copy, an unpinned vs
`hipHostMalloc` buffer per board, `lspci -vv` MaxReadReq on the switch ports. Even 2-4x
here is 50-80 ms a chunk (and D5).

### P4. Experts: the G19 contradiction

The experts are 260 ms of 730 (36 %) at ~2.0-2.6 TMAC/s (fp16 MXFP4 items kernel). G19
measured the 16-row item kernel **1.26x faster standalone** (1595 -> 1263 us) with 20 %
fewer weight bytes, and the engine did not move at all (733.0 vs 729.7 ms). Resolve that
before touching the kernel: `G9_NM_PROF=1` per phase (`pf.up` / `pf.dn`), check whether the
expert phases wait on the grouping kernel (`k_nm_moe_group`), the `y16` stride (21 MB) or
launch gaps; the doc's own candidate list is in G19. The arithmetic ceiling options: an
fp16-FMA item kernel beyond 16 rows an item, or the dense GEMM tier for the big groups.

### P5. Dense GEMM tier

`pf.mix` 119 ms at 3.9 TMAC/s (our `k_gemm_hg`) vs rocBLAS 4-5.9, peak ~8.3. G20: the
kernel is not load-bound; the lever is deeper L2 tiling (super-tiles / persistent blocks)
and split-K for the small-N shapes. Also: the `G9_DQ_CACHE_MB=512` fp16 weight cache
(G18) only saved 1.3 % - check whether its "512 MB stay free" gate blocks it in the
server's VRAM layout (5 boards at ctx 262144).

### P6. Chunk cap

`nm_pchunk()` = `min(G9_NM_PCHUNK, NMTS_FLOATS / (2*E) = 682, 512)` (`nemochonk.hip:5492`,
`NMTS_FLOATS = 1<<22`, 1788): the 512 is a literal. 682 is free and turns a 574-token
prompt into one chunk (461 -> ~770 tok/s in the server log's own case). 1024 needs a bigger
sum plane (`2*E*1024 = 6.3M` floats a slot) and about +350 MB a slot of VRAM (`nm_pf_alloc`,
5507) - audit against the 5-board budget at ctx 262144. Note the host `buf[]` of `NmComm`
(2 ranks x 2 slots x plane) is allocated even when P2P is on - make it lazy if 100 MB a
pair matters.

### P7. Chunk graphs

The G21 prefill graph capture was removed with the verify (N6) - the chunk path launches
~600 kernels by hand. Once P1 exists the host enqueue will matter; record a per-side chunk
graph (as Qwen4's `q4_prefill` does; the chunk kernels bake `pf_pos0_` into their arguments
- they would first read the position from `g_nm_step`, as the decode kernels do).

---

## C. MTP

Cycle at `--mtp 1` (measured): `draft 2.3-2.6 ms` (the draft layer at nt = 1 + head over
32768 ids + the top-2 readback), `verify + rows 17.8-18.4 ms` = **fixed 7.8 (= one decode
pass) + 5.3 a column** (ffn 2.8, mixer 1.1), `commit 0.1` -> 21 ms for ~1.8 tokens =
83-86 tok/s against 67-70 plain (**1.24x**). Acceptance 0.62-1.0 drafts a cycle.

**The marginal column is at the bandwidth floor**: the two columns share the dense matrices
once (52 MB a layer a rank) but read their own 10 experts (17 MB each, ~7 % overlap) -
85 MB for two columns against 137 MB for two decode calls = 62 % (measured 63 %). So
K = 1 is at its ceiling (~1.58x at 100 % acceptance, 1.24x at 0.8). Micro-tuning the verify
buys little; decode's latency work (D1-D3) buys here too, because 7.8 ms of the 18.5 is
"one decode pass".

| id | item | status | expected |
|---|---|---|---|
| **M1** | Record the draft step as a graph | [ ] | -1.5 ms a cycle (~7 %) at K = 1; makes K = 2 viable |
| **M2** | Long-context MTP is neutral: the per-column indexer cost | [ ] | restores +20-25 % at 2k+ ctx (with D4) |
| **M3** | Acceptance: gap rule sweep, deeper K economics | [ ] | second draft only where it is certain |
| **M4** | Depth K and draft vocab | [–] | measured: K = 1 wins; 8192 vs 32768 = same |
| **M5** | Copies of the context as drafts (`spec_ctl.h`'s lookup) | [x] | +20-30 % where the reply repeats the context (76.8 -> 92.1 tok/s); same replies |

### M1. Graph the draft step

`mtp_step` (`nemochonk.hip:4742`) and `mtp` (4860) launch ~20 kernels one by one (no
`DGraphs`; only `nm_run_side` (4516) records). The layer already reads its position, bar
and sequence from `g_nm_step` (`NmStepD`), so a per-(slot, column-count) graph should
capture the same way decode's does (`nm_graph_key`, 4498 - add the draft layer's key: the
direct-audit knobs, `mtp_dpos_`, `nm_no_head_`). Worth ~1.5 ms of the 2.4 ms draft phase a
cycle, and it is what would make K = 2 (or the gap rule's third draft) affordable.
Acceptance: `G9_FWDN_TEST=1` PASS, the greedy reply byte-identical to `--mtp 0`,
`G9_MTP_TRACE=1` draft ms.

### M2. Long-context MTP is neutral

In the live 5-board server (`--mtp 1`) at 17k-31k prompts decode is **55-66 tok/s** with
0.62-0.8 accept, while plain decode at 30k measured 59.8 tok/s (G22) - **the gain is
gone**. The reason: past `ITK_` = 2048 the verify pays the indexer path (score + topk +
selected attention) **per column**, twice, 8 attention layers each - roughly +4-8 ms of a
cycle. Two ways out: cut those kernels (D4), and share the per-column work in the verify
(`k_nm_idx_score1_m` / `k_nm_idx_topk_m` are per column). Also worth a gate: below 2048
`--mtp 1` wins, above it is parity today.

### M3. Acceptance

0.62-1.0 drafts accepted a cycle (`--draft-vocab 32768`, the head file). The gap rule
(`G9_MTP_GAP`, Qwen4's AdaptiveStop; `nm_draft_top` 2496 / `nm_draft_top_now` 2504 read
the top-2 already) is implemented and off by default: needs a threshold sweep on long
replies before it can default (`docs/nemochonk-mtp-qwen4.md` 4.3 #15). K > 1 was measured
worse at every prompt (`--mtp 2` 79.6/76.5/78.7, `--mtp 3` 75.7/73.1/63.2 against `--mtp 1`
79.4/82.0/79.8) - revisit only after M1.

### M4. Closed by measurement

- **Depth**: K = 1 wins at every prompt measured (4.3 #17); the 1705-token prompt also
  measured 63.1 at K = 3 against 54-57.
- **Draft vocab**: 8192 vs 32768 gives the same draft (2.2-2.6 ms) and the same acceptance
  (4.3 #13) - the draft step is its layer plus the round-trip, not the head.
- **Docs/multi-gpu.md's Qwen4 row-split row** (2-8 cards) is wrong upstream (the engine
  throws "two different cards"); not a NemoChonk item.
- **The verify is not the gap** against upstream's v0.17 numbers: their marginal column is
  5.1 ms (40.6 -> 98 tok/s at 4 columns), ours measured 5.3 (section C's header), and the
  routed experts' ~7 % overlap across columns is all a column-grouped MXFP4 matvec
  (`NEMO_GRP = 8` upstream) or `k_nemo_stage_cold`'s staging could share. Depth K > 1 loses
  on acceptance (M3), not on the verify.

### M5. Copies of the context as drafts (done)

`NmEngine` drafted from the MTP head alone: no lookup at all, unlike the Qwen slots. Now it
offers the `spec_ctl.h` copy first (`LookupTrail` over the reply's own tokens and the
request's numbered lines without their numbers, `lookup_strip`), the head's drafts only
where there is no copy, and `LookupCtl` keeps the faster of the two per match length from
what it measured (`lkc_.seen`). The verify is the same either way, so the text is
byte-identical (`G9_LOOKUP=0`: same sha).

| prompt (temp 0, `--mtp 1`) | `G9_LOOKUP=0` | on | kept |
|---|---|---|---|
| code edit (rename in a 4 kB function, 900 tokens) | 76.8 tok/s | **92.1 tok/s** | lookup 400/418, MTP 167/254 |
| summary of a 1.4 k-token prompt | 70.1 | 69.0 | lookup 3/9 (nothing to copy) |
| doc continuation, 1.3 k tokens | 70.4 | 69.4 | lookup 9/15 |
| 20 823-token prompt, 32 tokens | 88.6 | 81.6 | lookup 0/0 |

The knobs are `G9_LOOKUP` (on), `G9_LOOKUP_MAX` (7: the most copies a cycle), `G9_LOOKUP_FIRST`
(3: the most a plain cycle; a run - the last cycle kept all of a copy's drafts - goes on to
the max), `G9_LOOKUP_WIDE_LEN` (24: the match a run needs to go past `G9_LOOKUP_FIRST`). All
7 columns verify through the nt path (`nm_ffn_sm(8)` = 22.6 KB, under the 32 KB guard), so
no cycle falls back to one column a pass. `--mtp 0` still drafts the copies alone.

Upstream's `NgramStack` (`src/core/ngram_pool.h`, `spec_ctl.h`'s `offer_stacked`, ported) now sits
in its place: the same `LookupTrail` copy first, then two host-RAM n-gram tables (`NgramModPool`
12-token keys; `NgramMapK4v` 8-token keys with a 2x dominance gate) learned from every reply this
engine has written - so a reply that repeats text from an *earlier* conversation, which `cur_` no
longer holds, is drafted too. New-conversation sequence (a `gcd()` Python function asked with a
38- then two 42-token prompts, temp 0, `--mtp 1`):

| run | `G9_NGRAM_STACK=0` | on | offers (context / n-gram) | text |
|---|---|---|---|---|
| 0 cold prompt (38 tok) | 99.5 tok/s | 96.6 | 19 / 0 | same |
| 1 new conversation (42 tok, 0 reused) | 101.9 | **127.9** | 34 / 39 | same |
| 2 same prompt (41 reused) | 102.9 | **139.5** | 49 / 91 | same |

+26 % and +36 %; the cold run is within noise (the tables are empty). The text is identical in
both arms. Cost: 24 MiB host RAM, no VRAM, no kernel; `G9_NGRAM_STACK=0` allocates nothing.

---

## D. Priority (my order)

| # | id | path | expected | effort |
|---|---|---|---|---|
| 1 | P1 | prefill | 2-5x on long prompts | large (per-side threads + per-thread state) |
| 2 | D1 | decode (+verify) | +30-50 % if regs/LDS allow (measure first) | medium |
| 3 | D2 + D3 | decode (+verify) | 15-20 % | medium |
| 4 | D4 (+M2) | decode + MTP at 2k+ ctx | +10-15 % decode, restores MTP's gain | small-medium |
| 5 | P6 | prefill | 1.6x for prompts 512-700 | tiny |
| 6 | P2 | prefill | ~-40 ms of 730 (5 %) | small |
| 7 | M1 | MTP | -1.5 ms a cycle (~7 %), makes K = 2 viable | small |
| 8 | P3 | prefill hop / head | unknown, potentially -100 ms a chunk | investigation |
| 9 | P4 | prefill | up to -30 % of the experts (10 % of prefill) if real | investigation |
| 10 | D7 / P8 | capacity | +20 % (12 dies vs 10) | medium |

## E. Negative results - do not repeat

- **Own-row prefill sums (`spo`/`spt` + `xch` of the mixer outputs)**: the exchange costs
  as much as the saving (G2, analysed).
- **Fine-grained (`cached`) peer memory `G9_NM_FG=1`**: hangs (prefill gaps doc, G17).
- **Cross-card `hipStreamWaitEvent` in a hop**: wedges the card on this driver
  (`qcm fence wait loop timeout`, preemption fails) - Qwen4 and Glimmer both paid for it;
  host-ordered hops only (`docs/multi-gpu.md`).
- **Draft vocab sweep** (M4), **deeper K** (M4), **`G9_MX4_IT8=1`** (8-row items: a wash in
  the engine, G19), **`k_gemm_hg` global-load retiling** (G20: the kernel is not
  load-bound), **`G9_GEMM_F16=0`** (not worth a look), **one-way P2P for the long sums**
  (G9_RS_P2P_LONG: slower on PCIe 3).

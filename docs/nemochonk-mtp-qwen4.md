# NemoChonk MTP: the Qwen4 design, and the changes it asks of us

`docs/nemochonk-mtp.md` is the MTP head as it stands (the draft layer, the verify cycle, the numbers) and it is
slower than plain decode on this rig: 11.5 – 13.2 tok/s against 67.4 – 67.7. This file is the plan to fix that by
bringing NemoChonk's MTP in line with Qwen4's, which is faster than decode on its own model (177.8 against 124.1
tok/s, `docs/mtp-head.md`). Read it with the Qwen4 sources open:
`src/models/qwen4-35b-a3b/{qwen4_host.inc,qwen4_batch.inc,qwen4_graph.inc,qwen4_dec.inc}` and
`src/models/qwen3.8-27b/qwen35.hip` (`layer_gdn_n`, `k_gdn_commit`, `commit`, `commit_col`).

## 1. Why our MTP loses (measured, 12x V340, G9_SPLIT "0,1;2,3;4,5;6,7;8,9;10,11:8,14,20,26,32", ctx 64K)

| a cycle (K = 3) | ms |
|---|---|
| draft steps | 6.3 |
| snapshot (pinned host, both cards) | 8.3 (now **0.06** in VRAM) |
| verify chunk, 4 tokens (a `prefill` chunk) | 58.7 |
| `mtp_rows(4)` (the head for the 4 rows) | 8.4 |
| accept | 2.4 |
| rerun of the accepted prefix, 60 % of the cycles | 60 – 93 |
| **decode, one token** | **15 – 16** |

Three things are wrong with the shape of it, not the arithmetic (the head matches a numpy reference):

1. **The verify runs the prefill chunk path.** `Nemochonk::prefill` for n <= 8 is launch-bound: 1500 kernels a chunk,
   ~56 us a launch, no recorded graph. `G9_NM_NOMV=1` (every matvec skipped) still says P=1 83.5 ms, P=4 86.5 ms
   against `decode()`'s 5.7 ms — the decode path replays a `DGraphs` capture per side, the chunk path does not. The
   matvec work of a 4-token chunk is 18.5 ms of its 105 ms.
2. **A rejected draft costs a rerun.** The GDP recurrence cannot be rewound, so `state_save` → rerun the accepted
   prefix through `prefill` → a second chunk, the same cost as the verify. `state_save_vram`/`state_restore_vram`
   made the snapshot free (0.06 ms) but the rerun is still a whole chunk.
3. **The draft's pairs are per token.** `mtp_prime` runs one `mtp_step` a position for the prompt: 0.82 ms a token,
   419 ms for a 512-token prompt, i.e. 40 % on top of a 1023 ms prefill. And the rows the draft holds for the
   *generated* tokens are the ones its own chained steps wrote (draft h), not the trunk's h: `prefill(..., false)`
   writes no draft rows, so only `mtp_step` ever writes them, from (previous draft's h, draft token).

Qwen4 has none of these: the verify is the decode pass with C columns, the recurrent state is committed after the
accept (no snapshot, no rerun), and the draft runs n pairs at a time, both for the prompt's chunks and for the
pairs a cycle consumed.

## 2. Qwen4's MTP, in detail

### 2.1 The three engine primitives (qwen35.h, qwen35.hip, qwen4_host.inc)

    mtp(h, toks, n, pos0, want_logits, embd)   n pairs (the draft's h rows, tokens) in one pass: n columns
    forward_n(toks, n)                          n tokens (1 .. NMAX = 24) at n_past .. n_past + n - 1, WITHOUT
                                                committing the recurrent state; logits_n(i) and h_n(i) per token
    commit(a) / commit_col(slot, col, a)        advance every recurrent layer's state by the first a tokens

Caller = the server, the cycle in `g9-server.cpp` (`mtp_cycle`, `settle`):

    np = S.pt.size();  m.mtp(S.ph, S.pt.data(), np, n_past - np + 1, want_logits)     # the consumed pairs
    d[0] = top-1 of that; d[k] = m.mtp(m.mtp_h(), &d[k-1], 1, n_past + k, true)       # chained, one pair each
    m.forward_n([y, d...], D + 1)                                                     # the verify
    settle(): per row i: topk_rows(logits_n(i)) -> the sampler's own draw -> accept;  m.commit(a + 1)
    S.ph = m.h_n(0);  S.pt = d[0 .. a-1] + nxt                                         # what the next cycle's pairs are

- `forward_n` leaves the state alone: `layer_gdn_n` (qwen35.hip:3793) runs the GDN head with the state in registers
  and **never writes S**; it saves each token's normalised k, v and (g, beta) (`qkvs_`/`gsv_`), and the conv window
  is read from the pin half and not written either.
- `commit(a)` (qwen35.hip:4365) runs `k_gdn_commit<128>` (qwen35.hip:1237, `GdnCommitL` one row a recurrent layer)
  once, grid (ssm_v_heads, n_recr): it re-runs the recurrence for a tokens from the pre-chunk state with the saved
  k / v / g / beta, and shifts the conv window by the a saved raw qkv rows (`Lr.qkv[tk*qst + ch]`). One launch a
  card, no rewind: the pre-chunk state was never touched.
- `logits_n(i)` = `logits_ + i * n_vocab` and `h_n(i)` = `hbuf_ + i * h_width()`: the pass writes all n rows of
  both. The head is part of the pass (`mv(q4_lm(f_), xn_, E, logits_, nt)`), so a verify row is the arithmetic of a
  decode row: greedy MTP text is decode's text (`g9-gen --check-n`).

### 2.2 One kernel set for decode and verify (qwen4_batch.inc, qwen35.hip)

Every matvec and every fused kernel takes a column count; `nt = 1` is decode, `nt = C` is the verify, and a column
gets the sums it would have alone ("the multi-column kernels give each column the same sums as one column"):

| unit | decode / verify kernel | columns come from |
|---|---|---|
| dense matvec | `mv()`: `mv_cols_` (NMAX 24) columns of matvecs, past that `mnb_` columns of rocBLAS GEMM | `Cols cols(mv_cols_, BMAX)` scope |
| hc mixers | `hc_pre` / `hc_post`, `HcCols` (G9_HC_C default 2): `k_q4_hcdown` / `k_q4_hcup` C > 1 | `hcc_` |
| GDN head | `k_gdn_head_n<128,BF>`: grid (H, nt); `k_gdn_head_b` for B slots (a `GdnBTab`: per column conv window + state); `k_gdn_pf_pre3` / `k_gdn_pf_scan_c` / `k_gdn_pf_post` for a chunk (G9_GDN_COLS) | n columns |
| GDN commit | `k_gdn_commit<128>` over `GdnCommitL[]` | a (the accepted count) |
| attention | `k_attn_prep_b` / `k_attn_split_b<G>` / `k_attn_combine_b` on an `AttnBTab` (per column: K, V, pos, n_kv, CH, nch); QSA selection: `k_qsa_score_b`, `k_qsa_topk_b`, `k_attn_sel_b` on a `QsaBTab` | `AttnBCol c[24]` |
| indexer cache | `k_idx_raw_b`, `k_idx_pool_b` (per column its pool position and block) | `IdxBTab` |
| MoE | `q4_moe(il, nt)` in 3 launches (router+route, gate/up+SwiGLU, down+sum), shared expert over nt columns | nt |
| lm head | `mv(q4_lm(f_), xn_, E, logits_, nt)` | nt |
| pair sums | `rs_ksum(nt)`, `k_ts_sum` with nt rows | nt |

Nothing in the pass is positional in a frozen way: the pass's first kernel writes a `Q4Step` on each card
(`seq`, `seq2`, `seq3`, `gen`, `m9`, `kstep`, `past`, `row`, `pos`, `poff`, `conv`, `pcp`, `hcb`), and the kernels
take `QInt<&Q4Step::field>` arguments that count from it (`DInt::rel(off)`), so the same recorded graph serves any
position.

### 2.3 The graphs (qwen4_graph.inc)

- `q4g_begin(mode, n, row)` → `q4g_run(f)` → `q4g_end()`: the pass's kernels are captured on the card's own stream
  and replayed. **mode 0 = decode, 1 = forward_n**; the key mixes `mode | n << 4 | var << 12`, `var` encoding the
  grid bucket (dense: `nch / 16`, the key chunks; selection: the padded block count, a power of two; plus bits for
  `k_idx_pool` and a planned host-KV ring). Grids are padded so a replay's shape is fixed (blocks past their end
  just exit); the buffers are mixed into the key (another slot's state, or one made again, is another graph).
- A key's first pass runs plainly (it makes buffers a graph may not hold), the second is captured, the rest replay;
  `DGraphs::launch(key, st, f)` does it. The host's counters (TsComm's seq, `rs_gen_`, `kstep_`, `m9_.seq`) are
  advanced after a replay from what the capture advanced (`Seg`), never by running f.
- What it is worth for them (two MI25s): 9.07 -> 8.94 ms for one column, 10.51 -> 10.32 for two, under 1 % from 4
  to 12 columns. **The win is not the graph, it is the fused multi-column kernels.** "An MTP head's draft step: 22
  kernels, as a graph it took longer (211.3 -> 210.6 tok/s)" — they leave the draft step plain.

### 2.4 The draft head: layer `c.n_layer`, n columns, pairs (q4_mtp, qwen4_host.inc:743)

    x_ = eh_proj . [rms(e) enorm ; rms(h) hnorm]        one matvec over n columns (<= NMAX) or the GEMM (chunk)
    hc_pre -> attn_mv9(il, n, pos0) -> qsa_index(il, n, pos0) -> layer_attn(il, pos4, n, pos0) -> hc_pre(ffn)
      -> layer_moe(il, n) -> hc_post(n)
    hl = hres + (n-1) * HW;  mtph_ = hl                   # the last pair's residual is the next mtp_h()
    want_logits: hc_pre(nextn.hc_head_, hl, 1) -> the lm head on xn_ row 0, mtp_nlog_ ids

The draft layer is the trunk's layer path with `il = c.n_layer`, i.e. **the same kernels as the verify, with n
columns and a position base** (`q4_record_pool_positions(pos0, n)` for the pool rows). Two consequences:
- the draft's KV and indexer rows for a chunk of pairs are written in one pass — `q4_prefill` calls
  `pairs(hbuf_, P, toks + s, n_past_)`, so priming a 512-token prompt is one call a chunk (a GEMM), not a step a
  token (a matvec); the same lambda does the small `forward_n` chunks: `pairs(h_n(0), k, toks + s, p0)`;
- the draft's logits are read off a **row view of the lm matrix**: `mtp_vocab > 0` sets `Wr.L.N = min(mtp_vocab,
  Wo.L.N)` (rounded to a row group) and `mtp_nlog_`; `mtp()`'s logits are then `mtp_nlog_` wide and `topk_rows(…,
  mtp_nlog())` reads them. Their head file's default is 65536 (0.98 ms a draft step, `mv_cols_` matvecs).
- `pairs()` shifts by one: pair i is (h of position p0 + i - 1, token at p0 + i); the h rows are kept one chunk
  ahead (`hpend_`), so a chunk's pairs need no extra trunk pass.

### 2.5 The server cycle (g9-server.cpp, Qwen35 path)

    feed_pairs (S.hb -> the device, past 32 pairs on the prefill's GEMMs)
    d[0] = top-1 of m.mtp(S.ph, S.pt, np, ...)              # np pairs: what the last cycle consumed
    d[k] = top-1 of m.mtp(m.mtp_h(), &d[k-1], 1, ...)       # up to the depth (gap rule: AdaptiveStop)
    m.forward_n([y, d...], D + 1)
    settle(): topk_rows per row (K = topk_needed: 1 for greedy, the sampler's K for sampled),
              the sampler's own draw per row, accept while it equals the draft, the first disagreeing row is nxt;
              emit;  m.commit(a + 1);  S.ph = m.h_n(0);  S.pt = d[0..a-1] + nxt
    a lookup run (a long n-gram match) runs the same verify with no heads drafted (S.keep_pairs)

There is no snapshot and no rerun anywhere: the verify never wrote the state, `commit(a + 1)` writes the accepted
prefix's. Sampled and greedy are both exact for the same reason ours are: the accept rule is the sampler's own draw
at that row.

## 3. NemoChonk today (the map)

| what | where |
|---|---|
| the decode pass | `Nemochonk::pass` / `pass_rank` / `nm_run_side(s, r)` / `nm_side_kernels(s)`, one token a pass, a `DGraphs` graph per (slot, side) (`nm_graph_key`), the step `NmStepD{pos, bar, seq, xseq}` written by `k_nm_step` (`nm_step_write`) |
| the layer | `layer(il)`: `read_hc` (hc_attn_read + attn_norm) -> `run_attn` / `run_gdp` -> `write_hc` -> `run_moe` (`run_moe_fused`: `k_nm_shexp`, `k_nm_experts`, grid barrier) -> `write_hc` |
| the verify | `prefill(vt, K + 1, nullptr, false, false)`: the *prefill* chunk path (`pf_*` buffers, `layer_pf`, `pf_ng_ = 8` -> matvecs, the `Gemm::attn` batching, the hop through host RAM a side) |
| the verify's rows | `mtp_rows(k)`: `mtp_chunk_h` (k_nm_read over the chunk's streams) + `mv_q8(lm(), nt = k)` + D2H, 3.8 / 8.3 / 15.6 ms for k 1 / 4 / 8 |
| the state | `S().ssm[il]` (H x VG rows of DL) and `S().convs[il]` ([D][3]), written in place by `run_gdp` (`k_nm_gdp_mix` or `k_nm_gdp`) and by `run_gdp_pf` (`k_nm_gdp_p2`, `k_nm_gdp_p`, `k_nm_conv_p`) |
| the draft | `mtp_step(token, pos, hsrc, head)`: `mtp_ranks` over the home-side pair, the layer `c_.n_layer` (`mtp_w_`, KV rows `T.kvk[n_layer]`, `mtp_dpos_`), the head over `lm()` or the `mtp.head.weight` row view (`set_mtp_vocab`), `mtp_topk` |
| the pairs | `mtp_prime(toks, P, pos0)`: one `mtp_step` a position (prompt chunks); a cycle's drafts chained `mtp_step` by `mtp_step` from `mtp_h()` |
| the cycle | `NmEngine::generate` (g9-server.cpp): draft K, `state_save_vram`, `prefill(vt, K+1, false, false)`, `mtp_rows(K+1)`, `draw_row` a row, `state_restore_vram` + `prefill(vt, j+1, false, false)` + `mtp_chunk_h(j+1)` when j < K |
| already done (working tree) | `state_save_vram` / `state_restore_vram` (0.06 ms), `set_mtp_vocab` / `mtp_vocab` / `mtp_topk`, `prefill(..., head)` and `pf_head_` (no last-row logits) — `mtp_step` with a 32768 draft vocab is 1.13 ms (from 2.12) |

## 3.1 Progress

| step | state | measured |
|---|---|---|
| 0 | done | `state_save_vram` (0.06 ms), `set_mtp_vocab` / `mtp_topk`, `pf_head_` |
| 1 = N3 + the rerun removed | **done**: `prefill(..., state_defer)`, `NmSlot::gsv`, `k_nm_gdp_p2<...,WST=false>`, `k_nm_conv_p(..., wst)`, `k_nm_conv_commit`, `Nemochonk::commit(a)`, the server cycle | `commit` **0.3 ms** a cycle; decode **19.3 – 23.1 tok/s** (was 11.5 – 13.2); the state after a deferred 4-token chunk + `commit(a)` **byte-identical** to a plain chunk of a tokens for a = 1..4 (`g9-mtptest`, `G9_MTP_DEFER_TEST=1`) |
| 2a = N2 (the verify as the decode pass) | **done**, and **verified end to end**: a 200-token greedy reply with `--mtp 3` is byte-identical to `--mtp 0`'s: `forward_n` + the VRAM snapshot + `ksav` + `commit(a)` (decode branch) + `logits_rows` / `h_n(i)` / `logits_n(i)` / `mtp_h_from_xf(i)` + `nm_no_head_`, the server's cycle | **42.8 tok/s** (was 23.1); verify 4 columns **46.1 ms** (= 4 decodes: 45.8), rows **5.3 ms**, commit **0.4 – 1.2 ms** a cycle; the rows and the state after `commit(a)` **bit-identical** to decode for a = 1..4 (`G9_FWDN_TEST=1`) |
| 2b = N1 (nt columns in the decode kernels) | **done**: `pass_n(toks, nt)` / `pass_impl` with `nm_nt_`, the column counts inside `k_nm_gdp_mix`, `k_nm_ffn`, the attention / indexer / head kernels and `mv`, `sum_nt` / `sum_hc_nt`, graphs keyed on nt; `G9_NM_NT=0` falls back to the per-column pass | verify 4 columns **27.6 ms** (was 46.1), rows 5.3, commit 0.6 - 0.8; rows and the state after `commit(a)` **bit-identical** to decode for a = 1..4, and the pass **deterministic** over 3000 repeats (`G9_FWDN_TEST=1 G9_FWDN_FLAKY=3000`); server: verify+rows **28.4 ms** (enq 21.8), **78.3 tok/s** decode against 70.0 - 70.4 with `--mtp 0` |
| 3 = N4 | **done**: `mtp(hsrc, hrow, toks, n, pos0, want_logits, embd)` (the draft layer at nt = n on the verify's own layer path), `mtp_prime` a chunk of pairs, the server's consumed pairs (`pt[]`, `np`, `G9_MTP_PAIRS=0` the chained steps) | prompt priming a chunk: a 1696-token prompt **410 tok/s** prefill (was ~307 at 0.82 ms a token: the priming was 1.4 s of its 5.5 s); the draft **6.9 -> 6.6 - 7.4 ms** a cycle (pairs **2.5 ms** for 1-4 columns, the two chained `mtp_step`s **4.2 ms** — the pairs replace one 2.1 ms step, so the draft phase is a wash at K = 3); replies byte-identical to `--mtp 0`, **1.35 - 1.87** drafts accepted a cycle (unchanged) |
| 3b = N4b/N4c | **done**: kv-only priming (the draft's KV rows alone: no attention, no MoE), the chunk's embeddings hoisted, the two ranks one host thread; `k_nm_attn_ntc<2>` (two columns a block share their key / value rows) | priming **0.6 -> 0.05 ms a prompt token**: a 1705-token prompt 409 -> **554 tok/s** prefill (1705 tokens 4.15 -> 3.08 s; priming off 2.99 s), a 5901-token prompt **572 tok/s**; verify at 5901 keys **30.6 ms** (enq 23.0) against 29.2 at 28 keys — the KV no longer grows the verify (it was 33.7 at 1900 keys before); replies byte-identical to `--mtp 0`; `G9_FWDN_TEST=1` PASS |
| 6 = N6b | **done**: the verify leaves the recurrent state untouched (`k_nm_gdp_mix` `nostate`: the conv window in registers over the columns, the ssm store skipped); `commit(a)` writes the accepted prefix from the saved rows — **no snapshot, no restore**; the `ssn`/`csn` buffers are only made for the `G9_NM_NT=0` fallback | commit **0.1 ms** in the server (was 0.3 - 0.4), the columns 28.1 - 28.4 ms (was 28.6 - 28.9); decode **82.3 / 84.8 / 82.5** tok/s (was 79.4 / 81.9 / 80.0); 360 MB of snapshot VRAM freed; `G9_FWDN_TEST=1` PASS on both paths |
| 5 = N6 | **done**: the chunk-defer path and its graph capture, `mtp_rows` / `mtp_chunk_h` / `mtp_h_row`, `pf_head_` and prefill's `head` / `defer_state` arguments | 303 lines out (3 files); bit-identity `G9_FWDN_TEST=1` PASS (0 of 1 048 576 rows, 0 of 31.6 M state bytes), the three replies byte-identical, decode 79.4 / 81.9 / 80.0 at `--mtp 1`, prefill 510 tok/s on a 1702-token prompt |
| 4 = N5 | **the gap rule in** (`G9_MTP_GAP=<logit lead>`, `--mtp 3` stops the chain while the last draft's top-1 leads its top-2); **the depth is the finding**: the verify's column costs ~6 ms and the marginal draft buys ~0.5 tokens, so **K = 1 wins** | short prompts (108 / 150 / 40 tokens): K=1 **79.4 / 82.0 / 79.8**, K=2 79.6 / 76.5 / 78.7, K=3 75.7 / 73.1 / 63.2 (plain decode 67.3 - 70.4); 1705-token prompt + 200 tokens: K=1 **62.9** against 54 - 57 at K=3; replies byte-identical at every depth |

The server's cycle with 2b (K = 3, `G9_MTP_TRACE=1`, 5-board split): draft 6.9 ms (3 steps), verify + rows
**28.5 ms** (the enqueue 21.8: the 4 columns 27.6-30), accept 0.0 (the top-K rows, 4.3 #8), commit 0.3 — **1.83
drafts accepted a cycle**, ~35.7 ms a cycle, i.e. 2.83 tokens a cycle at **78.3 tok/s**.

**That is now above plain decode**: `--mtp 0` on the same 5-board split serves **67.3 - 70.4 tok/s** (14.2 ms a
token), and a 150-token greedy reply with `--mtp 3` is byte-identical to `--mtp 0`'s (the verify is decode's own
arithmetic, column by column). What is left of the cycle is the draft (6.9 ms = 3 chained `mtp_step`s, N4's pairs
take it to ~3.4 ms and 3.4 #2's `mtp_ranks` spawns) and the rows (5.3 ms, 4.3 #8): with both the cycle is ~29 ms
-> ~95 tok/s.

**N4 measured it, and the draft number was wrong** (section 4, N4 as built): a pair *column* is 0.6 ms, but a
*step* is still 2.1 ms and 2 of the 3 drafts are still steps that chain off the draft's own h — so the draft phase
stays at 6.6 - 7.4 ms and the cycle at 76.5 / 73.5 / 63.9 tok/s (unchanged). What N4 did buy: the prompt priming a
chunk (a 1696-token prompt 307 -> 410 tok/s prefill) and the draft's KV rows from the trunk's h.

The decode's own split (G9_NM_PROF, 5 boards, graphs off so launch costs are in it: 16.4 ms a token): **mixer 7.05,
ffn 6.14, read 2.57**, write 0.43, init 0.17, head 0.04. So N1's two targets are `k_nm_gdp_mix` (32 layers) and
`k_nm_ffn` (28 layers, 8 phases and 6 grid barriers a layer: the exchange slots have to become per-unit); the
routed experts are 0.2 ms of bandwidth a token all told, the rest is the layer-serial latency N1 amortises.
(G9_NM_PROF needed a fix to run at all on a multi-card split: its event pool was one list for every card and HIP
events belong to the device that made them.)

## 4. The changes

### N1. Column counts in the decode kernels (the big item)

`Nemochonk::pass(token)` -> `pass_n(const int32_t * toks, int nt)` (nt = 1 .. `NM_MTP_K` = 8, our NMAX). The
decode kernels get nt and a per-column table. What each one needs:

| kernel (file) | today | nt columns |
|---|---|---|
| `k_nm_init` (nemochonk.hip) | 1 block a stream row, 1 token | grid (rows, nt); the embedding rows nt apart |
| `read_hc` (`k_nm_read` + norm + q8_1) | grid (1, 1) | grid (1, nt): `xa_`/`aq8_` nt rows; the MoE's read (`xb_`, `bq8_`) the same |
| `mv_q8_quad` (gdp q,k,v,gate) | nt = 1 | the signature already takes `int nt = 1`; the four outputs nt rows apart |
| `k_nm_gdp_mix` (conv, gates, recurrence, norm, q8 in one launch, grid barrier G) | one token; writes `S().ssm` and `S().convs` | **deferred** (N3): the recurrence holds S in registers over nt columns and writes nothing; saves the per-column k, v, g, beta and the raw qkv rows |
| `k_nm_gdp` (the unfused recurrence) | grid H | `k_nm_gdp_p`/`k_nm_gdp_p2` (already the chunk recurrence, state in registers over P) with a save/deferred mode |
| `k_nm_attn` (dense causal attention + KV store + the q8_1 of the output) | grid HQR_, `p = nm_step_1(g_nm_step.pos)` | two kernels: the KV store of all nt rows first (`k_nm_kv_store1` with a grid over nt, Qwen4's rule: every column's row written before any is read), then the attention with a column axis — `q + c * HQR_*HD`, `p + c`, keys 0 .. p + c, grid (HQR_, nt) or Qwen4's `AttnBTab` + `k_attn_split_b` shape if the key count is chunked |
| `k_nm_kv_store1` | one row at `g_nm_step.pos` | grid nt: row `pos + c` |
| `nm_idx_dec`: `k_nm_idx_kln1`, `k_nm_idx_qln`, `indexer.attn_k` / `attn_q_b` / `proj` matvecs | one token | grid nt for the two layer-norm kernels (rows `pos + c`); the matvecs nt |
| `k_nm_idx_score1<true>` (n = pos + 1 keys; grid (n_ctx + 1)/256, fixed) | reads the step | a grid axis over c; column c has `pos + c + 1` keys — the score blocks of a shorter column exit (Qwen4 pads the grid to the pass's largest) or the kernel reads `n = pos + c + 1` from the step |
| `k_nm_idx_topk<true>` | 1 block, 1024 | grid nt (a block a column), `ldsc`, the selection stride; the fixed grid `ITK_ + 1` covers every column |
| `k_nm_attn_sel_ds` / `k_nm_attn_sel_dm` | grid (HQR_, NS) and HQR_ | grid (HQR_, NS, nt) and (HQR_, nt); per column the selection base and the key count |
| `k_nm_shexp<Q8_0>` (shared expert, grid barrier) | reads `aq8_` (1 row), writes `mid8_`, `ou2_ + E` | grid barrier over nt columns: `aq8_` rows nt, `mid8_` nt rows, `ou2_` is `[nt][2][E]` |
| `k_nm_route` | 1 block 32 threads, NE logits + the latent | grid nt; `moe_ids_`/`moe_w_` become `[nt][NZ]` |
| `k_nm_experts<MXFP4>` (routed experts, grid barrier) | NZ experts of one token | per column its own NZ experts: the item list is nt * NZ, the group/sum per column (Qwen4 fuses the router into `k_q4_router` and the experts into `k_q4_gu` / `k_q4_down` with nt) |
| matvecs via `mv()` / `mv_wo_hc` | nt = 1 | nt (mv_q8 already dispatches 2/3/4/8-column kernels when the type's scratch allows: `mv_v4_max`, `q8_nt_mask`) |
| pair sums `S().comm->sum` | (NE + L) or 2E floats | nt rows: one exchange a layer with nt * count floats (Qwen4's `rs_ksum(nt)`, `k_ts_sum` with nt rows) |
| `head()` | `k_nm_read` (1 row) + `mv_q8(lm(), nt = 1)` -> `logits_` | `k_nm_read` grid (1, nt) -> nt h rows (`h_n(i)`); `mv_q8(lm(), ..., nt)` -> nt logits rows (`logits_n(i)`) |

Buffers to grow to nt rows: `xa_`, `xb_`, `aq8_`, `bq8_`, `qk_`, `kd_`, `vd_`, `ao_`, `ao8_`, `qkv_`, `galpha_`,
`gbeta_`, `gg_`, `gdp_`, `gdp8_`, `mid_`, `mid8_`, `ou2_`, `lat_`, `lat8_`, `up10_`, `up10_8_`, `dn10_`, `glat_`,
`moe_logits_`, `moe_ids_`, `moe_w_`, `idxk1_`, `idxqn_`, `idxqn8_`, `idxq_`, `idxw_`, `idxs_`, `idxsel_`, `idxpart_`,
`xf_`, `xf8_`, `logits_` (nt x n_vocab / 2 rows a rank). Sizes at nt = 8 and E = 4096, ctx 64K: a few MB a card, the
logits rows 8 x 131072 x 4 = 4 MB a rank. `NmStepD` gains the pass's first row and its column count (the position
of column c is `pos + c`; the decode kernels keep reading `g_nm_step`).

`nm_run_side(s, r, nt)` and `nm_graph_key`: the key mixes nt (as Qwen4's `mode | n << 4 | var << 12`) and the padded
grid bucket (`idx_score1`: the largest column's key count, as `G.nblk`); the pair sums' sequence numbers are per
column-count, so a graph's `bar_d` / `seq_d` / `xseq_d` are recorded per key (already how `NmGraphs` works: one
`bar_d`, `seq_d` a graph — they become per key). `pass_n` writes the embedding rows of all nt tokens to the first
side (one H2D copy of nt x E), runs `nm_step_write` with `pos = n_past_`, then per side `nm_run_side(s, r, nt)`.

**As built (step 2b, `G9_FWDN_TEST=1` passes and is deterministic over 3000 repeats).** The kernel table above is a
wish list; what the verify actually needed was less, because a column must be decode's arithmetic bit for bit:

- `nm_nt_` (1 = decode) with `pass_n(toks, n)` / `pass_impl`, and the kernels taking a template column count
  (`k_nm_gdp_mix<NT>`, `k_nm_ffn<NT>`, `nm_rg_mv_nt` / `nm_rg_mvf_nt` for the row-group matvecs) or a grid axis over
  the columns (`k_nm_kv_store_m`, `k_nm_attn_nt`, `k_nm_idx_score1_m` / `k_nm_idx_topk_m`, `k_nm_attn_sel_ds/dm`,
  `k_nm_read`, `k_nm_write`, `k_nm_init_n`, `head`). `mv_q8_pair` / `mv_q8_quad` take nt with an output stride,
  `sum_nt` / `sum_hc_nt` exchange an nt * n flat vector in one launch.
- the buffers are `[nt][capacity]` rows (every q8 buffer `nt` rows of `capacity/32` blocks), the exchange planes are
  `NMX_CAP = 64 * NM_MTP_K` floats a block slot (the phase-1 row-group partials of all nt columns in one exchange),
  and the graphs are keyed on `nm_nt_` (the barrier and sequence advances recorded per key).
- `k_nm_gdp_mix<NT>` loops the columns inside its three barrier phases: the conv window advances a column a step in
  the same thread, the recurrence keeps `m[32]` in registers across the columns (column c + 1 starts from column c's
  state), the alpha/beta rows, the l2norms, the gates and the output norms take a column loop each.
- `k_nm_ffn<NT>` loops the columns in every phase; phase 4 keeps a *column's own* full/tail split (its tail halves
  meet in the block-0 plane, `glat` the temp), so a column's sums are the decode's.
- measured: 4 columns **27.6 ms** (a=2..4; 31 on the first call) against 4 decodes 44.5 ms = 1.6x; the verify's rows
  (5.3 ms) and the commit (0.6 - 0.8 ms) are unchanged. Per-column cost is 6.9 ms against 11.1 for a decode: the
  weight traffic is shared, the grid barriers (6 a layer in the MoE, 3 in the mixer) and the exchanges are not.
- **where the 27.6 ms is (G9_NM_PROF on the server, graphs off so launch cost is in it; `nmprof`: verify pass =
  read 2.79, mixer 10.48, write 0.42, ffn 14.50, init 0.22)** against decode's 16.4 ms (read 2.57, mixer 7.05,
  write 0.43, ffn 6.14): **mixer 1.49x, ffn 2.36x, read 1.09x**. The routed experts must be read 4x (each column
  its own 10 of 512 experts: E[shared] = 1 - (1 - 1/512)^40 ~ 7 %, i.e. ~1.5 of 40 - **sharing the MXFP4 expert
  weights across columns is not worth building**). What is left above the bandwidth bound is the MoE's non-expert
  part (its shared phases + the 8 grid barriers a layer, ~4 ms) and the mixer's serial column loop (its
  recurrence/conv/norm, 4x in 12 of 56 blocks, ~3 ms) - the next N1-lever if the verify is the bottleneck again
  (after N4 / the draft-side flags).

Two bugs the bit-identity test caught (both would have been invisible in a timing benchmark):

1. **the nt = 1 router's staged activation overflowed the new shared size**: the fused kernel's `yints` (the staging
   words a column) had dropped the original `yneed`'s `E/NG` term, so the decode's `nm_rg_mvf` staged 1536 floats
   into 864 (writing past the block's dynamic shared memory). Deterministic but wrong: the decode's router logits
   differed from the verify's. `yints` now takes the `K1` router term for nt = 1 and only the q8 activations for
   nt > 1 (where the router reads x directly).
2. **the folded hyper-connection write read peer data it had not waited for**: `k_nm_ts_sum`'s `st` branch
   (`sum_hc_nt`) looped the columns inside the block's share (`e4 = E/4` a column) while the exchange above wrote
   `mine` flat over nt * E/4 - blocks 0..2 read what the peer's blocks 3..15 had written, with only their own flags
   waited (a ~1 % flake in `G9_FWDN_FLAKY`: 4 of 400 passes, the corrupted layer's state and everything after it).
   The branch now uses the same flat partition as the exchange (and for nt = 1 it is the same partition as before).

Both are worth remembering for N4 / N5: a column loop inside a block must not cross the exchange's block partition,
and any shared staging size has to be derived from the same units as the kernel's own loops.

3. **the verify at the selection (pos >= 2048) picked one other key in the top-k**: `G9_FWDN_WARM=2100` (the whole
   test run at base 2103, past `idx_topk` = 2048) failed on the 4th column's row only (262 143 of 262 144 logits,
   max |d| 0.211) and its state, deterministically, while columns 0..2 were exact. The probe (`nm_seldbg`) showed
   the query, the weights and the hidden state exact, the indexer's *key projection* (`indexer.attn_k`, N = 128)
   differing by a few 1e-5, and every attention layer's top-k therefore swapping one near-tied key. Cause: `mv()`
   kept decode's split-K for small-N matrices (`mv_splits = min(16, nsb / S)`: 12 for that one) but forced `ks = 1`
   at nt > 1, so the columns summed the superblocks in one chain where a decode sums 12 partials and combines them in
   order. `mv()` now runs the split-K path a column (the same kernel, ks and `k_nm_combine`) whenever `mv_splits > 1`
   (only that matrix; 8 attention layers, 2 tiny launches a column) — `G9_FWDN_TEST=1 G9_FWDN_WARM=2100` and 3000
   now PASS bit-exactly, and the dense pass is unchanged (27.5 ms for 4 columns, 0 of 1000 flaky).

### N2. The verify = `forward_n` + `logits_n` + `commit`

- `void Nemochonk::forward_n(const int32_t * toks, int n)` (n <= 8): `pass_n(toks, n)` without advancing
  `n_past_`, state untouched (N3); it leaves n h rows and n logits rows on the home side's cards, read back by
  `h_n(i)` and `logits_n(i)` (device pointers, as Qwen4's `hbuf_` / `logits_` rows).
- `void Nemochonk::commit(int a)`: the GDP commit (N3), then `n_past_ += a`, `mtp_n_`/`mtp_dpos_` handling, the
  draft's rows kept as they are.
- Delete `mtp_rows`, `pf_head_`/`head` (the head skip), `mtp_chunk_h`, and the server's rerun path. `mtp_read_h`
  stays only if the prompt's pairs keep using it (N4 replaces it: the pairs' h rows come from `forward_n`'s `h_n(i)`
  and, for the prompt, the prefill chunk's h rows).
- The verify's numerics become decode's: greedy MTP text equals plain decode, which we do not have today
  (`--check-pf` 0.0016 – 0.0039 KLD against decode 0.000874; the MTP reply drifts past ~50 tokens).

**As built (step 2a, `G9_FWDN_TEST=1` passes for a = 1..4).** The verify is the decode pass run once a column, so
its rows and its state are decode's *by construction* (no new kernels, no per-column tables yet):

- `forward_n(toks, n)`: `state_save_vram()` (the snapshot the commit comes back to), then for each column
  `n_past_ = base + i; nm_col_ = i; pass(toks[i])`, then per rank one `k_nm_read` of the column's output-normed h
  row into `xf_` row `i` (`h_n(i)`), then one n-column `mv_q8` of the vocabulary (`logits_n(i)`, the head itself
  skipped in the pass by `nm_no_head_`). `n_past_` is not advanced: `commit(a)` sets it.
- the state advances over the columns as decode's would; `run_gdp` hands the mixer `A.ksv = ksav[il] + col * (E + D)`
  and the mixer saves the column's `xa` and pre-conv qkv row for the re-run (`col` from `g_nm_step`, section 6).
- `commit(a)`: `state_restore_vram()`, then an a-column re-run of the recurrent layers' mixers (`gdp_mix_run`, no
  `nm_seq_alloc` needed: the barrier targets stay relative to the last pass's base), `n_past_ = base + a`.
  Measured 0.4 / 0.6 / 0.9 / 1.2 ms for a = 1..4.
- `logits_rows(k)` (the pinned rows), `mtp_h_from_xf(j)` (the accepted row's h into `ht_`), the server cycle switched
  to `forward_n` + `logits_rows` + `accept` + `commit(j + 1)` + `mtp_h_from_xf(j)`.
- Cost of not having N1 yet: the verify is n decode passes (46.1 ms at n = 4, i.e. 11.5 ms a column, the decode's
  own rate) instead of the amortised ~15 ms the column-count kernels would give. 2b is the whole of that gap.

### N3. The deferred GDP state and `commit(a)`

Qwen4's `layer_gdn_n` + `k_gdn_commit` cannot be copied piece for piece (their GDN head is a different kernel
layout), but the contract carries over:

1. The verify's GDP mixer (`k_nm_gdp_mix` / the unfused set) **writes no state**: `S().ssm[il]` and
   `S().convs[il]` are read, not written. The recurrence runs over nt columns with the state in registers
   (`k_nm_gdp_p2` already does this for a chunk: `float m[RPL]` over the chunk's tokens, the store at the end is
   what comes out), and each column's per-step inputs are saved: `k` (normalised), `v`, `g` (the decay), `beta` and
   the raw (pre-conv) qkv row for the conv window. Sizes: one `qkv` row a column (D floats) + g/beta, per layer:
   <= 8 x (D + 4 H) x 4 bytes a layer, a few MB over 40 layers — a per-slot buffer a layer, `T.gsav[il]`, as
   `T.ssn[il]` is today.
2. `commit(a)` runs one kernel a card over the recurrent layers, `kNmGdpCommit<...>` on a table (state, conv, the
   saved rows — Qwen4's `GdnCommitL`): for each layer, take the pre-chunk state, run the recurrence for `a`
   columns from the saved k / v / g / beta (the same lane order and the same math as the mixer's recurrence, so the
   state equals what `a` decodes would leave), write it; then shift the conv window by the `a` saved raw qkv rows
   (the 4-tap window of `k_nm_conv`: read the state's window, shift in the rows, write).
3. What is saved must be what the recurrence consumed: the post-`k_nm_gates` `gg_` (decay, `decay_min` applied) and
   `gbeta_` (the sigmoid), and the post-conv, post-norm k / v rows — not the raw alpha / beta rows.
4. `state_save_vram` / `state_restore_vram` stay for checkpoints and prefix reuse but leave the cycle. The
   snapshot's write of `T.ssn/csn` stays useful if a cycle must be abandoned (an error path, `m.reset()`).

Cost: the commit is a launch a card over the recurrent layers — 40 layers x 1 kernel + the state's read/write
(30 MB) — ~0.5 – 1.5 ms, against 60 – 93 ms for the rerun.

### N4. The draft head over n pairs

`Nemochonk::mtp(const float * h, const int32_t * toks, int n, int pos0, bool want_logits, const float * embd)`
replaces `mtp_step`'s one-pair shape (keep `mtp_step` as the `n = 1` path inside it):

- the draft layer is the verify's layer path at `il = c_.n_layer`: `eh_proj` over n columns (`mv_q8` for n <= 8, the
  GEMM past that — Qwen4's `ehc = n <= NMAX ? mv_cols_ : mnb_`), its attention over n columns on its own KV rows at
  `pos0 .. pos0 + n - 1` (the draft's `T.kvk[n_layer]`, `T.idxv[n_layer]`), its MoE over n columns, the residual's
  last row = `mtp_h()`, and (want_logits) `shared_head_norm` + the lm head with the `mtp.vocab` row view for the
  last pair (or all pairs: `mtp_nlog()` rows).
- Priming: `mtp_prime(toks, P, pos0)` calls `mtp(h rows of the chunk, toks, P, pos0, false)` **once a chunk** —
  the prompt goes from 0.82 ms a token to a chunk of columns (419 ms -> ~2 ms for 512 tokens, and the same for
  every later `prefill` chunk).
- The pairs of the *consumed* tokens: after `forward_n`, the slot keeps `(h_n(0..a), d[0..a-1], nxt)` and the next
  cycle's first call is `mtp(ph, pt, np, n_past - np + 1, true)` — the verify pass's h rows with the consumed
  tokens, i.e. the draft's KV rows for generated positions get the trunk's h (they hold the draft's own h today,
  item 3 of section 1). The extra drafts still chain one pair at a time from `mtp_h()`.
- `mtp_vocab` / `mtp_nlog()` / `mtp_topk` (done) place the draft's head at 1.13 ms for 32768 ids (from 2.12); for
  the pairs the same row view applies to the last row.

**N4 as built** (`Nemochonk::mtp`, the server's pairs):

1. `const float * Nemochonk::mtp(int hsrc, int hrow, const int32_t * toks, int n, int pos0, bool want_logits,
   const float * embd)` — the draft layer (`il = c_.n_layer`) at `nt = n`: one `mtp_ranks` spawn, the step written
   once (`v.pos = pos0`, `v.bar`, `v.xseq` of the pass's own block, `v.seq` a rank), `n` rows of `nextn.enorm` /
   `hnorm` (`k_nm_norm` grid (1, n)), `eh_ = [e_i ; hh_i]` a column (2 D2D copies a column), `eh_proj` at nt, the
   layer's attention (`run_attn`), `res_ = x_ + out_`, the norms, the MoE (`run_moe`) and, for the last row,
   `nextn.shared_head_norm` + the lm head (`mtp.head.weight` view, 1 row). `hsrc` -1: the trunk's `xf_` rows
   (`hrow + i`, the verify's h rows), 0: `ht_`, 1: the draft's own `h_`, 2+: `hr_ + i*E`. `embd` avoids the embed
   read (`mtp_prime` passes the chunk's embeddings).
2. The draft layer's MoE is the **fused** kernel: `mffn_ok(il)` no longer returns false for `il >= n_layer` and
   `run_moe_fused` sets `nohc` for it — no hyper-connection read / write (`k_nm_ffn` phase 0 skipped, phase 7 adds
   the update into `A.out_res` = the residual `res_` the server's callback puts in the `thread_local
   nm_ffn_res`). It is one buffer **a rank thread** (`mtp_ranks` runs rank 0 on the caller's thread and rank 1 on a
   spawned one): a plain member was shared and rank 1 read it after rank 0 had cleared it ("the draft layer's fused
   MoE needs a residual buffer"). `mtp_step` goes through the same path (its unfused `ou2_` adds stay for `!fused`).
3. `mtp_prime(toks, P, pos0)`: `mtp(..., n = min(NM_MTP_K, P - i), pos0 + i, false)` a chunk — the prompt's draft
   KV rows in chunks of up to 8 columns. **A 1696-token prompt: 4.13 s, 410 tok/s prefill** (was ~307: the 0.82 ms
   a token priming was 1.4 s of it), and a 512-token chunk's priming is ~2 ms.
4. The server's pairs: `pt[NM_MTP_K + 1]` / `np` = the last cycle's **committed** tokens (its accepted drafts and the
   bonus) with the verify's h rows 0 .. np-1: `m.mtp(-1, 0, pt, np, n0 + 1, true)` — pair i = (h(n0 + i), the token
   at n0 + i + 1) — then `d[0]` from the logits it left, `d[1..]` chained (`mtp_step`); `np = 0` after a plain
   `decode` (its pass rewrites `xf_`), `G9_MTP_PAIRS=0` restores the chained steps alone. `nm_seq_alloc` reserves
   the draft layer's own exchange numbers (`5 * (n_layer + 1)`).
5. Measured (K = 3, `G9_MTP_TRACE=1`, 5 boards): the draft **6.6 - 7.4 ms** a cycle = `pairs(n)` **2.5 ms** for
   n = 1 .. 4 (0.6 ms a column) + **4.2 ms** for the two chained `mtp_step`s (2.1 ms each). The pairs therefore
   replace one 2.1 ms step with 2.5 ms — the draft phase is unchanged, and the pair's win is the priming and the
   draft's KV rows (the trunk's h instead of the draft's own). Acceptance **1.35 - 1.87** a cycle, replies
   byte-identical to `--mtp 0`. **Flagged**: the draft phase is now 2 chained steps of 2.1 ms for ~0.6 ms of work
   each — the per-step cost is launches + the `mtp_ranks` spawn + the syncs (the 4.3 #2 item), not the arithmetic;
   `G9_NM_MTP_SYNC=1` showed embed 0.5, `eh_proj` 0.3, attn 0.3, residual 0.2, moe 0.4, h 0.1 ms a step.

**N4b / N4c as built** (priming cheap, the verify's attention):

1. **Priming needs only the draft's KV rows.** `mtp(..., kv_only)`: `eh_proj` → `attn_norm` → the `attn_k` / `attn_v`
   projections (`mv_q8_pair`) → `k_nm_kv_store_m` → the indexer's key (`indexer.attn_k` + `k_nm_idx_kln`), and nothing
   else. No attention output, no `attn_q` / `attn_output`, no residual, no MoE, no `shared_head_norm`, no head — the
   draft's own h is never read (the consumed pairs feed it the trunk's h rows), so a primed draft h would be dead
   work. 54 pair calls a 426-token chunk went from **255 ms to 6 - 9 ms**.
2. **The chunk's embeddings once**: `NmMtp::emb_` (P rows) filled by a host loop + one async copy a rank, and
   `mtp(..., emb_off)` reads them (the per-call `embed_row` + pinned-stage event sync is what kept the host behind
   the GPU).
3. **One host thread**: `G9_NM_MTP_SEQ=1` (default) runs the two ranks' bodies one after the other (the two rank
   threads of `mtp_ranks` contend on the launch path). `G9_NM_MTP_SEQ=0` restores the threads.
4. **`k_nm_attn_ntc<CG>`**: a block takes a head and a group of CG columns, so a key row and a value row are read
   once for the group (the verify's nt columns paid nt times the KV traffic). A column's arithmetic is unchanged
   (its keys w, w + 8, ... in that order, the same 8-warp merge) → bit-identical. **CG = 2**: CG = 4 halved the grid
   (HQR_ blocks over ~60 CUs: the verify went 29 -> 47 ms at 1900 keys), CG = 2 keeps the parallelism and halves the
   reads.
5. Measured: a 1705-token prompt **554 tok/s** prefill (priming off 566), 5901 tokens **572 tok/s**; the verify
   + rows at 5901 keys **30.6 ms** (enq 23.0) vs 29.2 at 28 keys (it was 33.7 at 1900 keys with the per-column
   kernel); decode 75.7 / 73.1 / 63.2 tok/s on the three short prompts (unchanged), 64.8 at 5900 keys (was 41 - 57
   at 1700); acceptance unchanged (1.87 / 1.73 / 1.35 short, 1.28 - 1.52 long).

### N5. The server cycle (NmEngine, g9-server.cpp)

    ph_, pt_: the pending pairs (device h rows, tokens)                        # Qwen4's S.ph / S.pt
    np = pt_.size(); m.mtp(ph_, pt_.data(), np, n_past - np + 1, true)         # one call: the consumed pairs
    d[0] = draft top-1 (mtp_vocab + mtp_topk, 0.06 ms); d[k] from m.mtp(m.mtp_h(), &d[k-1], 1, n_past + k, true)
    m.forward_n([y, d...], K + 1)                                              # the verify, nt columns
    per row i: topk_rows(logits_n(i), V, K + 1, K_s, ...) -> the sampler's own draw -> accept  (settle's shape)
    m.commit(j + 1);  emit;  ph_ = m.h_n(0) (j + 1 rows); pt_ = d[0..j-1] + bonus
    no state_save_vram / state_restore_vram, no rerun, no mtp_rows, no fetch() after the cycle

The accept rule stays ours (the sampler's own draw per row, `draw_row`/`sample_now`), and `cur_` stays the tokens
the state holds. `--mtp D`, `G9_MTP_DEPTH`, `G9_MTP_TRACE` keep their meaning; add the gap rule (draft k + 1 only
while draft k's top-1 leads its top-2 by >= G, Qwen4's AdaptiveStop / our head files' `ruby.mtp.gap`) if the
accept-per-draft telemetry says it pays.

**N5 as built** (`g9-server.cpp`):

1. **The depth is the lever, not the draft's overhead.** Measured on the same build (5 boards, `--draft-vocab 32768`,
   `G9_MTP_TRACE=1`): a verify *column* costs ~6 ms (enq 21.8 for 4 columns, the rows 5.2 fixed), a draft step
   2.1 - 2.3 ms (its head 1.1 of that), and the marginal draft is accepted ~0.6 times. So K = 3 spends 2 x 6 + 2 x
   2.2 ms on ~1.2 tokens:

   | depth | short prompts (108 / 150 / 40 tokens) | 1705-token prompt + 200 tokens |
   |---|---|---|
   | `--mtp 0` (plain decode) | 67.3 - 70.4 | — |
   | `--mtp 1` | **79.4 / 82.0 / 79.8** | **62.9** |
   | `--mtp 2` | 79.6 / 76.5 / 78.7 | — |
   | `--mtp 3` | 75.7 / 73.1 / 63.2 | 54 - 57 |

   A cycle at K = 1: draft 2.6, verify + rows 18.9 (enq 13.8), commit 0.3 = 21.8 ms for 1.8 tokens.
2. **The gap rule** (Qwen4's AdaptiveStop): `nm_draft_top` / `nm_draft_top_now` read the top-2 (`mtp_topk(2, ...)`:
   `mtp_topk` already took K up to 64, so the margin is free) and the cycle stops the chain while the last draft's
   top-1 leads its top-2 by less than `G9_MTP_GAP` (unset: off). `--mtp 3 G9_MTP_GAP=1e9` reproduces `--mtp 1`
   exactly (61 / 82 / 23 cycles, 0.77 / 0.80 / 0.74 accepted, 79.0 / 82.2 / 79.5 tok/s, the same replies), which is
   the check of the path.
3. **Not the fix, measured**: the `mtp_ranks` spawns (4.3 #2) — running the two ranks' bodies on one thread
   (as N4b did for `mtp`'s priming loop) left the chained steps at 4.3 - 5.4 ms for 2: the spawn is not the 2.1 ms,
   the step is (head 1.1 ms + layer ~0.6 ms + the top-2 read back).

### What is left after N6b (the cycle at `--mtp 1`: 21 ms for 1.8 tokens = 82 - 85 tok/s)

| part | ms | where the time goes |
|---|---|---|
| draft (one pair) | 2.3 - 2.6 | the draft layer at nt = 1 + its head over 32768 ids (~1 ms of it: `--draft-vocab`) |
| verify + rows (2 columns) | 18.5 | **fixed 7.8** + **5.3 a column** (enq 13.5, the tail after the enqueue 5.0) |
| commit | 0.1 | the mixer over the accepted columns |
| accept | 0.0 | the device top-K rows |

1. **The verify's marginal column: 5.3 ms, of which the MoE (`k_nm_ffn`) ~2.8 and the mixer
   (`k_nm_gdp_mix`) ~1.1** (N1's 4-column profile: ffn 14.50 against decode's 6.14, mixer 10.48 against
   7.05). A column's *new weights* are 10 experts of 512 — ~40 MB, 0.1 ms of bandwidth — so the cost is the fused
   kernel's occupancy at nt columns (6 grid barriers a layer, the expert items of the nt columns in the same
   blocks), not the traffic. Qwen4's number for the same step: 1 column 8.94 ms, 2 columns 10.32 (+1.4). **This is
   the biggest single item left: ~4 ms of a 21 ms cycle (~20 %).**
2. **The verify's fixed 7.8 ms** is decode's own cost (mixer 7.05, ffn 6.14 at nt = 1): N1's own headroom — the
   28 MoE layers' 6 barriers and the 32 mixer layers' 3.
3. **The draft head** at `--draft-vocab 32768`: ~1 ms of the 2.4 ms draft. Lower values trade acceptance for time
   (8192 would be ~0.2 ms); worth a sweep at K = 1.
4. **The trunk head at nt = 2**: `mv_q8` over 262 144 x 3072 (402 MB a card). Check that the 2-column kernel reads
   the weights once (`G9_V4_SPILL_LOG`): the doc's mtp_rows numbers showed ~2x traffic at nt = 4.
5. **The gap rule's default**: measured K = 1 best on the three short prompts (K = 2: 79.6 / 76.5 / 78.7); on
   repetitive text (long generations) a second draft pays more often, which is what `G9_MTP_GAP` is for. Needs a
   threshold sweep on a long reply before it becomes a default.
6. **The 4.3 #2 spawns** were measured and are not the cost (one host thread left the chained steps at 4.3 - 5.4 ms
   for 2): a draft step is its head plus the layer.

### N6. What goes away

`mtp_rows`, `lrows_`, `pf_head_`, the `head` flag's verify use (`prefill(..., head=false)` may stay for callers),
`mtp_chunk_h`, `mtp_read_h` (the pairs read the h rows off `h_n(i)`), the server's `snap_` field (already gone) and
the rerun branch, `pf_ng_ = 8` for the verify (the chunk path is back to prompt chunks only — `n <= 8` still takes
the matvec path there, that is fine for a prompt tail).

**N6 as built** (removals, no behaviour change):

- **`Nemochonk::prefill` lost its `head` and `defer_state` arguments** (and `pf_head_`, `pf_defer_`, `pf_step_`): the
  verify has been `forward_n` since 2a, so nothing ever passed `head = false` or `defer_state = true`.
- **The chunk-defer path** (G20): `NmSlot::gsv` (its `NM_MTP_K x (2D + H + SR*H)` buffer a GDP layer a card),
  `commit(a)`'s second branch (the one that replayed a deferred chunk from saved rows, now a throw: `commit` needs a
  `forward_n` pass), `k_nm_conv_p`'s `wst` argument use, `k_nm_gdp_p2<..., false>`, `run_gdp_pf`'s `def` / `sv`
  saves, `k_nm_idx_kln<true>`'s prefill call, `k_nm_kv_store_p<true>`, `k_nm_attn_p<true>`.
- **The verify's old row path**: `mtp_rows`, `mtp_chunk_h`, `mtp_h_row` (`logits_rows` and its `lrows_` stay: a
  grammar / logprobs sampler still takes the whole rows; `mtp_read_h` stays — `mtp_prime` reads the chunk's h rows),
  and the bench blocks in `g9-mtptest` that timed them (`G9_MTP_DEFER_TEST`, the defer + commit bench, `mtp_rows`).
- **The G21 prefill graph capture**: `pf_graph_side`, `nm_pf_graph_key`, and the record/replay wrapper in
  `prefill_rank` (it only ever captured the verify chunk's side bodies, which no longer go through `prefill`).
- Checked: all targets build; `G9_FWDN_TEST=1` PASS; the three greedy replies byte-identical to `--mtp 0`; decode
  79.4 / 81.9 / 80.0 at `--mtp 1`; a 1702-token prompt 510 tok/s prefill (kv-only priming intact).

**N6b as built** (the state commit, Qwen4's shape):

- `NmGdpArgs::nostate`: in the verify's pass (`nm_defer_ && nt > 1`) `k_nm_gdp_mix` keeps the state in the kernel — the
  conv window in registers over the columns (stored only when `!nostate`) and the `ssm` rows written only when
  `!nostate`. The columns' arithmetic is unchanged (the same float order): the rows and the state after `commit(a)`
  are still bit-identical to decode (`G9_FWDN_TEST=1` PASS, a = 1..4, both the nt path and the `G9_NM_NT=0` fallback).
- `forward_n` no longer snapshots and `commit(a)` no longer restores: the state the pass read is still there, so
  `commit(a)` = the mixer over the `a` accepted columns from the saved `ksav` rows (xa + pre-conv qkv), one launch a
  layer. The `ssn`/`csn` buffers (30 MB a card, 360 MB over the 12) are allocated lazily and only the
  one-column-a-pass fallback takes the snapshot.
- Worth: commit 0.3 - 0.4 -> **0.1 ms** a cycle in the server (0.6 - 0.8 -> 0.4 - 0.5 in the bench), the verify's
  columns 28.6 - 28.9 -> 28.1 - 28.4 ms (the mixer no longer writes the state), decode **82.3 / 84.8 / 82.5** tok/s
  (79.4 / 81.9 / 80.0), and the snapshot VRAM back.

## 5. Order of work, and what each step is worth

| step | change | expected |
|---|---|---|
| 0 (done) | `state_save_vram`, `set_mtp_vocab`/`mtp_topk`, `pf_head_` | snapshot 8.3 -> 0.06 ms; draft step 2.12 -> 1.13 ms at 32768 |
| 1 = N3 + N5's rerun removal | deferred GDP + `commit(a)`; the verify stays a prefill chunk for now | the rerun (60 – 93 ms, 60 % of cycles) -> ~1 ms; a cycle ~129 -> ~84 ms, i.e. ~1.5x the present rate (~18 – 20 tok/s) |
| 2a (done) = N2 | `forward_n`/`logits_n`/`logits_rows`/`commit(a)`; the verify is decode's own kernels | the verify 105 -> 51.4 ms for 4 rows (46.1 the columns = 4 decodes, 5.3 the rows); a cycle ~84 -> ~61 ms; **42.8 tok/s** |
| 2b (done) = N1 | nt columns *inside* the decode kernels; the per-column tables; graphs keyed on nt | the verify 46.1 -> **27.6 ms** for 4 columns (not the ~15 ms estimated: the column loops amortise the weight loads, not the grid barriers and the exchanges, and the MoE phases run the decode's 6 barriers a layer once for nt columns); a cycle ~53 -> **35.7 ms** = **78.3 tok/s** (plain decode 70) |
| 3 (done) = N4 | `mtp(pairs)`: the draft layer with n columns; prompt chunks; the consumed pairs | the priming a chunk: a 1696-token prompt **410 tok/s** prefill (was ~307, 419 -> ~2 ms a 512-chunk); the draft **6.6 - 7.4 ms** (pairs 2.5 for 1-4 columns + 2 steps 4.2) — **not** the ~3.4 estimated, the 2 chained steps stay; the draft's KV rows from the trunk's h; 76.5 / 73.5 / 63.9 tok/s (unchanged) |
| 4 = N5 tail + the flags | the server at the settle shape, the gap rule; the rows' copy (4.3 #8), `mtp_ranks`' spawns (4.3 #2) | a cycle ~23 ms (verify 15 + draft pairs 3.4 + commit 1 + accept 2.4): at today's acceptance ~65 - 70 tok/s, i.e. parity with the 67.4 baseline; Qwen4's rate (2.42 tokens a cycle) would put it well above |

Step 1 and 2 are independent; step 2 is the bulk of the work (about 20 kernels and the per-column tables).

Two things to fix while at it:
- **the head's nt path is not amortised**: `mtp_rows` costs 3.8 / 8.3 / 15.6 ms for k = 1 / 4 / 8 rows, i.e.
  ~2x the weight traffic at nt = 4 (and ~2x at nt = 8) instead of the ~1x a column-count kernel should take.
  `mv_q8`'s nt dispatch (`mv_q4kn` 2..8, `mv_wide_n`, the 2/3/4/8-column kernels gated by `q8_nt_mask`'s scratch
  limit, `mv_v4_max`) is the first place to look: `G9_V4_SPILL_LOG=1` prints the type's mask; a 4-column launch
  that reads the output matrix once would make the verify's head ~4 ms for 4 rows, as Qwen4's is
  (`mv(q4_lm(f_), xn_, E, logits_, nt)` in the pass; 1.44 ms more for the second column).
- **the pair sums at nt columns**: `S().comm->sum` is a (NE + L) / 2E exchange a layer; at nt columns it is nt times
  the bytes. Qwen4's `rs_ksum(nt)` and `k_ts_sum` already take nt rows; ours must too, and the exchange sequence
  per layer must be per column-count (a graph key).

### 4.1 What the verify's time actually is (G22, measured)

`G9_NM_NOSUM=1` (the chunk path's pair sums skipped) takes the verify chunk from **105 ms to 36 ms** at P=4, and
P=1 96.8 -> 28.7, P=8 118.8 -> 48.3. So:

| the verify chunk (P=4, bench) | ms |
|---|---|
| everything (plain) | 105 |
| everything but the pair sums | 36 |
| with the side bodies recorded as graphs (G21) | 98 (host enqueue 55 -> 0.1 a side) |
| the sums' share, both ranks in lockstep (`G9_NM_PF_RANK=1`: 58.2 ms each) | ~68 |

The chunk path all-reduces five vectors a layer over the pair's P2P plane (`sum` in `mv_pf` for `attn_output`,
three in `run_moe_pf`: the router + latent-down partial, the latent up, and the MoE's 2E output): 224 KB a rank a
layer at P=4, ~9 MB a chunk, 128 sum calls (22 / 21 / 21 / 21 / 18 / 25 a side, `G9_NM_PF_GRAPH=1` counts them).
Crossing them as fp16 (G22: the threshold lowered from 65536 to 2048 floats) **changed nothing**, and the device
counters (`g_nm_wsum`, block 0 of each sum: 58 us a kernel, 32 us of it the spin) do not add up to 68 ms either:
the cost is in the exchange's own phases (the plane write / fence) or in blocks the counters do not cover. Next
thing to measure there: the sum kernel's entry-to-exit time per block, and whether the *peer's* card (the
laggard/leader) shows the wait.

This reshapes the plan: the chunk path exchanges whole activations because its kernels are unfused (the sum of a
matmul's column halves lands in a separate kernel); the decode path's `k_nm_ffn` exchanges only row-group partials
(a few KB a layer) inside its fused kernel — and that is why decode is 11 ms with the same 40 layers. **N1 is not
just the numerics fix, it is the sums fix.**

### 4.2 The rig's slow board (found while measuring the verify)

The per-layer `G9_NM_PF_TRACE` of a chunk is flat across the sides except **the board of cards 10, 11**: at P = 4 its
8 layers take 45.8 ms where the other five boards' layers take 9 – 14 ms (3x a layer); at P = 128, 132.5 against
61 – 82 ms (1.5x). It follows the *cards* and not the side: with `G9_SPLIT` swapping cards 10,11 into the middle
(side 4), that side is the slow one (35.8 ms at P=4) and the new home side is fast (12.2 ms). Temps are equal
(28 – 48 C), every link is x16 Gen3, so it looks like the two devices' launch / doorbell latency rather than
bandwidth (the gap is 3x on small launches, 1.5x on big ones).

What it costs: the trunk's layers on that board are ~31 ms of a P=4 verify chunk (45.8 vs the ~14.2 those layers
would take on a fast board).

**It is the board, not the split** — a V340 is one card with two dies, so the two slow devices are always the two
halves of the same board (with its own PCIe uplink, a bifurcated x8/x8 riser) and travel together in any
`G9_SPLIT`: that is why the slowness "followed the cards". Nothing in the software fixes it; the usable answer is
to not schedule that board:

| 5 pairs (`0,1;2,3;4,5;6,7;8,9:8,16,24,32`), ctx 64K, mtp 3 | weights a die | VRAM in use a die (of 8.57 GB) |
|---|---|---|
| 0,1 layers 0-7 | 3.82 GB | 5.69 GB |
| 2,3 layers 8-15 | 6.38 GB | 8.17 GB (0.40 free) |
| 4,5 layers 16-23 | 5.49 GB | 7.31 GB |
| 6,7 layers 24-31 | 5.50 GB | 7.26 GB |
| 8,9 layers 32-39 + head + draft | 5.12 + 0.91 GB | 8.07 GB (0.50 free) |

The model is 53.38 GB (40 layers: 8 attention, 32 GDP, 28 MoE; 512 experts top-10, embd 3072, vocab 262144), so 5
boards carry ~5.4 GB of weights a die. Loaded and served: **44.0 tok/s** against 42.8 on 6 boards (1.65 drafts
accepted a cycle), i.e. the +20 % weights a die is paid back by dropping the slow board (the 3x was a chunk-width
number; the verify is `forward_n` now, so the gain is the small one). Cards 10, 11 sit at ~10 MB.

The ceiling: the cut is lopsided (7.64 GB of weights a side for 0-7 against 12.76 for 8-15) and two pairs keep
0.4-0.5 GB free, so this cut tops out around **~200K ctx**. Balanced it would be ~5.4 GB a die -> ~2.3 GB free ->
~1M ctx. The first rebalanced attempt (`10,11;2,3;4,5;6,7;8,9;0,1:3,12,21,30,39`) died with
`HSA_STATUS_ERROR_MEMORY_FAULT` at the first chunk; its first side had layers 0-2, i.e. **no attention layer at
all** (attention blocks are 3 7 12 17 22 27 32 36), so the suspect is a side without attention in the KV / indexer
allocation or in the fit check's `na`. That is software, and 4.3 #10 tracks it.

### 4.3 Flags found on the way (each is a small item, to follow while the big ones are done)

1. **`mtp_rows` re-reads the h rows** — **moot after step 2a**: `forward_n` keeps the columns' h rows in `xf_`
   (`h_n(i)`) and `mtp_h_from_xf(j)` copies one row into `ht_` (no `k_nm_read`, no second read). `mtp_rows` itself
   is only the chunk path's now: N6 deletes it with the chunk-defer machinery.
2. **`mtp_ranks` spawns a thread a call.** A cycle calls it 4 times now (3 draft steps + `commit`), so still ~4
   spawns: the draft is 6.9 ms in the server against 3 x 1.13 ms in the bench, commit 0.6 ms against 1.2 ms there.
   A persistent rank-1 worker (a queue, as `Qwen35`'s `ts_run`), or one sync a chain, is worth ~3 ms a cycle.
3. **`mtp_rows` syncs per rank** — **moot after step 2a**: `logits_rows(k)` enqueues both ranks' copies, then
   waits once (as `state_save` does).
4. **The snapshot buffers are live again** (step 2a): `T.ssn` / `T.csn` (30 MB a card, 360 MB over the 12 cards)
   are `forward_n`'s snapshot and `commit(a)`'s restore, every cycle. If VRAM gets tight (8.6 GB a card, 5.6 in use
   now) they are the first thing to trade back.
5. **The trace's split misled** — fixed: `G9_MTP_TRACE` now prints `verify+rows` and the enqueue in brackets.
6. **`G9_NM_PF_GRAPH` (trace) / `G9_NM_PF_RANK` (a chunk's ms a rank) / `nm_sum_stats`** (the sums' cycles: kernels,
   wait, kernel windows) are in: the G21 / G22 diagnostics.
7. **The verify chunk's graph covered the dense range only** (`pos + P <= idx_topk` = 2048) — **moot after step
   2a**: the verify is the decode pass, and decode's graphs already key on `idx_on_ && n_past_ >= ITK_` and run the
   fixed-grid selection kernels (`k_nm_idx_score1<true>`, `k_nm_idx_topk<true>`, `k_nm_attn_sel_ds/dm`), so the
   verify's columns are covered past 2048 as decode is. **Checked in 2b** (`G9_FWDN_WARM=2100`: the whole run at
   base 2103) and it failed until `mv()` kept decode's split-K for the small-N matrices: `indexer.attn_k` (N = 128)
   is split 12 ways by a decode, and the nt path's `ks = 1` rounded its sums differently, which swapped one near-tied
   key in every layer's top-k (only the last column's row, max |d| 0.211). Same class of gotcha as (b): a column
   must be the decode's *kernels and split*, not merely the same math.

8. **The verify's logit rows** — **done**: `logits_rows_topk(k, K, ids, vals)` runs the device top-K of each row
   (`k_nm_topk<4>` twice a row a rank, as `mtp_topk`), both halves merged on the host, and the server's cycle uses it
   whenever the sampler is a top-K one (`tkK = smp.topk_needed()`: greedy -> 1, top_k <= 64 -> top_k; the whole rows
   stay for a grammar, logprobs or a wide sampler), as the Qwen35 path does with `topk_rows`. Cycle: verify+rows
   51.4 -> 45.4 ms, accept 2.4 -> 0.0, 44.0 -> **50.1 tok/s**.
9. **The chunk-defer path is now dead weight** (step 1's `prefill(..., defer_state)` + `NmSlot::gsv` +
   `k_nm_gdp_p2<..., WST=false>` + `commit`'s chunk branch): the server's verify is `forward_n`, so only
   `G9_MTP_DEFER_TEST` exercises it. It is N6's to remove. Its recurrence is `k_nm_gdp_p2`'s (DPP sums, not the decode
   mixer's lane order), so it is bit-identical to a plain chunk of the same tokens and not to `a` decodes — which was
   the point when the verify was a chunk, and is why the decode-path commit must not reuse it.
   `G9_MTP_DEFER_TEST` now passes for a = 3, 4 and **fails for a = 1, 2** (116 of 128 state regions, max |d| 0.31):
   the test compares a deferred `P = 4` chunk's `commit(a)` with a plain chunk of `a` tokens, and since G22 the pair
   sums cross in fp16 only above 2048 floats a rank (`N * P`; the GDP output's `N = 768`: a = 1, 2 are 768 / 1536 →
   fp32, a = 3, 4 → fp16). Not a regression of the code, a broken premise of the test — and both sides of it are
   chunk-path numbers, none is decode's.
10. **A rebalanced `G9_SPLIT` (after the MTP work, not before)** — lower priority by decision: the verify's time
    is the thing to buy first, and the 5-board layout works as it is at ~200K ctx. What it would buy: balanced
    weights a die (5.4 GB against today's 3.82 / 6.38), so ~2.3 GB free a die and ~1M ctx on 5 boards; and it is
    the only way to use all 6 boards with the slow one carrying fewer, cheaper layers. The blocker is the
    `HSA_STATUS_ERROR_MEMORY_FAULT` of the one attempt (4.2): the cut gave a side with no attention layer (0-2),
    which is the first thing to look at in the KV / indexer allocation and the fit check (`na`); a cut that keeps
    an attention layer on every side (e.g. `9,17,25,32` on 5 boards, or `7,13,19,25,31,36` on 6) has not been
    tried. Until then: 5 boards, `G9_SPLIT='0,1;2,3;4,5;6,7;8,9:8,16,24,32'`.

11. **The verify's marginal column** (the cycle at `--mtp 1` is draft 2.4 + verify 17.8 - 18.4 (N6c) + commit 0.1 =
    21 ms for 1.8 tokens; 83 - 86 tok/s): **measured in-kernel** with `G9_NM_FTS=40 G9_NM_FTS_IL=8` (a MoE layer, nt = 2, both
    ranks of a side): **184 us a layer** = p0 6.8 (hc read) | p1 36.6 (shared up, router, latent down) | p2 21.9
    (route, shared down) | **p3 30.4 (experts up, barrier wait 11.7)** | **p4 41.3 (experts down)** | **p56 18.5
    (single block: weighted sum, exchange, norm)** | p7 11.6 (latent up) — 28 layers = 5.2 ms, and the rest of the
    18.8 ms is the 32 mixers, the 8 attention layers and the head.
    - The expert phases (72 us) are **traffic-bound**: 2 columns x 10 experts x 2 matrices x (768 x 4096) MXFP4 over
      the pair's two ranks = ~35 MB a card a layer -> 245 GB/s (the card's peak is ~350 - 400). The marginal column's
      expert cost is unavoidable except by sharing experts across columns (~7 % overlap -> dropped, section 3.1).
    - The rest of the kernel is **not** bandwidth-bound: a decode token's traffic is ~1.6 - 2 GB over 14.2 ms =
      ~130 GB/s. So the fixed part (7.8 ms) and the mixer's marginal column (1.1) are latency / occupancy: the 28
      MoE layers' 6 grid barriers (~19 us of barrier wait a layer) and the 32 mixer layers' 3.
    - **`p56` was one block for every column** (18.5 us = 10 % of the layer): **fixed (N6c)** — a column a block
      (blocks 0 .. nt-1), the exchange a column's own flag slot, the arithmetic unchanged.
    Qwen4's same step: 1 column 8.94 ms, 2 columns 10.32 (+1.4).
12. **The verify's fixed 7.8 ms is decode's own cost** (mixer 7.05 + ffn 6.14 at nt = 1): the 28 MoE layers' 6 grid
    barriers a layer and the 32 mixer layers' 3 are what N1 amortised but never removed.
12b. **The verify's graphs do replay** (`G9_NM_GRAPH_TRACE=1`, new): each side's body is recorded once (~1 ms a
    side) and replayed after; the 13.5 - 13.8 ms "enq" in `G9_MTP_TRACE` is not the host — it is the four per-side
    `hipStreamSynchronize` of the hop in `pass_rank_n`, i.e. real GPU time, so the 18.8 ms is the GPU's own. The hop
    itself (3E x n floats D2H + H2D a side, 147 KB at nt = 2) is ~0.7 ms of the pass and could be a device-to-device
    copy where the cards can see each other (pairs can: `G9_RS_P2P`), if the pass is ever reworked.
13. **The draft head's vocabulary — CLOSED by measurement**: `--draft-vocab 8192` against 32768 gives the same
    draft (2.2 - 2.6 ms) and the same acceptance (0.74 a cycle on the 40-token prompt): decode 82.2 / 84.4 against
    82.3 / 84.8. The draft step is its layer (eh_proj, attention, the fused MoE), not the head: 32768 ids of a
    Q8_0 row view a rank is ~53 MB, ~0.2 ms.
14. **The trunk head at nt = 2 — CLOSED**: `mv_q8` at nt = 2 takes `dispatch_q8<2>` (`q8_nt_mask` = 0x11E: 2, 3, 4
    and 8 columns allowed), which reads the output matrix once for both columns.
15. **The gap rule's default** (`G9_MTP_GAP`, unset = off): K = 1 wins on the three short prompts (K = 2: 79.6 /
    76.5 / 78.7), but on repetitive text a second draft is accepted more often. A threshold sweep on a long reply
    is what would make it a default.

16. **`p56` parallelised (N6c, done)** — `k_nm_ffn`'s phase 5+6 (the experts' weighted sum, the latent's exchange with
    the peer, the routed rmsnorm + q8_1) was one block for every column (18.5 us of a 184 us layer at nt = 2 = 10 %).
    Now blocks 0 .. nt-1 take a column each: the column's latent goes in the kind-1 plane at `c * L`, its own flag slot
    `nm_xfoff(1, sq + 1, c)`, and the sum / norm keep the thread mapping they had (j = tid + k*T). Bit-identical
    (`G9_FWDN_TEST=1` PASS: rows 0 of 1 048 576, state 0 of 31.6 M). Worth: the 4-column verify 28.4 -> **27.3 - 27.6
    ms**, the nt = 2 verify + rows 18.5 -> **17.8 - 18.4**, decode at `--mtp 1` **83.4 / 85.9 / 83.6** (was 82.3 /
    84.8 / 82.5).
17. **The depth again, on the N6b + N6c build** (flag 15): **K = 1 still wins everywhere measured** — `--mtp 1`
    83.4 / 85.9 / 83.6 on the three short prompts and **63.1** on the 1705-token prompt + 200 tokens; `--mtp 2`
    82.9 / 79.7 / 82.8 and **58.9**. K = 2 offers a second draft that is accepted 0.94 - 1.41 times a cycle but
    costs a third verify column (~4.5 ms) plus a chained step (2.2 ms) for ~0.5 more tokens. The gap rule
    (`G9_MTP_GAP`) stays the way to take a second draft only where it is certain.

## 6. Risks and gotchas

- **Bit-identity is the point, and it is per kernel.** Qwen4's decode_batch comment says it plainly: the
  multi-column kernels must give each column the same sums as one column (the lane order and the reduction tree of
  `k_nm_gdp_p2`/`k_nm_attn`/the fused experts at nt > 1 against nt = 1). Validate with a KLD/`--check-n`-style
  comparison of MTP-off decode against the verify's rows at a fixed prompt before trusting the greedy text.
- **A recorded graph freezes everything the host passes it, including the *node kinds*.** The verify's per-column
  rows (`ksav`) were first written by three `hipMemcpyAsync` D2D calls inside `run_gdp`. They are captured as copy
  nodes of the decode graph, so their destination (`ksav + nm_col_ * per`) is frozen at capture: every replay wrote
  column 0's row. The symptom was exactly confusing: `commit(1)` bit-identical, `commit(4)` 29 M bytes off. The
  column has to be a *card* value: `NmStepD` gained `col` (written by `nm_step_write` a column) and the mixer saves
  the row itself (`NmGdpArgs::ksv`, the base pointer is the same for every column, so it can be a kernel argument).
  The same rule applies to anything else per-column inside a side body: the selections, the per-column tables.
- **The graph keys and the host counters.** `NmGraphs` advances `bar_next_`/`seq` from what the capture advanced;
  at nt columns the advance differs per nt (more sums a layer), so the recorded deltas are per key. The exchange
  sequence bases are handed out by `nm_seq_alloc` before both ranks enqueue — both ranks must take the same key.
- **One `pass` = one rank a thread, and the callback's state must be a thread's.** `mtp_ranks` runs rank 0 on the
  caller's thread and rank 1 on a worker: anything the callback sets and reads across its own calls (the draft's
  residual `nm_ffn_res`) is `thread_local`. A member was read as null -> a throw on rank 1.
- **Two ranks, one thread each.** `pass_rank` runs rank 0 on the caller's thread and rank 1 on a worker, per side;
  the column tables (`NmStepD`, the per-column selections) live on the card: the worker must write its own copy.
- **`k_nm_read`'s h rows and the pairs.** The pairs of a chunk need the h rows of the *previous* chunk's last token
  (the `hpend_` shift): `mtp_prime` in the prefill path takes them from `ht_` today; in the new `forward_n` shape
  the rows are `h_n(i)` of the pass itself and the shift is the server's (`ph_`/`pt_` as Qwen4's `S.ph`/`S.pt`).
- **The draft's weights are split on the home-side pair** (`mtp_w_`, one a rank: experts by rows, attn_output by
  columns, eh_proj mirrored). The nt-column kernels must keep those splits (the draft layer's `M()/V()` already
  do).
- **The draft's MoE router at nt columns**: 8 experts a column of 512; the fused `k_nm_experts` grid barrier is
  sized for NZ experts (`units = max(NZ*(FR/64), NZ*(L/64))`, at most one block a CU); at nt columns the grid is
  nt * NZ units — watch `gmax` (48 – 64 blocks here) against the card's CU count: the barrier needs every block
  resident. Qwen4 splits this into `k_q4_gu` / `k_q4_down` (no grid barrier).
- **`reset()`/error paths** must clear the saved per-column rows and the pair buffer, as they clear the states.
- **Do not put the draft step in a graph** (Qwen4 measured it slower: 211.3 -> 210.6 tok/s, 22 kernels); our draft
  step is 0.82 ms plain.

## 7. Knobs and instrumentation to carry over

Qwen4's switches, mapped to ours:

| Qwen4 | ours | what it does |
|---|---|---|
| `G9_MTP_BATCH` (`can_verify_batch`) | `G9_NM_COLS=0` | the verify falls back to the prefill chunk path (an A/B against the new `forward_n`) |
| `G9_GDN_COLS`, `G9_GDN_COLS=0` | `G9_NM_STATE_DEFER=0` | the GDP mixer may write the state again (only legal with the snapshot + rerun back on) |
| `G9_Q4_GRAPH` (`q4_graph_cols`) | `G9_NM_GRAPH` (exists), `G9_NM_GRAPH_COLS` | the most columns a graph serves; past it the pass runs plainly |
| `G9_VERIFY_N` | `G9_MTP_DEPTH` / `--mtp D` (exists) | drafts a cycle (our NV) |
| `G9_LOOKUP_FIRST` | none | we have no n-gram lookup path |

Benches to extend in `tools/g9-mtptest.cpp` (it has the `G9_MTP_BENCH` block today): `forward_n` against n = 1..8
and against `decode()` (bit-identity hash of the rows), `commit(a)` against a rerun's state (byte compare of
`state_regions`), the pair `mtp` at n = 1, 4, 32, 512 (ms a pair), `mtp_rows` removed.

In place since step 2a:

| knob | what it does |
|---|---|
| `G9_FWDN_TEST=1` (g9-mtptest) | the N1/N2 check: P decodes as the reference (rows + the state after each a), then `forward_n(P)`'s rows and its columns' state, then `commit(a)`'s state for a = 1..P, byte for byte, with the per-region breakdown and the timings |
| `G9_NM_COMMIT_TRACE=1` | prints every re-run launch of `commit(a)` (slot, layer, column, the saved row's address, `bar_next_` / `bar_base_`) |
| `nm_bar_err()` (API) | the fused kernels' barrier error flags: a timed-out grid barrier leaves one set; 0 is the only good value |
| `G9_MTP_TRACE=1` (server) | `draft (pairs n ms, steps ms) / verify+rows (enq) / accept / commit` ms a cycle |
| `G9_MTP_PAIRS=0` (server) | the chained `mtp_step`s only (the A/B of the consumed pairs) |

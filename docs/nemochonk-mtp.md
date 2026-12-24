# NemoChonk MTP (the draft head `blk.40`)

The head file `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (3.53 GB) carries one next-token block,
`blk.40.*`, trained as llama.cpp's `build_mtp` reads it. Everything in it besides that block
(`token_embd.weight`, `output.weight`) is byte-identical to the trunk's (`sha256` verified), so only the block
is loaded (~0.88 GB a rank on the home side pair).

The plan to bring this in line with Qwen4's MTP (multi-column verify, deferred state, batched draft pairs) is
`docs/nemochonk-mtp-qwen4.md`.

`--mtp D` (or `--mtp auto`, depth 3) on g9-server runs it; `--mtp-file F` picks the head file explicitly
(else the `mtp-*.gguf` next to the model), `G9_MTP_OFF=1` keeps the head loaded but off, `G9_MTP_DEPTH=D`
overrides the depth. MTP off is the default and the release path.

## The layer (`Nemochonk::mtp_step`, nemochonk.hip)

    e   = rms(embd(tok)) * nextn.enorm           h = rms(h_in) * nextn.hnorm
    x   = nextn.eh_proj [e; h]                   cur = rms(x) * attn_norm
    ao  = mqa(cur)   (16 q heads, 1 kv head, its own KV rows and indexer keys at the draft's own position)
    res = x + ao                                 cur = rms(res) * ffn_norm
    routed = rms(x) * ffn_pre_exp_norm           (the x BEFORE the attention, as llama's shortcut)
    moe = latent_up rms(experts(routed)) + down_shexp(relu2(up_shexp(cur)))
    h   = rms(res + moe) * nextn.shared_head_norm, logits = trunk's output matrix @ h

The draft layer is addressed as layer `c_.n_layer` (`= 40`): `M()/V()` read the head file's own `Weights`
(`mtp_w_`, one a home-side rank, split as that side's layers are: `ffn_up_exps` by rows, `ffn_down_exps` /
`attn_output` by columns, `nextn.eh_proj` mirrored), its KV and indexer rows are `T.kvk/kvv/idxk[40]`, and
`mr_run` reuses `run_attn` / `run_moe` with the hyper-connection reads / writes skipped. The draft's position is
`mtp_dpos_` (the attention kernels read `g_nm_step.pos`).

The numbers match a numpy reference of the same block (numpy in fp32, the engine's q8_1 activations):
`x` 2.3e-4 relative with the q8_1 input emulated, `k/v` 3e-2, `moe` 8.5e-2, and the top-1 of the draft's logits
the same (top-3 ids in the same order; the reference's own expert picks drift because its router input differs
by 3e-2).

`mtp_rows(k)` is the verify's head: the trunk's logits of the last chunk's `k` rows as a k-column `mv_q8` of the
output matrix (no dequantised copy of the vocabulary matrix, which would be 805 MB a card and does not fit next
to the draft layer's weights — that is why `G9_KLD`'s `all_logits` head is not used here).

The verify chunk runs with `prefill(..., state_defer = true)`: the GDP layers write **no** state and save the first
`NM_MTP_K` tokens' inputs (`NmSlot::gsv`: the post-conv packed rows, the raw rows for the conv window, the decays
and the betas). `commit(a)` then advances the state by the accepted prefix's `a` tokens — `k_nm_gdp_p2` /
`k_nm_gdp_p` over the saved rows from the untouched state plus `k_nm_conv_commit` for the window — 0.3 ms a cycle,
so there is no snapshot and no rerun (measured: the state after a deferred 4-token chunk + `commit(a)` is
byte-identical to a plain chunk of `a` tokens, `g9-mtptest` `G9_MTP_DEFER_TEST=1`). `state_save/state_restore`
(30 MB, pinned host RAM, ~8 ms) remain for checkpoints and prefix reuse.

## The cycle (g9-server, NmEngine::generate)

    y = the sampler's draw from the current logits (position n_past - 1)
    d[0] = draft(y, n_past, h = the trunk's h at n_past - 1)
    d[k] = draft(d[k-1], n_past + k, h = the draft's own)          K- 1 more
    prefill([y, d...], K + 1, no head, state_defer); rows = mtp_rows(K + 1)
    j = how many drafts hold: draw from row i; the first row whose draw is not d[i] ends it (that draw is the next token)
    commit(j + 1)                  the GDP state advances by the accepted prefix (no state_restore, no rerun)
    if j < K: mtp_chunk_h(j + 1)   row j's h is the next cycle's first draft input
    emit d[0..j-1] and the row-j draw; the next cycle starts from row j
    cur_ keeps the tokens the state holds, so prefix reuse and the checkpoints stay exact

Sampled (`--temp > 0`) and greedy both use the sampler's own draw per row, so the accept rule is exact for any
temperature, top-k / top-p / min_p, penalties and grammars: a row is accepted only when the trunk's sampler at
that row draws the draft, exactly as plain decode would.

The prompt's own draft rows are written by `prefill` (`mtp_prime`: the chunk's h rows via the trunk's head read,
then a draft step a position, head off). `G9_NM_MTP_PRIME=0` leaves them and the draft then attends only to the
rows its own steps write.

## Measured (12× V340, G9_SPLIT="0,1;2,3;4,5;6,7;8,9;10,11:8,14,20,26,32", ctx 64K)

| | |
|---|---|
| acceptance | 1.35 – 1.84 of 3 drafts a cycle |
| g9-server decode | **20.4 – 24.4 tok/s with MTP** (commit path, draft vocab 32768, verify chunk graphed), 67.4 – 67.7 tok/s without |
| draft: 3 steps | 6.9 ms a cycle (2.3 ms a step in the server; the bench says 1.13 ms with the head) |
| verify chunk (4 tokens) | ~105 ms, of which the **pair sums ~68 ms** (`G9_NM_NOSUM=1`: 36 ms; the launches, now graphed, ~5 ms) |
| mtp_rows(4) | 8.4 ms; mtp_rows(1) 3.9 ms; mtp_rows(8) 15.6 ms |
| commit(j + 1) | **0.3 ms** (was: state_restore + a ~60 – 93 ms rerun chunk) |

The verify chunk's launches are recorded per (slot, rank, side, P) as graphs (G21: `pf_step_`, the three kernels
that held a position on the host read `g_nm_step`, the replay advances the sums' sequence by the recorded delta):
record 1.4 – 6.4 ms, replay 0.0 – 0.1 ms of host a side — worth ~5 ms of the chunk, because the chunk is not
launch-bound after all. With `G9_NM_NOSUM=1` the chunk takes 36 ms of the 105: **the pair all-reduces are its
cost** (128 sums a chunk, 5 a layer: `attn_output`, the MoE's router + latent, the latent up, the MoE out; each
moves P x the activation vector — 224 KB a layer a rank — over the pair's uncached P2P plane). The two ranks are in
lockstep (58.2 ms each, `G9_NM_PF_RANK=1`), the sums' own fp16 crossing changed nothing, and the per-sum device
windows (block 0 of one card) read ~58 us... see docs/nemochonk-mtp-qwen4.md, section 4.1 for what is open.

**MTP is still slower than plain decode on this rig and this model** (19 – 23 against 67), by the verify's chunk
path now that the rerun is gone. The blockers, in order:

0. **The pair sums** are the first blocker now (see below and section 4.1 of the plan doc): 68 ms of the 105 ms chunk.
1. (measured before G21) the **small-chunk `prefill` path is launch-bound**: `G9_NM_NOMV=1` (every matvec skipped) still says
   P=1 83.5 ms, P=4 86.5 ms, P=8 90.1 ms, while `decode()`'s own non-matvec time is 5.7 ms a token. The chunk
   path issues ~37 kernels a layer (~1500 a chunk) with no recorded graph, ~56 µs a launch here; the decode path
   replays a captured graph (G14) per side. The matvec work itself is only 19 ms of the 105 ms a 4-token chunk
   takes (ctx 4096: P=1 96.9, P=2 100.3, P=4 105.2, P=8 119.5, P=16 359.6 — P > 8 switches to the 512-column
   GEMMs, which only pays from ~128 tokens: P=512 1023.7 ms = 2.0 ms/token).
2. **What a batched verify can amortise is small here.** Per token the active weights are ~half MoE experts
   (8 of 512 selected: at P=4 there is no sharing between the four tokens, so the expert traffic is 4×) and,
   separately, the 262144-row output matrix (805 MB, 428 MB a card) which buys one logits row a token in either
   path. The bench's own numbers: the matvec work of a 4-token chunk is 18.5 ms (4.6 ms a token, of which the
   head 8.4 ms) against 6.2 ms a token for decode — a 1.35× on the trunk's own work, before any cycle overhead.
3. **Per-cycle overheads** that a small batch cannot hide: the draft steps 6.3 ms, the snapshot 8.3 ms, the head
   rows 8.4 ms, and a rerun of the accepted prefix (~60 ms today) in the 60 % of cycles with a rejection.
4. The verify's rows come from the **chunk path, whose numerics differ from the decode path** by the same margin
   the prefill path always has (`--check-pf` KLD 0.0016–0.0039 against decode's 0.000874), so a greedy MTP reply
   is not token-for-token the decode reply past ~50 tokens (the two agree on the first tokens and then pick
   differently where the logits are close). Qwen4 keeps this by making `decode_batch` bit-for-bit decode's own
   columns; a NemoChonk verify that keeps greedy text identical would need the same (a batched form of the fused
   decode kernels).

What would make it pay, in cost order:

* `prefill` for `n <= 8` as a **recorded graph** per side and chunk width. The chunk kernels bake `pf_pos0_` into
  their arguments (`k_nm_kv_store_p`, `k_nm_attn_p`, `k_nm_idx_kln`, the indexer selection), so they would first
  have to read the position off `g_nm_step` as the decode kernels do; the pair sums already carry `seq_base`
  through the step. That removes ~80 ms of the verify's 105.
* the verify's `head_pf` (the last row's logits, 3.9 ms) is not needed when `mtp_rows` computes every row;
* `state_save` enqueued before the draft steps (they only touch the home side's cards) so its 8 ms hides behind
  the 6.3 ms of drafting;
* a reduced draft vocabulary (`--draft-vocab`): the draft's head matvec is half of its 2.1 ms step.

## Knobs

| | |
|---|---|
| `G9_MTP_OFF=1` | load the head, run plain decode |
| `G9_MTP_DEPTH=D` | drafts a cycle (1..7, overrides `--mtp`) |
| `G9_MTP_TRACE=1` | a line a cycle: draft / snapshot / verify / rows / accept / rerun ms and j |
| `G9_NM_MTP_PRIME=0` | no draft rows for the prompt |
| `G9_NM_MTP_TRACE=1` | the draft step's pair sum counts and boot bar, the priming chunk |
| `G9_NM_MTP_SYNC=1` | a sync a draft phase (debug) |
| `G9_NM_MTP_DUMP=dir` | the draft's KV rows and the chunk's h rows on disk |
| `g9-mtptest MODEL MTPFILE toks --ctx N [--steps K]` | the draft layer's top-8 logits a step, `G9_MTP_BENCH=1`: the chunk path against P, decode, the draft step, `mtp_rows`, `state_save`, and `G9_MTP_DEFER_TEST=1`: a deferred chunk + `commit(a)` against a plain chunk of a tokens (the state byte compare) |

## Known issue

`g9-mtptest` exits with `free(): invalid size` after its destructors ran (the replies and the dumps are
correct). Not yet traced; the server has not shown it (it is killed, not closed).

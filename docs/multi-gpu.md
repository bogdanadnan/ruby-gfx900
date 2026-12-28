# Two GPUs

Ruby can run one model across two cards in two ways, or put a whole copy on each ([`--cards`](#the-whole-model-on-each-card---cards-opt-in)).
All are switched on with an environment variable; with Docker, pass it with `-e` (the container sees every card by default).

| | Layer split (`G9_SPLIT`) | Row split (`G9_RSPLIT`) | Tensor split (`G9_TSPLIT`) |
|---|---|---|---|
| How | Card A holds the first layers, card B the rest and head | Both cards split routed experts, heads, KV, and output projections | Every layer is cut in half across both cards |
| Models | Qwen3.8-27B, Qwen4-35B-A3B | **Qwen4-35B-A3B** (primary dual-MI25 mode) | **Muse Glimmer 1.5 30B**, **Qwen3.8-27B** |
| Replies | Byte-identical to one card | Bit-identical to solo across 1–4 slots (`G9_RS_KO=0` matches 1-card) | KLD within release bound; graphs bit-identical |
| Two 16 GB cards | Works (`G9_SPLIT=1,0`) | **Recommended for Qwen4** (`G9_RSPLIT=0,1 G9_KV_HOST=1`, 196K ctx) | **Recommended for Glimmer 1.5 & Qwen3.8-27B** (`G9_TSPLIT=0,1`) |
| Separate drafter | `--mtp-file` | `--mtp-file` and `--dflash` | `--dflash-file` (Muse Glimmer 1.5); built-in MTP (Qwen3.8-27B) |
| Check fit first | `G9_SPLIT=1,0 g9-info MODEL --fit gpu` | `G9_RSPLIT=0,1 G9_KV_HOST=1 g9-info MODEL --fit gpu` | `G9_TSPLIT=0,1 g9-info MODEL --fit gpu` |

## Layer split

```
docker run ... -e G9_SPLIT=1,0 ...          # card 1 holds the first layers, card 0 the rest; Ruby picks where to cut
docker run ... -e G9_SPLIT=1,0:22 ...       # or say where: layers 0-21 on card 1
```

- `G9_SPLIT=far,home[:K]`: `home` holds the output head and the layers from `K` on. Without `K`, Ruby fits the cut to
  the free memory of both cards.
- `G9_VRAM_LIMIT_GB=16` caps every card at 16 GB (to plan for, or test, 16 GB cards on bigger ones).
- With two or more requests at once, both cards work at the same time (two groups of requests in flight);
  `G9_SPLIT_PIPE=0` turns that off. Prefill of long prompts also keeps both cards busy.
- No peer-to-peer copies between the cards: state goes through host memory, so it works on boards where one card has a
  small (16 GB) BAR.
- More than two cards: `G9_SPLIT=d0,d1[,d2...][:K0,K1...]`, a side a card, the cuts the first layer of sides 1 .. n-1.
- **Hybrid, a pair of dies a side:** `G9_SPLIT=d0,d1;e0,e1[:K0,...]` takes the two dies of one board as one side: each
  side splits every matrix by its rows (the row split's scheme: half the expert rows, half the attention and GDN
  heads, the head) and the layer ranges are split between the pairs. Qwen4-35B-A3B UD-Q4_K_XL on four pairs of V340
  dies (8.6 GB a die, 24.7 GB of weights + the 11.5 GB n-gram table in host RAM): 86-88 tok/s decode and 183 tok/s
  prefill against 62-63 tok/s for the same model on the four dies layer-split. The row split sums `attn_output` /
  `ssm_out` halves (`G9_RS_KO`, the Qwen4 default), so replies are close to one card's, not byte-identical.
- With the sides on different PSU groups the hop is ordered by the cards (a cross-card `hipStreamWaitEvent`) and a
  chunk's side 0 runs while the previous chunk's last side is still on its way (`Qwen35::hop_host`, `G9_HOP_HOST`):
  Qwen4-35B-A3B on `0,1;4,5;8,9`, `--pp 8192` **1272 -> 3096 tok/s** prefill (a 5233-token prompt 984 -> 2029), the
  same greedy reply. Two sides in one group keep the host-ordered hop, one side at a time: two boards of a PSU group
  at once at prefill power kill it (the old `0,1;2,3;4,5` server layout had sides 0 and 1 in group 0-3).
- The fit sizes the hybrid honestly: a rank holds half the attention and GDN heads, so its KV cache and state are the
  halved config's (the row split's buffers and KV), and the cuts are chosen by weights **plus the KV rows of the
  context asked for** (at 256k that outweighs the weights). Qwen4-35B-A3B UD-Q4_K_XL on four V340 pairs, 8.6 GB a
  die: --ctx 262144 needs 5.6-6.5 GB a card and passes, the most that fits is 754k; 3,067-token prefill 837 tok/s,
  decode 87 tok/s.
- The row split's MoE kernels (`k_ffn`, `k_ffm`) synchronise with a grid barrier over all `RS_G = 64` work-groups, so
  every work-group must be resident: 128 VGPRs allow one 512-work-item work-group a CU. A 56-CU Vega 10 die (Radeon
  Pro V340) launches 56 blocks, and below 64 blocks the MoE runs `k_ffn` (grid-independent) instead of `k_ffm`
  (whose block pairs cover the 32 row groups two each). `G9_RS_FFM` overrides the choice. The three block numbers of
  a card are printed once at load. `tools/g9-rsffn-fixture.cpp` measures one MoE launch alone (grid, columns, both
  kernels): 64.9 us (k_ffn) / 89.7 us (k_ffm) at 56 blocks, c=1.

Measured on two MI50 32 GB, 2026-12-09, same session, cool cards, current power cap. Qwen4-35B-A3B UD-Q4_K_XL:

| | One card | Layer split |
|---|---|---|
| Prefill, 4,096 tokens | 1,574 tok/s | 2,320 tok/s |
| Decode, one chat, MTP 1 | 151.6 tok/s | 144.2 tok/s |
| Server, 8 requests at once (total) | 276 tok/s | 423 tok/s |

Qwen3.8-27B UD-IQ3_XXS:

| | One card | Layer split | Tensor split |
|---|---|---|---|
| Prefill, 4,096 tokens | 347 tok/s | 504 tok/s | 446 tok/s |
| Decode, one chat, MTP 1 | 55.7 tok/s | 57.2 tok/s | 74.7 tok/s |
| Decode, one chat, no MTP | 39.7 tok/s | 39.0 tok/s | 57.1 tok/s |
| Server, 4 requests at once (total) | 91.7 tok/s | 101.6 tok/s | 105.7 tok/s |

A single chat does not get faster: each token still passes every layer one after the other. The split pays off for
long prompts, for several chats at once and for models or contexts that do not fit one card.

## Muse Glimmer 1.5

The PR's engine carries its own two-card tensor split (`G9_TSPLIT=a,b`: half the heads and the FFN width a card, the
lm head on card a), and the layer split and the hybrid work on it the same way as on Qwen4.

- Muse-Glimmer-1.5-30B UD-Q4_K_XL (15.7 GB) does **not** fit two 8.6 GB dies: card a needs 9.7 GB with a minimal
  context (its half 7.8 GB plus the 0.76 GB lm head) and 8.6 GB is free. Four dies hold 3.5 - 4.0 GB of weights each.
- Layer split, four V340 dies (`G9_SPLIT=0,1,2,3`, cuts chosen by the fit: 14/27/40): prefill 47-49 tok/s, decode
  12 tok/s. Replies are byte-identical across cut layouts (12/25/38 against 14/27/40).
- Hybrid, two pairs (`G9_SPLIT="0,1;2,3"`, a tensor split inside each side, P2P all-reduce): prefill 71 tok/s, decode
  15 tok/s, and the same text as the plain layer split.
- The layer split hops the residual stream through pinned host memory at every cut, so decode does not speed up (the
  cards take turns); the hybrid is where the speed is.
- The residual (and the taps, `hop_taps`) hop through pinned host memory; who orders the two copies across a cut is
  `gl_pipe()`, the pass pipeline, on by default when every side's cards sit in a different PSU group (`G9_GL_PIPE=0/1`
  forces it off / on). **On**: the hop uses a cross-card `hipStreamWaitEvent` and a pass does not drain the home side,
  so a chunk's side 0 runs while the previous chunk's last side (its layers, the head, the argmax) is still on its
  way; the hops (the residual's and the taps') order everything the two share. **Off**: the host orders the copies
  (`hipEventSynchronize`) and a pass drains the home side's stream first - the previous pass ended on the home card
  and nothing syncs between passes, so without the drain the next pass's layer 0 ran on another card while that tail
  was still in flight (long prefills on four sides hung at the first cut without it; a two-card tensor split never did,
  there the tail and the next chunk share one stream).
- The prefill GEMMs are rocBLAS fp16 with a Tensile solution per shape. A sweep of `rocblas_gemm_ex_get_solutions`
  over the per-rank shapes at nt 1024 (NN and NT candidates, 88 + 63 solutions) showed the hard-coded 603980426 is
  refused for all four (so the code fell back to the library's pick) and that one solution, -603980235, wins the NT
  branch the three wide shapes take: attn q/k/v/gate 4.28 -> 4.01 ms, ffn gate+up 18.54 -> 17.33, ffn down 9.47 ->
  9.12; Wo's own NN pick (1.90 ms) is the best (a table in `gl_nt_sol`, `gemm.hip`). `--pp 8192` on `0,1;4,5;8,9`:
  **670 -> 721 tok/s** (+7.6 %), `--check-pf` 4804 positions PASS (mean KLD 0.001714, max 0.0979, top-1 97.9 %).
- Prefill, `G9_SPLIT="0,1;4,5"`, `--pp 8192`: **299 -> 513 tok/s** without the drafter (2 of 2 runs), **273 -> 478**
  with DFlash-2's taps (`--pp 16384`: 490); a single 512-token chunk has nothing to overlap and is unchanged (308).
  `--check-pf` over 4804 positions of 10 chunks gives the sequential schedule's numbers exactly (mean KLD 0.001652, max
  0.119398, top-1 98.0 %), and DFlash-2 decode the same greedy text (the GlDflCtl verify width moves with the timings,
  so the pass counts differ). 16 chunks x 3 passes with taps, and the 10-chunk check-pf, ran clean.
- The overlap is what the power rule bounds: a PSU feeds two boards (4 consecutive cards) and two of its boards at once
  at prefill power kill that group's SMU (measured on this rig), so the pipeline is on for layouts with one side a
  group (`0,1;4,5`, `0,1;4,5;8,9`) and off for the others (`0,1;2,3;4,5;6,7`).
- The Dec-25 wedge (`amdgpu: qcm fence wait loop timeout expired`, `unsuccessful queues preemption`, `device lost from
  bus`) was read as the hop's cross-card `hipStreamWaitEvent` and `bcefbbd` replaced it with host-ordered copies. It
  was not that: the same event-based hop runs a 16384-token prefill clean, and the drafter's pair merge
  (`hipStreamWaitEvent(st_, peer_->ev_r1_)`) has used one on every draft all along. The four-pair layout of that run
  had two pairs of one PSU group (0,1 with 2,3; 4,5 with 6,7) and no drain between passes, so two adjacent sides - a
  group's two boards - ran at once; the cards that fell off the bus were 4 and 5.
- On Muse Glimmer a side is a tensor-split pair (`d0,d1;e0,e1:K0,...`): a side of one card is refused.
- DFlash-2 works under a layer split and a hybrid. Its five taps are the target's residual rows entering layers 2, 14,
  26, 38 and 50, which on a 4-side hybrid live on four different cards: each side fills the slots of the tap layers it
  owns and hands them on at the cut through the same pinned hop the residual takes (`hop_taps`), so the home card ends
  the pass with all five, in the drafter's fc order. On a pair (`G9_SPLIT="0,1;..."`) the drafter itself is
  tensor-split across the home pair, like the model's layers (half its Q4_K weights a card, the two selector tables
  on both), and both cards get the same tap rows. It wants the `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` drafter; the
  Q8_0 one published next to the model is not loadable (its matrices are q8_0, the manifest wants Q4_K).
  The pair's candidate merge waits for the peer with a cross-card `hipStreamWaitEvent` (`peer_->ev_r1_`, inside the
  P2P pair). The all-reduce watchdog checks
  every side's comm, not only side 0's: on a hybrid a diverged pair on sides 1-3 used to go unnoticed.
- Measured on the four-card hybrid (`G9_SPLIT="0,1;2,3;4,5;6,7:13,26,39"`) with `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`:
  greedy decode **125 tok/s against 34.8** plain (`--temp 0`, one 96-token reply, the same text), 89 of 105 drafts kept
  (13.7 tokens a pass), the drafter 10.2 ms a draft; 0.97 GiB of the drafter on the home pair's first card and 792 MiB
  on its second (tensor split). `g9-info --fit gpu` with `G9_SPLIT` prints the sides and the drafter's share.

## The whole model on each card (`--cards`, opt-in)

```
docker run ... -e G9_CARDS=0,1 ...          # or --cards 0,1 on g9-server
```

Each card holds the whole model and half of the slots (`--slots 8`: 4 a card), so requests on different cards do not slow
each other down. A request runs on one card from start to end, and its reply is that card's reply. The server sends it
where it is expected to finish first: a chat stays on the card that still holds its last turn, unless that card is busy
enough that reading the prompt again on the other one is faster (`G9_CARDS_SHARE`).

- The model and the context have to fit one card: for two 16 GB cards, or a model over 32 GB, use the layer split.
- One chat alone runs at one card's speed, and so does reading one long prompt (the layer split reads it faster).
- Qwen3.8-27B and Qwen4-35B-A3B; only Qwen4 has been tested. Not together with `G9_SPLIT` or `G9_TSPLIT`.

## Row split (`G9_RSPLIT`, recommended for Qwen4-35B-A3B on dual 16 GiB `gfx900`)

```bash
docker run ... -e G9_RSPLIT=0,1 -e G9_KV_HOST=1 ...   # Qwen4-35B-A3B: both cards work on every token
```

Both cards run every layer together. Each card holds half the attention and GDN heads (and half the KV rows, host-KV ring/cache, and GDN state), half of each routed expert, and half of `attn_output` / `ssm_out` (`G9_RS_KO`, default on for MoE). On dual 16 GiB MI25s with 16 GiB ReBAR, symmetric P2P (`G9_RS_P2P=2`, default) writes partial sums directly into the peer's uncached VRAM; on OCuLink/x4 links or asymmetric BAR setups, pass `G9_RS_P2P=0` to route through pinned host memory.

- Works with the separate 12-07 MTP head (`--mtp-file`), `--dflash`, `G9_KV_HOST=1` (196K+ ctx), and 1–4 concurrent slots (`238–239 tok/s` aggregate with host-KV, `220–228 tok/s` with `q8_0` KV + MTP, bit-identical to solo replies).
- Check exact per-card room with `G9_RSPLIT=0,1 G9_KV_HOST=1 g9-info MODEL.gguf --fit gpu --mtp-file MTP.gguf --slots N`.
- Not together with `G9_SPLIT`, `G9_TSPLIT` or `--cards`.

## Tensor split (`G9_TSPLIT`, Muse Glimmer 1.5 30B & Qwen3.8-27B)

```bash
docker run ... -e G9_TSPLIT=0,1 ...                   # Muse Glimmer 1.5 30B (+ --dflash-file / --mmproj) or Qwen3.8-27B
```

Each card holds half of every layer (`glimmer_ts_slice` / `ts_slice`) and exchanges partial outputs via symmetric P2P (`G9_RS_P2P=2` default; `G9_RS_P2P=0` for host-memory fallback):

- **Muse Glimmer 1.5 30B (`UD-Q4_K_XL`):** fits comfortably on dual 16 GiB cards (`~7.5 GiB` weights/card, up to 1M training context checked by `G9_TSPLIT=0,1 g9-info MODEL.gguf --fit gpu --dflash-file DFLASH.gguf`), with tensor-split **DFlash-2** (`--dflash-file`), default-on HIP decode & draft graphs (`G9_GL_GRAPH=1`, `G9_DFL_GRAPH=1`), sliding-window ring + server checkpoints (`--sys-checkpoint`, `--edit-checkpoint`, `--chat-resume`), and **GPU ViT-G/14 vision** (`--mmproj`, `G9_VISION_GPU=1`).
- **Qwen3.8-27B (`UD-Q6_K`):** fits dual 16 GiB cards with up to `~103K` f16 KV or `~194K` `q8_0` KV (`G9_TSPLIT=0,1 g9-info MODEL.gguf --fit gpu`). Wave 12 adds grouped FP16 prefill (`G9_GEMM_KCG=1`, `315–324 tok/s` `pp2048`), auto-on packed FP16 MTP matvecs (`G9_MV_PK16`, `41–42 tok/s` `--mtp auto`), symmetric P2P (`+1.4%`), opt-in FlashAttention-2 prefill (`G9_PF_FA2=1`), and opt-in decode graphs (`G9_27B_GRAPH=1`).

**Not on Qwen4 in 2.0.** Ruby refuses `G9_TSPLIT` with Qwen4-35B-A3B. With two or more slots its replies differed from
solo replies (and with eight, requests failed), and with one slot it was slower than one card (MTP 1: 146.5 vs
151.6 tok/s), since Qwen4 reads only about 3 B parameters a token and the extra synchronisation outweighs the halved
reads. Use the layer split for Qwen4; what's planned is in [known issues](https://github.com/G0ldd1/ruby-gfx906/issues/24).

**16 GB cards:** use the layer split. It is the mode the release gate checks on two cards capped at 16 GB, its replies
match one card, and it fits Qwen4 UD-Q4_K_XL on two 16 GB cards. The tensor split is not available for Qwen4 and
has not been tested with 16 GB limits.

**PCIe link:** the layer split passes only a small activation between the cards at the cut, so a slower link barely
matters. A user report on 2 × Radeon Pro VII 16 GB at PCIe 3.0 x8 each (150 W) measured Qwen4-35B-A3B prefill at
2,116–2,141 tok/s on a 21k-token prompt, in the same range as PCIe 4.0 x16. Measure prefill with a warm page cache:
the first prompt after the model files were pushed out of RAM is slower (1,348 tok/s in that report).

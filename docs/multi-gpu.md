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

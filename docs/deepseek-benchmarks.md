# DeepSeek validation results · 2026-12-18

**Scope:** These are functional checks on the experimental branch at
`f6d3d15`. The V4.1 fixture contains random weights. No trained V4.1
throughput, coding score or production readiness claim follows from these tests.

## Hardware and controls

- Dell Precision 5820, Xeon W-2125, 32 GB system RAM, two 16 GiB MI25s
  (gfx900), Samsung 870 SATA SSD, ROCm 6.3.4 and a gfx900-capable rocBLAS build.
- During miniature GPU checks each card had a 20 W cap. Peak sampled GPU
  temperature was 27°C. Power caps and sampled readings do not bound transients.
- The CPU reference ran on an x86-64 AVX2 VM with two inference threads.
  The [V4.1 guide](../src/models/deepseek41/README.md) pins the converter,
  model revision and separate upstream llama.cpp build.

## Trained DeepSeek-Coder-V2-Lite-Instruct

The [Q4_K_M check](../src/models/deepseek2/README.md) used 19 input tokens
for the addition prompt. With one layer offloaded, all 12 generated tokens
matched CPU. With all 28 layers offloaded, the initial build emitted garbled
text after token one. Setting `GGML_G906_MMVQ=0` restored coherent text.
The addition prompt then matched the first two tokens before the wording
changed. The local chat smoke test passed, and the square-function example
matched all 16 CPU token IDs.

The branch subsequently restricted gfx906 dispatch and fixed HIP linking.
The V2 workaround run and the later V4.1 build are separate experiments.
A clean V2 rerun of the permanent fix is pending.

## Miniature V4.1 text fixture

Each prompt generated eight greedy tokens. Counts include an explicit BOS.
Use Bash to construct the exact prompts.

```sh
short=hello
varied=$(printf ' test%d' {1..85})
long=$(printf ' a%.0s' {1..290})
stress=$(printf ' a%.0s' {1..1152})
```

| Prompt | Input tokens | Context | GPU choices matching serial CPU | Upstream batched prefix matching serial CPU |
|---|---:|---:|---:|---:|
| short | 2 | 512 | 8/8 | 8/8 |
| varied | 171 | 512 | 8/8 | 0/8 |
| long | 291 | 512 | 8/8 | 6/8 |
| stress | 1,153 | 2,048 | 8/8 | Unmeasured |

For the first three prompts each card alone and both together agreed with
the upstream serial reference. The 1,153-token case used both cards, with
and without a 4 MiB cache. The largest observed single-step KL divergence
against serial CPU was about 0.00000225. The largest absolute logit difference
was about 0.00953. These short probes are separate from the repository's
[formal KLD gate](../CONTRIBUTING.md).

Ruby serial CPU logits were byte-identical to upstream serial CPU for the
first three prompts. Upstream batched prefill diverged at the first choice
for varied and the seventh for long. Once a choice differs, the next logits
condition on different histories. The comparator includes the first differing
step and excludes subsequent steps. The source of the discrepancy remains open.

For the first three cases run the reference in `serial` and `batch` modes.
For stress use reference mode `stress` and Ruby `--ctx 2048`. Keep the same
GGUF, prompt and thread count. Use `--serial` to compare Ruby serial prefill.
The default Ruby path batches prompts.

### Expert cache and placement

- The dual-card resident run reported 7/7 layers offloaded with 15.22 and
  37.79 MiB of ROCm model buffers. Host allocations remained.
- With a 4 MiB cache, single- and dual-card traces agreed on 54/54, 42/42
  and 42/42 selected expert sets for short, varied and long respectively.
  These counts cover traced lookups only.
- Dual-card small-batch hit rates ranged from 82.99% to 85.07% across
  the four cases. The 12 MiB budget was also exercised on the first three.
  Cache hits on repeated random-weight outputs cannot predict trained routing.

## Storage and transfer experiment

Across 120 routed expert matrices in the first four verified shards of the
[1214 UD-IQ1_S checkpoint](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF),
the measured extent was 115,228,016,640 bytes. Dividing by 40 layers and
384 experts per layer gives 7.1543 MiB per expert on average. Six selections
per layer imply 240 expert requests per token before reuse.

From the repository root, set `sample` to an existing local file of at least
1 GiB on the storage device to measure. The original run read the V2 GGUF.
Use Linux with direct I/O support. Omit `--hip` for storage and simulation only.

```sh
sample="$HOME/models/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf"
HIP_VISIBLE_DEVICES=1 python3 src/models/deepseek41/transfers.py "$sample" --expert-mib 7.154296875 --hip
```

| Measurement | Observed |
|---|---:|
| 32 random aligned direct reads | 529 MB/s |
| Warm memory-mapped copies through Python | 3.19 GB/s |
| 240 synchronous pageable RAM-to-GPU copies on one card | 155 ms, 11.65 GB/s |

The RAM-to-GPU measurement used device 1. Results depend on the storage
device, concurrent I/O and host buffers. No NVMe device was tested.

| Expert-only budget | Uniform misses, MB/token | Concentrated misses, MB/token |
|---|---:|---:|
| 16 GiB | 1,544 | 558 |
| 24 GiB | 1,412 | 322 |
| 48 GiB | 1,005 | 202 |
| 96 GiB | 193 | 38 |
| 120 GiB | 0 | 4 |

The synthetic simulation uses one LRU per layer, seed 41, 1,024 warmup tokens
and 1,024 measured tokens. Concentrated routing draws from 48 experts on 80%
of layer visits and the full 384 otherwise. Even a cache large enough to hold
everything can miss on a previously unseen expert. The budgets exclude all
other allocations. A miss may be served from RAM. See the [memory tiers](deepseek-architecture.md)
before interpreting these figures as storage demand.

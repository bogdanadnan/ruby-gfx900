<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/banner-dark.svg">
  <img alt="ruby-gfx900: Fast HIP LLM Inference for AMD Vega 10 (Instinct MI25 / WX 9100 / Vega 56 & 64)" src="assets/brand/banner-light.svg" width="100%">
</picture>

<br/>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![GPU: gfx900](https://img.shields.io/badge/GPU-MI25%20%2F%20WX%209100%20%2F%20Vega%2010-e11d48.svg)](#hardware-tested)
[![ROCm 6.3.4](https://img.shields.io/badge/ROCm-6.3.4%20Docker-6366f1.svg)](#quickstart-docker--rocm-634)
[![Verified: llama-benchy + Official SDKs](https://img.shields.io/badge/Verified-llama--benchy%20%2B%20Official%20SDKs-10b981.svg)](#independent-proof--verification)
[![Hardware Fund](https://img.shields.io/badge/Next%20GPU%20Fund-Ko--fi-ff5e5b.svg)](https://ko-fi.com/vegabench)
[![Discussions](https://img.shields.io/badge/Discussions-GPU%20Loans%20%26%20Help-38bdf8.svg)](https://github.com/vega-bench/ruby-gfx900/discussions)

<p>
  <a href="#live-demo-10-real-time-dual-120-mi25">Live Demo</a> ·
  <a href="#benchmarks-dual-amd-mi25-32-gib-hbm2-250-w-unlock">Benchmarks</a> ·
  <a href="#independent-proof--verification">Independent Proof</a> ·
  <a href="#architecture--key-additions">Architecture</a> ·
  <a href="#hardware-tested">Hardware Tested</a> ·
  <a href="#quickstart-docker--rocm-634">Quickstart</a> ·
  <a href="mi25-kit/">MI25 250 W Kit</a> ·
  <a href="#support-the-next-architecture-hardware-ladder-goal">Hardware Fund</a>
</p>

</div>

> [!NOTE]
> Built on and forked from [`G0ldd1/ruby-gfx906`](https://github.com/G0ldd1/ruby-gfx906) (MIT License). All credit for the Ruby engine architecture, native-quant matvecs, fused Gated DeltaNet layers, split-K attention, and MTP framework goes to **G0ldd1**. Shared improvements (Anthropic `/v1/messages` fixes, `G9_LOOKUP_STRIP`, MTP `eh_proj` matvecs, and `rsplit` column-cuts) are being contributed back upstream.

---

## At a Glance (Dual $120 AMD Instinct MI25 · 32 GiB HBM2 · 196K Context)

| Cold Code Decode (`Qwen4-35B-A3B`) | Claude Code `Read → Write` Edits | Prefill (`pp4096` / `pp2048`) | Total GPU Cost & Memory |
| :---: | :---: | :---: | :---: |
| **159–172 tok/s** greedy<br/>*(141–155 tok/s sampled `t=1`)* | **309–315 tok/s** (`AST+edits PASS`)<br/>*(up to **320 tok/s** plain edits)* | **~960–1,000 tok/s**<br/>*(honest client `e2e_ttft`)* | **~$240–$300** for 2× MI25<br/>*(32 GiB HBM2 · 968 GB/s · 196K host-KV)* |

---

## Why This Exists

AMD dropped official ROCm support for `gfx900` (Vega 10) years ago, and `gfx900` lacks hardware `v_dot4` (`dp4a`) and matrix cores (`MFMA`). Yet surplus **AMD Instinct MI25** cards sell for **~$120–$150** with **16 GiB of 484 GB/s HBM2** each. Two of them deliver **32 GiB of HBM2 (~968 GB/s aggregate)** for under $300.

`ruby-gfx900` ports Ruby's HIP engine to `gfx900`—adding inline GCN assembly `sdot4` emulation, instruction-cache-rolled loops, column-cut dual-GPU row-splitting (`G9_RSPLIT`), pinned host-RAM KV cache (`G9_KV_HOST=1` up to 196K+ context), and lossless prompt-lookup acceleration specifically engineered for coding agents like **Claude Code**.

---

## Live Demo (1.0× Real-Time, Dual $120 MI25)

[![304 tok/s Live Dual-MI25 Claude Code Edit Demo (1.0× Real-Time)](charts/demo-304tps.gif)](https://github.com/vega-bench/ruby-gfx900/releases/download/v0.7-wave7/demo-304tps.mp4)

*Real-time (`1.0×`) capture against `/v1/messages` (`qwen4-35b-a3b-q4`, Wave 7 `ced33b5`, 196K host-KV): 3,417-token numbered `Read` prompt → 2,058-token `Write` refactor (203 lines, verified) in **6.78 s (`303.7 tok/s`)**, alongside live 100 ms dual-MI25 sysfs power (`25 W → 242 W`) and temps. Click the preview or grab the [full 1080p 30fps MP4](https://github.com/vega-bench/ruby-gfx900/releases/download/v0.7-wave7/demo-304tps.mp4).*

---

## Benchmarks (Dual AMD MI25, 32 GiB HBM2, 250 W Unlock)

Model: **Qwen4-35B-A3B `UD-Q4_K_XL`** + 12-07 `Q8_0` MTP head (`--mtp auto`), `G9_RSPLIT=0,1`, `G9_KV_HOST=1`, Ubuntu Linux, ROCm 6.3.4 container, commit `ced33b5`.

![Decode Progression](charts/progression.png)

| Engine / Build | Workload | Context | Decode (tok/s) | Notes |
| :--- | :--- | :--- | ---: | :--- |
| `llama.cpp` Vulkan (patched, pinned MTP) | Greedy code | 131K | **78.7** | Production `sync_fd` baseline |
| `ruby-gfx900` (`--mtp 0`, no draft) | Greedy code | 32K | **97.1** | Pure HIP dual-MI25 row-split |
| `ruby-gfx900` Wave 6 (`8cd7120`) | Greedy code | 32K / 196K | **159.2 / 155.3** | 138.1 tok/s sampled (`temp=1.0`) |
| `ruby-gfx900` Wave 6 (`8cd7120`) | Claude Code `Read→Write` edit | 32K / 196K | **266.3 / 266.4** | `G9_LOOKUP_STRIP=1` (plain edit **270.9**) |
| `ruby-gfx900` **Wave 7** (`ced33b5`) | Greedy code / Sampled `t=1` | 32K / 196K | **159.4 / 156.7** | **140.7** code `t=1` · **137.1** think · **128.7** @ 18K depth |
| `ruby-gfx900` **Wave 7** (`ced33b5`) | **Claude Code `Read→Write` edit** | 32K / 196K | **311.9 / 309.4** | `NMAX=16` + `G9_HC_CS=5` + `G9_LOOKUP_STRIP=1` (`rlong` **317.2**) |
| `ruby-gfx900` **Wave 7** (`ced33b5`) | **Plain file edit** | 32K / 196K | **320.3 / 320.0** | Up to **13.97** tokens accepted per cycle (`max_apc`) |

* **Prefill (`pp4096`):** `~1,000 tok/s` (`1,002.9 / 998.5`) · **Model load:** `~22.0 s` (host mmap + lossless repack)
* **VRAM usage @ 196K host-KV:** `14.5 GiB` / card (`+32 MiB` for `NMAX=16`; fit allows up to `250K` ctx)

<details>
<summary><b>View Real-World Workload Profile &amp; ~$600 Dual-MI25 Reference Build Card</b></summary>
<br/>

![Workload Profile](charts/workloads.png)

</details>

---

## Value Comparison: `tok/s` per `$100`

How two `$120–$150` 2017 MI25s stack up on **Qwen4-35B-A3B Q4** value efficiency against 10 popular local LLM GPUs and unified-memory systems (comparing each platform's best tuned code/chat decode speed divided by approximate Dec 2026 street price; both **GPUs-only `$300`** and **complete `$600` Dell 5820 tower** are shown so whole-system comparisons vs. Mac Studio / Strix Halo stay apples-to-apples):

![Local LLM Value: Tokens / Second per $100](charts/tok_per_dollar.png)

* **Why we show both `$300` (GPUs) and `$600` (full tower):** Unified-memory boxes (`*`) include CPU + RAM, so comparing them against a complete dual-MI25 workstation (`26.6 tok/s per $100`) keeps the math honest—and even the complete tower still edges out single-GPU cards at street prices.
* **No sandbagging:** NVIDIA cards use published tuned CUDA/MTP decode speeds (`~215–450 tok/s`, not unoptimized baselines), and the RTX 5090 subtitle notes both Dec 2026 street (`8.2/$100`) and `$2,000` MSRP (`22.5/$100`). Note that 24 GB cards are tight for 35B Q4 + long context without spilling, whereas 32 GB+ setups fit 196K host-KV cleanly.

---

## Independent Proof & Verification

Extraordinary speed claims on 2017 GPUs deserve **zero-trust third-party proof**. Every measurement below was captured live against `g9-server` (`commit ced33b5`, 196K host-KV, dual MI25s) using **official and community-trusted tools** timing strictly on the **client wall clock**—never trusting server-reported `tok/s`. All raw JSONs, verbatim logs, and reproducible scripts are committed in [`bench/verification/`](bench/verification/) and [`docs/verification.md`](docs/verification.md).

![Independent Third-Party Verification](charts/verification.png)

### Side-by-Side: Claim vs. Independent Client-Side Measurement

| Claimed Metric | Verification Tool | Independent Measurement (Client Wall-Clock) | Quality / Validity Check | Raw Artifact |
| :--- | :--- | :--- | :--- | :--- |
| **Claude Code `Read→Write` (`309–312 tok/s`)** | Official `anthropic==2.21.0` SDK (`/v1/messages`) | **312.5 / 315.4 tok/s** (250 W R1–R2) · **297.7 ± 28.2** 3-run mean\* | `3/3 Python AST+edits PASS`, **identical SHA `2b6c1891a47bfff8`** to unnumbered edit | [`sdk_verify.json`](bench/verification/sdk_verify.json) |
| **Plain File Edit (`~310–320 tok/s`)** | Official `anthropic==2.21.0` SDK (`/v1/messages`) | **308.6 ± 5.6 tok/s** (`313.4` peak, `937.8 tok/s` prefill) | `3/3 Python AST+edits PASS`, SHA `2b6c1891a47bfff8` | [`sdk_verify.json`](bench/verification/sdk_verify.json) |
| **Cold Greedy Code (`~157–160 tok/s`)** | Official `openai==3.69.1` SDK (`/v1/chat/completions`) | **172.1 ± 8.1 tok/s** (`179.4` peak, 512 out, `temp=0`) | Deterministic greedy Python implementation | [`sdk_verify.json`](bench/verification/sdk_verify.json) |
| **Cold Sampled Code (`~141 tok/s`)** | Official `openai==3.69.1` SDK (`t=1.0, p=0.95, k=20`) | **154.8 ± 3.7 tok/s** (`159.0` peak, 512 out) | Production sampling parameters | [`sdk_verify.json`](bench/verification/sdk_verify.json) |
| **Community Prose Bench (`tg128` / `pp2048`)** | [`llama-benchy`](https://github.com/eugr/llama-benchy) `0.4.0` (`--no-cache`, 3 runs) | **134.5 ± 2.6 tok/s** (`tg128`) · **960.8 tok/s** (`pp2048` honest `e2e_ttft`) | Built-in **Coherence test PASSED** (Sherlock Holmes unseen prose) | [`llama-benchy-depth0.json`](bench/verification/llama-benchy-depth0.json) |
| **Deep Context @ 16K–18K (`~128 tok/s`)** | `openai==3.69.1` SDK + `llama-benchy 0.4.0` (`depth=16384`) | **128.1 tok/s** (250 W R1, 18.2K prompt) · **114.6 ± 1.0 tok/s** (`llama-benchy d=16K`) | `G9_KV_HOST=1` host-RAM KV, HBM2 max `74.0 °C` | [`llama-benchy-deep.json`](bench/verification/llama-benchy-deep.json) |
| **Speculative Parity & API Compliance** | `g9-gen --check-n`, `g9-kld` (vs `llama.cpp`), `g9-api-test` | **0 / 2,741** diffs (`max \|diff\| = 0`) · **KLD 0.0265** (PPL `5.365` vs `5.298`) | **58 / 58 PASS** (`g9-api-test`) · **45 / 45** churn+abort · **0** `dmesg` faults | [`w7-gates.txt`](bench/verification/w7-gates.txt) · [`g9-api-test.log`](bench/verification/g9-api-test.log) |
| **Real `gfx900` Hardware & 16 GiB ReBAR** | `rocminfo`, `lspci -nn`, Linux `sysfs`, `sensors` | `2× gfx900` (`64 CUs`, `16 GiB`), `17,163,091,968 B` visible ×2, `AVFS flips=4` | Peak live temps: HBM2 `74 °C` / Junction `75 °C` / Edge `67 °C` | [`hardware_proof.txt`](bench/verification/hardware_proof.txt) |

<sub>*On back-to-back zero-pause stress runs, the MI25 thermal guardrail steps power down to keep passive HBM2 below 80 °C (see [`docs/verification.md`](docs/verification.md) for per-run sensor caps and why `llama-benchy` `e2e_ttft` is reported instead of `ttfr`).</sub>

<details>
<summary><b>1. Verbatim Output — <code>llama-benchy 0.4.0</code> (Community OpenAI Benchmark, <code>--no-cache</code>)</b></summary>

```text
llama-benchy (0.4.0) | Date: 2026-12-15 | Model: qwen4-35b-a3b-q4 | --no-cache --latency-mode generation
Running coherence test...
Coherence test PASSED.

Context Depth |   pp  |  tg  | Runs | Decode tg (tok/s)   | Peak tg     | Honest e2e_ttft | Eff. Prefill (pp/e2e_ttft)
--------------|-------|------|------|---------------------|-------------|-----------------|---------------------------
            0 |   512 |  128 |    3 | 134.54 ± 2.57 tok/s | 135.60 t/s  |       558.5 ms  |  916.7 tok/s
            0 |   512 |  256 |    3 | 129.31 ± 6.59 tok/s | 130.00 t/s  |       600.1 ms  |  853.1 tok/s
            0 |  2048 |  128 |    3 | 131.04 ± 3.41 tok/s | 132.07 t/s  |     2,131.5 ms  |  960.8 tok/s
        4,096 |   512 |  256 |    2 | 122.23 ± 3.97 tok/s | 123.00 t/s  |     5,417.1 ms  | ~850 tok/s (4.6K ctx)
       16,384 |   512 |  256 |    2 | 114.63 ± 1.01 tok/s | 115.00 t/s  |    23,851.2 ms  | ~708 tok/s (16.9K ctx)
```
Full raw JSONs & logs: [`llama-benchy-depth0.json`](bench/verification/llama-benchy-depth0.json) · [`llama-benchy-deep.json`](bench/verification/llama-benchy-deep.json)

</details>

<details>
<summary><b>2. Verbatim Output — Official <code>openai==3.69.1</code> &amp; <code>anthropic==2.21.0</code> SDK Verifier</b></summary>

```text
Official SDK Independent Client-Side Verifier | openai==3.69.1 | anthropic==2.21.0
Target: http://127.0.0.1:10006 | Model: qwen4-35b-a3b-q4 | Runs: 3

Workload                   SDK / Route                 Prompt    Out  TTFT(ms)   Prefill     Decode (tok/s)
------------------------------------------------------------------------------------------------------------
cold_code_greedy           openai /v1/chat/completions      75    512     212.3   354.4/s  172.08 ± 8.07  tok/s
cold_code_sampled          openai /v1/chat/completions      75    512     204.0   367.7/s  154.75 ± 3.71  tok/s
reasoning_sampled          openai /v1/chat/completions      88    512     234.5   378.3/s  116.33 ± 11.04 tok/s
claude_code_read_write     anthropic /v1/messages        3172   1600    3912.0   813.7/s  297.69 ± 28.17 tok/s  [AST+edits PASS]
plain_file_edit            anthropic /v1/messages        1923   1600    2050.7   937.8/s  308.59 ± 5.60  tok/s  [AST+edits PASS]
deep_ctx_16k_decode        openai /v1/chat/completions   18226    384   27107.0   690.2/s  117.04 ± 9.83  tok/s
```
Per-run raw JSON with SHAs, AST checks, and live `sensors` power/thermals: [`sdk_verify.json`](bench/verification/sdk_verify.json)

</details>

<details>
<summary><b>3. Verbatim Hardware Proof — <code>rocminfo</code>, <code>lspci</code>, 16 GiB ReBAR &amp; <code>vega10_avfs_keep</code></b></summary>

```text
=== PCI DEVICES (AMD Vega 10 / gfx900) ===
0000:19:00.0 VGA compatible controller [0300]: Advanced Micro Devices, Inc. [AMD/ATI] Vega 10 XT [Radeon PRO WX 9100] [1002:6861]
0000:67:00.0 VGA compatible controller [0300]: Advanced Micro Devices, Inc. [AMD/ATI] Vega 10 XT [Radeon PRO WX 9100] [1002:6861]

=== 16 GiB ReBAR CHECK (mem_info_vis_vram_total / mem_info_vram_total) ===
0000:19:00.0: visible_vram=17163091968 bytes / total_vram=17163091968 bytes
0000:67:00.0: visible_vram=17163091968 bytes / total_vram=17163091968 bytes

=== AVFS KEEP KERNEL MODULE ===
vega10_avfs_keep flips=4

=== ROCm AGENT INFO (rocminfo) ===
Agent 2: Name: gfx900 | Marketing Name: Radeon Pro WX 9100 | Compute Unit: 64 | Pool 1: 16760832 KB | amdgcn-amd-amdhsa--gfx900:xnack-
Agent 3: Name: gfx900 | Marketing Name: Radeon Pro WX 9100 | Compute Unit: 64 | Pool 1: 16760832 KB | amdgcn-amd-amdhsa--gfx900:xnack-
```
Full capture: [`hardware_proof.txt`](bench/verification/hardware_proof.txt)

</details>

<details>
<summary><b>4. Verbatim Correctness Gates — <code>--check-n</code>, <code>g9-kld</code> &amp; <code>g9-api-test</code></b></summary>

```text
=== check-n default (G9_HC_CS=5, exercises 16-col 8+8 split + b+60) ===
code.txt (cs5): check-n: 0 of 46 columns differ from decode() (max |diff| 0) -> PASS
edit_src.py (cs5): check-n: 0 of 2741 columns differ from decode() (max |diff| 0) -> PASS
=== check-n unsplit (G9_HC_CS=0, exercises native k_hcfn<16>) ===
code.txt (cs0): check-n: 0 of 46 columns differ from decode() (max |diff| 0) -> PASS
=== g9-api-test ===
api: PASS: 58 checks, 0 failed
=== g9-kld 4x512 (vs frozen llama.cpp UD-Q4_K_XL reference) ===
kld:   Mean KLD: 0.026472 +- 0.003219  (Median KLD: 0.005385)
kld:   Same top p: 94.902 %
kld:   PPL(ours) 5.3646  PPL(base) 5.2977  RMS dp 4.6717 %
=== dmesg new faults ===
dmesg_new: 0
```
Full logs: [`w7-gates.txt`](bench/verification/w7-gates.txt) · [`w7-kld.txt`](bench/verification/w7-kld.txt) · [`g9-api-test.log`](bench/verification/g9-api-test.log)

</details>

**Verify it on your own machine in one command:**

```bash
BASE_URL=http://127.0.0.1:8080 MODEL=qwen4-35b-a3b-q4 ./bench/verify/run_verification.sh
```

Read the full methodology, thermal/power breakdown, and `llama-benchy` `e2e_ttft` analysis in [**`docs/verification.md`**](docs/verification.md).

---

## Architecture & Key Additions

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/architecture-dark.svg">
  <img alt="ruby-gfx900 architecture: load, dual-MI25 gfx900 kernels, OpenAI & Anthropic serving" src="docs/architecture-light.svg" width="100%">
</picture>

### Key Additions Over Upstream `ruby-gfx906`

1. **`gfx900` (Vega 10) Backend:**
   * Inline GCN assembly `sdot4` emulation (`bad719e`) + `--fp-contract=off` correctness fixes
   * Rolled K-quant / `k_ffn` / `k_hcfn` / `k_q4_hcf` loops to eliminate Vega 10 instruction-fetch stalls (`bef194a` shrinks `rs::k_ffn<*, Q6_K>` from `47.4 → 32.7 KB`, VGPR `128 → 114`, `6 → 0` register spills)
   * Dual-GPU `rsplit` column-cut exchanges (`G9_RS_FFN_COL`, `G9_RS_KO`) reducing cross-card traffic to one exchange per layer, plus split `k_hcfn` columns across both cards for `5..16` columns (`ced33b5`, `G9_HC_CS=5`)
2. **Coding-Agent Acceleration (`G9_LOOKUP_RUN`, `G9_LOOKUP_STRIP`, `NMAX=16`):**
   * `G9_LOOKUP_RUN` (`3f25b8d`): long prompt-lookup matches verify directly without invoking the MTP draft head
   * `G9_LOOKUP_STRIP` (`8cd7120`, on by default): maintains a lossless line-number-stripped shadow of prompt tokens so Claude Code's line-numbered `Read` tool outputs (`  42→  ...`) match verbatim during `Write`/`Edit` tool calls (`~1.1 ms` overhead at 2.5K tokens / `~8.7 ms` at 28K tokens)
   * `NMAX=16` (`647d690`): widens `forward_n` verification from `8 → 16` columns (`+32 MiB` VRAM/card), pushing real Claude Code `Read→Write` edits from **266 → 312 tok/s** (**309.4 tok/s @ 196K ctx**) and plain edits to **320 tok/s** (up to **13.97** tokens accepted per cycle)
3. **Drop-In Claude Code Compatibility (`/v1/messages`):**
   * Supports `tool_reference`, `output_config.effort` / `reasoning_effort`, `system`/`developer` roles inside `messages[]`, server-tool block handling, and lock-free `GET /slots` telemetry

---

## Hardware Tested

| GPU (`gfx900` / Vega 10) | VRAM / Bandwidth | Status | Notes |
| :--- | :--- | :--- | :--- |
| **2× AMD Instinct MI25** *(flashed WX 9100)* | 32 GiB HBM2 (968 GB/s) | **Verified (Primary)** | 250 W unlock + `vega10_avfs_keep` + 16 GiB ReBAR ([`mi25-kit/`](mi25-kit/)) |
| **AMD Radeon Pro WX 9100** | 16 GiB HBM2 (484 GB/s) | **Compatible** | Same Vega 10 XT silicon (`1002:6861`); 16 GiB fits `Qwen3.8-27B` or dual-card `Qwen4-35B` |
| **AMD Radeon Vega Frontier Edition** | 16 GiB HBM2 (484 GB/s) | **Expected compatible** | Same `gfx900` ISA (64 CUs); community reports welcome in [Discussions](https://github.com/vega-bench/ruby-gfx900/discussions) |
| **AMD Radeon RX Vega 56 / 64** | 8 GiB HBM2 (410–484 GB/s) | **Expected compatible** | Same `gfx900` ISA; fits smaller quants or multi-card splits; reports welcome in [Discussions](https://github.com/vega-bench/ruby-gfx900/discussions) |

---

## Quickstart (Docker + ROCm 6.3.4)

> [!WARNING]
> **MI25 Thermal & Power Notice:** Stock WX 9100 VBIOS caps power at 170 W, and writing a custom `pp_table` normally disables Vega 10 AVFS (~140 mV penalty). MI25 cards also use **passive datacenter heatsinks**—do not exceed 75–90 W without dedicated ducted airflow. See [`mi25-kit/`](mi25-kit/) for the 56-line `vega10_avfs_keep` kernel module, 250 W unlock script, 16 GiB ReBAR fix, and fan/thermal guardrails.

### 1. Build inside ROCm 6.3.4 container

The stock `rocm/dev-ubuntu-24.04:6.3.4-complete` image has no `cmake`/`ninja`, so build a small image on top of it first ([`mi25-kit/Dockerfile.build`](mi25-kit/Dockerfile.build)). Pick the GPU target with `-DGPU_TARGETS=gfx900` (`CMakeLists.txt` defaults to `gfx906`); verify CMake prints `g9: HIP target gfx900`.

```bash
docker build -t ruby-gfx900-build -f mi25-kit/Dockerfile.build mi25-kit

docker run --rm -it \
  --device=/dev/kfd --device=/dev/dri \
  --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" \
  -u "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD:/work" -w /work \
  ruby-gfx900-build \
  bash -c 'cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
             -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
             -DGPU_TARGETS=gfx900 \
           && cmake --build build -j --target g9-server g9-gen g9-kld g9-api-test \
           && ./build/bin/g9-api-test'
```

*Note: The first build takes ~40 minutes because `src/kernels/mv.hip` is a single large translation unit compiling on one core.*

### 2. Run `g9-server` (Dual MI25, 196K Host-KV Context, Claude Code Ready)

```bash
G9_RSPLIT=0,1 \
G9_KV_HOST=1 \
./build/bin/g9-server \
  --host 127.0.0.1 --port 8080 \
  --ctx 196608 \
  --mtp auto \
  --mtp-file /path/to/mtp-Qwen4-35B-A3B-1207-Q8_0.gguf \
  /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
```

Or launch via Docker using [`mi25-kit/run-ruby-docker.sh`](mi25-kit/run-ruby-docker.sh).

### 3. Point Claude Code at It

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 \
ANTHROPIC_API_KEY=local \
claude --model qwen4-35b-a3b
```

---

## Documentation

| Guide | What's Inside |
| :--- | :--- |
| [**Technical Write-Up**](docs/writeup.md) | Full engineering story: Dell 5820 ReBAR unlock, the 140 mV AVFS trap, and Waves 1 → 7 |
| [**Independent Verification Report**](docs/verification.md) | Full `llama-benchy`, official `openai` & `anthropic` SDK results, raw logs, and reproduction guide |
| [**MI25 250 W Unlock Kit**](mi25-kit/README.md) | `vega10_avfs_keep` DKMS module, `mi25-pptable-250w.sh`, 16 GiB ReBAR, and Docker launch script |
| [**Architecture**](docs/architecture.md) · [**Server API**](docs/api.md) | Engine layout + OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, and Ollama endpoints |
| [**MTP Head**](docs/mtp-head.md) · [**Long Context (QSA + Host KV)**](docs/qwen4-long-context.md) | Separate 12-07 MTP head setup + how `G9_KV_HOST=1` scales to 196K–250K context |
| [**Troubleshooting**](docs/troubleshooting.md) · [**FAQ**](docs/faq.md) | Common ROCm/Docker fixes, quant selection, and multi-GPU notes |

---

## Support the Next Architecture (Hardware Ladder Goal)

Everything in this repository and the companion MI25 unlock kit is **100% free and open-source (MIT / GPL-2.0)**—no paywalls, no "pro" tier.

If this saved you from buying a $2,000+ GPU—or if you want these exact kernels and Claude Code lookup optimizations ported to the next wave of AMD cards—we're running a transparent **Hardware Fund** to buy the next target cards:

| Milestone | Target GPU | Why It Matters | Goal |
| :--- | :--- | :--- | ---: |
| **1** | **AMD Instinct MI100 (`gfx908`, 32 GiB HBM2)** | Direct wave64 sibling of Vega + unlocks CDNA1 **MFMA** matrix cores (~$800–$950 used) | **$900** |
| **2** | **AMD Radeon RX 7900 XTX (`gfx1100`, 24 GiB)** | Brings Ruby's MoE + MTP + `G9_LOOKUP_STRIP` fast paths to consumer RDNA3 | **$1,800** *(+$900)* |
| **3** | **AMD Instinct MI210 (`gfx90a`, 64 GiB HBM2e)** | Single-card 64 GiB / dual-card 128 GiB CDNA2 for 125B+ models | **$4,500** *(+$2,700)* |

* **Donate toward the Hardware Ladder:** [Ko-fi Hardware Goal (`ko-fi.com/vegabench`)](https://ko-fi.com/vegabench)
* **Skip the line with a 30-day GPU loan:** Have a spare MI100, MI210, RX 7900 XTX, or W7900 sitting in a drawer? Open a [Discussion](https://github.com/vega-bench/ruby-gfx900/discussions)—we'll cover return shipping, put your name in the README, and move that architecture straight to the front of the queue.
* **Need custom GPU kernel / local inference consulting?** Reach out via [Discussions](https://github.com/vega-bench/ruby-gfx900/discussions).

---

## License & Credits

* Engine: **MIT License** — Copyright (c) 2026 G0ldd1, with `gfx900` port and Wave 1–7 additions by **vega-bench**.
* `vega10_avfs_keep` kernel module (in companion kit): **GPL-2.0**.

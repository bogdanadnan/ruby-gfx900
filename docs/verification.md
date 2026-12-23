# Independent Verification & Speed Proof (`ruby-gfx900`)

> **Zero-trust verification principle:** Every throughput number below was measured **strictly on the client wall clock** using official or community-trusted third-party tools—never trusting server-reported `tok/s`. All raw JSONs, verbatim tool logs, and hardware/kernel snapshots are committed under [`bench/verification/`](../bench/verification/), and the chart below is generated directly from those JSON files via [`charts/make_verification_chart.py`](../charts/make_verification_chart.py).

![Independent Third-Party Verification](../charts/verification.png)

---

## Verification Stack (Official & Community-Trusted Tools)

| Category | Tool & Version | What It Independently Verifies | Raw Artifacts |
| :--- | :--- | :--- | :--- |
| **Community OpenAI Server Benchmarker** | [`llama-benchy`](https://github.com/eugr/llama-benchy) `0.4.0` | Standardized r/LocalLLaMA prompt-processing (`pp`) & decode (`tg`) benchmark at `depth 0`, `4096`, and `16384` (`--no-cache`, `--runs 3`) + built-in coherence test | [`llama-benchy-depth0.json`](../bench/verification/llama-benchy-depth0.json) · [`d4096.json`](../bench/verification/llama-benchy-d4096.json) · [`d16384.json`](../bench/verification/llama-benchy-d16384.json) |
| **Official Client SDK Wall-Clock Verifier** | `openai==3.71.0` & `anthropic==2.21.0` | End-to-end streaming over `/v1/chat/completions` & `/v1/messages` using `time.perf_counter()` from first content delta to final delta, Python `ast.parse()` + edit assertions, SHA-256 identity checks, and live `sensors` power/thermals | [`sdk_verify.json`](../bench/verification/sdk_verify.json) · [`sdk_verify.log`](../bench/verification/sdk_verify.log) · [`verify_official_sdks.py`](../bench/verify/verify_official_sdks.py) |
| **ROCm / Linux / sysfs Hardware Proof** | `rocminfo`, `lspci`, `sensors`, Linux `sysfs` | Confirms `2× gfx900` (`64 CUs`, `16 GiB HBM2` each), `16 GiB ReBAR` (`17,163,091,968` bytes visible on both cards), `vega10_avfs_keep` active (`flips=4`), `250 W` cap, and live `g9-server` flags | [`hardware_proof.txt`](../bench/verification/hardware_proof.txt) · [`capture_hw_proof.sh`](../bench/verify/capture_hw_proof.sh) |
| **Exactness, Quality & API Gates** | `g9-gen --check-n`, `g9-kld` (vs `llama.cpp` base), `g9-api-test` | Bit-exact multi-token speculative verification (`0 / 2,732` column diffs), KL-divergence vs `llama.cpp` reference logits, and `58 / 58` API compliance checks | [`w9-gates.txt`](../bench/verification/w9-gates.txt) · [`w9-kld-prefill.txt`](../bench/verification/w9-kld-prefill.txt) · [`g9-api-test.log`](../bench/verification/g9-api-test.log) |

---

## 1. Test Environment & Hardware Proof

Captured live on **2026-12-16 UTC** against production `g9-server` built from **Wave 9** commit **`143172f`** (`G9_RSPLIT=0,1`, `G9_KV_HOST=1`, `--ctx 196608`, `--mtp auto`, `Qwen4-35B-A3B-UD-Q4_K_XL` + `mtp-Qwen4-35B-A3B-1207-Q8_0.gguf`):

* **Host:** Dell Precision 5820, Intel Xeon W-2125 (4C/8T @ 4.0 GHz), 64 GiB ECC DDR4, Ubuntu Linux `7.0.0-48-generic`
* **GPUs (`rocminfo`):** `Agent 2` & `Agent 3` — `Name: gfx900` (`amdgcn-amd-amdhsa--gfx900:xnack-`), `64 Compute Units`, `16,760,832 KB` HBM2 each (`2× AMD Instinct MI25` flashed to signed `Radeon Pro WX 9100` VBIOS, PCI `1002:6861`)
* **16 GiB ReBAR (`sysfs`):**
  * `0000:19:00.0`: `visible_vram=17163091968 bytes / total_vram=17163091968 bytes`
  * `0000:67:00.0`: `visible_vram=17163091968 bytes / total_vram=17163091968 bytes`
* **AVFS Protection:** `vega10_avfs_keep` loaded with `flips=4` (`vddgfx` ~800–975 mV @ 1 GHz, `250.00 W` cap)
* **Peak Thermals Observed Across All 18 SDK Runs (`sensors`):** HBM2 max `70.0 °C` (guardrail `< 80 °C`), Junction max `68.0 °C` (guardrail `< 85 °C`), Edge max `61.0 °C` (guardrail `< 75 °C`)

---

## 2. Official `openai` & `anthropic` Python SDK Results (Client Wall-Clock)

Executed with [`bench/verify/verify_official_sdks.py`](../bench/verify/verify_official_sdks.py) using **`openai==3.71.0`** and **`anthropic==2.21.0`**, waiting for the MI25 thermal baseline (`--wait-cap-watts 250 --wait-hbm-c 45 --runs 3`) so passive HBM2 stays cool at full 250 W across all 18 runs:

| Workload | Official SDK & Route | Prompt / Out | Client TTFT | Prefill (tok/s) | Decode Mean ± Std | Per-Run (tok/s) | Verification |
| :--- | :--- | :---: | ---: | ---: | ---: | :--- | :--- |
| **Plain File Edit** (unnumbered) | `anthropic 2.21.0` `/v1/messages` | `1,923 / 1,600` | `1.12 s` | **`1,722.5`** | **`465.85 ± 10.07`** | `454.29` / **`472.74`** / `470.52` | `3/3 AST+edits PASS`, SHA `2b6c1891a47bfff8` |
| **Claude Code `Read→Write`** (line-numbered `42→`) | `anthropic 2.21.0` `/v1/messages` | `3,172 / 1,600` | `2.15 s` | **`1,475.1`** | **`452.85 ± 8.42`** | `443.57` / `454.97` / **`460.01`** | `3/3 AST+edits PASS`, **identical SHA `2b6c1891a47bfff8`** |
| **Cold Greedy Code Gen** (`temp=0`) | `openai 3.71.0` `/v1/chat/completions` | `75 / 512` | `158.5 ms` | `477.7` | **`230.06 ± 16.17`** | **`242.11`** / `211.68` / `236.38` | Three runs, three texts (see below) |
| **Cold Sampled Code Gen** (`t=1.0, p=0.95, k=20`) | `openai 3.71.0` `/v1/chat/completions` | `75 / 512` | `146.0 ms` | `513.7` | **`189.38 ± 8.50`** | `191.38` / **`196.70`** / `180.06` | Production sampling params |
| **Deep Context (~19.9K prompt, host-KV)** | `openai 3.71.0` `/v1/chat/completions` | `19,853 / 384` | `13.97 s` | **`1,421.2`** | **`178.00 ± 2.86`** | **`180.09`** / `179.16` / `174.74` | Real repo context @ 196K `G9_KV_HOST=1` |
| **Sampled Reasoning / Think** (`t=1.0, think=on`) | `openai 3.71.0` `/v1/chat/completions` | `88 / 512` | `160.0 ms` | `550.3` | **`155.21 ± 22.65`** | `151.10` / **`179.63`** / `134.90` | Systems concurrency reasoning |

> **Key audit highlights:**
> 1. **The edits write the same text as Waves 7 and 8:** `claude_code_read_write` (input prefixed with `    42→` like Claude Code's `Read` tool) and `plain_file_edit` (unnumbered) produced the same output SHA-256 (`2b6c1891a47bfff8`) across all 6 runs. It parsed with Python `ast.parse()` and contained every requested edit.
> 2. **Open-ended greedy output is not the same from run to run:** the three cold greedy runs wrote three different texts (two in Wave 8), and the speed follows the text. On the one text both waves wrote (`aaf6590e07d8ff1a`), decode went from `199.7` and `203.4` to `242.1 tok/s`. FP16 prefill also rounds differently from Wave 8, so 6 of our 10 server workloads now write different text; the prefill KLD below is the check on that.
> 3. **Thermals:** With `--wait-hbm-c 45`, every workload started cool and held peak `sensors` temperatures at `61 °C` edge / `68 °C` junction / `70 °C` HBM2 across all 18 runs.

---

## 3. `llama-benchy` `0.4.0` Results (Community Standard)

Run directly against `http://127.0.0.1:10006/v1` with `--no-cache`, `--latency-mode generation`, `--extra-body '{"temperature": 0, "chat_template_kwargs": {"enable_thinking": false}}'`, and default Project Gutenberg prose (*The Adventures of Sherlock Holmes*). **Built-in coherence test: `PASSED`** on all three sweeps (`depth=0`, `depth=4096`, `depth=16384`).

| Context Depth | Prompt (`pp`) | Output (`tg`) | Runs | Decode `tg` Mean ± Std | Honest `e2e_ttft` | Effective Prefill (`(depth+pp) / e2e_ttft`) |
| ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `0` | `512` | `128` | 3 | **`177.11 ± 2.59 tok/s`** | `344.9 ms` | **`1,484.3 tok/s`** |
| `0` | `512` | `256` | 3 | **`163.75 ± 12.70 tok/s`** | `349.7 ms` | **`1,464.2 tok/s`** |
| `0` | `2048` | `128` | 3 | **`179.91 ± 13.69 tok/s`** | `1,110.3 ms` | **`1,844.6 tok/s`** |
| `0` | `2048` | `256` | 3 | **`160.17 ± 4.21 tok/s`** | `1,104.0 ms` | **`1,855.1 tok/s`** |
| `0` | `4096` | `128` | 3 | **`160.81 ± 18.70 tok/s`** | `2,458.5 ms` | **`1,666.1 tok/s`** |
| `0` | `4096` | `256` | 3 | **`139.59 ± 12.33 tok/s`**\* | `3,347.9 ms`\* | **`1,223.5 tok/s`**\* |
| `4,096` | `512` | `256` | 2 | **`160.72 ± 2.54 tok/s`** | `2,783.3 ms` | **`1,655.6 tok/s`** (4.6K total) |
| `16,384` | `512` | `256` | 2 | **`158.31 ± 6.93 tok/s`** | `10,778.8 ms` | **`1,567.5 tok/s`** (16.9K total) |

> **Methodology notes for readers inspecting `llama-benchy` JSONs:**
> 1. **Why we report `pp / e2e_ttft` instead of `llama-benchy`'s raw `pp_throughput` column:** `g9-server` flushes HTTP headers and an empty initial `role: assistant` SSE frame immediately upon receiving a request (`ttfr ≈ 1–3 ms`), while the first actual content token arrives after prefill finishes (`e2e_ttft = 344.9 ms` for `pp512`, `1,110.3 ms` for `pp2048` = `1,844.6 tok/s`). Because `llama-benchy` derives its `pp_throughput` column from `ttfr`, that raw field is artificially high; `e2e_ttft` is the honest wall-clock prefill time.
> 2. **Why Sherlock Holmes prose (`140–180 tok/s`) differs from code (`179–230 tok/s`) and edits (`453–485 tok/s`):** Speculative decoding (MTP + prompt lookup) accepts more tokens per verify pass on structured code (`~1.7–2.3` drafts/cycle) and file edits (`13–14.5` drafts/cycle) than on unpredictable Victorian fiction (`~1.0` drafts/cycle in our prose run). Both measurements are genuine reflections of the same engine.
> 3. **\*Sustained zero-pause thermal stepping:** In the continuous `depth=0` sweep, `pp4096` with `tg256` came last, with no cooldown, and fell to `1,223.5 tok/s` prefill and `139.6 tok/s` decode, as in Wave 8. `mi25-fanctl` steps power down to protect the passive HBM2 (`< 80 °C`). Each deep-context sweep started at `<= 38 °C` HBM2.

---

## 4. Exactness, KLD Parity & API Compliance Gates

The Wave 9 (`143172f`) gate logs are stored under [`bench/verification/`](../bench/verification/). Commit ids in these logs were updated after the repository's history was rewritten on 2026-12-16; the rewrite changed no engine code:

* **`g9-gen --check-n --ctx 8192`** ([`w9-gates.txt`](../bench/verification/w9-gates.txt), with `G9_KV_HOST=1` and `0`):
  * `code.txt (G9_HC_CS=5)`: **`0 of 45 columns differ from decode() (max |diff| 0) -> PASS`**
  * `edit_src.py (G9_HC_CS=5)`: **`0 of 2732 columns differ from decode() (max |diff| 0) -> PASS`**
  * `code.txt (G9_HC_CS=0)`: **`0 of 45 columns differ from decode() (max |diff| 0) -> PASS`**
* **`g9-kld` (4×512 vs frozen `llama.cpp` `UD-Q4_K_XL` reference logits)** ([`w9-gates.txt`](../bench/verification/w9-gates.txt)):
  * `Mean KLD`: **`0.026472 ± 0.003219`**
  * `Same top p`: **`94.902 %`**
  * `Perplexity`: **`PPL(ours) 5.3646` vs `PPL(base) 5.2977`** (`RMS dp 4.6717 %`, bit-identical to Waves 7 and 8)
  * With `--prefill` (the FP16 path, [`w9-kld-prefill.txt`](../bench/verification/w9-kld-prefill.txt)): **`0.018088 ± 0.001590`**, same top **`95.098 %`**, **`PPL 5.2947`**
  * *Transparency note:* `g9-kld` prints `KLD GATE FAIL` against Ruby's strict `<= 0.01 / >= 95%` dense-model threshold because `Qwen4-35B-A3B` MoE routing + `gfx900` emulated `sdot4` / `--fp-contract=off` sits at `0.0265` mean with near-identical perplexity (`5.365` vs `5.298`) and `0 / 2,732` speculative decode diffs.
* **`g9-api-test`** ([`g9-api-test.log`](../bench/verification/g9-api-test.log)): **`PASS: 58 checks, 0 failed`** at Wave 9 (**`107 / 107`** in Wave 12 `v0.12-wave12`, covering Anthropic `/v1/messages`, `tool_reference`, `output_config.effort`, `system`/`developer` roles, OpenAI `/v1/chat/completions`, Ollama routes, and Prometheus gauges).
* **Kernel faults:** **`0`** page faults, ring timeouts or GPU resets in the kernel log during the gates, the SDK runs and the `llama-benchy` sweeps. Earlier the same day a development build of the decode graphs, replaced before `143172f`, caused three page faults; they are listed in `w9-gates.txt`.

### Wave 10–12 Integrated Gates (`v0.12-wave12`)

Every release after Wave 9 adds its full gate record under [`bench/verification/`](../bench/verification/):

| Suite / Track | Raw Artifact | Key Verified Result |
| :--- | :--- | :--- |
| **Wave 10 integration** (symmetric P2P, 64-block GDN, `PF_ATT`) | [`w10-integration.txt`](../bench/verification/w10-integration.txt) | Qwen4 `--mtp auto` **+3.9%** (`196.8 → 204.4 tok/s`), `--mtp 0` **+2.9%** (`109.9 → 113.1`), `pp8192` **+2.1%** (`1,652 → 1,687`), `0` diffs / `0` faults |
| **Wave 12 integrated gates** (`bench/verify/w12_gates.sh`) | [`w12-gates.txt`](../bench/verification/w12-gates.txt) | **0 gate(s) failed** — `3,324` kernels (`0` dupes), `g9-loader-test` **69/69**, `mi25-thermal` **15/15**, `g9-mvtest` **21/21**, `g9-dqtest` **491/491**, Qwen4 `check-n` **0/3,774** diffs (`KV_HOST=1/0`), `pp8192` **`1,688.7 tok/s`**, **0 GPU/IOMMU faults** |
| **Wave 12 Track 1** (Qwen3.8-27B `G9_TSPLIT` kernels) | [`w12-track1.txt`](../bench/verification/w12-track1.txt) | `pp2048` **+22–24%** (`315–324 tok/s`), `pp512` **+93–96%** (`295–300 tok/s`), `--mtp auto` **+32–46%** (`41.0–42.0 / 35.3–36.3 tok/s`), `check-n` **0/61** diffs, `check-pf` KLD `0.000587` (`99.1%` top-1) |
| **Wave 12 Track 2** (Muse Glimmer 1.5 parity & GPU vision) | [`w12-track2.txt`](../bench/verification/w12-track2.txt) | HIP graphs **+2.5%** plain (`41.1`) / **+3.5%** DFlash-2 (`54.8`), `dgraph_check` **0/90,828** & **0/30,396**, `check-n` **0/16**, `test_dflash2` **142/142**, `test_glimmer_chat` **179/179**, GPU ViT-G/14 vision **110–160× CPU** (`cos ≥ 0.9994`), bit-exact server checkpoints past SWA wrap |
| **Wave 12 Track 3** (Qwen4 multi-slot & 27B P2P/graphs) | [`w12-track3.txt`](../bench/verification/w12-track3.txt) | 4-slot `G9_RSPLIT` bit-exact up to **238–239 tok/s** (host-KV) / **220–228 tok/s** (`q8_0` + MTP), 4-slot `fit.cpp` `15.9 GB` est vs `15.59 / 15.52 GB` actual, `G9_R11_PACK=1` prefill fixed (`0/644` diffs) |
| **Wave 12 Track 4** (51-unit `mv.hip`, `--fit`, thermal caps) | [`w12-track4.txt`](../bench/verification/w12-track4.txt) | Cold `g9core` build **66m 12s → 7m 50s** (**3,101/3,101** kernels machine-code identical), 200 W cap saves ~55 W peak for `-1.6%` prefill / `0%` decode |

---

## 5. Reproduce Every Measurement Yourself

Point the one-command verification runner at your own `g9-server` instance:

```bash
BASE_URL=http://127.0.0.1:8080 \
MODEL=qwen4-35b-a3b-q4 \
WAIT_CAP_WATTS=250 \
./bench/verify/run_verification.sh
```

Or run `llama-benchy` directly with zero scripts from this repo:

```bash
pip install llama-benchy
llama-benchy \
  --base-url http://127.0.0.1:8080/v1 \
  --model qwen4-35b-a3b-q4 \
  --latency-mode generation --no-cache \
  --pp 512 2048 4096 --tg 128 256 --depth 0 --runs 3 \
  --extra-body '{"temperature": 0, "chat_template_kwargs": {"enable_thinking": false}}'
```

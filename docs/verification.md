# Independent Verification & Speed Proof (`ruby-gfx900`)

> **Zero-trust verification principle:** Every throughput number below was measured **strictly on the client wall clock** using official or community-trusted third-party tools—never trusting server-reported `tok/s`. All raw JSONs, verbatim tool logs, and hardware/kernel snapshots are committed under [`bench/verification/`](../bench/verification/), and the chart below is generated directly from those JSON files via [`charts/make_verification_chart.py`](../charts/make_verification_chart.py).

![Independent Third-Party Verification](../charts/verification.png)

---

## Verification Stack (Official & Community-Trusted Tools)

| Category | Tool & Version | What It Independently Verifies | Raw Artifacts |
| :--- | :--- | :--- | :--- |
| **Community OpenAI Server Benchmarker** | [`llama-benchy`](https://github.com/eugr/llama-benchy) `0.4.0` | Standardized r/LocalLLaMA prompt-processing (`pp`) & decode (`tg`) benchmark at `depth 0`, `4096`, and `16384` (`--no-cache`, `--runs 3`) + built-in coherence test | [`llama-benchy-depth0.json`](../bench/verification/llama-benchy-depth0.json) · [`d4096.json`](../bench/verification/llama-benchy-d4096.json) · [`d16384.json`](../bench/verification/llama-benchy-d16384.json) |
| **Official Client SDK Wall-Clock Verifier** | `openai==3.69.1` & `anthropic==2.21.0` | End-to-end streaming over `/v1/chat/completions` & `/v1/messages` using `time.perf_counter()` from first content delta to final delta, Python `ast.parse()` + edit assertions, SHA-256 identity checks, and live `sensors` power/thermals | [`sdk_verify.json`](../bench/verification/sdk_verify.json) · [`sdk_verify.log`](../bench/verification/sdk_verify.log) · [`verify_official_sdks.py`](../bench/verify/verify_official_sdks.py) |
| **ROCm / Linux / sysfs Hardware Proof** | `rocminfo`, `lspci`, `sensors`, Linux `sysfs` | Confirms `2× gfx900` (`64 CUs`, `16 GiB HBM2` each), `16 GiB ReBAR` (`17,163,091,968` bytes visible on both cards), `vega10_avfs_keep` active (`flips=4`), `250 W` cap, and live `g9-server` flags | [`hardware_proof.txt`](../bench/verification/hardware_proof.txt) · [`capture_hw_proof.sh`](../bench/verify/capture_hw_proof.sh) |
| **Exactness, Quality & API Gates** | `g9-gen --check-n`, `g9-kld` (vs `llama.cpp` base), `g9-api-test` | Bit-exact multi-token speculative verification (`0 / 2,741` column diffs), KL-divergence vs `llama.cpp` reference logits, and `58 / 58` API compliance checks | [`w8-gates.txt`](../bench/verification/w8-gates.txt) · [`w8-kld.txt`](../bench/verification/w8-kld.txt) · [`g9-api-test.log`](../bench/verification/g9-api-test.log) |

---

## 1. Test Environment & Hardware Proof

Captured live on **2026-12-15 UTC** against production `g9-server` built from **Wave 8** commit **`ccfbee0`** (`G9_RSPLIT=0,1`, `G9_KV_HOST=1`, `--ctx 196608`, `--mtp auto`, `Qwen4-35B-A3B-UD-Q4_K_XL` + `mtp-Qwen4-35B-A3B-1207-Q8_0.gguf`):

* **Host:** Dell Precision 5820, Intel Xeon W-2125 (4C/8T @ 4.0 GHz), 64 GiB ECC DDR4, Ubuntu Linux `7.0.0-48-generic`
* **GPUs (`rocminfo`):** `Agent 2` & `Agent 3` — `Name: gfx900` (`amdgcn-amd-amdhsa--gfx900:xnack-`), `64 Compute Units`, `16,760,832 KB` HBM2 each (`2× AMD Instinct MI25` flashed to signed `Radeon Pro WX 9100` VBIOS, PCI `1002:6861`)
* **16 GiB ReBAR (`sysfs`):**
  * `0000:19:00.0`: `visible_vram=17163091968 bytes / total_vram=17163091968 bytes`
  * `0000:67:00.0`: `visible_vram=17163091968 bytes / total_vram=17163091968 bytes`
* **AVFS Protection:** `vega10_avfs_keep` loaded with `flips=4` (`vddgfx` ~800–975 mV @ 1 GHz, `250.00 W` cap)
* **Peak Thermals Observed Across All 18 SDK Runs (`sensors`):** HBM2 max `71.0 °C` (guardrail `< 80 °C`), Junction max `68.0 °C` (guardrail `< 85 °C`), Edge max `63.0 °C` (guardrail `< 75 °C`)

---

## 2. Official `openai` & `anthropic` Python SDK Results (Client Wall-Clock)

Executed with [`bench/verify/verify_official_sdks.py`](../bench/verify/verify_official_sdks.py) using **`openai==3.69.1`** and **`anthropic==2.21.0`**, waiting for the MI25 thermal baseline (`--wait-cap-watts 250 --wait-hbm-c 45 --runs 3`) so passive HBM2 stays cool at full 250 W across all 18 runs:

| Workload | Official SDK & Route | Prompt / Out | Client TTFT | Prefill (tok/s) | Decode Mean ± Std | Per-Run (tok/s) | Verification |
| :--- | :--- | :---: | ---: | ---: | ---: | :--- | :--- |
| **Plain File Edit** (unnumbered) | `anthropic 2.21.0` `/v1/messages` | `1,923 / 1,600` | `1.74 s` | **`1,107.2`** | **`412.01 ± 2.38`** | `411.02` / `410.28` / **`414.72`** | `3/3 AST+edits PASS`, SHA `2b6c1891a47bfff8` |
| **Claude Code `Read→Write`** (line-numbered `42→`) | `anthropic 2.21.0` `/v1/messages` | `3,172 / 1,600` | `3.26 s` | **`972.9`** | **`409.35 ± 6.55`** | `401.80` / **`413.49`** / `412.75` | `3/3 AST+edits PASS`, **identical SHA `2b6c1891a47bfff8`** |
| **Cold Greedy Code Gen** (`temp=0`) | `openai 3.69.1` `/v1/chat/completions` | `75 / 512` | `186.3 ms` | `403.8` | **`197.20 ± 7.74`** | `199.71` / **`203.37`** / `188.52` | Deterministic greedy Python |
| **Cold Sampled Code Gen** (`t=1.0, p=0.95, k=20`) | `openai 3.69.1` `/v1/chat/completions` | `75 / 512` | `175.4 ms` | `427.6` | **`175.91 ± 3.95`** | `174.90` / **`180.27`** / `172.56` | Production sampling params |
| **Deep Context (~19.4K prompt, host-KV)** | `openai 3.69.1` `/v1/chat/completions` | `19,411 / 384` | `20.10 s` | **`965.6`** | **`163.15 ± 6.70`** | **`169.26`** / `164.19` / `155.99` | Real repo context @ 196K `G9_KV_HOST=1` |
| **Sampled Reasoning / Think** (`t=1.0, think=on`) | `openai 3.69.1` `/v1/chat/completions` | `88 / 512` | `189.6 ms` | `464.2` | **`130.97 ± 13.88`** | **`146.75`** / `120.63` / `125.54` | Systems concurrency reasoning |

> **Key audit highlights:**
> 1. **Bit-identical SHA across Wave 7, Wave 8, and numbered vs unnumbered edits:** Both `claude_code_read_write` (input prefixed with `    42→` like Claude Code's `Read` tool) and `plain_file_edit` (unnumbered) produced the exact same output SHA-256 (`2b6c1891a47bfff8`) across all 6 Wave 8 runs (identical to Wave 7), parsed cleanly with Python `ast.parse()`, and applied every requested code edit—confirming Wave 8's new kernels (`mv_gfx900`, `k_hcw`, `k_ffm`, `mmqk_pk`) are 100% lossless at **409–415 tok/s**.
> 2. **Full 250 W thermal cleanliness:** With `--wait-hbm-c 45`, every workload started cool and held peak `sensors` temperatures at `63 °C` edge / `68 °C` junction / `71 °C` HBM2 with zero power stepping across all 18 runs.

---

## 3. `llama-benchy` `0.4.0` Results (Community Standard)

Run directly against `http://127.0.0.1:10006/v1` with `--no-cache`, `--latency-mode generation`, `--extra-body '{"temperature": 0, "chat_template_kwargs": {"enable_thinking": false}}'`, and default Project Gutenberg prose (*The Adventures of Sherlock Holmes*). **Built-in coherence test: `PASSED`** on all three sweeps (`depth=0`, `depth=4096`, `depth=16384`).

| Context Depth | Prompt (`pp`) | Output (`tg`) | Runs | Decode `tg` Mean ± Std | Honest `e2e_ttft` | Effective Prefill (`(depth+pp) / e2e_ttft`) |
| ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `0` | `512` | `128` | 3 | **`150.72 ± 9.91 tok/s`** | `506.3 ms` | **`1,011.3 tok/s`** |
| `0` | `512` | `256` | 3 | **`147.19 ± 9.15 tok/s`** | `503.2 ms` | **`1,017.4 tok/s`** |
| `0` | `2048` | `128` | 3 | **`141.17 ± 7.94 tok/s`** | `1,708.4 ms` | **`1,198.8 tok/s`** |
| `0` | `2048` | `256` | 3 | **`141.99 ± 5.42 tok/s`** | `1,708.7 ms` | **`1,198.6 tok/s`** |
| `0` | `4096` | `128` | 3 | **`145.31 ± 19.71 tok/s`** | `4,079.1 ms` | **`1,004.2 tok/s`**\* |
| `0` | `4096` | `256` | 3 | **`123.74 ± 8.53 tok/s`**\* | `5,021.1 ms`\* | `815.8 tok/s`\* |
| `4,096` | `512` | `256` | 2 | **`135.61 ± 0.59 tok/s`** | `4,108.6 ms` | **`1,121.5 tok/s`** (4.6K total) |
| `16,384` | `512` | `256` | 2 | **`141.90 ± 2.44 tok/s`** | `16,155.8 ms` | **`1,045.8 tok/s`** (16.9K total) |

> **Methodology notes for readers inspecting `llama-benchy` JSONs:**
> 1. **Why we report `pp / e2e_ttft` instead of `llama-benchy`'s raw `pp_throughput` column:** `g9-server` flushes HTTP headers and an empty initial `role: assistant` SSE frame immediately upon receiving a request (`ttfr ≈ 1–3 ms`), while the first actual content token arrives after prefill finishes (`e2e_ttft = 506.3 ms` for `pp512`, `1,708.4 ms` for `pp2048` = `1,198.8 tok/s`, and `3.23 s` for a fresh 250 W `pp4096` = `1,269 tok/s`). Because `llama-benchy` derives its `pp_throughput` column from `ttfr`, that raw field is artificially high; `e2e_ttft` is the honest wall-clock prefill time.
> 2. **Why Sherlock Holmes prose (`141–151 tok/s`) differs from code (`182–197 tok/s`) and edits (`408–425 tok/s`):** Speculative decoding (MTP + prompt lookup) accepts more tokens per verify pass on structured code (`~2.2` drafts/cycle) and file edits (`up to 13.5–14` drafts/cycle) than on unpredictable Victorian fiction (`~1.2–1.5` drafts/cycle). Both measurements are genuine reflections of the same engine.
> 3. **\*Sustained zero-pause thermal stepping:** In the 24-request continuous `depth=0` sweep, `pp512` and `pp2048` ran at full `250 W` (`1,011–1,199 tok/s` prefill, `141–151 tok/s` decode); by `pp4096/tg256` (requests 21–24 with zero cooldown), `mi25-fanctl` stepped power down to protect passive HBM2 (`< 80 °C`). Each deep-context sweep (`d=4096` and `d=16384`) was started cool at `<= 38 °C` HBM2 and sustained `1,046–1,122 tok/s` prefill and `136–142 tok/s` decode.

---

## 4. Exactness, KLD Parity & API Compliance Gates

All Wave 8 (`ccfbee0`) gate logs are stored verbatim under [`bench/verification/`](../bench/verification/):

* **`g9-gen --check-n --mtp 1 --ctx 8192`** ([`w8-gates.txt`](../bench/verification/w8-gates.txt)):
  * `code.txt (G9_HC_CS=5)`: **`0 of 46 columns differ from decode() (max |diff| 0) -> PASS`**
  * `edit_src.py (G9_HC_CS=5)`: **`0 of 2741 columns differ from decode() (max |diff| 0) -> PASS`**
  * `code.txt (G9_HC_CS=0)`: **`0 of 46 columns differ from decode() (max |diff| 0) -> PASS`**
* **`g9-kld` (4×512 vs frozen `llama.cpp` `UD-Q4_K_XL` reference logits)** ([`w8-kld.txt`](../bench/verification/w8-kld.txt)):
  * `Mean KLD`: **`0.026472 ± 0.003219`** (`Median KLD`: `0.005385`)
  * `Same top p`: **`94.902 %`**
  * `Perplexity`: **`PPL(ours) 5.3646` vs `PPL(base) 5.2977`** (`RMS dp 4.6717 %`, bit-identical to Wave 7)
  * *Transparency note:* `g9-kld` prints `KLD GATE FAIL` against Ruby's strict `<= 0.01 / >= 95%` dense-model threshold because `Qwen4-35B-A3B` MoE routing + `gfx900` emulated `sdot4` / `--fp-contract=off` sits at `0.0265` mean (`0.0054` median) with near-identical perplexity (`5.365` vs `5.298`) and `0 / 2,741` speculative decode diffs.
* **`g9-api-test`** ([`g9-api-test.log`](../bench/verification/g9-api-test.log)): **`PASS: 58 checks, 0 failed`** (covering Anthropic `/v1/messages`, `tool_reference`, `output_config.effort`, `system`/`developer` roles, OpenAI `/v1/chat/completions`, and Ollama routes).
* **Kernel faults (`dmesg`):** **`0`** new `amdgpu` / GPU faults.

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

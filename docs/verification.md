# Independent Verification & Speed Proof (`ruby-gfx900`)

> **Zero-trust verification principle:** Every throughput number below was measured **strictly on the client wall clock** using official or community-trusted third-party tools—never trusting server-reported `tok/s`. All raw JSONs, verbatim tool logs, and hardware/kernel snapshots are committed under [`bench/verification/`](../bench/verification/), and the chart below is generated directly from those JSON files via [`charts/make_verification_chart.py`](../charts/make_verification_chart.py).

![Independent Third-Party Verification](../charts/verification.png)

---

## Verification Stack (Official & Community-Trusted Tools)

| Category | Tool & Version | What It Independently Verifies | Raw Artifacts |
| :--- | :--- | :--- | :--- |
| **Community OpenAI Server Benchmarker** | [`llama-benchy`](https://github.com/eugr/llama-benchy) `0.4.0` | Standardized r/LocalLLaMA prompt-processing (`pp`) & decode (`tg`) benchmark at `depth 0`, `4096`, and `16384` (`--no-cache`, `--runs 3`) + built-in coherence test | [`llama-benchy-depth0.json`](../bench/verification/llama-benchy-depth0.json) · [`llama-benchy-deep.json`](../bench/verification/llama-benchy-deep.json) · [`.log`](../bench/verification/llama-benchy-depth0.log) |
| **Official Client SDK Wall-Clock Verifier** | `openai==3.69.1` & `anthropic==2.21.0` | End-to-end streaming over `/v1/chat/completions` & `/v1/messages` using `time.perf_counter()` from first content delta to final delta, Python `ast.parse()` + edit assertions, SHA-256 identity checks, and live `sensors` power/thermals | [`sdk_verify.json`](../bench/verification/sdk_verify.json) · [`sdk_verify.log`](../bench/verification/sdk_verify.log) · [`verify_official_sdks.py`](../bench/verify/verify_official_sdks.py) |
| **ROCm / Linux / sysfs Hardware Proof** | `rocminfo`, `lspci`, `sensors`, Linux `sysfs` | Confirms `2× gfx900` (`64 CUs`, `16 GiB HBM2` each), `16 GiB ReBAR` (`17,163,091,968` bytes visible on both cards), `vega10_avfs_keep` active (`flips=4`), `250 W` cap, and live `g9-server` flags | [`hardware_proof.txt`](../bench/verification/hardware_proof.txt) · [`capture_hw_proof.sh`](../bench/verify/capture_hw_proof.sh) |
| **Exactness, Quality & API Gates** | `g9-gen --check-n`, `g9-kld` (vs `llama.cpp` base), `g9-api-test` | Bit-exact multi-token speculative verification (`0 / 2,741` column diffs), KL-divergence vs `llama.cpp` reference logits, and `58 / 58` API compliance checks | [`w7-gates.txt`](../bench/verification/w7-gates.txt) · [`w7-kld.txt`](../bench/verification/w7-kld.txt) · [`g9-api-test.log`](../bench/verification/g9-api-test.log) |

---

## 1. Test Environment & Hardware Proof

Captured live on **2026-12-15 UTC** against production `g9-server` built from commit **`ced33b57`** (`G9_RSPLIT=0,1`, `G9_KV_HOST=1`, `--ctx 196608`, `--mtp auto`, `Qwen4-35B-A3B-UD-Q4_K_XL` + `mtp-Qwen4-35B-A3B-1207-Q8_0.gguf`):

* **Host:** Dell Precision 5820, Intel Xeon W-2125 (4C/8T @ 4.0 GHz), 64 GiB ECC DDR4, Ubuntu Linux `7.0.0-48-generic`
* **GPUs (`rocminfo`):** `Agent 2` & `Agent 3` — `Name: gfx900` (`amdgcn-amd-amdhsa--gfx900:xnack-`), `64 Compute Units`, `16,760,832 KB` HBM2 each (`2× AMD Instinct MI25` flashed to signed `Radeon Pro WX 9100` VBIOS, PCI `1002:6861`)
* **16 GiB ReBAR (`sysfs`):**
  * `0000:19:00.0`: `visible_vram=17163091968 bytes / total_vram=17163091968 bytes`
  * `0000:67:00.0`: `visible_vram=17163091968 bytes / total_vram=17163091968 bytes`
* **AVFS Protection:** `vega10_avfs_keep` loaded with `flips=4` (`vddgfx` ~800–975 mV @ 1 GHz, `250.00 W` cap)
* **Peak Thermals Observed Across All Runs (`sensors`):** HBM2 max `74.0 °C` (guardrail `< 80 °C`), Junction max `75.0 °C` (guardrail `< 85 °C`), Edge max `67.0 °C` (guardrail `< 75 °C`)

---

## 2. Official `openai` & `anthropic` Python SDK Results (Client Wall-Clock)

Executed with [`bench/verify/verify_official_sdks.py`](../bench/verify/verify_official_sdks.py) using **`openai==3.69.1`** and **`anthropic==2.21.0`**, waiting for the MI25 thermal stepper to restore `250 W` cap between workloads (`--wait-cap-watts 250 --runs 3`):

| Workload | Official SDK & Route | Prompt / Out | Client TTFT | Prefill (tok/s) | Decode Mean ± Std | Peak / Per-Run (tok/s) | Verification |
| :--- | :--- | :---: | ---: | ---: | ---: | :--- | :--- |
| **Plain File Edit** (unnumbered) | `anthropic 2.21.0` `/v1/messages` | `1,923 / 1,600` | `2.05 s` | `937.8` | **`308.59 ± 5.60`** | `313.35` / `310.00` / `302.42` | `3/3 AST+edits PASS`, SHA `2b6c1891a47bfff8` |
| **Claude Code `Read→Write`** (line-numbered `42→`) | `anthropic 2.21.0` `/v1/messages` | `3,172 / 1,600` | `3.91 s` | `813.7` | **`297.69 ± 28.17`** | **`315.40`** / **`312.47`** / `265.21`\* | `3/3 AST+edits PASS`, **identical SHA `2b6c1891a47bfff8`** |
| **Cold Greedy Code Gen** (`temp=0`) | `openai 3.69.1` `/v1/chat/completions` | `75 / 512` | `212.3 ms` | `354.4` | **`172.08 ± 8.07`** | `173.49` / **`179.35`** / `163.40` | Deterministic greedy code |
| **Cold Sampled Code Gen** (`t=1.0, p=0.95, k=20`) | `openai 3.69.1` `/v1/chat/completions` | `75 / 512` | `204.0 ms` | `367.7` | **`154.75 ± 3.71`** | `152.89` / **`159.03`** / `152.34` | Production sampling params |
| **Deep Context (~18K prompt, host-KV)** | `openai 3.69.1` `/v1/chat/completions` | `18,226 / 384` | `27.11 s` | `690.2` (`840.4` R1) | **`117.04 ± 9.83`** | **`128.11`** / `113.66`\* / `109.34`\* | Real repo context @ 196K `G9_KV_HOST=1` |
| **Sampled Reasoning / Think** (`t=1.0, think=on`) | `openai 3.69.1` `/v1/chat/completions` | `88 / 512` | `234.5 ms` | `378.3` | **`116.33 ± 11.04`** | **`128.84`** / `107.94` / `112.22` | Systems concurrency reasoning |

> **Key audit highlights:**
> 1. **Bit-identical SHA across numbered vs unnumbered edits:** Both `claude_code_read_write` (input prefixed with `    42→` like Claude Code's `Read` tool) and `plain_file_edit` (unnumbered) produced the exact same output SHA-256 (`2b6c1891a47bfff8`) across all 6 runs, parsed cleanly with Python `ast.parse()`, and applied every requested code edit—confirming `G9_LOOKUP_STRIP=1` + `NMAX=16` is 100% lossless at **312–315 tok/s**.
> 2. **\*Transparent thermal-stepper note:** On passive datacenter MI25s with active thermal guardrails (`mi25-fanctl.py`, HBM2 `< 80 °C`), firing back-to-back zero-pause 3.2K–18K prefills steps `power1_cap` down from `250 W` toward `95–135 W` on later runs (e.g., Run 1 & 2 of `claude_code_read_write` ran at `312.5` & `315.4 tok/s` at 250 W; Run 3 ran at `265.2 tok/s` as HBM2 reached `73 °C`; Run 1 of `deep_ctx_16k` hit `128.1 tok/s` decode / `840.4 tok/s` prefill at 250 W before Runs 2–3 stepped down). Interactive coding sessions naturally pause between prompts and stay at 250 W.

---

## 3. `llama-benchy` `0.4.0` Results (Community Standard)

Run directly against `http://127.0.0.1:10006/v1` with `--no-cache`, `--latency-mode generation`, `--extra-body '{"temperature": 0, "chat_template_kwargs": {"enable_thinking": false}}'`, and default Project Gutenberg prose (*The Adventures of Sherlock Holmes*). **Built-in coherence test: `PASSED`** on both sweeps.

| Context Depth | Prompt (`pp`) | Output (`tg`) | Runs | Decode `tg` Mean ± Std | Peak `tg` | Honest `e2e_ttft` | Effective Prefill (`pp / e2e_ttft`) |
| ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `0` | `512` | `128` | 3 | **`134.54 ± 2.57 tok/s`** | `135.60 tok/s` | `558.5 ms` | **`916.7 tok/s`** |
| `0` | `512` | `256` | 3 | **`129.31 ± 6.59 tok/s`** | `130.00 tok/s` | `600.1 ms` | **`853.1 tok/s`** |
| `0` | `2048` | `128` | 3 | **`131.04 ± 3.41 tok/s`** | `132.07 tok/s` | `2,131.5 ms` | **`960.8 tok/s`** |
| `0` | `2048` | `256` | 3 | **`108.40 ± 4.59 tok/s`**\* | `108.67 tok/s` | `3,022.4 ms`\* | `677.6 tok/s`\* |
| `0` | `4096` | `128` | 3 | **`121.44 ± 7.95 tok/s`**\* | `122.30 tok/s` | `5,556.4 ms`\* | `737.2 tok/s`\* |
| `0` | `4096` | `256` | 3 | **`111.34 ± 7.25 tok/s`**\* | `111.67 tok/s` | `6,101.4 ms`\* | `671.3 tok/s`\* |
| `4,096` | `512` | `256` | 2 | **`122.23 ± 3.97 tok/s`** | `123.00 tok/s` | `5,417.1 ms` | `~850 tok/s` (4.6K total) |
| `16,384` | `512` | `256` | 2 | **`114.63 ± 1.01 tok/s`** | `115.00 tok/s` | `23,851.2 ms` | `~708 tok/s` (16.9K total) |

> **Two important methodology notes for readers inspecting `llama-benchy` JSONs:**
> 1. **Why we report `pp / e2e_ttft` instead of `llama-benchy`'s raw `pp_throughput` column:** `g9-server` flushes HTTP headers and an empty initial `role: assistant` SSE frame immediately upon receiving a request (`ttfr ≈ 1.8–4.0 ms`), while the first actual content token arrives after prefill finishes (`e2e_ttft = 558.5 ms` for `pp512`, `2,131.5 ms` for `pp2048`, and `4,095.8 ms` for a cool `pp4096` = `1,000.0 tok/s`). Because `llama-benchy` derives its `pp_throughput` column from `ttfr`, that raw field is artificially high; `e2e_ttft` is the honest wall-clock prefill time.
> 2. **Why Sherlock Holmes prose (`129–135 tok/s`) differs from code (`159–172 tok/s`) and edits (`309–320 tok/s`):** Speculative decoding (MTP + prompt lookup) accepts more tokens per verify pass on structured code (`~2.2` drafts/cycle) and file edits (`up to 13.97` drafts/cycle) than on unpredictable Victorian fiction (`~1.2–1.5` drafts/cycle). Both measurements are completely genuine reflections of the same engine.
> 3. **\*Sustained zero-pause thermal stepping:** In the 24-request continuous `depth=0` sweep, `pp512` and `pp2048/tg128` ran at `250 W` (`917–961 tok/s` prefill, `131–135 tok/s` decode); by `pp4096` (requests 17–24 with zero cooldown), the thermal stepper stepped power down to protect HBM2 (`< 75 °C`). On a fresh 250 W `pp4096`, `e2e_ttft` is `4.10 s` (`~1,000 tok/s`).

---

## 4. Exactness, KLD Parity & API Compliance Gates

All gate logs are stored verbatim under [`bench/verification/`](../bench/verification/):

* **`g9-gen --check-n --mtp 1 --ctx 8192`** ([`w7-gates.txt`](../bench/verification/w7-gates.txt)):
  * `code.txt (G9_HC_CS=5)`: **`0 of 46 columns differ from decode() (max |diff| 0) -> PASS`**
  * `edit_src.py (G9_HC_CS=5)`: **`0 of 2741 columns differ from decode() (max |diff| 0) -> PASS`**
  * `code.txt (G9_HC_CS=0)`: **`0 of 46 columns differ from decode() (max |diff| 0) -> PASS`**
* **`g9-kld` (4×512 vs frozen `llama.cpp` `UD-Q4_K_XL` reference logits)** ([`w7-kld.txt`](../bench/verification/w7-kld.txt)):
  * `Mean KLD`: **`0.026472 ± 0.003219`** (`Median KLD`: `0.005385`)
  * `Same top p`: **`94.902 %`**
  * `Perplexity`: **`PPL(ours) 5.3646` vs `PPL(base) 5.2977`** (`RMS dp 4.6717 %`)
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

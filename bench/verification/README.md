# Independent Verification Artifacts (`ruby-gfx900`)

This directory contains **raw outputs** from official and community-trusted tools run against a live dual-AMD Instinct MI25 (`gfx900`, 32 GiB HBM2, 196K host-KV) `g9-server` instance (**Wave 9**, commit `9f9ca01`).

See [`docs/verification.md`](../../docs/verification.md) for the full narrative analysis and methodology, or reproduce every file yourself with:

```bash
BASE_URL=http://127.0.0.1:8080 MODEL=qwen4-35b-a3b-q4 ./bench/verify/run_verification.sh
```

## Artifact Inventory

| File | Tool | What It Proves |
| :--- | :--- | :--- |
| [`llama-benchy-depth0.json`](llama-benchy-depth0.json) / [`.log`](llama-benchy-depth0.log) | [`llama-benchy`](https://github.com/eugr/llama-benchy) `0.4.0` | Standardized r/LocalLLaMA OpenAI endpoint benchmark (`pp512`, `pp2048`, `pp4096`, `tg128`, `tg256`, `--no-cache`, `--runs 3`) + coherence test PASS |
| [`llama-benchy-d4096.json`](llama-benchy-d4096.json) / [`llama-benchy-d16384.json`](llama-benchy-d16384.json) | [`llama-benchy`](https://github.com/eugr/llama-benchy) `0.4.0` | Deep-context decode & prefill (`depth 4096` and `depth 16384`, `--no-cache`, coherence PASS) with host-RAM KV (`G9_KV_HOST=1`) |
| [`sdk_verify.json`](sdk_verify.json) / [`.log`](sdk_verify.log) | Official `openai` + `anthropic` Python SDKs | Zero-trust client-side wall-clock streaming (`perf_counter`) across cold greedy code, sampled code, reasoning, Claude Code `Read → Write` numbered-line edits (`AST+edits PASS`), plain file edits, and 19.9K deep context, with live `sensors` power & thermal readings |
| [`hardware_proof.txt`](hardware_proof.txt) | `rocminfo`, `lspci`, `sensors`, sysfs | Verifies `2× gfx900` (`64 CUs`, `16 GiB HBM2` each), `16 GiB ReBAR` (`17163091968` bytes visible per card), `vega10_avfs_keep` active (`flips=4`), `250 W` cap, and live `g9-server` flags |
| [`g9-api-test.log`](g9-api-test.log) | `g9-api-test` | `58 / 58 PASS` compliance checks across `/v1/messages` (Anthropic / Claude Code), `/v1/chat/completions`, and Ollama routes |
| [`w9-gates.txt`](w9-gates.txt) & [`w9-kld-prefill.txt`](w9-kld-prefill.txt) | `g9-gen --check-n`, `g9-kld`, kernel log | `0 / 2,732` column diffs (`max \|diff\| = 0`), KLD `0.0265 ± 0.0032` decode and `0.0181 ± 0.0016` prefill (PPL `5.365` / `5.295` vs `5.298` `llama.cpp` reference), `0` GPU faults during the gates and benchmarks. `w9-gates.txt` is assembled from the gate logs |

# Sources for tok_per_dollar.png

Each speed is the fastest single-stream code-decode figure the linked project publishes for Qwen4-35B-A3B. Prices are our own estimates of Dec 2026 used and street prices, not quotes. Workloads differ, and every number is self-reported by its project.

| Card / system | tok/s | Workload | Source |
|---|---:|---|---|
| 2× AMD MI25 (ours) | 214.4 | ruby-gfx900 Wave 9 `143172f`, MTP, 1,200-token greedy code | [docs/verification.md](https://github.com/vega-bench/ruby-gfx900/blob/gfx900-mi25/docs/verification.md) |
| RTX 3090 | 790.5 | seppia v0.8, Hybrid DFlash2+Suffix, `int8` KV, HumanEval code, UD-IQ4_XS | [sfumato-ai/seppia](https://github.com/sfumato-ai/seppia#benchmarks) |
| RTX 4090 | 1,108.4 | seppia v0.8, same mode and quant | [sfumato-ai/seppia](https://github.com/sfumato-ai/seppia#benchmarks) |
| AMD MI50 32 GB | 219 | Ruby 2.1.3 server with MTP, code, UD-Q4_K_XL | [G0ldd1/ruby-gfx906](https://github.com/G0ldd1/ruby-gfx906) |
| Mac Studio M4 Max 64 GB | ~170 | oMLX 0.8.6rc1 + DFlash, 4-bit, one request | [@hqmank on X](https://x.com/hqmank/status/2129815692631503000) |
| Strix Halo 128 GB (Radeon 8060S) | 102.9 | llama.cpp Vulkan branch, MTP n-max 4, **Q8_0** | [sudoingX/qwen4-35b-mtp](https://github.com/sudoingX/qwen4-35b-mtp) |

Other 3090 references: [feveromo/qwen4-3090](https://github.com/feveromo/qwen4-3090) (313.5 code), [sayomiyori/qwen4-35b-a3b-lab](https://github.com/sayomiyori/qwen4-35b-a3b-lab) (691.2 short code, seppia). Stock llama.cpp with MTP on a 3090 is 177.7 ([sudoingX](https://github.com/sudoingX/qwen4-35b-mtp)).

Removed from the earlier chart because we found no published single-card source: RTX 5090, RTX 7900 XTX, RTX A6000 and M3 Ultra.

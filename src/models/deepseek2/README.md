# DeepSeek-Coder-V2-Lite-Instruct on Ruby

Experimental standalone target. Ruby's GGUF reader checks the Lite dimensions,
expert counts, special IDs and tensor layout. The vendored llama.cpp backend
handles latent attention and expert routing. The standalone build leaves Qwen services alone. Ruby's Qwen benchmarks don't predict the
speed of this path. The metadata checks cannot distinguish all fine-tunes,
so use the pinned Instruct file for reproducibility.

## CPU reference

Run from the Ruby checkout. Use a C++17 compiler, CMake 3.21+ and Python 3.
Allow 10.4 GB for the weights plus build space. The model is memory mapped.

```sh
cmake -S src/models/deepseek2 -B build-dsc -DCMAKE_BUILD_TYPE=Release
cmake --build build-dsc --target g9-deepseek -j4
model="$HOME/models/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf"
mkdir -p "$HOME/models"
curl -fL --retry 3 -C - 'https://huggingface.co/bartowski/DeepSeek-Coder-V2-Lite-Instruct-GGUF/resolve/8f248fa2072348f77a8bc37754e470de1f61866e/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf' -o "$model.part" &&
echo "603bd3f8a0281d16571da7c08bd661ee17ff0d1be6fcbd1b42242da257ef0bb8  $model.part" | sha256sum -c - &&
mv -n "$model.part" "$model"
echo "603bd3f8a0281d16571da7c08bd661ee17ff0d1be6fcbd1b42242da257ef0bb8  $model" | sha256sum -c -
```

Stop if verification fails. Skip the download if you already have a verified copy.

```sh
run=build-dsc/g9-deepseek
prompt='Complete this Python line: def add(a, b):'
"$run" "$model" --inspect
"$run" "$model" --prompt "$prompt" --tokens
"$run" "$model" --prompt "$prompt" -n 12 --json
python3 src/models/deepseek2/smoke.py "$run" "$model"
```

The x86 CPU reference returned 19 input tokens and greedy output IDs
`[41257,0,2158,3938,254,1157,2030,1770,63,344,4497,984]`.
This short probe checks decoding. It does not establish coding accuracy.
Use `--raw` to omit chat formatting while keeping BOS. Defaults are 2048
context tokens, four CPU threads and a 64-token reply budget.

## MI25 validation

On ROCm 6.3.4, a one-layer run matched the 12-token CPU probe. Full offload
initially produced corrupted text. Disabling the gfx906-only fast path with
`GGML_G906_MMVQ=0` restored coherent output and passed the chat smoke test.
The Python square-function example matched CPU exactly. The open-ended
addition prompt diverged after two tokens. This branch includes a permanent
dispatch guard. Repeating the complete V2 comparison without the environment
override is still [open](../../../docs/deepseek-roadmap.md).

[Measurement details](../../../docs/deepseek-benchmarks.md) · [Architecture](../../../docs/deepseek-architecture.md)

Use a separate build in a ROCm 6.3+ environment with gfx900 support in
the compiler and rocBLAS. Confirm the exhaust is powered and responding,
temperature monitoring works and the selected GPU is idle before offloading.
Keep existing services and power settings unchanged. If resources are in use,
defer the test. Use the verified model and prompt variables above.

```sh
cmake -S src/models/deepseek2 -B build-dsc-hip -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON -DGPU_TARGETS=gfx900 -DCMAKE_HIP_ARCHITECTURES=gfx900 -DGGML_CUDA_FA=OFF
cmake --build build-dsc-hip --target g9-deepseek -j4
run=build-dsc-hip/g9-deepseek
"$run" "$model" --inspect
HIP_VISIBLE_DEVICES=0 "$run" "$model" --gpu-layers 1 --prompt "$prompt" -n 12 --json
```

Check stderr for the device and offloaded layer count. Compare the IDs
and rendered text with the CPU reference. Investigate divergence before
increasing load. Floating-point differences can change greedy choices.
Stop on thermal issues, missing kernels, memory errors or invalid output.
Only after the first check passes and VRAM headroom is confirmed, try
all 27 blocks plus output on the same card.

```sh
HIP_VISIBLE_DEVICES=0 "$run" "$model" --gpu-layers 28 --prompt "$prompt" -n 12 --json
HIP_VISIBLE_DEVICES=0 python3 src/models/deepseek2/smoke.py "$run" "$model" --gpu-layers 28
```

## Local chat

```sh
build-dsc/g9-deepseek "$model" --port 8098
```

In a second terminal run

```sh
curl -sS http://127.0.0.1:8098/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-coder-v2-lite-instruct","messages":[{"role":"user","content":"Write a Python add function. Code only."}],"temperature":0,"max_tokens":64}'
```

Loopback only, no authentication. GET /health and /v1/models are available.
Send an optional system message followed by alternating user and assistant
text ending in a user message. Send history with each request. One request
runs at a time. Busy requests return 503. Only greedy, non-streaming text
is supported. Ctrl-C exits. No startup service is installed.

# DeepSeek V4.1 Flash miniature text probe

Use this guide to check token generation, GPU placement and cache behavior.
The [tiny-random checkpoint](https://huggingface.co/tiny-random/deepseek-v4.1-flash)
has random weights. **Expect nonsensical text.** Use the [V2 Lite guide](../deepseek2/README.md)
for trained code generation. Vision, DSpark and trained V4.1 Flash 1214 are outside this probe.

## Download and convert

Complete the [CPU build](../../../README.md#deepseek-quickstart) and stay in the repository root.
The standalone target lives in `src/models/deepseek2` and serves both models.
Use Linux x86-64, Bash, curl, sha256sum, Python 3.12 with venv and a network connection.
The source checkpoint is small, but the converter also downloads PyTorch and a separate
upstream checkout. Allow several GB of space. Run once in a fresh build directory.
The upstream checkout supplies the converter and independent build for comparisons.
Ruby links against its bundled copy.

```sh
set -eu
work="$PWD/build-dsc/fixture"
rev=8bc11f63e507ef62cdd4d64fb8b2a4d85c915833
model="$work/$rev"
upstream="$work/upstream"
mkdir -p "$model"
for f in README.md config.json tokenizer.json tokenizer_config.json chat_template.jinja model.safetensors; do
  curl -fsSL --retry 3 "https://huggingface.co/tiny-random/deepseek-v4.1-flash/resolve/$rev/$f" -o "$model/$f"
done
echo "53aae999fdcacd310c400a2fc3112bb68ce35588441784c75dca5820abf0f35b  $model/model.safetensors" | sha256sum -c -
git init -q "$upstream"
git -C "$upstream" fetch --depth 1 https://github.com/ggml-org/llama.cpp.git 1e64a02f0e2f3d590e7a29b3e91c9b63a63e9ce4
git -C "$upstream" checkout -q --detach FETCH_HEAD
python3.12 -m venv "$work/env"
. "$work/env/bin/activate"
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0
python -m pip install "$upstream/gguf-py" transformers==5.27.1 sentencepiece==0.2.3 protobuf==7.37.0 tiktoken==0.14.0 safetensors==0.8.0 numpy==2.5.5
OMP_NUM_THREADS=2 python "$upstream/convert_hf_to_gguf.py" "$model" --outfile "$work/tiny.gguf" --outtype f16
echo "350824a4176ad37c0ef27e64a277eb142d9f8cf5032f8602c90fae849d82f4f6  $work/tiny.gguf" | sha256sum -c -
```

The tested GGUF contains 171 text tensors. Keep the checkpoint README in
the input directory because it supplies the base-model metadata.
If yours differs, check the source revision and conversion environment before comparing logits.

## Check the CPU runner

Run from the repository root. These commands work in a new shell.

```sh
fixture=build-dsc/fixture/tiny.gguf
run=build-dsc/g9-deepseek
"$run" "$fixture" --inspect
"$run" "$fixture" --ctx 512 --threads 2 --prompt hello -n 4 --json
"$run" "$fixture" --ctx 512 --threads 2 --port 8099
```

Look for `deepseek41` and `random_weights: true` in the inspection result.
The reference output IDs for `hello` are `[103460, 115093, 103460, 115093]`.
The last command holds the terminal open. From a second terminal in the same checkout run

```sh
curl -fsS http://127.0.0.1:8099/health
curl -fsS http://127.0.0.1:8099/probe -H 'Content-Type: application/json' -d '{"prompt":"hello","max_tokens":4}'
python3 src/models/deepseek41/smoke.py
```

Expect `PASS`. The test uses port 8099 and a 512-token context. It checks
input limits, a 291-token prompt and repeatability after a different request.
The loopback endpoint accepts raw text and 1–32 generated tokens. Ctrl-C stops it.

## Run on one or two MI25s

Use an idle system with working cooling and independent temperature monitoring.
The public runner does not manage the fans, power or thermal shutdown.
Use a ROCm build with gfx900 support in the compiler and rocBLAS.
The test environment used ROCm 6.3.4. If using a container, expose the GPU devices
and mount the working directory so the GGUF and outputs are accessible.

```sh
cmake -S src/models/deepseek2 -B build-dsc-hip -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON -DGPU_TARGETS=gfx900 -DCMAKE_HIP_ARCHITECTURES=gfx900 -DGGML_CUDA_FA=OFF
cmake --build build-dsc-hip --target g9-deepseek -j3
run=build-dsc-hip/g9-deepseek
fixture=build-dsc/fixture/tiny.gguf
HIP_VISIBLE_DEVICES=0 "$run" "$fixture" --gpu-layers 7 --threads 2 --ctx 512 \
  --lazy --prompt hello -n 8 --json --logits build-dsc/single.bin
```

Check stderr for `offloaded 7/7` and a ROCm buffer. With two cards, repeat
with device 1 alone and a fresh logit file. Then run the following loop.
Each trace and logit file is overwritten on rerun.

```sh
for devices in 0 0,1; do
  HIP_VISIBLE_DEVICES="$devices" LLAMA_MOE_CACHE_TRACE="build-dsc/$devices.trace" \
    "$run" "$fixture" --gpu-layers 7 --threads 2 --ctx 512 --lazy \
    --expert-cache-mib 4 --prompt hello -n 8 --json --logits "build-dsc/$devices.bin"
done
python3 src/models/deepseek41/routes.py build-dsc/0.trace build-dsc/0,1.trace
```

Look for both ROCm devices in the dual-card buffer log, cache statistics at exit
and 54 matching top-six sets for this short probe. The log shows the actual
placement. The HTTP health response only reports the requested backend.

## Compare with upstream CPU logits

Use the Ruby and upstream builds with the **same GGUF**. If the CPU
reference and HIP runs are on different machines, copy their dumps into the
same build directory before comparing. Use an AVX2 CPU and the Python environment above.

```sh
work="$PWD/build-dsc/fixture"
upstream="$work/upstream"
ref="$work/ref"
cmake -S "$upstream" -B "$ref" -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF \
  -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$ref" --target llama -j3
g++ -std=c++17 -I"$upstream/include" -I"$upstream/ggml/include" src/models/deepseek41/reference.cpp \
  -L"$ref/bin" -Wl,-rpath,"$ref/bin" -lllama -o "$work/reference"
"$work/reference" "$work/tiny.gguf" hello build-dsc/short.ref serial
build-dsc/g9-deepseek "$work/tiny.gguf" --serial --ctx 512 --threads 2 \
  --prompt hello -n 8 --json --logits build-dsc/cpu.bin
"$work/env/bin/python" src/models/deepseek41/compare.py build-dsc/short.ref build-dsc/cpu.bin
```

For the GPU comparisons replace the last argument with
`build-dsc/single.bin build-dsc/0.bin build-dsc/0,1.bin`. The comparison expects
eight rows of 129,280 native FP32 logits. It exits nonzero on greedy divergence.
See the [results and longer prompts](../../../docs/deepseek-benchmarks.md),
[architecture](../../../docs/deepseek-architecture.md) and [roadmap](../../../docs/deepseek-roadmap.md).

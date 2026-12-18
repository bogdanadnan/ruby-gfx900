# V4.1 text probe

The standalone Ruby compatibility runner uses the vendored llama.cpp implementation.
The random fixture exercises token generation and cache reset. Its output has no
semantic meaning. This path excludes vision, DSpark and the full 1214 checkpoint.

The deployed files are in /home/agent/ruby-v41-tiny on agent-headless.
The VM build workspace is /home/agent/ruby-deepseek.h5LnG2.
The converter under upstream is ggml-org/llama.cpp at
1e64a02f0e2f3d590e7a29b3e91c9b63a63e9ce4. With its Python environment activated,
reproduce the text conversion and build from the workspace root.

```sh
M=$HOME/models/tiny-random/deepseek-v4.1-flash/8bc11f63e507ef62cdd4d64fb8b2a4d85c915833
OMP_NUM_THREADS=2 python upstream/convert_hf_to_gguf.py "$M" --outfile tiny.gguf --outtype f16
cmake -S src/models/deepseek2 -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target g9-deepseek -j3
build/g9-deepseek tiny.gguf --ctx 512 --threads 2 --port 8099
```

From a second shell in the same VM workspace run

```sh
python3 src/models/deepseek41/smoke.py
curl -fsS http://127.0.0.1:8099/probe -H 'Content-Type: application/json' -d '{"prompt":"hello","max_tokens":4}'
```

Loopback only. Use 1–32 generated tokens. The probe uses raw input with BOS.
The deployed GGUF SHA-256 is 350824a4176ad37c0ef27e64a277eb142d9f8cf5032f8602c90fae849d82f4f6.
To restart after a reboot run the following on agent-headless.

```sh
cd ~/ruby-v41-tiny
./g9-deepseek tiny.gguf --ctx 512 --threads 2 --port 8099
```

## MI25 test build and numerical checks · 2026-12-18

The existing VM and Dell listeners use CPU. The test executable in
`~/ruby-test.yR3FYq/hip/g9-deepseek` on the Dell also supports HIP.
Run GPU tests under supervision with the fan powered and both power caps verified.
The temporary Dell probe scripts guard.py, tight.py and stress.py sample both
controllers, require fresh telemetry, airflow and two 20 W caps, and kill the
test at 60°C. The test executable is separate from the installed CPU listener.

Build in the ROCm 6.3.4 gfx900 environment with a clean build directory.

```sh
cmake -S src/models/deepseek2 -B hip -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON -DGPU_TARGETS=gfx900 -DCMAKE_HIP_ARCHITECTURES=gfx900 -DGGML_CUDA_FA=OFF
cmake --build hip --target g9-deepseek -j5
```

For the reference, use the upstream checkout pinned above in upstream/ with
CMake, an AVX2 CPU and NumPy for compare.py. The reference explicitly inserts
BOS to match Ruby. Both use the same GGUF. This checks backend agreement,
not the original Safetensors conversion or pretrained intelligence.

```sh
cmake -S upstream -B ref -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DLLAMA_BUILD_COMMON=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build ref --target llama -j3
g++ -std=c++17 -Iupstream/include -Iupstream/ggml/include src/models/deepseek41/reference.cpp \
  -Lref/bin -Wl,-rpath,"$PWD/ref/bin" -lllama -o reference
./reference tiny.gguf hello short.ref serial
```

In the HIP environment with the reference dump available, a single case is

```sh
HIP_VISIBLE_DEVICES=0,1 LLAMA_MOE_CACHE_TRACE=dual.trace hip/g9-deepseek tiny.gguf \
  --gpu-layers 7 --threads 2 --ctx 512 --lazy --expert-cache-mib 4 \
  --prompt hello -n 8 --json --logits dual.bin
python3 src/models/deepseek41/compare.py short.ref dual.bin
```

Use devices 0 or 1 alone for single-card trials. Omit the cache flag for
resident experts. The cache option keeps expert matrices in host memory with
an LRU device cache split by layer placement. Lazy mode requests mmap and
on-demand Engram rows. Use routes.py on two cache traces to compare top-six
sets. The trace includes slot lookups only. For serial Ruby prefill use
--serial. Logit dumps contain native FP32 rows and overwrite the specified
output file. Use a fresh path. The comparison measures KL through the first
diverging choice and exits nonzero on any greedy mismatch.

Prompts include hello, concatenated strings " test1" through " test85", and
" a" repeated 290 or 1152 times. For the last use reference mode stress
and --ctx 2048. The rest use serial and --ctx 512. Mode batch exercises
upstream batched prefill, which differed on the two intermediate prompts.

For storage and transfer simulation use `python3 src/models/deepseek41/transfers.py coder.gguf --hip`
on Linux. It reads 32 random aligned blocks from a large local file and times
warm mmap copies and synchronous pageable HIP uploads. The synthetic routing
simulation uses 1024 warmup tokens and 1024 measured tokens per scenario.
Hot routing selects from the first 48 experts on 80% of layer visits and from
all 384 otherwise. This models one cache tier at a time.

# V4.1 CPU text probe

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

# How Ruby runs DeepSeek on gfx900

The branch exposes one standalone executable, `g9-deepseek`. Its build entry
point is [src/models/deepseek2/CMakeLists.txt](../src/models/deepseek2/CMakeLists.txt).
It combines Ruby's GGUF reader with the bundled llama.cpp graph builder and
ggml CPU or HIP backends. The Qwen server, row splitting and MTP flags have
no role in this executable.

## From a checkpoint to a response

1. [The runner](../tools/g9-deepseek.cpp) inspects GGUF metadata. The V2 Lite
   check covers layer count, attention dimensions, expert layout, special tokens
   and selected tensor names. V4.1 requires the tiny six-layer, 128-wide,
   32-expert layout with six experts selected and BOS ID zero. A matching
   header alone cannot establish the provenance of a model.
2. [V2 Lite](../src/models/deepseek2/README.md) accepts messages through
   `/v1/chat/completions` or a CLI prompt. It formats user and assistant turns
   unless the CLI requests raw input. [Tiny V4.1](../src/models/deepseek41/README.md)
   exposes `/probe` and always uses raw text with an explicit beginning-of-sequence
   token. Both bind only to loopback.
3. Each request clears the context memory. The runner submits up to 256
   prompt tokens per decode call with microbatches of 128. `--serial` submits
   one token per call. Generation uses the largest finite logit and stops on
   an end token or the requested limit. Nonfinite logits fail the request.
4. Logit dumps from `--logits FILE` let the [comparison tool](../src/models/deepseek41/compare.py)
   check the output distributions while both runs still share the same history.

## Device placement

| Control | Effect |
|---|---|
| `--gpu-layers 0` | CPU execution by default |
| `--gpu-layers 7` | Request all six tiny V4.1 layers plus the output layer on GPU |
| `--gpu-layers 28` | Request all 27 V2 Lite blocks plus output on GPU |
| `HIP_VISIBLE_DEVICES=0,1` | Expose both GPUs to the layer scheduler |
| `--expert-cache-mib 4` | Keep routed expert matrices in host memory and request a shared 4 MiB device-cache budget |
| `--lazy` | Request a memory map and on-demand reads for tensors marked by the architecture |

The runner selects layer splitting. Check model and compute buffer logs for
both devices. A full offload count can still include CPU-mapped embeddings
and other host allocations. Individual cards need room for their assigned
weights, context state, buffers and cache.

The bundled [gfx906 matrix-vector implementation](../third_party/llama.cpp/ggml/src/ggml-cuda/g906-mmvq.cuh)
was previously selected for the broader GCN family. Its device implementation
is specific to gfx906. Commit `7055889` restricts dispatch to Vega 20 so
gfx900 uses the fallback. The V2 tests that isolated this issue used the
environment workaround described in the [results](deepseek-benchmarks.md).

## What moves between storage, RAM and VRAM

The model file can stay mapped while the OS caches recently accessed pages.
For V4.1 the per-layer token embedding table supports lazy row access.
The expert-cache option independently places matching routed expert matrices
on the host and enables the [backend cache](../third_party/llama.cpp/src/llama-moe-cache.cpp).
The cache budget is split across devices. A hit reuses a GPU slot. A miss
can upload weights already present in RAM. Only pages absent from RAM require
storage reads. Large prompt batches can take a different path from decoding.

Cache traces describe slot lookups. They do not count every model operation,
measure disk misses or establish how frequently a trained model reuses experts.
See [measurements](deepseek-benchmarks.md) and [remaining work](deepseek-roadmap.md).

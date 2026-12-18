# DeepSeek roadmap

This branch is experimental. The goal is a reproducible demonstration of
trained DeepSeek inference on gfx900. The [results](deepseek-benchmarks.md)
describe the evidence available so far.

## What works

- [V2 Lite](../src/models/deepseek2/README.md) generated text and passed the chat smoke test on CPU and one MI25 with the gfx906 fast path disabled.
- [Tiny V4.1](../src/models/deepseek41/README.md) ran on CPU, each MI25 separately and both together. The test covers greedy text decoding, lazy Engram reads and expert caching.
- A standalone upstream CPU reference, logit comparator, expert trace reader and synthetic transfer benchmark are available in the V4.1 directory.

## Next checks

1. **Repeat V2 full offload.** Use a clean build with the permanent dispatch guard and no environment workaround. Compare the addition and square prompts, then repeat the local chat test. Save the token IDs and runtime configuration.
2. **Resolve batched differences.** Hold the GGUF, token IDs, context and precision fixed. Vary prefill chunking, inspect the first differing logits and compare routing and cache state. Cross-check conversion against the original weights before drawing conclusions about the model. Follow the [contribution requirements](../CONTRIBUTING.md) for any numerical or kernel changes.
3. **Check the trained 1214 layout.** Verify all shard checksums, metadata, tensor shapes, quantization support and tokenizer behavior. Add an explicit model path for the trained checkpoint, retaining the miniature guard. Measure actual memory use with a short context before attempting longer requests.
4. **Demonstrate useful generation.** Start with the 128 GB host configuration and existing SATA SSD. Ask for a function that removes duplicates while preserving order. Review the generated code and check empty input, ordering and repeated values in isolation. Save the prompt, answer, test cases and results.
5. **Measure the bottleneck.** Compare cold and warm starts. Record time to first token, generation rate, peak RAM and VRAM, storage reads during decoding, page faults, swap, GPU power and temperatures. Repeat with multiple cache budgets and real routing traces.

## Hardware decisions

Defer further purchases until the trained checkpoint produces useful output
and the measurements identify a constraint. Consider more RAM for sustained
paging and faster storage for slow cold starts. If compute or PCIe dominates,
profile that path first. The underlying file size alone cannot predict speed.
The [architecture guide](deepseek-architecture.md) explains the memory tiers.

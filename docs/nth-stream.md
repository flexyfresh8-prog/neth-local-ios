# NTH Stream

## Install and run

Download the ARM64 IPA from the Extreme Offload Actions run. The unsigned package needs an external signer and an iPad-specific provisioning profile. The Impactor package carries an ad-hoc signature with capability requests for external signing. Check the IPA against the accompanying SHA-256 file before signing. The deployment target is iPadOS 18.

1. Open **Models & context** in NethLocal. Download both **Qwen4-35B-A3B** shards or select both files in **Import GGUF**. An interrupted download keeps the completed bytes and verified shards.
2. Select Qwen4 and leave **Extreme Offload Mode** on. Start with **Maximum Stability**, 512 tokens of context, prompt batch 1, a 256 MiB expert cache, Metal and uncached reads. iPadOS headroom controls the effective budget.
3. Run **Benchmark model storage** and **Run 32-token offline benchmark**. The first compares sequential and random reads across pread, F_NOCACHE and mmap. The second includes model load and reports inference metrics separately. Airplane Mode can verify local generation after download.
4. Use the dashboard to compare the byte-weighted hybrid and LRU hit rates on the same request sequence. For a warm-profile run, repeat the same prompt after unloading the model. **Balanced** enables predictive reads and increases I/O concurrency. Test it against **Maximum Stability** on the same prompt with a similar thermal state. Select **Maximum Metal**, **CPU + Metal** and **CPU mmap** in turn and repeat the benchmark to compare backends. The benchmark keeps each run’s summary until the app restarts.

## Model files

The catalog uses the [Unsloth UD-IQ2_XXS two-shard package](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/9bf175881f7277a5721b020e78d42b0983b07cb1/UD-IQ2_XXS). The downloader checks file size and SHA-256 for each shard. The publisher's larger IQ2_XS and IQ2_S packages and the ggml-org Q2_K package use different mixes. Some smaller releases require a separately supplied PLE file in a different packaging convention. The catalog uses the verified numbered two-shard package, including its PLE table.

| Shard | Bytes | SHA-256 |
| --- | ---: | --- |
| 00001 | 11,876,524,128 | `a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b` |
| 00002 | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |

The GGUF metadata identifies `qwen4exp`, 40 decoder layers, width 2,048, 256 routed experts with eight selected per token, one shared expert per layer, and 248,320 vocabulary entries. The router is 2,048 × 256 in F32. Expert slabs use IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS. Shared layer tensors and input/output embeddings total 2,067,370,496 bytes before runtime overhead. The IQ4_NL PLE table is 128 × 160,003,584 and occupies 11,520,258,048 bytes. The runtime uses its upstream lazy gather. The bundle is text-only in Extreme Offload Mode and leaves out the optional vision projector and speculative MTP execution.

## Cache and measurements

- The cache keys each expert with its layer. Decaying activation frequency and recency protect frequently used slots while allowing a new workload to replace them. Buffers remain bounded for the life of a context.
- The app saves aggregate per-layer activation counts and miss timing. It uses this history to initialize frequency scores and partition the next context's available cache across compatible tensor layouts. An iPadOS memory warning stops the current run, unloads the cache and reduces the next context, batch and cache sizes.
- An LRU comparison consumes the same routed IDs and the same cache allocation in each tensor-layout group. The dashboard weights an expert by the quantized bytes across its projections. It records a prefetch as demand I/O avoided only when the subsequently selected expert supplies the exact requested bytes.
- Direct expert reads use a bounded, double-buffered staging ring that Metal wraps once as shared memory. Transfer fences protect buffer reuse while other reads complete. The Metal model loader keeps routed weights outside the GPU weight ranges. Matrix kernels dequantize supported IQ2 weights during expert computation. Optional predictive prefetch puts one probable next-layer expert into a separate bounded buffer. It checks historical activation probability, observes actual reuse, and periodically retries after poor results. A pending prediction cannot delay demand work. Neither path changes the router.
- The CPU fallback reads experts through file mapping. The explicit cache, storage byte counters and predictive reads are features of the accelerated path. Hybrid mode can compute up to one quarter of cache misses on the CPU after the cache fills, while Metal executes the remaining experts and supported shared operations. Mapped bytes are bytes copied by the runtime and may be served by the OS page cache.
- This quant's 40 decoder layers select 290,979,840 bytes of expert weights per token before hits or read alignment. At 758 MB/s that is a ceiling of roughly 2.6 tok/s with zero hits and no compute costs. Reaching 5 tok/s requires at least 48% byte reuse under that bandwidth assumption, with additional reuse needed for other I/O and compute.
- The 32-token benchmark is a short functional check. A sustained A16 run is needed for actual per-token throughput, cache hit rates, thermal behavior and peak footprint. The dashboard reports end-to-end decode, Metal compute command-buffer time, demand storage wait, expert I/O/upload time and app footprint. The command-buffer clock covers graph work on the GPU. The storage clock measures time waiting for demand reads to finish. Those clocks may overlap.

The iPad build uses llama.cpp commit [d317870](https://github.com/ggml-org/llama.cpp/commit/d3178706c44cca43ac5f4c37b60715f9aa254938). The Windows companion retains its existing engine pin. See `scripts/check-nth-stream.cpp` for the inference equivalence and profiling test.

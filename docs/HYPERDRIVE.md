# Neth Local Hyperdrive — architecture, validation and performance report

Hyperdrive is the storage-backed expert engine of Neth Local 3.12.0 for the
EXTREME profile on iPad (A16 in particular): a mixture-of-experts MLX model
whose routed experts exceed memory keeps them on storage and still decodes as
fast as the flash, the cache and the router allow. This report records what
was built, why, what was measured, and what was not.

- Code: `Packages/HyperdriveCore` (the engine, pure Swift), `Packages/NethMLX/Storage` (the MLX glue, compiled into MLXLMCommon by `scripts/prepare-mlx.py`).
- Branch: `hyperdrive-a16`, based on `main` at `49ec530`, which is also tagged `baseline-before-hyperdrive`. `main` is untouched.
- Tests: `cd Packages/HyperdriveCore && swift test` (77 tests) and `scripts/check-glue-linux.sh` (9 tests against MLX built from its pinned sources, CPU backend). CI runs both on Linux; **the suite itself has not been run on macOS** — the Mac job compiles the package for iPad and exercises the engine end to end through `mlx-check` on Metal.

## 1. Why GPT-OSS expert biases were rejected

`Packages/NethMLX/Storage/ExpertStorage.swift` (baseline, `plan(path:linear:...)`) planned each expert projection from the `SwitchLinear` leaf modules and refused the whole model with `ExpertStorageError.unsupported("its experts carry biases")` when either:

```swift
guard linear.bias == nil, tensors["\(path).bias"] == nil else {
    throw ExpertStorageError.unsupported("its experts carry biases")
}
```

GPT-OSS builds every expert projection with `bias: true` (`SwiGLUSwitchGLU` in mlx-swift-lm, `MLXLLM/Models/GPTOSS.swift`), and its checkpoint ships `gate_proj.bias`, `up_proj.bias` and `down_proj.bias` of shape `[experts, outputs]` for every layer, so the first condition alone rejected the model. The refusal was correct: the storage layers passed `bias: nil` to `QuantizedSwitchLinear` and `StorageQuantizedSwitchLinear` never added a layer bias, so offloading GPT-OSS would have produced wrong numbers silently rather than an error. A second, quieter defect would have dropped the bias even if the first guard had passed: the excluded namespace is the projection path (`…mlp.experts.gate_proj`), so `<path>.bias` is skipped by the regular loader together with the weights, and nothing reloaded it.

The fix keeps the bias semantics of the resident model, not just the weights:

- `ExpertPlanner` records a `ResidentBias` per projection (rows = the expert slices of the stacked bias, or the per-expert bias tensors), validates it against the architecture adapter (`Architectures.swift`: `gpt-oss` requires every projection module to be built with a bias; `qwen3-moe`, `lfm2-moe` and `mixtral` build none, so a module that has one where the checkpoint has none is rejected; `olmoe` and the generic adapter leave it optional) and against the module (`biasShape`).
- `ExpertStorage.apply` reads every bias once into one resident `[experts, outputs]` array of the checkpoint's dtype, coalescing contiguous rows into single reads.
- `StorageQuantizedSwitchLinear` / `StorageSwitchLinear` add it exactly as upstream does — `result + MLX.expandedDimensions(bias[indices], axis: -2)` — after the experts' outputs, with the ids clamped to valid experts (an out-of-range router id would otherwise index past the bias tensor). A module built with a bias whose checkpoint has none keeps a zero bias (no term), as the regular loader does.
- Biases stay out of the cache: for GPT-OSS-20b they are 3 projections × 2880 outputs × 32 experts × 2 bytes ≈ 0.55 MB per layer at bf16 (≈13 MB over 24 layers) and are used by every token.

Validated numerically: `scripts/check-glue-linux.sh` compares the storage layers with resident `QuantizedSwitchLinear`/`SwitchLinear` modules holding the same tensors for affine 4-bit, mxfp4 and bf16 experts with biases, stacked and per-expert layouts, in decode, batch and prefill shapes (`GlueTests.swift`: maximum absolute difference below 0.05 on bf16 outputs, 0.0 in most cases).

## 2. Architecture

```
router → ids ──► ExpertStorage.projection
                   ├─ HyperdriveEngine.observe(group, experts)      RoutePredictor: next-pass / next-block
                   ├─ HyperdriveEngine.acquire(units)               Tier 2: CacheEngine (hot / warm / probation / prefetch)
                   │     hit → ExpertTensors (materialized MLX arrays)
                   │     miss → MLXExpertLoader.load → ExpertReader  Tier 3: WeightStore (pread / F_NOCACHE / mmap)
                   │              └─ mlx_load_safetensors_reader(VirtualSafetensors) → Load::eval_cpu
                   ├─ decode: one quantizedMM per routed expert (no stacked copy)
                   ├─ prefill: stacked chunks + gather_qmm
                   └─ + resident bias[ids]
```

### Tier 3 — storage (`WeightStore.swift`, `ExpertReader.swift`)

- One `PositionedFile` (or `MappedFile`) per safetensors file; headers parsed once, each tensor validated against the file size, header digests recorded (xxHash64) for the checksum index.
- `VirtualSafetensors` presents one expert's tensors as a small safetensors "file": a JSON header whose `data_offsets` are relative to the data block and whose data bytes resolve to byte ranges of the real files.
- `ExpertReader` hands that file to MLX itself through the C reader vtable (`mlx_io_reader_new` + `mlx_load_safetensors_reader`), so MLX creates every array and reads it: no intermediate `Data`, no staging buffer and no deallocator of this project's own. In the pinned MLX (`mlx/backend/common/load.cpp`), `Load::eval_cpu` allocates the array's buffer through MLX's allocator (`allocator::malloc(out.nbytes())`) and performs exactly one `reader->read(ptr, nbytes, offset)` per tensor on the I/O thread pool; the failure of a read is rethrown from a task queued on the load's stream (section 6). **Not measured:** whether, on a Metal device, that buffer is a shared `MTLBuffer` the GPU reads in place or CPU memory that Metal copies on first use — the Metal allocator is the active allocator by default there, but no copy was instrumented on the runner. What is verified is what the brief asked for: no memory mapping is relied on for GPU access.
- This is why memory mapping was not chosen: the brief's rule holds — a mapping does not give the GPU zero-copy access, since the bytes would still have to be copied into an MLX buffer — whereas a positioned read fills the buffer MLX itself allocated for the array that keeps it. `IOMode.mmap` remains available for measurement (`MLX_CHECK_IO=mmap`, the `stack` configuration uses it).
- Fixed-stride expert storage is what quantized MLX checkpoints already are: `SwitchLinear` stores every expert of a projection in one stacked tensor whose leading axis is the expert, so each expert is a contiguous byte range, read as one positioned read per tensor (weights, scales, quantization biases). Per-expert layouts (Mixtral-style `experts.<i>.<proj>.`) are planned through `ProjectionLayout.perExpert`. A repack of checkpoints into a packed expert file was therefore not needed for these formats; the planner rejects layouts it cannot validate (fused `gate_up_proj`, unknown names) with the reason.
- Coalescing: each tensor is one read; biases are read as runs of contiguous rows.

### Tier 2 — cache (`CacheEngine.swift`, `Budget.swift`, `HyperdriveEngine.swift`)

- Segmented LRU: `probation` (first access), `prefetch` (speculative, not demanded), `warm` (second use), `hot` (third). Eviction empties probation, then unused prefetches, then warm, then hot; within a segment the least recently used unpinned expert goes first.
- Frequency-aware admission: a decayed access count `f = f·2^(−Δ/halfLife) + 1` with a 256-access half-life; an expert is admitted to warm at 1.5 and promoted to hot at 2.5, so a one-time read (prefill of an unusual prompt) never displaces a repeatedly used expert. Evicted experts remember their frequency so a second demand re-admits them.
- Byte budgets per segment (hot 60 %, warm 25 %, probation 5 %, prefetch 10 % of the budget; a segment may use what the others leave). The budget defaults to everything the resident weights leave free above a 512 MB reserve, bounded to 64 MB … 8 GB, and the cap set by `cacheBytes` is never exceeded.
- Pins: a demanded expert is pinned for the next step (`pinnedUntil = step + 2`), so the pass that needs it cannot evict it; pins are dropped as steps advance.
- Memory pressure: `MemoryPressureMonitor` (DispatchSource, Darwin) feeds `HyperdriveEngine.setPressure`, which scales the budget by 1 / 0.75 / 0.5 / 0.25 as the pressure level rises and restores it as the system normalises; every 16 steps (`budgetCheckInterval`) the engine re-evaluates the budget against `os_proc_available_memory()`.
- Safe eviction: the cache holds `ExpertTensors` (MLX arrays). An eviction only drops the cache's reference; a graph that still uses those arrays keeps them alive through MLX's own reference counting, so nothing is freed under a pending GPU operation. The arrays are materialized by `MLX.eval` in the loader, before they are handed out, so the GPU never triggers a read.
- No copies by the engine: a tensor's bytes are read once into the array's own buffer and the cache stores the arrays; decode consumes them in place. (Any copy Metal itself makes on first use of a buffer is MLX's and was not measured, see Tier 3.)

### Prefetch (`Prefetch.swift`)

- `RoutePredictor` records each group's routed set per pass and learns (a) transitions: given this pass's experts, which experts followed in the next pass, (b) per-block transitions for the next layer group, and (c) popularity. Predictions mix the transition estimate with a shrunk popularity prior (shrinkage 2) and decay 0.995; state count is halved past 4096.
- `PrefetchQueue` holds unique requests, byte-budgeted, ordered by deadline step then probability; `cancelStale(currentStep:)` drops requests whose step passed; the engine refuses predictions below 0.30 (configurable) and speculative reads when the prefetch segment would exceed its share.
- Non-blocking: prefetch threads (QoS utility) pause while a demand read is in flight, so a token's own reads get the flash first. A demand that arrives while a speculative read of its expert is in flight joins that read (`joinedReads`) instead of reading twice.
- Dedup: one entry per expert in the queue and one `Flight` per expert in the engine.

### Routing and compute (`StorageLayers.swift`, `ExpertStorage.project`)

- Routing is read from the router output (`asArray`), mapped to distinct experts in order of first use (`Routing.slots`), with each route's position; ids beyond the last expert are clamped.
- **Decode path (the default: `perExpertLimit` = 32 distinct experts, so every decode step): one matmul per expert.** Each routed expert computes `MLX.quantizedMM` (or `matmul`) on exactly its rows straight from its cached arrays, the rows are concatenated and restored to route order in the gather matmul's shape (a shape probe over zero weights, since a gather-sorted call has another rank). Each expert weight is read once; no stacked copy is made. The previous implementation stacked the routed experts into a new `[k, out, in]` array for every projection call (`MLX.stacked`): for GPT-OSS-20b decode that is 4 × 13.2 MB copied 72 times per token (≈ 3.8 GB of extra memory traffic per token) before the gather matmul read them again. On the CI Mac runner the offloaded OLMoE decodes at the resident model's speed with this path (section 4).
- **Input rows.** The model hands a projection one row per token, except that mlx-swift-lm gather-sorts every call with 64 routes or more (`gatherSort`: x flattened to `[routes, 1, inputs]`, gathered in expert-sorted order; the router output is flat). The first Metal run produced a wrong reply here: the path read `row = route / topK` for sorted inputs too, so a prefill with at most 32 distinct experts read the wrong rows (the tensor-level diagnosis showed the matmul itself correct, sections 4 and 5). Rows are now one per route whenever x has a row per route, and the glue tests cover gather-sorted calls.
- **Prefill path**: distinct experts beyond the limit (long prompts touch many experts) use the stacked gather (`gather_qmm`/`gather_mm`) in byte-bounded chunks with a zero expert padding the tail, so memory stays bounded; chunk bytes default 256 MB (an earlier benchmark override of 1 MB stacked one expert at a time and serialized the reads).
- The bias is added once, after the projection, for both paths.

### Telemetry (`Telemetry.swift`)

Hits, prefetch hits, misses, joined reads, evictions and bytes, prefetch wasted/issued/bytes/cancelled/refused, SSD reads and bytes, read nanoseconds, demand wait nanoseconds, steps and decode steps, cache occupancy per segment, peak and budget; derived hit rate, prefetch accuracy, average read ms, SSD bytes per step, demand-wait fraction. Exposed as `MlxHyperdriveStats` (`MlxEngine.hyperdriveStats()`, with `delta(since:)`) and used by the benchmark.

## 3. Architecture adapters

| Adapter (`Architectures.swift` name) | Detected from | Bias policy | Layout validated | Numerical validation |
| --- | --- | --- | --- | --- |
| `gpt-oss` | `model_type` `gpt_oss`, `gptoss` (or an architecture name such as `GptOssForCausalLM`), or the `.mlp.experts` block marker | required: every projection module built with a bias | stacked (mlx-community 4-bit/8-bit layout: `gate/up/down_proj.{weight,scales,biases,bias}`), mxfp4 and affine | Linux glue tests with synthetic checkpoints; Mac CI, Metal: `scripts/make-gptoss-fixture.py` checkpoints (mxfp4 and affine, with checksums), resident vs `stack`/`lru`/`prefetch`/`prefetch-nocache` — token for token (run 52938788019) |
| `olmoe` | `olmoe` | optional (`mlp_bias`) | stacked | Mac CI, Metal: resident vs the four configurations, token for token, sorted prefill included (all four stacked in run 52924892952; `lru`/`prefetch`/`prefetch-nocache` on the per-expert decode path in runs 52937627341 and 52938788019) |
| `qwen3-moe` | `qwen3_moe` | none: a module bias the checkpoint does not carry is rejected | stacked | planner tests only (`testQwen3MoEPlansWithoutBiases`) — not claimed numerically on this branch |
| `lfm2-moe` | `lfm2` | none | stacked | planner tests only — not claimed numerically |
| `mixtral` | `mixtral` (or `MixtralForCausalLM`) | none | per-expert (`w1`/`w2`/`w3` mapped to gate/down/up) and stacked | planner tests only — not claimed numerically |
| `switch-experts` (generic) | any other model with switch projections | optional | stacked / per-expert | planner tests; offload is attempted and fails closed if a projection does not validate |

An adapter checks a block's projections against its three expected names and its bias policy; the planner validates the tensors of every projection (shape against the module's dimensions, dtype, quantization parameters from the packed width and scales shape, stacked or per-expert layout) before anything is offloaded.

Dense inference is untouched: `ExpertStorageMode.off` (and every model without `SwitchLinear` leaves) loads exactly as before.

## 4. Benchmarks

`mlx-check` (on the Mac it runs on) measures, per configuration and trial: decode tok/s (tokens after the first over their span), time to first token, median and p95 token latency, SSD bytes per token, hit rate, prefetch accuracy (prefetch hits / issued), evictions, peak cache bytes, MLX active memory, process footprint and the thermal state (`ProcessInfo.thermalState`). `MLX_CHECK_REPORT` writes the JSON. `MLX_CHECK_BENCH=1`, `MLX_CHECK_TRIALS`, `MLX_CHECK_TOKENS`, `MLX_CHECK_CONFIGS`.

| Configuration | What it runs |
| --- | --- |
| `resident` | The original engine, experts in memory (only if the model fits). |
| `lru` | Hyperdrive cache, one matmul per expert in decode, pread, no prefetch. |
| `prefetch` | `lru` + predictive prefetch (the app's default). |
| `prefetch-nocache` | `prefetch` with `F_NOCACHE` reads, which keeps file pages out of the app's footprint. |
| `MLX_CHECK_CACHE_BYTES` | Budget of the in-memory cache; with it below the experts' size the hit rate, SSD bytes per token and prefetch accuracy become the deciding numbers. |
| `MLX_CHECK_PER_EXPERT` | The decode path: 0 stacks the routed experts (the `stack` configuration's path), 32 (the default of `lru`, `prefetch`, `prefetch-nocache`) is one matmul per expert. |

- **A16 iPad: none.** No A16 device was available to this work; no A16 number is claimed. Every number below is from the GitHub `xcode-27` Mac runner, an "Apple M1 (Virtual)" VM on Metal, and is labeled as such in the reports (`chip` field).
- **OLMoE-1B-7B-4bit, 96 greedy tokens × 3 trials, run 52938788019** (48 projections, 64 experts, 3456 MB on storage, 257 MB resident). Trials after the first, medians over the two:

| Configuration | Decode tok/s | TTFT ms | Median / p95 token ms | SSD MB/token | Hit rate | Prefetch issued | MLX active MB | Footprint MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `resident` (original) | 15.68 | 346 | 541 / 737 | 0 | — | — | 3734 | 3826 |
| `stack` (original + offload, 6.4 GB cache) | 7.42 | 4793 | 5267 / 5601 | 0 | 100% | 0 | 3014 | 3149 |
| `lru` (Hyperdrive, 6.4 GB cache) | **16.31** | 1267 | 1467 / 1650 | 0 | 100% | 0 | 2987 | 3123 |
| `prefetch` (6.4 GB cache) | 14.71 | 1320 | 1524 / 1728 | 0 | 100% | 0 | 2993 | 3125 |
| `lru`, 256 MB cache | 9.81 | 1729 | 2034 / 2342 | 1005 | 61% | 0 | 525 | 644 |
| `prefetch`, 256 MB cache | 10.43 | 1532 | 1828 / 2108 | 1007 | 61% | 0 | 537 | 648 |
| `stack`, 256 MB cache | 6.30 | 1549 | 2021 / 2502 | 1003 | 61% | 0 | 542 | 638 |

  With the default cache, every expert stays resident after the first pass, so the storage reads are zero and what is measured is compute: the per-expert decode path keeps the offloaded model at the resident model's speed (16.3 vs 15.7 tok/s, within the VM's run-to-run spread) with 0.75 GB less MLX memory; the stacked path, which copies every routed expert before reading it, is 2.1× slower. Thermal state stayed `nominal` throughout. The first trial of each configuration includes the prompt's reads (the cold trial; see `bench-olmoe.json`).
- **What the 256 MB run measures, and what it does not.** A token of this model routes to 8 experts × 16 layers = 128 units ≈ 384 MB, more than the whole budget, so the cache thrashes: the 61% hit rate comes from units still resident between their three projections, and ≈1,000 MB per token passes through the read path. The 10 tok/s seen there is only possible because a 16 GB Mac serves those reads from its page cache; on a device they would be flash-bound. The lesson for the EXTREME profile is arithmetic: the cache budget must exceed the per-token working set (GPT-OSS-20b: ≈1.27 GB) or every token re-reads most of it.
- **Predictive prefetch did not issue a single read** on this model in any run, with or without cache pressure. The predictor is a Markov model over the exact expert set of a layer, with a popularity prior; with 64 experts and 8 per token the sets do not recur and the most popular expert reaches ≈0.2, under the 0.30 threshold. The mechanism works on the synthetic tests (`RoutePredictorTests`); on real routing it needs a per-expert transition model and a threshold tuned on the device. It is on by default in the app (it costs nothing when it predicts nothing) but it is **not** shown to help.
- **GPT-OSS fixtures** (synthetic, 8 experts of ~13 KB): token-for-token equality in all four configurations and checksum verification of 96 (mxfp4) and 144 (affine) tensors; their benchmark numbers (`bench-gptoss-*.json`, 170–800 tok/s) say nothing about storage, the experts fit in L3 cache.
- **Tensor-level diagnosis** (`hyperdrive-diagnostics/diagnose-*.json`, run 52938788019; every projection, with 1 input row (the decode shape) and 4 rows (a batch shape), repeated on copies of the same tensors and with a float32 input). OLMoE-1B-7B-4bit: with one row the per-expert matmul equals the stacked gather matmul bit for bit on all 48 projections (max |difference| 0.0); with four rows the two differ by at most 3.8e-6 (the order of float32 accumulation); both are within 3.6e-4 … 1.3e-3 of the dequantized reference at a result scale of 3.3–10.2 (bfloat16 rounding). GPT-OSS mxfp4 fixture: every difference 0.0. Affine fixture: per-expert vs stacked at most 1.7e-6, both within 0.0030–0.0055 of the reference (the 4-bit affine error of the tiny synthetic weights).
- **Linux CPU** (correctness only): `GlueTests` against MLX 0.33.1 built from its pinned sources, including gather-sorted calls; throughput on an x86 CPU backend is not representative and was not recorded.
- **Storage-bound budget (arithmetic, not a measurement).** GPT-OSS-20b at mxfp4: per expert 3 × (2880 × 2880 × 0.5 B + 2880 × 90 B) ≈ 13.2 MB; a token routes to 4 experts × 24 layers → ≈ 1.27 GB of expert bytes per token with no cache hit. At an assumed flash read rate of 0.5–1 GB/s (no iPad measurement exists for this branch), a fully cold token costs 1.3–2.5 s of flash time; the cache and the predictor cut that by the hit rate and hide part of the remainder behind the pass. These are the numbers the benchmark reports directly on the device it runs on (SSD bytes per token, hit rate, demand-wait fraction).

GPU idle could not be measured: MLX exposes no GPU busy counter without Metal performance counters; the demand-wait fraction (time the decode path spent waiting on reads) is reported instead as the closest proxy.

## 5. Validation

| Suite | Where | Count | Status |
| --- | --- | --- | --- |
| `HyperdriveCoreTests` — planner/bias/quantization inference, every I/O backend, virtual file, truncation, checksum index (incl. concurrent reads), cache LRU/admission/eviction/pins, predictor, prefetch queue (dedup, cancel), memory budget, engine (demand joins, failure, prefetch, decode/prefill steps) | Linux only (CI `swift:6.2` container, run 52938788019; `ci-hyperdrive-core-52938788019.log`); not run on macOS | 77 | all pass (14 cache, 14 engine, 17 planner, 8 storage, 5 routing, 8 predictor, 4 queue, 5 budget, 2 xxHash) |
| `GlueTests` (Linux, real MLX CPU backend): stacked/per-expert × affine/mxfp4/bf16 × decode/batch/prefill × unsorted and gather-sorted inputs, equality with resident modules, zero-bias, truncation, checksum verification and corruption detection, NaN failure path, no error left on the stream after a failed read | `scripts/check-glue-linux.sh` (CI, `swift:6.2` container) | 9 | all pass (run 52938788019); the glue also compiles in Swift 6 language mode, as MLXLMCommon does |
| Mac CI (`unsigned-ipa.yml`, run 52938788019, commit `61a402a`), dense Qwen3-0.6B generation | `xcode-27` runner ("Apple M1 (Virtual)", Metal) | 1 | pass (96 tokens) |
| Mac CI, OLMoE-1B-7B-4bit experts on storage vs resident, greedy reply | same | 4 configurations (`stack`, `lru`, `prefetch`, `prefetch-nocache`; 48 projections, 64 experts, 3456 MB on storage, 257 MB resident), `lru`/`prefetch`/`prefetch-nocache` on the per-expert decode path | all match token for token (sorted 19-token prefill included) |
| Mac CI, the defect that was fixed along the way | same | 1 | the per-expert path gave a wrong reply before gather-sorted inputs were read per route: in run 52920072425 `stack` matched and `lru` did not; the diagnostic step of run 52934947055 showed the matmul itself exact, which located the defect in the row mapping; fixed in `912e01a`, every configuration matched in runs 52937627341 and 52938788019 |
| Mac CI, GPT-OSS fixtures (mxfp4 + affine, `MLX_CHECK_VERIFY=1`, `all` configurations) | same | 2 × 4 configurations, 96 + 144 tensors verified | all match token for token |
| Mac CI, benchmarks (`hyperdrive-benchmarks`), tensor-level diagnosis (`hyperdrive-diagnostics`), iPad packages (`NethLocal-iPad`) | same | 4 reports, 3 reports, 2 IPAs | produced and verified (run 52938788019) |
| Whole workflow, run 52938788019 | build, hyperdrive-core, cloud-contract, nethhost, windows | 5 jobs | all pass (the `cloud-contract` job needed one re-run: `test_multi_turn_history`, a pre-existing llama.cpp fixture test, asks a tiny fixture model to recall a word and is flaky on this runner; it is unchanged on this branch) |
| Linux CI: `swift test` of HyperdriveCore in the `swift:6.2` container (ubuntu-24.04) | GitHub Linux runner | 77 | pass (every run since 52918866672) |
| Linux CI: `scripts/check-glue-linux.sh` — MLX 0.33.1 built from its pinned sources, `GlueTests` on the CPU backend | same | 9 | pass (run 52938788019; logs in `hyperdrive-reports/`) |

Regression safety for model loading: the regular loader path is unchanged when offload is off; with it on, `ExpertStorage.apply` performs the same resident quantization and strict parameter update (`verify: [.noUnusedKeys, .shapeMismatch]`) as `applyCheckpoint`, then replaces only the expert projections.

## 6. Decisions and trade-offs

- **Reads through MLX's loader rather than a custom staging buffer.** It costs a virtual file and a C vtable; it buys MLX-owned buffers (the read fills the buffer MLX allocated for the array that keeps it, with no staging copy of this project's), correct reference counting for eviction, and the safetensors validation MLX performs itself. Whether Metal reads that buffer in place or copies it on first use was not measured. `MLXArray(rawPointer:…finalizer:)` was rejected: a managed payload would have needed a custom allocator and a safe deallocation handshake with the GPU.
- **prefetch by default, verification off by default.** Indexing the experts reads the whole expert set once (≈ 10 GB for GPT-OSS-20b) — too slow to do unasked; the app's **Verify expert checksums** switch enables it (`MlxStorageOptions.verifyChecksums`), and `MLXEngine.verifyExperts()` runs a pass on demand. Structural checks (short reads, shape, dtype) always run.
- **No custom Metal kernels.** No A16 device was available and no kernel could be profiled on one; the brief allows one only with profiling evidence. The engine uses MLX's own quantized kernels on both paths and the MLX backend remains the correctness baseline; the tensor-level diagnosis shows the per-expert and gather matmuls agreeing bit for bit in the decode shape and within 3.8e-6 in a four-row shape on the runner.
- **One matmul per expert is the decode path** (`HyperdriveOptions.perExpertLimit`, 32 distinct experts); 0 stacks every call. It was switched off for three runs while the first Metal reply differed, and switched back once the cause was found in the row mapping of gather-sorted inputs (section 2) and every configuration matched on Metal.
- **Benchmark with the engine's own settings.** `mlx-check` overrode the 256 MB chunk with 1 MB in its first runs: one expert stacked at a time, serialized reads, 7–34 s time to first token. A benchmark must run what the app runs; overrides exist for stress (`MLX_CHECK_CHUNK_BYTES`) and for the regime that matters (`MLX_CHECK_CACHE_BYTES`).
- **The cache budget must exceed the per-token working set.** Below it (256 MB against ≈384 MB per token for OLMoE) the cache thrashes and every token re-reads most of its experts; the budget controller's reserve is sized for memory, not for this, and the EXTREME profile on iPad should be tuned on the device with the benchmark's SSD bytes per token in hand.
- **Predictive prefetch stays on, unproven on real routing.** It issued nothing on OLMoE (section 4). Turning it off by default would hide the mechanism that has to improve; it costs nothing when it predicts nothing, and the telemetry (`prefetchIssued`) shows when it does.
- **Failures are recorded, not thrown, in projections** (`Module.callAsFunction` cannot throw): a failed read yields an output of NaN and `ExpertStorage.consumeFailure()` hands the error to `MlxEngine.stream`, which fails the reply at the next token instead of emitting NaN logits.
- **A failed read never leaves its error behind.** MLX runs a `Load`'s read on its I/O pool and rethrows the failure from a task it queues on the load's stream; the scheduler *stores a failed task's error on the stream and throws it, once, from the next evaluation that checks the stream* (MLX `scheduler.cpp`, "Throw and clear the error stored in the stream"). An evaluation that fails must therefore not let the next evaluation on that stream — from any thread, on any array, where no error handler is installed — be the one to raise it. The CI runner hit this once (run 52930862237, Linux glue job): `testReaderRejectsAFileThatEndsInsideAnExpert` passed, and the next test's router evaluation crashed in `asArray → mlx_async_eval → fatalError` with the stale `[mlx_io_reader] unable to read 128 bytes` error. `ExpertReader` evaluates under a handler, drains the stream's error after any failure (tiny CPU evaluations until one does not throw) and retries once when the thrown error did not come from its own reads; `ExpertStorage.routing` does the same and throws into the projection's failure path. Without the drain, a Metal device would surface the stale error as a spurious failure of the next expert load (and so of the reply) rather than a crash, because there the router evaluates on the Metal stream.

## 7. Building and installing

1. `hyperdrive-a16` is pushed and **Build Neth Local apps** has run on it. The run of commit `61a402a` is green in all five jobs: https://github.com/flexyfresh8-prog/neth-local-ios/actions/runs/52938788019 — artifact `NethLocal-iPad` (id 18319965816, https://github.com/flexyfresh8-prog/neth-local-ios/actions/runs/52938788019/artifacts/18319965816, expires 2027-03-31) holds `NethLocal-v3.12.0-Impactor.ipa` and `NethLocal-v3.12.0-unsigned.ipa` (arm64, `com.neth.local` 3.12.0 build 16, iOS 18.0, iPad only, `llama` and `Cmlx` frameworks; verified on the runner and by inspection of the archives). `hyperdrive-benchmarks` (id 18319267282) and `hyperdrive-diagnostics` (id 18318133710) hold the reports summarized above.
2. For Impactor choose `NethLocal-v3.12.0-Impactor.ipa`, select **Signing → Apple ID**, leave **Entitlements** empty, click **Install** (see README). The IPA is unsigned/ad-hoc: no Apple certificate was available to this work and none was invented; the workflow builds it without credentials.
3. Import an MLX GPT-OSS or Qwen3-MoE conversion larger than free memory; **Models & context → MLX storage offload → Automatic** (or **Always**). The header shows **MLX Hyperdrive**; the profile line shows the expert count, prefetch and the cache hit rate.

## 8. Files changed (against `baseline-before-hyperdrive`)

- Added — engine (`Packages/HyperdriveCore`): `Package.swift`; `Sources/HyperdriveCore/{Telemetry,ExpertLayout,Architectures,ExpertPlanner,XXHash64,WeightStore,CacheEngine,Prefetch,Budget,HyperdriveEngine}.swift`; `Tests/HyperdriveCoreTests/{TestSupport,StorageTests,EngineTests,PlannerAndStorageTests,CachePredictorBudgetTests}.swift`.
- Added — MLX glue: `Packages/NethMLX/Storage/{ExpertReader,ExpertLoader,StorageLayers}.swift` (C reader vtable, per-expert loading, router and projection layers).
- Added — checks and tooling: `scripts/make-gptoss-fixture.py` (GPT-OSS fixture builder: WordPiece tokenizer, bf16 sinks, zeroed special rows), `scripts/check-glue-linux.sh` and `scripts/linux-glue/**` (Linux CPU build of the MLX glue with a stub Cmlx, gather-sort comparison), `scripts/bench-summary.py` (Markdown table from `bench-*.json`), `.gitignore` entries.
- Modified — MLX glue: `Packages/NethMLX/Storage/ExpertStorage.swift` (the engine: Tier 2/3 wiring, bias-aware GPT-OSS loading, routing, `projection`/`perExpert`, checksum and diagnosis), `Packages/NethMLX/Sources/NethMLX/NethMLX.swift` (public API: offload options, storage info, bias diagnostics, projection diagnosis), `Packages/NethMLX/checks/mlx-check/main.swift` (configurations, equality, bench, diagnosis).
- Modified — app and CI: `App/{MlxEngine,LocalEngine,ModelsPanel,NethLocal}.swift`, `App/Info.plist` (3.12.0 / 16), `.github/workflows/unsigned-ipa.yml` (Linux check job, fixtures, OLMoE equality, benchmarks, diagnostics, artifact upload), `scripts/prepare-mlx.py`.
- Modified — docs: `README.md`, `docs/DEPENDENCIES.md`, this file.

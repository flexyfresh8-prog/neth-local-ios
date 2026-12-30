# Neth Local Hyperdrive — architecture, validation and performance report

Hyperdrive is the storage-backed expert engine of Neth Local 3.12.0 for the
EXTREME profile on iPad (A16 in particular): a mixture-of-experts MLX model
whose routed experts exceed memory keeps them on storage and still decodes as
fast as the flash, the cache and the router allow. This report records what
was built, why, what was measured, and what was not.

- Code: `Packages/HyperdriveCore` (the engine, pure Swift), `Packages/NethMLX/Storage` (the MLX glue, compiled into MLXLMCommon by `scripts/prepare-mlx.py`).
- Branch: `hyperdrive-a16`, based on `main` at `49ec530`, which is also tagged `baseline-before-hyperdrive`. `main` is untouched.
- Tests: `cd Packages/HyperdriveCore && swift test` (77 tests, Linux or macOS); the glue against MLX built from source: `scripts/check-glue-linux.sh` (9 tests, about a quarter of an hour of build on two cores).

## 1. Why GPT-OSS expert biases were rejected

`Packages/NethMLX/Storage/ExpertStorage.swift` (baseline, `plan(path:linear:...)`) planned each expert projection from the `SwitchLinear` leaf modules and refused the whole model with `ExpertStorageError.unsupported("its experts carry biases")` when either:

```swift
guard linear.bias == nil, tensors["\(path).bias"] == nil else {
    throw ExpertStorageError.unsupported("its experts carry biases")
}
```

GPT-OSS builds every expert projection with `bias: true` (`SwiGLUSwitchGLU` in mlx-swift-lm, `MLXLLM/Models/GPTOSS.swift`), and its checkpoint ships `gate_proj.bias`, `up_proj.bias` and `down_proj.bias` of shape `[experts, outputs]` for every layer, so the first condition alone rejected the model. The refusal was correct: the storage layers passed `bias: nil` to `QuantizedSwitchLinear` and `StorageQuantizedSwitchLinear` never added a layer bias, so offloading GPT-OSS would have produced wrong numbers silently rather than an error. A second, quieter defect would have dropped the bias even if the first guard had passed: the excluded namespace is the projection path (`…mlp.experts.gate_proj`), so `<path>.bias` is skipped by the regular loader together with the weights, and nothing reloaded it.

The fix keeps the bias semantics of the resident model, not just the weights:

- `ExpertPlanner` records a `ResidentBias` per projection (rows = the expert slices of the stacked bias, or the per-expert bias tensors), validates it against the architecture adapter (`gpt-oss` requires the bias on every projection, `qwen3-moe`/`olmoe` forbid one, `mixtral` allows one) and against the module (`biasShape`).
- `ExpertStorage.apply` reads every bias once into one resident `[experts, outputs]` array of the checkpoint's dtype, coalescing contiguous rows into single reads.
- `StorageQuantizedSwitchLinear` / `StorageSwitchLinear` add it exactly as upstream does — `result + MLX.expandedDimensions(bias[indices], axis: -2)` — after the experts' outputs, with the ids clamped to valid experts (an out-of-range router id would otherwise index past the bias tensor). A module built with a bias whose checkpoint has none keeps a zero bias (no term), as the regular loader does.
- Biases stay out of the cache: they are ~0.7 MB per layer for GPT-OSS-20b and are used by every token.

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
- `ExpertReader` hands that file to MLX itself through the C reader vtable (`mlx_io_reader_new` + `mlx_load_safetensors_reader`), so MLX creates every array and reads it. In mlx v0.33.0 (`mlx/backend/common/load.cpp`), `Load::eval_cpu` allocates `out.nbytes()` through MLX's allocator and performs exactly one `reader->read(ptr, nbytes, offset)` per tensor on the I/O thread pool; `Load::eval_gpu` is not implemented, so loads run on the CPU stream. With the Metal allocator (`mlx/backend/metal/allocator.cpp`), buffers are `MTLResourceStorageModeShared`, which the GPU reads without a copy. The vtable is the chain MLX's own file reader uses (`mlx-c/private/io.h`, `CReader`): `is_open`, `good`, `tell`, `seek(SEEK_SET/CUR/END)`, `read`, `read_at_offset`, `label`, `free`. The reader object is released by the vtable's `free` when the last array made from it goes away.
- This is why memory mapping was not chosen: the brief's rule holds — a mapping does not give the GPU zero-copy access, since the bytes would still have to be copied into an MLX buffer — and a pread lands directly in the buffer the GPU will read. `IOMode.mmap` remains available for measurement (`MLX_CHECK_IO=mmap`, the `stack` configuration uses it).
- Fixed-stride expert storage is what quantized MLX checkpoints already are: `SwitchLinear` stores every expert of a projection in one stacked tensor whose leading axis is the expert, so each expert is a contiguous byte range, read as one positioned read per tensor (weights, scales, quantization biases). Per-expert layouts (Mixtral-style `experts.<i>.<proj>.`) are planned through `ProjectionLayout.perExpert`. A repack of checkpoints into a packed expert file was therefore not needed for these formats; the planner rejects layouts it cannot validate (fused `gate_up_proj`, unknown names) with the reason.
- Coalescing: each tensor is one read; biases are read as runs of contiguous rows.

### Tier 2 — cache (`CacheEngine.swift`, `Budget.swift`, `HyperdriveEngine.swift`)

- Segmented LRU: `probation` (first access), `prefetch` (speculative, not demanded), `warm` (second use), `hot` (third). Eviction empties probation, then unused prefetches, then warm, then hot; within a segment the least recently used unpinned expert goes first.
- Frequency-aware admission: a decayed access count `f = f·2^(−Δ/halfLife) + 1` with a 256-access half-life; an expert is admitted to warm at 1.5 and promoted to hot at 2.5, so a one-time read (prefill of an unusual prompt) never displaces a repeatedly used expert. Evicted experts remember their frequency so a second demand re-admits them.
- Byte budgets per segment (hot 60 %, warm 25 %, probation 5 %, prefetch 10 % of the budget; a segment may use what the others leave). The budget defaults to everything the resident weights leave free above a 512 MB reserve, bounded to 64 MB … 8 GB, and the cap set by `cacheBytes` is never exceeded.
- Pins: a demanded expert is pinned for the next step (`pinnedUntil = step + 2`), so the pass that needs it cannot evict it; pins are dropped as steps advance.
- Memory pressure: `MemoryPressureMonitor` (DispatchSource, Darwin) feeds `HyperdriveEngine.setPressure`, which shrinks the budget to 75/50/25 % at warning/critical and restores it as the system normalises; every 16 steps the engine re-evaluates the budget against `os_proc_available_memory()`.
- Safe eviction: the cache holds `ExpertTensors` (MLX arrays). An eviction only drops the cache's reference; a graph that still uses those arrays keeps them alive through MLX's own reference counting, so nothing is freed under a pending GPU operation. The arrays are materialized by `MLX.eval` in the loader, before they are handed out, so the GPU never triggers a read.
- No copies: the bytes go from the file into the MLX buffer once; the cache stores the arrays; decode consumes them in place.

### Prefetch (`Prefetch.swift`)

- `RoutePredictor` records each group's routed set per pass and learns (a) transitions: given this pass's experts, which experts followed in the next pass, (b) per-block transitions for the next layer group, and (c) popularity. Predictions mix the transition estimate with a shrunk popularity prior (shrinkage 2) and decay 0.995; state count is halved past 4096.
- `PrefetchQueue` holds unique requests, byte-budgeted, ordered by deadline step then probability; `cancelStale(currentStep:)` drops requests whose step passed; the engine refuses predictions below 0.30 (configurable) and speculative reads when the prefetch segment would exceed its share.
- Non-blocking: prefetch threads (QoS utility) pause while a demand read is in flight, so a token's own reads get the flash first. A demand that arrives while a speculative read of its expert is in flight joins that read (`joinedReads`) instead of reading twice.
- Dedup: one entry per expert in the queue and one `Flight` per expert in the engine.

### Routing and compute (`StorageLayers.swift`, `ExpertStorage.project`)

- Routing is read from the router output (`asArray`), mapped to distinct experts in order of first use (`Routing.slots`), with each route's position; ids beyond the last expert are clamped.
- **Decode path** (at most `perExpertLimit` = 32 distinct experts, so every decode step): one `MLX.quantizedMM` (or `matmul`) per routed expert on exactly its rows, the rows concatenated and restored to route order, reshaped to `indices.shape + [1, outputs]`. Each expert weight is read once from its cached array; no stacked copy is made. The previous implementation stacked the routed experts into a new `[k, out, in]` array for every projection call (`MLX.stacked`): for GPT-OSS-20b decode that is 4 × 13.2 MB copied 72 times per token (≈ 3.8 GB of extra memory traffic per token) before the gather matmul read them again.
- **Prefill path**: distinct experts beyond the limit (long prompts touch many experts) use the stacked gather (`gather_qmm`/`gather_mm`) in byte-bounded chunks with a zero expert padding the tail, so memory stays bounded; chunk bytes default 256 MB.
- The bias is added once, after the projection, for both paths.

### Telemetry (`Telemetry.swift`)

Hits, prefetch hits, misses, joined reads, evictions and bytes, prefetch wasted/issued/bytes/cancelled/refused, SSD reads and bytes, read nanoseconds, demand wait nanoseconds, steps and decode steps, cache occupancy per segment, peak and budget; derived hit rate, prefetch accuracy, average read ms, SSD bytes per step, demand-wait fraction. Exposed as `MlxHyperdriveStats` (`MlxEngine.hyperdriveStats()`, with `delta(since:)`) and used by the benchmark.

## 3. Architecture adapters

Adapters declare the bias policy, the block marker, the projection names and the declared model types (`Architectures.swift`); the planner validates the tensors of every projection (shape against the module's dimensions, dtype, quantization parameters from the packed width and scales shape, stacked or per-expert layout) before anything is offloaded.

| Adapter | Declared `model_type` | Bias policy | Layout validated | Numerical validation |
| --- | --- | --- | --- | --- |
| `gpt-oss` | `gpt_oss`, `gptoss`; or `.mlp.experts` marker | required on every projection | stacked (mlx-community 4-bit/8-bit layout: `gate/up/down_proj.{weight,scales,biases,bias}`), mxfp4 and affine | Linux glue tests with synthetic checkpoints (this report); CI: `scripts/make-gptoss-fixture.py` checkpoints, resident vs `stack`/`lru`/`prefetch`, Metal (pending) |
| `qwen3-moe` | `qwen3_moe` | none | stacked and per-expert | planner tests (HyperdriveCore); CI equality on OLMoE-1B-7B-4bit (same adapter family) |
| `olmoE` | `olmoe` | optional | stacked | CI equality (MLX_CHECK_STORAGE=1), Metal (pending on this branch) |
| `lfm2-moe` | `lfm2` | optional | stacked | planner tests only — not claimed numerically |
| `mixtral` | `mixtral` | optional | per-expert (`w1/w2/w3` mapping) | planner tests only — not claimed numerically |
| `generic` | anything else | optional | stacked/per-expert | planner tests; offload is attempted and fails closed if a projection does not validate |

Dense inference is untouched: `ExpertStorageMode.off` (and every model without `SwitchLinear` leaves) loads exactly as before.

## 4. Benchmarks

`mlx-check` (on the Mac it runs on) measures, per configuration and trial: decode tok/s (tokens after the first over their span), time to first token, median and p95 token latency, SSD bytes per token, hit rate, prefetch accuracy (prefetch hits / issued), evictions, peak cache bytes, MLX active memory, process footprint and the thermal state (`ProcessInfo.thermalState`). `MLX_CHECK_REPORT` writes the JSON. `MLX_CHECK_BENCH=1`, `MLX_CHECK_TRIALS`, `MLX_CHECK_TOKENS`, `MLX_CHECK_CONFIGS`.

| Configuration | What it runs |
| --- | --- |
| `resident` | The original engine, experts in memory (only if the model fits). |
| `stack` | The original offload compute path: mmap reads, chunked stacked gather for every call, no prefetch. The only difference from the baseline is that reads go through MLX's own reader instead of `Data` copies. |
| `lru` | Hyperdrive cache, per-expert decode path, pread, no prefetch. |
| `prefetch` | `lru` + predictive prefetch (the app's default). |
| `prefetch-nocache` | `prefetch` with `F_NOCACHE` reads, which keeps file pages out of the app's footprint. |

### Results

- **A16 iPad: none.** No A16 device was available to this work; no A16 number is claimed. The CI runner is an Apple silicon Mac, and its numbers are labeled as such in the reports (`chip` field).
- **CI (Mac, Metal): pending.** The workflow runs on `hyperdrive-a16` once the branch is pushed: fixture equality for GPT-OSS (mxfp4 and affine, with checksums), OLMoE equality, and the benchmarks (`out/bench/*.json`, artifact `hyperdrive-benchmarks`). Until a run completes, there are no Metal numbers on this branch.
- **Linux CPU (this sandbox, correctness only):** 9 glue tests against mlx v0.33.0 built from source (commit `cfc675e`), all passing; throughput on an x86 CPU backend is not representative and was not recorded.
- **Storage-bound budget (arithmetic, not a measurement).** GPT-OSS-20b at mxfp4: per expert 3 × (2880 × 2880 × 0.5 B + 2880 × 90 B) ≈ 13.2 MB; a token routes to 4 experts × 24 layers → ≈ 1.27 GB of expert bytes per token with no cache hit. At an assumed flash read rate of 0.5–1 GB/s (no iPad measurement exists for this branch), a fully cold token costs 1.3–2.5 s of flash time; the cache and the predictor cut that by the hit rate and hide part of the remainder behind the pass. These are the numbers the benchmark reports directly on the device it runs on (SSD bytes per token, hit rate, demand-wait fraction).

GPU idle could not be measured: MLX exposes no GPU busy counter without Metal performance counters; the demand-wait fraction (time the decode path spent waiting on reads) is reported instead as the closest proxy.

## 5. Validation

| Suite | Where | Count | Status |
| --- | --- | --- | --- |
| `HyperdriveCoreTests` — planner/bias/quantization inference, every I/O backend, virtual file, truncation, checksum index (incl. concurrent reads), cache LRU/admission/eviction/pins, predictor, prefetch queue (dedup, cancel), memory budget, engine (demand joins, failure, prefetch, decode/prefill steps) | Linux (Swift 6.2.3), macOS | 77 | all pass |
| `GlueTests` (Linux, real MLX CPU backend): stacked/per-expert × affine/mxfp4/bf16 × decode/batch/prefill equality with resident modules, zero-bias, truncation, checksum verification and corruption detection, NaN failure path | `scripts/check-glue-linux.sh` | 9 | all pass; the glue also compiles in Swift 6 language mode, as MLXLMCommon does |
| Mac CI (`unsigned-ipa.yml`): dense Qwen3-0.6B generation, OLMoE-1B-7B-4bit resident-vs-storage equality, GPT-OSS fixtures (mxfp4 + affine, `MLX_CHECK_VERIFY=1`, all configurations), benchmarks | xcode-27 runner | — | pending (not yet run on this branch) |
| Linux CI: `swift test` of HyperdriveCore | ubuntu-latest | 77 | pending |

Regression safety for model loading: the regular loader path is unchanged when offload is off; with it on, `ExpertStorage.apply` performs the same resident quantization and strict parameter update (`verify: [.noUnusedKeys, .shapeMismatch]`) as `applyCheckpoint`, then replaces only the expert projections.

## 6. Decisions and trade-offs

- **Reads through MLX's loader rather than a custom staging buffer.** It costs a virtual file and a C vtable; it buys MLX-owned buffers read directly by the GPU, correct reference counting for eviction, and the safetensors validation MLX performs itself. `MLXArray(rawPointer:…finalizer:)` was rejected: a managed payload would have needed a custom allocator and a safe deallocation handshake with the GPU.
- **prefetch by default, verification off by default.** Indexing the experts reads the whole expert set once (≈ 10 GB for GPT-OSS-20b) — too slow to do unasked; the app's **Verify expert checksums** switch enables it (`MlxStorageOptions.verifyChecksums`), and `MLXEngine.verifyExperts()` runs a pass on demand. Structural checks (short reads, shape, dtype) always run.
- **No custom Metal kernels.** Without an A16 or any Metal device, no kernel could be profiled; the brief allows one only with profiling evidence. The decode path reduces work by construction (no stacked copy, one matmul per expert) and uses MLX's own quantized kernels; the MLX backend remains the correctness baseline.
- **Chunked stacked gather stays for large batches** because it is the path the baseline validated numerically in CI; the per-expert limit (32 distinct experts) is a setting the benchmark can tune (`HyperdriveOptions.perExpertLimit`).
- **Failures are recorded, not thrown, in projections** (`Module.callAsFunction` cannot throw): a failed read yields an output of NaN and `ExpertStorage.consumeFailure()` hands the error to `MlxEngine.stream`, which fails the reply at the next token instead of emitting NaN logits.

## 7. Building and installing

1. Push `hyperdrive-a16` and run **Build Neth Local apps** (GitHub Actions, `xcode-27`): it builds `mlx-check`, runs the checks above, builds the IPAs and uploads them as the `NethLocal-iPad` artifact (plus `hyperdrive-benchmarks`).
2. For Impactor choose `NethLocal-v3.12.0-Impactor.ipa`, select **Signing → Apple ID**, leave **Entitlements** empty, click **Install** (see README). The IPA is unsigned/ad-hoc: no Apple certificate was available to this work and none was invented; the workflow builds it without credentials.
3. Import an MLX GPT-OSS or Qwen3-MoE conversion larger than free memory; **Models & context → MLX storage offload → Automatic** (or **Always**). The header shows **MLX Hyperdrive**; the profile line shows the expert count, prefetch and the cache hit rate.

## 8. Files changed (against `baseline-before-hyperdrive`)

- Added: `Packages/HyperdriveCore/**` (`Telemetry`, `ExpertLayout`, `Architectures`, `ExpertPlanner`, `XXHash64`, `WeightStore`, `CacheEngine`, `Prefetch`, `Budget`, `HyperdriveEngine`, tests), `Packages/NethMLX/Storage/{ExpertReader,ExpertLoader,StorageLayers}.swift`, `scripts/make-gptoss-fixture.py`, `scripts/check-glue-linux.sh`, `scripts/linux-glue/**`.
- Modified: `Packages/NethMLX/Storage/ExpertStorage.swift`, `Packages/NethMLX/Sources/NethMLX/NethMLX.swift`, `Packages/NethMLX/checks/mlx-check/main.swift`, `scripts/prepare-mlx.py`, `.github/workflows/unsigned-ipa.yml`, `App/{MlxEngine,LocalEngine,ModelsPanel,NethLocal}.swift`, `App/Info.plist` (3.12.0 / 16), `README.md`, `docs/DEPENDENCIES.md`, this file.

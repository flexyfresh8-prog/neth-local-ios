# Dependency manifest

## iPad app (Neth Local 3.12.0)

| Component | Version / pin | Source |
| --- | --- | --- |
| llama.cpp (iOS device framework) | pinned by `scripts/prepare-engine.py` (upstream commit + `llama-qwen-split.patch` + `llama-storage-offload.patch`) | built from source in `scripts/build-ipa.sh` |
| MLX core (Cmlx framework + MLX/MLXNN/MLXOptimizers sources) | mlx-swift 0.33.1, SHA-256 pinned by `scripts/prepare-mlx.py` (prebuilt Cmlx with Metal kernels; Swift layer vendored) | ml-explore/mlx-swift GitHub release + sources |
| mlx-swift-lm (MLXLLM, MLXLMCommon) | 3.33.0 tarball, SHA-256 pinned, vendored by `scripts/prepare-mlx.py` | ml-explore/mlx-swift-lm |
| HyperdriveCore (storage-backed expert engine, Neth Local 3.12.0) | local package `Packages/HyperdriveCore`, no dependencies; compiled into MLXLMCommon through `scripts/prepare-mlx.py` | this repository |
| MLX for the Linux glue check | mlx-swift 0.33.1 tarball with its mlx (`cfc675e9`) and mlx-c (`663004b7`) submodules, built from source by `scripts/check-glue-linux.sh` | ml-explore/mlx-swift |
| swift-transformers (Tokenizers, Hub, Jinja) | 1.4.0 via Swift Package Manager | huggingface/swift-transformers |
| HauhauCS Qwen3.5 4B Uncensored Q4_K_M | pinned revision, SHA-256 checked | Hugging Face |
| Qwen vision projector (optional) | pinned revision, SHA-256 checked | Hugging Face |
| SQLite (system) | iOS system library | — |

The app links llama.framework, the Cmlx framework, sqlite3 and system
frameworks; the MLX Swift layer, the MLX libraries and the tokenizer compile
into a static archive through `scripts/build-mlx.sh`. Licenses: MIT (llama.cpp, mlx-swift,
mlx-swift-lm, swift-transformers).

## Neth Cloud (Colab notebook)

| Component | Version / pin | Source |
| --- | --- | --- |
| llama.cpp CUDA build | b12631 ubuntu-cuda-12.8-x64 + matching cudart | GitHub releases (official ggml-org assets) |
| GPT-OSS-20B-Uncensored-HauhauCS-Aggressive | MXFP4 GGUF, 12.1 GB, size + GGUF header verified | Hugging Face |
| huggingface_hub | latest (Colab) | PyPI |

The notebook downloads only from the official `ggml-org/llama.cpp` release
assets and the pinned HF repo, verifies sizes, and checks the downloaded
server against its own `/health` before tunnelling.

## NethHost v2.0.0 (`host/`)

Pinned ranges in `host/requirements.txt`:

| Package | Range | Why |
| --- | --- | --- |
| fastapi | >=0.115,<1.0 | REST + WebSocket API |
| uvicorn[standard] | >=0.30,<1.0 | ASGI server |
| httpx | >=0.27,<1.0 | backend client + preview proxy |

Optional:

| Package | Purpose |
| --- | --- |
| playwright (+chromium) | browser_open / console error capture |
| pyinstaller >=6.10 | Windows packaging (CI only) |
| pytest, pytest-asyncio | test suite (CI only) |

External programs used when present (never auto-installed system-wide):
git, node/npm (JS projects), Python 3.12 (the packaged runtime).

Integrity: the PyInstaller build runs on GitHub's windows-2022 runner from the
committed spec; the workflow smoke-tests the produced executable (boot,
`/healthz`, 401 auth gate) before publishing the artifact.

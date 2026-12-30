# Neth Local

Neth Local runs GGUF models on the iPad with llama.cpp and MLX models with the MLX engine. It downloads the HauhauCS Qwen3.5 4B Uncensored Q4_K_M checkpoint and an optional vision projector from Hugging Face. Both downloads are pinned to a specific revision and checked by SHA-256 before installation. The app supports local inference, shared text inference with a paired Windows computer, and remote inference on a cloud GPU (Neth Cloud, new in v3.7.0).

**New in v3.12.0 — Hyperdrive.** The MLX storage offload is now a storage-backed expert engine for the EXTREME profile: a segmented, frequency-aware cache with a byte budget that follows memory pressure, predictive prefetch of the experts the next passes route to, positioned reads straight into the MLX buffers the GPU reads, and one matmul per routed expert during decode instead of a stacked copy of every expert. **GPT-OSS checkpoints (mxfp4 and affine MLX conversions) now offload**: their per-expert biases, which v3.11.0 had to reject, stay resident and are applied after every expert projection. Models & context adds **Prefetch likely experts** and **Verify expert checksums** next to the offload picker. The app shows **MLX Hyperdrive** as the backend with the expert count and cache hit rate in the profile. Architecture, validation and what was and was not measured: [docs/HYPERDRIVE.md](docs/HYPERDRIVE.md). **New in v3.11.0:** storage offloading for MLX too. A mixture-of-experts MLX model that does not fit in memory (a Qwen3-30B-A3B or GPT-OSS class checkpoint) keeps its routed experts on storage and reads back only the experts each token uses, so **MLX Storage** appears as the backend. It engages automatically when the model is larger than the available memory; **MLX storage offload** in Models & context forces it on or off. It needs a quantized mlx-community checkpoint (stacked expert tensors) and an architecture whose experts route through MLX's switch projections, which covers Qwen3-MoE, OLMoE and LFM2-MoE (GPT-OSS only from v3.12.0, see above); the app says so when a model cannot be offloaded. **New in v3.10.0:** the MLX engine. Import an MLX model folder (from an mlx-community conversion) and it runs through Metal with the MLX framework — often faster than llama.cpp for models that fit in memory. **Local engine** in Models & context picks Automatic (the model's format decides), llama.cpp or MLX. **New in v3.9.0:** automatic storage offloading runs mixture-of-experts models that are larger than iPad memory — a 36B MoE works on a simple iPad. When the weights do not fit in RAM, the llama.cpp engine keeps attention, shared experts, norms and embeddings resident and reads the routed experts from storage on demand. The header shows **Storage** as the active backend. **New in v3.8.2:** cloud context can run at 10k+ tokens and native GPT-OSS tool calls are surfaced with their names and arguments. **NethHost v2.0.0** is the autonomous coding host for Windows: see [docs/NETH_HOST.md](docs/NETH_HOST.md).

## Build

Run **Build Neth Local apps** in GitHub Actions. Download **NethLocal-iPad** for the IPAs, **NethHost-v2** for the coding host executable, and **NethLocal-Windows** for the standalone Windows companion. For a local iPad build on macOS with Xcode, CMake, and Python 3.12 or newer, run `bash scripts/build-ipa.sh`. The IPAs are written to `out/`.

Both IPA filenames include the app version. For Impactor choose `NethLocal-v<version>-Impactor.ipa`, select **Signing → Apple ID**, leave the custom **Entitlements** field empty, and click **Install**. The app executable carries the Increased Memory Limit and Extended Virtual Addressing requests for Impactor to discover. Apple's provisioning profile determines which capabilities the signed app receives. The build also includes an unsigned package and the entitlement plist for other signing workflows. Both packages target ARM64 on iPadOS 18 and later. [Apple’s Increased Memory Limit documentation](https://developer.apple.com/documentation/bundleresources/entitlements/com.apple.developer.kernel.increased-memory-limit)

## Run a model

1. Open **Models** and download **Qwen3.5 4B Uncensored**. The download is 2.71 GB.
2. Close **Models** and send a message. **Settings → Inference** offers context requests from 512 to 131,072 tokens. Select Automatic, Q4, Q8 or F16 cache precision. The header reports the active window, cache and backend after the engine allocates memory.
3. To attach a photo, download **Qwen vision projector** (676 MB) and use the photo button next to the message field. Photo inference needs more memory than text chat. Text and still images are supported.

Use **Import GGUF** to add other decoder models with a llama.cpp-supported architecture and chat template. When an imported mixture-of-experts model is larger than the available memory, storage offloading engages automatically: the engine loads attention, shared experts and the other small tensors into memory and streams the routed experts from storage while replying, so a Q4 36B MoE (about 19 GB) runs on a base iPad. The header shows **Storage** as the backend while this is active, the context is sized to the remaining memory, and replies are slower than a fully resident model — keep the iPad plugged in and let it finish long prefills. [Qwen checkpoint and license](https://huggingface.co/HauhauCS/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive)

## Run MLX models

1. Download an MLX conversion (for example from [mlx-community](https://huggingface.co/mlx-community)) to your computer — a folder with `config.json`, tokenizer files and `.safetensors` weights.
2. Put the folder in iCloud Drive or the Files app, then choose **Models & context → Import MLX model folder**.
3. Send a message. The header shows **MLX** as the backend and generation runs on the GPU through Metal.

**Local engine** in Models & context switches between **Automatic** (the model's format picks the engine), **llama.cpp** and **MLX**. The MLX engine serves plain and effort text chats with the same composer, web search, history and reply formatting as the llama.cpp engine. Vision photos, prompt checkpoints, shared Windows compute and the Quattro tool agent need llama.cpp, so pick a GGUF model for those. MLX models load fully into memory, except for mixture-of-experts checkpoints larger than the available memory: those keep their routed experts on storage (see v3.11.0 above). Expect a couple of tokens per second for a 30B-class model on iPad flash, the same order as llama.cpp storage offloading, because reading experts from storage dominates the time.

## Share Qwen with Windows

1. Run **NethLocal-Windows-v3.6.1.exe** on Windows 11 x64 and choose **Download model**. Download the bundled Qwen3.5 4B in the iPad app as well.
2. In the Windows companion, open **Mobile Hotspot settings**. Set **Share over** to **Wi-Fi** and **Network band** to **5 GHz**. Turn on Mobile Hotspot, then choose **Start server**. The companion checks the selected band and listens on the hotspot adapter.
3. Join the Windows hotspot on the iPad. In Neth Local, open **Models & context → Compute device → Pair Windows device**. Scan the QR code from the Windows app or paste its pairing code, then allow Local Network access. The Windows computer appears by name in the device list.
4. Select the Windows computer and send a text prompt. **Layers on Windows** controls how many of the first 32 Qwen layers run on the laptop CPU. The iPad runs the remaining layers and samples the response. Check the composer for the measured token rate and use **This iPad** for a local comparison.

Both devices read their own copy of the same model. The shared link carries token IDs and intermediate activations over TLS. The iPad verifies the certificate from the pairing code. Treat the QR code and the copied pairing code as credentials. Shared mode supports text and up to 32K context. Local mode supports photos and prompt checkpoints. The Windows companion uses an AVX2-capable x64 CPU. Single-reply speed depends on the two devices and network latency.

## Send replies to Neth Cloud GPU

Run **NethCloud_GPTOSS20B_Aggressive.ipynb** (in `colab/`) on a Google Colab T4 or any GPU host. The notebook serves **GPT-OSS-20B-Uncensored-HauhauCS-Aggressive** (MXFP4 GGUF, 12.1 GB) with llama.cpp's OpenAI-compatible server, verifies the GPU, the download and the API key, and prints a `NETHCLOUD1.` connect code after every session start. In the app, open **Models & context → Neth Cloud GPU → Add cloud server** and paste the code: the server is stored in the keychain, the connection is health-checked, and the composer shows **GPT-OSS 20B · Cloud**. Streaming, reasoning-channel replies, effort levels and the Quattro tool agent all work over the cloud backend, and conversation history survives backend switches. Free Colab runtimes are interactive test environments — they sleep and disconnect on Google's schedule, and each new session prints a fresh code; see [Neth Cloud setup and troubleshooting](docs/NETH_CLOUD.md).

## Search, copy and history

Enable **Web** for the next message to send a search query to DuckDuckGo, with Bing RSS as a fallback. The app passes compact snippets to the model and shows clickable sources below its reply. The app sends the current query to the search provider. The history database and photos are stored on the iPad. A shared reply sends the text context as token IDs to the paired laptop.

Use **Copy** on a code block or **Copy reply** for the full answer. The sidebar saves conversations on disk, and **Search chats** can jump to earlier messages. The engine can recall matching excerpts from earlier in the current conversation.

Model weights use file-backed memory mapping. The database stores transcripts and incremental excerpts of older turns. **Compact older chat turns** adds a short digest to the prompt. The active attention cache uses device memory.

**Models & context → Prompt checkpoints** controls prompt reuse for text chats with the bundled Qwen model. **RAM + storage** keeps the matching prefix warm during chat, tool planning and continuation. When switching chats or leaving the app, it can save a checkpoint of at least 1,024 prompt tokens. Checkpoints must match the model, runtime configuration and prompt tokens. The app rebuilds the prompt when the checkpoint is missing or incompatible. The device can reclaim these cache files, and deleting a chat also deletes its checkpoints.

Use **Save checkpoint and unload model** to test a restore. After generating in a long chat, unload, then continue the reply or ask a follow-up. The settings show whether that pass used **Storage**, **RAM** or **Rebuilt**, how many tokens it reused, the prefill time, and the time to first token after loading the model. Compare with **RAM only** or **Rebuild every pass**. **Clear saved checkpoints** frees storage used by this cache.

## Quattro and effort

Enable **Quattro** in the main composer. It can choose tools for calculations, text and data transforms, dates, conversions, and search. The catalog distinguishes general actions from specific unit conversions. Choose an entry in **Quattro tools** to put an editable command in the composer. Use **Web** to send the current query to the search provider.

Use the **Effort** menu to choose Quick, Balanced, Deep or Max. The bar shows the current phase and step. If a reply hits a token or context limit, the app can continue from a bounded trailing excerpt. Tap **Continue** to resume a saved reply after stopping or reaching the effort limit.

Tap **Files** and describe a file or project, or type `/file Notes.pdf Summarize the topic ...`. Quattro plans the files, saves them inside the conversation and creates a ZIP for multi-file projects. Open file cards for a preview or use Share to save them to Files. **Save as file** on an existing answer also supports Markdown, text and PDF.

## NethHost v2 — the autonomous coding host

**NethHost-v2.0.0.exe** turns a Windows PC into the tool-execution half of Neth Local: the Colab notebook runs GPT-OSS 20B, the iPad shows the interface, and NethHost runs the agent loop, the real filesystem, commands, git and live website previews under `D:\NethLocal`. The PC still does not need to run the model. Setup is automatic on first launch (folders, SQLite databases, API key, toolchain report, idempotent install state), and the console prints the LAN address the iPad connects to.

The host speaks an OpenAI-compatible tool-calling loop: GPT-OSS proposes tool calls, NethHost executes them through a validated registry (17 tools: files, patch, commands, Python, dependency install, dev servers, git, browser capture) and feeds results back until the task is done. Context is compressed automatically at ~72% of the backend window with preserved notes for objectives, paths and errors. A live preview serves each project with auto-reload, and console errors can be captured back to the agent when Playwright is installed. Everything requires the Bearer API key generated at setup. Full setup, API reference and security notes: [docs/NETH_HOST.md](docs/NETH_HOST.md).

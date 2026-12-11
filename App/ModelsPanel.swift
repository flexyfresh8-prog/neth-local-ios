import SwiftUI
import UniformTypeIdentifiers

@MainActor
struct ModelPanel: View {
    @ObservedObject var models: LocalModels
    @ObservedObject var windows: WindowsDevices
    @ObservedObject var cloud: NethCloud
    @ObservedObject var offload: OffloadPreferences
    @ObservedObject var chat: LocalChat
    @Binding var context: Int
    @Binding var cpuOnly: Bool
    @Binding var thinking: Bool
    @Binding var cache: CachePrecision
    @Binding var compactHistory: Bool
    @Binding var promptCache: PromptCacheMode
    let active: RuntimeProfile?
    let metrics: PromptMetrics?
    let checkpointNotice: String?
    let inferenceBusy: Bool
    let unload: () -> Void
    let saveAndUnload: () async -> Void
    let clearCheckpoints: () async -> Void
    @Environment(\.dismiss) private var dismiss
    @State private var showImporter = false
    @State private var showWindowsPairing = false
    @State private var showCloudPairing = false
    @State private var windowsProblem: String?
    @State private var removal: URL?
    @State private var available = Int64(nl_available_memory())
    @State private var storageResults: [StorageSample] = []
    @State private var storageTesting = false

    var body: some View {
        NavigationStack {
            settingsList
            .scrollContentBackground(.hidden)
            .background(NethPalette.canvas)
            .navigationTitle("Models & context")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
            .navigationDestination(isPresented: $showWindowsPairing) {
                WindowsPairingPanel { peer in
                    windows.add(peer)
                    if models.has(.qwen) {
                        selectBundledModel()
                        windows.choose(peer)
                    }
                    showWindowsPairing = false
                }
            }
            .navigationDestination(isPresented: $showCloudPairing) {
                CloudPairingPanel(cloud: cloud) { _ in
                    if cloud.status.connected { windows.choose(nil) }
                    showCloudPairing = false
                }
            }
        }
        .fileImporter(isPresented: $showImporter, allowedContentTypes: [.data], allowsMultipleSelection: true) { result in
            switch result {
            case .success(let files): models.importGGUF(files)
            case .failure(let error): models.problem = error.localizedDescription
            }
        }
        .confirmationDialog("Remove this model file?", isPresented: Binding(
            get: { removal != nil }, set: { if !$0 { removal = nil } }), titleVisibility: .visible) {
            Button("Remove download", role: .destructive) {
                if let removal {
                    unload()
                    models.remove(removal)
                }
                removal = nil
            }
        }
        .alert("Models", isPresented: Binding(
            get: { models.problem != nil || windowsProblem != nil },
            set: { if !$0 { models.problem = nil; windowsProblem = nil } })) {
            Button("OK", role: .cancel) { models.problem = nil; windowsProblem = nil }
        } message: {
            Text(windowsProblem ?? models.problem ?? "")
        }
    }

    private var settingsList: some View {
        List {
            CloudComputeSection(cloud: cloud, windowsLinked: windows.compute != nil, busy: inferenceBusy,
                                pair: { showCloudPairing = true }, report: { windowsProblem = $0 })
            WindowsComputeSection(devices: windows, hasModel: models.has(.qwen), cloudLinked: cloud.compute != nil,
                                  busy: inferenceBusy, chooseModel: selectBundledModel, pair: { showWindowsPairing = true },
                                  report: { windowsProblem = $0 })
            Section {
                assetRow(.qwen, detail: "HauhauCS · Q4_K_M · \(LocalModels.size(ModelAsset.qwen.bytes))")
                assetRow(.vision, detail: "Photos · \(LocalModels.size(ModelAsset.vision.bytes))")
                Link("Model details", destination: ModelAsset.modelCard)
                    .font(.footnote)
            } header: { Text("Qwen3.5") }
            .listRowBackground(NethPalette.surface)

            Section {
                assetRow(.qwen4, detail: "Unsloth · UD-IQ2_XXS · \(LocalModels.size(ModelAsset.qwen4Bytes))")
                Text("qwen4exp · 2 GGUF shards · \(LocalModels.size(ModelAsset.qwen4Bytes + 256 * 1024 * 1024)) free storage. Estimated model working set starts near 2.8 GiB.")
                    .font(.caption).foregroundStyle(.secondary)
                Text("Backend supports qwen4exp. A16 performance is experimental.")
                    .font(.caption).foregroundStyle(.secondary)
                Link("Quantization and file details", destination: ModelAsset.qwen4Card).font(.footnote)
            } header: { Text("Extreme Offload model") }
            .listRowBackground(NethPalette.surface)

            Section {
                ForEach(models.installed) { model in
                    Button {
                        models.selectedID = model.id
                        if model.needsOffload { offload.enabled = true }
                    } label: {
                        HStack {
                            VStack(alignment: .leading, spacing: 3) {
                                Text(model.title).foregroundStyle(.primary)
                                Text(LocalModels.size(model.bytes)).font(.caption).foregroundStyle(.secondary)
                            }
                            Spacer()
                            if models.selectedID == model.id {
                                Image(systemName: "checkmark.circle.fill").foregroundStyle(NethPalette.text)
                            }
                        }
                    }
                    .disabled(inferenceBusy)
                    .swipeActions {
                        Button("Remove", role: .destructive) { removal = model.url }.disabled(inferenceBusy)
                    }
                }
                Button {
                    showImporter = true
                } label: {
                    Label(models.importing ? "Importing…" : "Import GGUF", systemImage: "folder")
                }
                .disabled(models.importing || inferenceBusy)
            } header: { Text("On this iPad") }
            .listRowBackground(NethPalette.surface)

            offloadControls
            if offload.enabled {
                Section {
                    OffloadDiagnostics(metrics: chat.offloadMetrics, fraction: chat.offloadLoading, backend: chat.profile?.backend)
                    if chat.benchmarkRunning {
                        Button("Stop inference benchmark") { chat.stop() }
                    } else {
                        Button("Run 32-token offline benchmark") {
                            guard let model = models.current, let settings = offload.effective else { return }
                            chat.runOffloadBenchmark(model: model, settings: settings)
                        }
                        .disabled(models.current == nil || inferenceBusy || storageTesting)
                    }
                    if let summary = chat.offloadBenchmarkResult {
                        Text(summary).font(.caption).textSelection(.enabled)
                    }
                    if let preview = chat.offloadBenchmarkPreview {
                        Text(preview).font(.caption).foregroundStyle(.secondary).textSelection(.enabled)
                    }
                    Button(storageTesting ? "Measuring storage…" : "Benchmark model storage") { measureStorage() }
                        .disabled(models.current == nil || inferenceBusy || storageTesting)
                    ForEach(storageResults) { result in
                        LabeledContent(result.id, value: result.speed)
                    }
                } header: { Text("NTH Stream diagnostics") }
                .listRowBackground(NethPalette.surface)
            }

            Section {
                Picker("Context", selection: $context) {
                    Text("512 tokens").tag(512)
                    Text("1,024 tokens").tag(1024)
                    Text("2,048 tokens").tag(2048)
                    Text("4,096 tokens").tag(4096)
                    Text("8,192 tokens").tag(8192)
                    Text("16,384 tokens").tag(16384)
                    Text("32,768 tokens").tag(32768)
                    Text("65,536 tokens").tag(65536)
                    Text("131,072 tokens").tag(131072)
                }
                Picker("Cache precision", selection: $cache) {
                    ForEach(CachePrecision.allCases) { mode in
                        Text(mode.title).tag(mode)
                    }
                }
                Toggle("Compact older chat turns", isOn: $compactHistory)
                    .tint(NethPalette.muted)
                Toggle("Thinking mode", isOn: $thinking)
                    .tint(NethPalette.muted)
                Toggle("CPU only", isOn: $cpuOnly)
                    .tint(NethPalette.muted)
                if let active {
                    LabeledContent("Active context", value: active.detail)
                }
            } header: { Text("Inference") } footer: {
                Text("Q4 and Q8 compress the bundled Qwen model’s active attention cache. iPadOS memory can reduce the actual context. Older chat excerpts are stored on disk.")
                if available > 0 {
                    Text("iPadOS reports \(LocalModels.size(available)) of additional memory available to this app.")
                }
            }
            .listRowBackground(NethPalette.surface)
            .disabled(inferenceBusy)

            Section {
                Picker("Prompt reuse", selection: $promptCache) {
                    ForEach(PromptCacheMode.allCases) { mode in Text(mode.title).tag(mode) }
                }
                .disabled(inferenceBusy || models.current?.isPreset != true || windows.compute != nil)
                if let metrics {
                    LabeledContent("Last prompt", value: metrics.source)
                    LabeledContent("Tokens reused", value: "\(metrics.reused.formatted()) / \(metrics.tokens.formatted())")
                    LabeledContent("Prefill", value: String(format: "%.2f s", metrics.prefill))
                    if let first = metrics.firstToken {
                        LabeledContent("First token after model load", value: String(format: "%.2f s", first))
                    }
                    if metrics.headroom > 0 {
                        LabeledContent("Memory available after prefill", value: LocalModels.size(metrics.headroom))
                    }
                }
                if promptCache == .storage {
                    Button("Save checkpoint and unload model") { Task { await saveAndUnload() } }
                        .disabled(inferenceBusy || active == nil || models.current?.isPreset != true || windows.compute != nil)
                }
                Button("Clear saved checkpoints", role: .destructive) { Task { await clearCheckpoints() } }
                    .disabled(inferenceBusy)
                if let checkpointNotice { Text(checkpointNotice).font(.footnote).foregroundStyle(.secondary) }
            } header: { Text("Prompt checkpoints") } footer: {
                Text("Bundled Qwen text chats can reuse matching prompts. Storage mode saves longer prompts when you switch chats or leave the app. Saved checkpoints use up to 1.5 GiB of storage.")
            }
            .listRowBackground(NethPalette.surface)
            if let version = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String {
                LabeledContent("App version", value: version)
                    .foregroundStyle(NethPalette.muted)
                    .listRowBackground(NethPalette.surface)
            }
        }
    }

    private var offloadControls: some View {
        Section {
            Toggle("Extreme Offload Mode", isOn: $offload.enabled)
            if offload.enabled {
                Picker("Preset", selection: Binding(get: { offload.settings.preset }, set: { offload.select($0) })) {
                    ForEach(OffloadPreset.allCases) { preset in Text(preset.rawValue).tag(preset) }
                }
                Stepper("Expert cache · \(offload.settings.expertCache) MiB", value: $offload.settings.expertCache,
                        in: 64...1536, step: 32)
                Stepper("Memory budget · \(offload.settings.budget) MiB", value: $offload.settings.budget,
                        in: 1024...6144, step: 32)
                Picker("Context", selection: $offload.settings.context) {
                    ForEach([256, 512, 1024, 2048, 4096], id: \.self) { n in Text("\(n) tokens").tag(n) }
                }
                Picker("Prompt batch", selection: $offload.settings.batch) {
                    ForEach([1, 2, 4, 8], id: \.self) { n in Text(n.formatted()).tag(n) }
                }
                Stepper("CPU threads · \(offload.settings.threads)", value: $offload.settings.threads, in: 1...8)
                Picker("KV cache", selection: $offload.settings.cache) {
                    ForEach(CachePrecision.allCases) { mode in Text(mode.title).tag(mode) }
                }
                Picker("Execution backend", selection: $offload.settings.backend) {
                    ForEach(OffloadBackend.allCases) { mode in Text(mode.rawValue).tag(mode) }
                }
                Picker("Expert reads", selection: $offload.settings.uncachedReads) {
                    Text("Uncached pread").tag(true)
                    Text("Memory mapping").tag(false)
                }
                .disabled(!offload.settings.backend.usesMetal)
                Picker("Read ahead", selection: $offload.settings.readDepth) {
                    ForEach([1, 2, 4, 8], id: \.self) { n in Text("\(n) requests").tag(n) }
                }
                .disabled(!offload.settings.backend.usesMetal || !offload.settings.uncachedReads)
                Toggle("Predict frequently used experts", isOn: $offload.settings.predict)
                    .disabled(!offload.settings.backend.usesMetal || !offload.settings.uncachedReads || offload.settings.readDepth < 2)
                if offload.reducedAfterPressure {
                    Text("Memory pressure reduced the next run’s context, cache and batch. Reapply a preset to reset.")
                        .foregroundStyle(.secondary).font(.caption)
                }
            }
        } header: { Text("NTH Stream") } footer: {
            Text("Runs on the iPad. iPadOS headroom caps the selected budget. Qwen4 uses text input in this mode.")
        }
        .listRowBackground(NethPalette.surface)
        .disabled(inferenceBusy)
    }

    private func measureStorage() {
        guard let url = models.current?.url, !storageTesting else { return }
        storageTesting = true
        storageResults = []
        Task {
            defer { storageTesting = false }
            do {
                storageResults = try await Task.detached(priority: .utility) { try OffloadStorageTest.run(url) }.value
            } catch { models.problem = error.localizedDescription }
        }
    }

    private func selectBundledModel() {
        if let model = models.installed.first(where: { $0.isPreset }) { models.selectedID = model.id }
    }

    private func assetRow(_ asset: ModelAsset, detail: String) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                VStack(alignment: .leading, spacing: 4) {
                    Text(asset.title).font(.body.weight(.medium))
                    Text(detail).font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                if models.has(asset) {
                    if asset == .vision, let projector = models.projector {
                        Button("Remove", systemImage: "trash") { removal = projector }
                            .labelStyle(.iconOnly)
                            .disabled(inferenceBusy)
                    } else {
                        Image(systemName: "checkmark.circle.fill").foregroundStyle(NethPalette.text)
                            .accessibilityLabel("Downloaded")
                    }
                } else if models.activeDownload == asset {
                    if !models.verifying {
                        Button("Pause") { models.cancelDownload() }
                    }
                } else {
                    Button(models.hasPartial(asset) ? "Resume" : "Download") { models.download(asset) }
                        .buttonStyle(.bordered)
                        .disabled(models.activeDownload != nil)
                }
            }
            if models.activeDownload == asset {
                if models.verifying {
                    ProgressView("Checking file")
                } else {
                    ProgressView(value: models.fraction) {
                        Text(models.fraction.formatted(.percent.precision(.fractionLength(0))))
                            .font(.caption.monospacedDigit())
                    }
                }
            }
        }
        .padding(.vertical, 3)
    }
}

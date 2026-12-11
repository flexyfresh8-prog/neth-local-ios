import CryptoKit
import Foundation
import SwiftUI

enum ModelAsset: String, CaseIterable {
    case qwen, vision, qwen4, qwen4Table

    private static let repo = "HauhauCS/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive"
    private static let revision = "c09cdbcdb1fefad6d335809d445621b5f5ba0c6e"

    private static let qwen4Repo = "unsloth/Qwen4-35B-A3B-GGUF"
    private static let qwen4Revision = "9bf175881f7277a5721b020e78d42b0983b07cb1"
    static let qwen4Card = URL(string: "https://huggingface.co/\(qwen4Repo)/tree/\(qwen4Revision)/UD-IQ2_XXS")!
    static let qwen4Bytes: Int64 = qwen4.bytes + qwen4Table.bytes

    var parts: [Self] { self == .qwen4 ? [.qwen4, .qwen4Table] : [self] }

    var title: String {
        switch self {
        case .qwen: "Qwen3.5 4B Uncensored"
        case .vision: "Qwen vision projector"
        case .qwen4, .qwen4Table: "Qwen4-35B-A3B"
        }
    }

    var filename: String {
        switch self {
        case .qwen: "Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf"
        case .vision: "mmproj-Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-BF16.gguf"
        case .qwen4: "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
        case .qwen4Table: "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
        }
    }

    var bytes: Int64 {
        switch self {
        case .qwen: 2_707_513_696
        case .vision: 675_568_768
        case .qwen4: 11_876_524_128
        case .qwen4Table: 11_520_258_240
        }
    }

    var checksum: String {
        switch self {
        case .qwen: "79e28ecacf84e75b6056cf4059636d435aa9eb67795780f7b7dbc7d32a962741"
        case .vision: "a1e32e86ea99aa7a56f3dcfe7e63c1d0be9439d31fd07087099f15bc0fda0f22"
        case .qwen4: "a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b"
        case .qwen4Table: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"
        }
    }

    var downloadURL: URL {
        if self == .qwen4 || self == .qwen4Table {
            return URL(string: "https://huggingface.co/\(Self.qwen4Repo)/resolve/\(Self.qwen4Revision)/UD-IQ2_XXS/\(filename)?download=true")!
        }
        return URL(string: "https://huggingface.co/\(Self.repo)/resolve/\(Self.revision)/\(filename)?download=true")!
    }

    static let modelCard = URL(string: "https://huggingface.co/\(repo)")!
}

struct InstalledModel: Identifiable, Equatable, Sendable {
    var id: String { url.path }
    let title: String
    let url: URL
    let bytes: Int64
    let isPreset: Bool
    var needsOffload: Bool { url.lastPathComponent.lowercased().hasPrefix("qwen4-35b-a3b") }
}

private final class ModelTransfer: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    private let destination: URL
    private let expected: Int64
    private let progress: @Sendable (Int64) -> Void
    private let completion: @Sendable (Result<URL, Error>) -> Void
    private var session: URLSession?
    private var task: URLSessionDataTask?
    private var file: FileHandle?
    private var offset: Int64 = 0
    private var lastProgress: Int64 = 0
    private var failure: Error?

    init(destination: URL, expected: Int64, progress: @escaping @Sendable (Int64) -> Void,
         completion: @escaping @Sendable (Result<URL, Error>) -> Void) {
        self.destination = destination
        self.expected = expected
        self.progress = progress
        self.completion = completion
    }

    func start(url: URL) {
        do {
            if !FileManager.default.fileExists(atPath: destination.path) {
                guard FileManager.default.createFile(atPath: destination.path, contents: nil) else {
                    throw LocalError(message: "Could not create the model download file.")
                }
            }
            let file = try FileHandle(forWritingTo: destination)
            self.file = file
            offset = Int64(try file.seekToEnd())
            if offset == expected {
                complete(nil)
                return
            }
            if offset < 0 || offset > expected {
                try file.truncate(atOffset: 0)
                try file.seek(toOffset: 0)
                offset = 0
            }
            lastProgress = offset
            progress(offset)
            var request = URLRequest(url: url)
            request.setValue("identity", forHTTPHeaderField: "Accept-Encoding")
            if offset > 0 { request.setValue("bytes=\(offset)-", forHTTPHeaderField: "Range") }
            let configuration = URLSessionConfiguration.ephemeral
            configuration.timeoutIntervalForResource = 8 * 60 * 60
            configuration.waitsForConnectivity = true
            let queue = OperationQueue()
            queue.maxConcurrentOperationCount = 1
            let session = URLSession(configuration: configuration, delegate: self, delegateQueue: queue)
            self.session = session
            task = session.dataTask(with: request)
            task?.resume()
        } catch { complete(error) }
    }

    func cancel() { task?.cancel() }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
                    completionHandler: @escaping (URLSession.ResponseDisposition) -> Void) {
        do {
            guard let http = response as? HTTPURLResponse else { throw URLError(.badServerResponse) }
            switch http.statusCode {
            case 206:
                let range = "bytes \(offset)-\(expected - 1)/\(expected)"
                guard http.value(forHTTPHeaderField: "Content-Range") == range else {
                    throw LocalError(message: "The server returned an unexpected resume range.")
                }
            case 200:
                try file?.truncate(atOffset: 0)
                try file?.seek(toOffset: 0)
                offset = 0
                lastProgress = 0
                progress(offset)
            default:
                throw LocalError(message: "The model server returned HTTP \(http.statusCode).")
            }
            completionHandler(.allow)
        } catch {
            failure = error
            completionHandler(.cancel)
        }
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        guard failure == nil else { return }
        do {
            guard offset + Int64(data.count) <= expected else { throw URLError(.badServerResponse) }
            try file?.write(contentsOf: data)
            offset += Int64(data.count)
            if offset - lastProgress >= 4 * 1024 * 1024 || offset == expected {
                lastProgress = offset
                progress(offset)
            }
        } catch {
            failure = error
            dataTask.cancel()
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        complete(failure ?? error)
    }

    private func complete(_ error: Error?) {
        defer {
            session?.finishTasksAndInvalidate()
            session = nil
        }
        do {
            try file?.close()
            file = nil
            if let error { throw error }
            guard offset == expected else {
                throw LocalError(message: "The download was interrupted. Download again to resume.")
            }
            completion(.success(destination))
        } catch { completion(.failure(error)) }
    }
}

@MainActor
final class LocalModels: ObservableObject {
    @Published private(set) var installed: [InstalledModel] = []
    @Published var selectedID: String? {
        didSet { UserDefaults.standard.set(selectedID, forKey: "selectedModel") }
    }
    @Published private(set) var activeDownload: ModelAsset?
    @Published private(set) var fraction: Double = 0
    @Published private(set) var verifying = false
    @Published private(set) var importing = false
    @Published private(set) var projector: URL?
    @Published var problem: String?

    private let root: URL
    private let imports: URL
    private var transfer: ModelTransfer?
    private var downloadID: UUID?

    var current: InstalledModel? { installed.first { $0.id == selectedID } }

    init() {
        root = URL.applicationSupportDirectory.appending(path: "Models", directoryHint: .isDirectory)
        imports = root.appending(path: "Imported", directoryHint: .isDirectory)
        selectedID = UserDefaults.standard.string(forKey: "selectedModel")
        do {
            try FileManager.default.createDirectory(at: imports, withIntermediateDirectories: true)
            var directory = root
            var values = URLResourceValues()
            values.isExcludedFromBackup = true
            try directory.setResourceValues(values)
            for file in try FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)
            where file.pathExtension == "partial"
                && !ModelAsset.allCases.contains(where: { file.lastPathComponent == $0.filename + ".partial" }) {
                try? FileManager.default.removeItem(at: file)
            }
            refresh()
        } catch {
            problem = error.localizedDescription
        }
    }

    func has(_ asset: ModelAsset) -> Bool {
        switch asset {
        case .qwen: installed.contains(where: \.isPreset)
        case .vision: projector != nil
        case .qwen4, .qwen4Table: installed.contains { $0.url == root.appending(path: ModelAsset.qwen4.filename) }
        }
    }

    func download(_ asset: ModelAsset) {
        guard activeDownload == nil, !has(asset) else { return }
        let parts = asset.parts
        let pending = parts.filter { !hasPart($0) }
        let needed = pending.reduce(Int64(0)) { $0 + $1.bytes }
        let persisted = pending.reduce(Int64(0)) { total, part in
            let partial = try? partialFile(part).resourceValues(forKeys: [.fileSizeKey]).fileSize
            return total + min(part.bytes, Int64(partial ?? 0))
        }
        let free = (try? root.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]))?
            .volumeAvailableCapacityForImportantUsage
        if let free, free < needed - persisted + 256 * 1024 * 1024 {
            problem = "Free at least \(Self.size(needed - persisted + 256 * 1024 * 1024)) of iPad storage to download this model."
            return
        }
        let id = UUID()
        downloadID = id
        activeDownload = asset
        let total = parts.reduce(Int64(0)) { $0 + $1.bytes }
        let completed = total - needed
        fraction = Double(completed) / Double(total)
        downloadNext(pending[...], completed: completed, total: total, id: id)
    }

    private func partialFile(_ asset: ModelAsset) -> URL {
        root.appending(path: asset.filename + ".partial")
    }

    private func hasPart(_ asset: ModelAsset) -> Bool {
        let size = (try? root.appending(path: asset.filename).resourceValues(forKeys: [.fileSizeKey]))?.fileSize
        return size.map(Int64.init) == asset.bytes
    }

    private func downloadNext(_ parts: ArraySlice<ModelAsset>, completed: Int64, total: Int64, id: UUID) {
        guard let part = parts.first else {
            endDownload()
            refresh()
            return
        }
        let temp = partialFile(part)
        let destination = root.appending(path: part.filename)
        let transfer = ModelTransfer(destination: temp, expected: part.bytes) { [weak self] bytes in
            Task { @MainActor in
                guard let self, self.downloadID == id else { return }
                self.fraction = min(1, Double(completed + bytes) / Double(total))
            }
        } completion: { [weak self] result in
            Task { @MainActor in
                guard let self, self.downloadID == id else { return }
                do {
                    let downloaded = try result.get()
                    self.verifying = true
                    try await Task.detached(priority: .utility) {
                        do {
                            try Self.verify(downloaded, asset: part)
                        } catch {
                            try? FileManager.default.removeItem(at: downloaded)
                            throw error
                        }
                        if FileManager.default.fileExists(atPath: destination.path) {
                            _ = try FileManager.default.replaceItemAt(destination, withItemAt: downloaded)
                        } else {
                            try FileManager.default.moveItem(at: downloaded, to: destination)
                        }
                    }.value
                    self.verifying = false
                    self.downloadNext(parts.dropFirst(), completed: completed + part.bytes, total: total, id: id)
                } catch {
                    if (error as? URLError)?.code != .cancelled { self.problem = error.localizedDescription }
                    self.endDownload()
                    self.refresh()
                }
            }
        }
        self.transfer = transfer
        transfer.start(url: part.downloadURL)
    }

    private func endDownload() {
        downloadID = nil
        activeDownload = nil
        verifying = false
        transfer = nil
    }

    func cancelDownload() { transfer?.cancel() }

    func hasPartial(_ asset: ModelAsset) -> Bool {
        asset.parts.contains { hasPart($0) || FileManager.default.fileExists(atPath: partialFile($0).path) }
    }

    func importGGUF(_ sources: [URL]) {
        guard !importing, !sources.isEmpty else { return }
        importing = true
        let imports = self.imports
        Task {
            defer { importing = false }
            do {
                let imported = try await Task.detached(priority: .utility) {
                    try sources.map { source in
                        let access = source.startAccessingSecurityScopedResource()
                        defer { if access { source.stopAccessingSecurityScopedResource() } }
                        let file = try FileHandle(forReadingFrom: source)
                        defer { try? file.close() }
                        guard try file.read(upToCount: 4) == Data("GGUF".utf8) else {
                            throw LocalError(message: "Choose GGUF model files in Files.")
                        }
                        let destination = imports.appending(path: source.lastPathComponent)
                        guard !FileManager.default.fileExists(atPath: destination.path) else {
                            throw LocalError(message: "A model with that filename is already imported.")
                        }
                        let temp = imports.appending(path: "\(UUID().uuidString).partial")
                        defer { try? FileManager.default.removeItem(at: temp) }
                        try FileManager.default.copyItem(at: source, to: temp)
                        if let known = [ModelAsset.qwen4, .qwen4Table].first(where: { $0.filename == source.lastPathComponent }) {
                            try Self.verify(temp, asset: known)
                        }
                        try FileManager.default.moveItem(at: temp, to: destination)
                        return destination
                    }
                }.value
                refresh()
                if let model = installed.first(where: { model in imported.contains(where: { Self.parts(of: model.url).contains($0) }) }) {
                    selectedID = model.id
                } else if imported.contains(where: { Self.parts(of: $0).count > 1 }) {
                    problem = "Import the remaining GGUF shards to select this model."
                }
            } catch {
                refresh()
                problem = error.localizedDescription
            }
        }
    }

    func remove(_ url: URL) {
        do {
            for part in Self.parts(of: url) where FileManager.default.fileExists(atPath: part.path) {
                try FileManager.default.removeItem(at: part)
            }
        } catch { problem = error.localizedDescription }
        refresh()
    }

    private nonisolated static func parts(of url: URL) -> [URL] {
        let base = url.deletingPathExtension().lastPathComponent
        guard url.pathExtension.lowercased() == "gguf",
              let suffix = base.range(of: #"-[0-9]{5}-of-[0-9]{5}$"#, options: .regularExpression),
              let total = Int(base.suffix(5)), (2...128).contains(total) else { return [url] }
        let stem = String(base[..<suffix.lowerBound])
        let directory = url.deletingLastPathComponent()
        return (1...total).map { index in
            directory.appending(path: stem + String(format: "-%05d-of-%05d.gguf", index, total))
        }
    }

    private func refresh() {
        let preset = root.appending(path: ModelAsset.qwen.filename)
        let qwen4 = root.appending(path: ModelAsset.qwen4.filename)
        let imported = (try? FileManager.default.contentsOfDirectory(at: imports, includingPropertiesForKeys: [.fileSizeKey])) ?? []
        let candidates = [preset, qwen4] + imported.sorted { $0.lastPathComponent < $1.lastPathComponent }
        installed = candidates.filter { $0.pathExtension.lowercased() == "gguf" }.compactMap { url in
            let parts = Self.parts(of: url)
            guard url.lastPathComponent == parts.first?.lastPathComponent else { return nil }
            if url == qwen4 && !ModelAsset.qwen4.parts.allSatisfy({ hasPart($0) }) { return nil }
            let sizes = parts.compactMap { (try? $0.resourceValues(forKeys: [.fileSizeKey]))?.fileSize }
            guard sizes.count == parts.count, sizes.allSatisfy({ $0 > 0 }) else { return nil }
            let title = url == preset ? ModelAsset.qwen.title : url == qwen4 ? ModelAsset.qwen4.title : url.deletingPathExtension().lastPathComponent
            return InstalledModel(title: title, url: url, bytes: sizes.reduce(Int64(0)) { $0 + Int64($1) }, isPreset: url == preset)
        }
        let vision = root.appending(path: ModelAsset.vision.filename)
        projector = hasPart(.vision) ? vision : nil
        if current == nil { selectedID = installed.first?.id }
    }

    nonisolated static func size(_ bytes: Int64) -> String {
        ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)
    }

    private nonisolated static func verify(_ url: URL, asset: ModelAsset) throws {
        let size = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0
        guard Int64(size) == asset.bytes else { throw LocalError(message: "The downloaded file is incomplete. Download it again.") }
        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }
        var hash = SHA256()
        while let block = try file.read(upToCount: 1_048_576), !block.isEmpty {
            hash.update(data: block)
        }
        let digest = hash.finalize().map { String(format: "%02x", $0) }.joined()
        guard digest == asset.checksum else {
            throw LocalError(message: "The downloaded file failed its integrity check. Download it again.")
        }
    }
}

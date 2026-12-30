// Tier 3: the storage of routed experts.
//
// Weight files are read through positioned reads or a memory mapping, headers
// are parsed once, and every expert's tensors are exposed as a small virtual
// safetensors file so that MLX's own loader materializes them straight into
// its buffers (see Packages/NethMLX/Storage/ExpertReader.swift).

import Foundation

#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

public enum StorageError: Error, LocalizedError, Equatable {
    case cannotOpen(String)
    case shortRead(String)
    case corrupt(String)

    public var errorDescription: String? {
        switch self {
        case .cannotOpen(let name): "Could not open the weight file \(name)"
        case .shortRead(let detail): "A weight file ended early: \(detail)"
        case .corrupt(let detail): "The expert storage is corrupt: \(detail)"
        }
    }
}

/// How expert bytes are read from a weight file.
public enum IOMode: String, Codable, Sendable, CaseIterable {
    /// Positioned reads into the destination (default).
    case pread
    /// Positioned reads that bypass the page cache: the file is read again
    /// every time, which keeps file pages out of the app's memory footprint.
    case preadNoCache
    /// A memory mapping: page faults bring the bytes in.
    case mmap
    case automatic

    public var title: String {
        switch self {
        case .pread: "Positioned reads"
        case .preadNoCache: "Positioned reads, uncached"
        case .mmap: "Memory mapping"
        case .automatic: "Automatic"
        }
    }

    /// The mode `automatic` resolves to. Positioned reads copy each expert
    /// once, straight from the kernel into the destination buffer, as one
    /// large sequential read per tensor; a mapping faults pages one at a
    /// time instead.
    public var resolved: IOMode { self == .automatic ? .pread : self }
}

/// Bytes of one weight file, readable at positioned offsets from any thread.
public protocol FileBytes: AnyObject {
    var size: Int64 { get }
    /// File name, for diagnostics.
    var name: String { get }
    /// Reads up to `count` bytes at `offset` into `buffer`; returns bytes read.
    func read(into buffer: UnsafeMutableRawPointer, count: Int, offset: Int64) throws -> Int
}

/// `pread` on a shared descriptor: no file offset to race on, one syscall per
/// read however many threads read.
public final class PositionedFile: FileBytes, @unchecked Sendable {
    public let size: Int64
    public let name: String
    private let descriptor: Int32

    public init(url: URL, uncached: Bool = false) throws {
        let path = url.path(percentEncoded: false)
        let descriptor = path.withCString { open($0, O_RDONLY) }
        guard descriptor >= 0 else {
            throw StorageError.cannotOpen(url.lastPathComponent)
        }
        var info = stat()
        guard fstat(descriptor, &info) == 0 else {
            close(descriptor)
            throw StorageError.cannotOpen(url.lastPathComponent)
        }
        self.descriptor = descriptor
        self.size = Int64(info.st_size)
        self.name = url.lastPathComponent
        #if canImport(Darwin)
        if uncached {
            _ = fcntl(descriptor, F_NOCACHE, 1)
        }
        #endif
    }

    deinit {
        close(descriptor)
    }

    public func read(into buffer: UnsafeMutableRawPointer, count: Int, offset: Int64) throws -> Int {
        guard count > 0, offset >= 0, offset < size else { return 0 }
        let wanted = Int(min(Int64(count), size - offset))
        return Int(pread(descriptor, buffer, wanted, off_t(offset)))
    }
}

/// A read-only mapping of the whole file; reads are memory copies and the
/// kernel brings pages in on fault. The mapping counts toward the app's
/// file-backed pages, so prefer positioned reads when memory is tight.
public final class MappedFile: FileBytes, @unchecked Sendable {
    public let size: Int64
    public let name: String
    private let mapping: UnsafeRawPointer
    private let mapped: Int

    public init(url: URL) throws {
        let path = url.path(percentEncoded: false)
        let descriptor = path.withCString { open($0, O_RDONLY) }
        guard descriptor >= 0 else {
            throw StorageError.cannotOpen(url.lastPathComponent)
        }
        var info = stat()
        guard fstat(descriptor, &info) == 0, info.st_size > 0 else {
            close(descriptor)
            throw StorageError.cannotOpen(url.lastPathComponent)
        }
        let length = Int(info.st_size)
        let raw = mmap(nil, length, PROT_READ, MAP_SHARED, descriptor, 0)
        guard let raw, UInt(bitPattern: raw) != UInt(bitPattern: -1) else {
            close(descriptor)
            throw StorageError.cannotOpen(url.lastPathComponent)
        }
        madvise(raw, length, MADV_RANDOM)
        close(descriptor)
        mapping = UnsafeRawPointer(raw)
        mapped = length
        size = Int64(length)
        name = url.lastPathComponent
    }

    deinit {
        munmap(UnsafeMutableRawPointer(mutating: mapping), mapped)
    }

    public func read(into buffer: UnsafeMutableRawPointer, count: Int, offset: Int64) throws -> Int {
        guard count > 0, offset >= 0, offset < size else { return 0 }
        let wanted = Int(min(Int64(count), size - offset))
        memcpy(buffer, mapping + Int(offset), wanted)
        return wanted
    }
}

/// In-memory bytes: the backing of tests and of fixtures built on the fly.
public final class DataFile: FileBytes, @unchecked Sendable {
    public let name: String
    private let bytes: [UInt8]

    public init(_ data: Data, name: String = "data") {
        self.bytes = [UInt8](data)
        self.name = name
        self.size = Int64(bytes.count)
    }

    public let size: Int64

    public func read(into buffer: UnsafeMutableRawPointer, count: Int, offset: Int64) throws -> Int {
        guard count > 0, offset >= 0, offset < size else { return 0 }
        let wanted = Int(min(Int64(count), size - offset))
        _ = bytes.withUnsafeBufferPointer { memcpy(buffer, $0.baseAddress! + Int(offset), wanted) }
        return wanted
    }
}

/// The model's weight files: every shard's tensors, read through one backend.
public final class WeightStore: @unchecked Sendable {
    public let files: [FileBytes]
    public let names: [String]
    /// Tensors of every file, by name.
    public let tensors: [String: TensorInfo]
    public let mode: IOMode
    /// xxHash64 of every file's safetensors header, to recognize a file
    /// that changed since a checksum index was built.
    public let headerDigests: [UInt64]
    public var bytes: Int64 { files.reduce(0) { $0 + $1.size } }

    public init(files: [FileBytes], mode: IOMode = .pread) throws {
        self.files = files
        self.mode = mode
        self.names = files.map(\.name)
        var tensors: [String: TensorInfo] = [:]
        var digests: [UInt64] = []
        for (index, file) in files.enumerated() {
            let header = try Self.header(of: file, index: index)
            tensors.merge(header.tensors) { _, new in new }
            digests.append(header.digest)
        }
        self.tensors = tensors
        self.headerDigests = digests
    }

    /// Opens the safetensors files of a model directory with one backend.
    public convenience init(urls: [URL], mode: IOMode) throws {
        let resolved = mode.resolved
        let files: [FileBytes] = try urls.map { url in
            switch resolved {
            case .mmap:
                return try MappedFile(url: url)
            case .preadNoCache:
                return try PositionedFile(url: url, uncached: true)
            case .pread, .automatic:
                return try PositionedFile(url: url)
            }
        }
        try self.init(files: files, mode: mode)
    }

    private struct Header {
        let tensors: [String: TensorInfo]
        let digest: UInt64
    }

    /// Reads and parses one file's header without touching tensor data.
    private static func header(of file: FileBytes, index: Int) throws -> Header {
        guard file.size >= 8 else {
            throw StorageError.corrupt("\(file.name) has no safetensors header")
        }
        var lengthBytes = [UInt8](repeating: 0, count: 8)
        let got = try lengthBytes.withUnsafeMutableBytes { raw in
            try file.read(into: raw.baseAddress!, count: 8, offset: 0)
        }
        guard got == 8 else {
            throw StorageError.corrupt("\(file.name) has no safetensors header")
        }
        let length = lengthBytes.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
        guard length > 0, length < Safetensors.headerLimit, Int64(length) + 8 <= file.size else {
            throw StorageError.corrupt("\(file.name) has an invalid safetensors header length")
        }
        var headerBytes = [UInt8](repeating: 0, count: Int(length))
        let read = try headerBytes.withUnsafeMutableBytes { raw in
            try file.read(into: raw.baseAddress!, count: Int(length), offset: 8)
        }
        guard read == Int(length) else {
            throw StorageError.corrupt("\(file.name) ends inside its header")
        }
        let data = Data(headerBytes)
        let tensors = try Safetensors.parse(header: data, file: index, dataStart: 8 + Int64(length))
        for (name, tensor) in tensors {
            guard tensor.range.end <= file.size, tensor.elementCount * tensor.dtype.byteSize == Int(tensor.range.length) else {
                throw StorageError.corrupt("\(file.name) declares \(name) beyond its end")
            }
        }
        return Header(tensors: tensors, digest: XXHash64.digest(data))
    }

    /// Reads one tensor's bytes.
    public func read(_ range: ByteRange) throws -> Data {
        var data = Data(count: Int(range.length))
        let copied = try data.withUnsafeMutableBytes { raw in
            try VirtualSafetensors.copyBytes(
                from: files[range.file], into: raw.baseAddress!, count: Int(range.length),
                offset: range.offset)
        }
        guard copied == Int(range.length) else {
            throw StorageError.shortRead("\(names[range.file]) ends at \(copied) of \(range.length) bytes")
        }
        return data
    }

    /// Builds the virtual safetensors file that presents the given tensors as
    /// one file, mapping them onto their real byte ranges.
    public func virtualFile(_ tensors: [(name: String, info: TensorInfo)], checksums: Bool = false) -> VirtualSafetensors {
        VirtualSafetensors(tensors: tensors, files: files, checksums: checksums)
    }
}

/// A small safetensors file that exists only in memory: a synthetic header
/// describes the tensors of one expert, and every data byte resolves to a
/// byte range of a real weight file. A reader that walks this file with
/// `read(offset:)` reads the expert's tensors and nothing else.
public final class VirtualSafetensors {
    public struct Segment: Equatable {
        public let name: String
        public let dtype: TensorDType
        public let shape: [Int]
        public let start: Int64
        public let length: Int64
        public let range: ByteRange
    }

    /// The complete header: 8-byte length, the JSON, and padding to 8 bytes.
    public let header: Data
    public let segments: [Segment]
    private let files: [FileBytes]
    private let checksums: Bool
    /// Guards the checksum state below: a lazy loader evaluates the tensors
    /// from several I/O threads at once. Each tensor is read by exactly one
    /// reader, so its bytes arrive in order; a segment read out of order
    /// (repeated or partial reads) has no digest instead of a wrong one.
    private let lock = NSLock()
    private var hashers: [XXHash64?]
    private var digests: [UInt64?]
    private var copied: [Int64]

    public var dataStart: Int64 { Int64(header.count) }
    public var size: Int64 { dataStart + segments.reduce(0) { $0 + $1.length } }
    public var dataBytes: Int64 { segments.reduce(0) { $0 + $1.length } }

    public init(tensors: [(name: String, info: TensorInfo)], files: [FileBytes], checksums: Bool) {
        self.files = files
        self.checksums = checksums
        var segments: [Segment] = []
        var offset: Int64 = 0
        for tensor in tensors {
            segments.append(
                Segment(
                    name: tensor.name, dtype: tensor.info.dtype, shape: tensor.info.shape, start: offset,
                    length: tensor.info.range.length, range: tensor.info.range))
            offset += tensor.info.range.length
        }
        self.segments = segments
        self.header = Self.header(segments)
        self.hashers = checksums ? segments.map { _ in XXHash64() } : segments.map { _ in nil }
        self.digests = segments.map { _ in nil }
        self.copied = segments.map { _ in 0 }
    }

    /// Serializes the header. The data offsets it names depend on its own
    /// length, so it is rebuilt until the length is stable.
    private static func header(_ segments: [Segment]) -> Data {
        var dataStart: Int64 = 0
        var header = Data()
        for _ in 0 ..< 16 {
            var entries: [String: Any] = [:]
            for segment in segments {
                entries[segment.name] = [
                    "dtype": segment.dtype.rawValue,
                    "shape": segment.shape,
                    "data_offsets": [dataStart + segment.start, dataStart + segment.start + segment.length],
                ]
            }
            guard let json = try? JSONSerialization.data(withJSONObject: entries, options: [.sortedKeys]) else {
                return Data()
            }
            header = json
            if 8 + json.count == dataStart { break }
            dataStart = Int64(8 + json.count)
        }
        var data = Data(count: 0)
        var length = UInt64(header.count).littleEndian
        withUnsafeBytes(of: &length) { data.append(contentsOf: $0) }
        data.append(header)
        return data
    }

    /// Copies `length` bytes at virtual `offset` into `buffer`; returns the
    /// bytes copied. Throws when a file ends inside the range.
    public func copy(into buffer: UnsafeMutableRawPointer, offset: Int64, length: Int) throws -> Int {
        guard length > 0 else { return 0 }
        var position = offset
        var remaining = length
        var written = 0
        if position < dataStart {
            let count = min(Int64(remaining), dataStart - position)
            let start = Int(position)
            _ = header.withUnsafeBytes { raw in
                memcpy(buffer, raw.baseAddress! + start, Int(count))
            }
            position += count
            remaining -= Int(count)
            written += Int(count)
        }
        for (index, segment) in segments.enumerated() {
            guard remaining > 0 else { break }
            let end = dataStart + segment.start + segment.length
            guard position < end else { continue }
            let within = position - (dataStart + segment.start)
            let count = min(Int64(remaining), segment.length - within)
            let file = files[segment.range.file]
            var done = 0
            let destination = buffer + written
            var hasher = beginSegment(index, at: within)
            var completed = false
            defer {
                if !completed { abandonSegment(index) }
            }
            while done < Int(count) {
                let got = try file.read(
                    into: destination + done, count: Int(count) - done, offset: segment.range.offset + within + Int64(done))
                guard got > 0 else {
                    throw StorageError.shortRead(
                        "\(file.name) ends at \(segment.range.offset + within + Int64(done) + Int64(got)) "
                            + "while reading \(segment.name)")
                }
                if var active = hasher {
                    active.update(destination + done, count: got)
                    hasher = active
                }
                done += got
            }
            endSegment(index, hasher: hasher, length: Int64(count))
            completed = true
            position += count
            remaining -= Int(count)
            written += Int(count)
        }
        return written
    }

    /// Starts hashing a segment only when the read continues its verified
    /// prefix. A full re-read of a finished segment verifies it again.
    private func beginSegment(_ index: Int, at offset: Int64) -> XXHash64? {
        guard checksums else { return nil }
        lock.lock()
        defer { lock.unlock() }
        if offset == 0, copied[index] == segments[index].length {
            hashers[index] = XXHash64()
            copied[index] = 0
            digests[index] = nil
        }
        guard offset == copied[index] else {
            hashers[index] = nil
            digests[index] = nil
            return nil
        }
        return hashers[index]
    }

    private func endSegment(_ index: Int, hasher: XXHash64?, length: Int64) {
        guard checksums else { return }
        lock.lock()
        defer { lock.unlock() }
        if let hasher {
            hashers[index] = hasher
            copied[index] += length
        }
    }

    /// A read that failed half-way leaves the prefix unverifiable.
    private func abandonSegment(_ index: Int) {
        guard checksums else { return }
        lock.lock()
        defer { lock.unlock() }
        hashers[index] = nil
        digests[index] = nil
    }

    /// The xxHash64 of a segment once all of its bytes passed through
    /// `copy` in order; nil until then, without checksums, or after a read
    /// that skipped or repeated bytes.
    public func digest(of index: Int) -> UInt64? {
        guard checksums, index < segments.count else { return nil }
        lock.lock()
        defer { lock.unlock() }
        guard copied[index] == segments[index].length else { return nil }
        if let digest = digests[index] { return digest }
        guard var hasher = hashers[index] else { return nil }
        let digest = hasher.finalize()
        digests[index] = digest
        hashers[index] = nil
        return digest
    }

    /// Copies bytes of a file, completing short reads from a pipe-like
    /// source; positioned files deliver the full count or throw.
    static func copyBytes(from file: FileBytes, into buffer: UnsafeMutableRawPointer, count: Int, offset: Int64) throws -> Int {
        var done = 0
        while done < count {
            let got = try file.read(into: buffer + done, count: count - done, offset: offset + Int64(done))
            guard got > 0 else { break }
            done += got
        }
        return done
    }
}

/// Per-tensor checksums of the expert storage, built by a one-time scan and
/// compared on reads when verification is enabled.
public struct ChecksumIndex: Codable, Equatable, Sendable {
    public struct FileInfo: Codable, Equatable, Sendable {
        public let name: String
        public let size: Int64
        public let header: UInt64

        public init(name: String, size: Int64, header: UInt64) {
            self.name = name
            self.size = size
            self.header = header
        }
    }

    public static let version = 1

    public let version: Int
    public let files: [FileInfo]
    /// "group/expert/tensor" -> xxHash64 of the tensor's bytes.
    public let tensors: [String: UInt64]

    public init(files: [FileInfo], tensors: [String: UInt64]) {
        self.version = ChecksumIndex.version
        self.files = files
        self.tensors = tensors
    }

    public static func key(_ unit: ExpertUnit, _ tensor: String) -> String {
        "\(unit.group)/\(unit.expert)/\(tensor)"
    }

    public func digest(_ unit: ExpertUnit, _ tensor: String) -> UInt64? {
        tensors[ChecksumIndex.key(unit, tensor)]
    }

    /// True when every file still has the size and header the index saw.
    public func matches(_ store: WeightStore) -> Bool {
        guard version == ChecksumIndex.version, files.count == store.files.count else { return false }
        for (index, file) in files.enumerated() {
            guard store.files[index].size == file.size, store.headerDigests[index] == file.header else {
                return false
            }
        }
        return true
    }

    public func save(to url: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        try encoder.encode(self).write(to: url, options: .atomic)
    }

    public static func load(from url: URL) -> ChecksumIndex? {
        guard let data = try? Data(contentsOf: url) else { return nil }
        return try? JSONDecoder().decode(ChecksumIndex.self, from: data)
    }
}

public enum ExpertChecksums {
    /// Reads every expert once and records the checksum of each tensor.
    /// `progress` receives (units done, units total) as the scan proceeds.
    public static func build(
        _ store: WeightStore, _ plan: ExpertPlan, progress: ((Int, Int) -> Void)? = nil
    ) throws -> ChecksumIndex {
        var tensors: [String: UInt64] = [:]
        var buffer = [UInt8](repeating: 0, count: 4 * 1024 * 1024)
        let units = plan.groups.flatMap { group in (0 ..< group.experts).map { ExpertUnit(group: group.id, expert: $0) } }
        for (done, unit) in units.enumerated() {
            let virtual = store.virtualFile(plan.unitTensors(unit), checksums: true)
            let length = Int(virtual.dataBytes)
            if length > buffer.count { buffer = [UInt8](repeating: 0, count: length) }
            let copied = try buffer.withUnsafeMutableBytes { raw in
                try virtual.copy(into: raw.baseAddress!, offset: virtual.dataStart, length: length)
            }
            guard copied == length else {
                throw StorageError.shortRead("\(unit) read \(copied) of \(length) bytes")
            }
            for (index, segment) in virtual.segments.enumerated() {
                guard let digest = virtual.digest(of: index) else {
                    throw StorageError.corrupt("\(unit): \(segment.name) was not read completely")
                }
                tensors[ChecksumIndex.key(unit, segment.name)] = digest
            }
            progress?(done + 1, units.count)
        }
        return ChecksumIndex(
            files: zip(store.names, zip(store.files.map(\.size), store.headerDigests)).map {
                ChecksumIndex.FileInfo(name: $0.0, size: $0.1.0, header: $0.1.1)
            },
            tensors: tensors)
    }
}

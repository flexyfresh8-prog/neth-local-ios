// Experts read through MLX's own safetensors loader.
//
// A ``VirtualSafetensors`` presents the tensors of one expert as a small
// safetensors "file" whose data bytes resolve to byte ranges of the real
// weight files. This hands that file to MLX through a C reader vtable
// (`mlx_io_reader_new` + `mlx_load_safetensors_reader`), so MLX itself
// creates each array and reads it:
//
// - the array's buffer comes from MLX's allocator -- on Apple Silicon a
//   `MTLBuffer` in shared storage, which the GPU reads without a copy;
// - `Load::eval_cpu` performs exactly one `read(buffer, nbytes, offset)` per
//   tensor on MLX's I/O thread pool, which is the pread into that buffer.
//
// No intermediate `Data`, no file mapping, no staging buffer and no
// deallocator of our own: the bytes move once, from the file into the array
// that keeps them.

import Cmlx
import Foundation
import HyperdriveCore
import MLX

enum ExpertReader {
    /// A reader that cannot read: no MLX is involved.
    enum ReaderError: Error {
        case failed(String)
    }

    /// Loads every tensor of `virtual` as an MLX array and blocks until its
    /// bytes are in the array's buffer.
    ///
    /// The returned arrays are materialized; no further read happens when
    /// the GPU consumes them.
    static func load(_ virtual: VirtualSafetensors, label: String) throws -> [String: MLXArray] {
        let box = ReaderBox(virtual: virtual, label: label)
        let descriptor = Unmanaged.passRetained(box).toOpaque()
        let vtable = mlx_io_vtable(
            is_open: readerIsOpen,
            good: readerGood,
            tell: readerTell,
            seek: readerSeek,
            read: readerRead,
            read_at_offset: readerReadAtOffset,
            write: readerWrite,
            label: readerLabel,
            free: readerFree)

        var arrays = mlx_map_string_to_array_new()
        var metadata = mlx_map_string_to_string_new()
        defer {
            mlx_map_string_to_array_free(arrays)
            mlx_map_string_to_string_free(metadata)
        }

        var mlxError: Error?
        do {
            try withError { mlxError in
                let reader = mlx_io_reader_new(descriptor, vtable)
                guard reader.ctx != nil else {
                    try mlxError.check()
                    throw ReaderError.failed("MLX refused a reader for \(label)")
                }
                // The arrays keep their own reference to the reader; this one
                // covers the load call only.
                defer { mlx_io_reader_free(reader) }
                // `Load` has no GPU implementation and MLX routes the load to
                // the CPU stream itself; the buffer is shared either way.
                let status = mlx_load_safetensors_reader(
                    &arrays, &metadata, reader, StreamOrDevice.cpu.ctx)
                if status != 0 {
                    // The MLX error names the cause; keep it.
                    try mlxError.check()
                    throw ReaderError.failed("MLX could not read \(label)")
                }
            }
        } catch {
            mlxError = error
        }
        // The reader's own reason is the precise one (which file ended inside
        // which tensor); MLX only reports how many bytes it missed.
        if let failure = box.firstFailure { throw failure }
        if let mlxError { throw mlxError }

        let result = Self.values(arrays)
        do {
            try Self.evaluate(Array(result.values))
        } catch {
            // MLX stores a failed task's error on its stream and throws it from
            // the next evaluation that checks the stream. An evaluation can
            // therefore throw the error of an earlier read that was already
            // handled (a failed speculative one, say): this reader did not
            // fail, so clear the stream and evaluate once more.
            let own = box.firstFailure
            Self.drain()
            if let own { throw own }
            do {
                try Self.evaluate(Array(result.values))
            } catch {
                if let failure = box.firstFailure { throw failure }
                throw error
            }
        }
        return result
    }

    /// Evaluates the arrays on their own stream, under an error handler.
    private static func evaluate(_ arrays: [MLXArray]) throws {
        try withError { MLX.eval(arrays) }
    }

    /// Clears the error a failed read left on the load's stream (MLX throws
    /// it, once, from the next evaluation that checks the stream): tiny
    /// evaluations on that stream under a handler, until one does not throw.
    static func drain(attempts: Int = 16) {
        let one = MLXArray.ones([1], dtype: .uint8)
        for _ in 0 ..< attempts {
            let probe = MLX.add(one, one, stream: StreamOrDevice.cpu)
            do {
                try withError { MLX.eval([probe]) }
                return
            } catch {
                continue
            }
        }
    }

    /// Walks a string-to-array map the way mlx-swift's own loader does.
    private static func values(_ map: mlx_map_string_to_array) -> [String: MLXArray] {
        var result: [String: MLXArray] = [:]
        let iterator = mlx_map_string_to_array_iterator_new(map)
        defer { mlx_map_string_to_array_iterator_free(iterator) }
        var key: UnsafePointer<CChar>?
        var value = mlx_array_new()
        defer { mlx_array_free(value) }
        while mlx_map_string_to_array_iterator_next(&key, &value, iterator) == 0 {
            guard let key else { continue }
            var copy = mlx_array_new()
            mlx_array_set(&copy, value)
            result[String(cString: key)] = MLXArray(copy)
        }
        return result
    }
}

/// The state behind the reader vtable. MLX owns it from `mlx_io_reader_new`
/// until the last array made from it goes away, and releases it through the
/// vtable's `free`.
private final class ReaderBox: @unchecked Sendable {
    let virtual: VirtualSafetensors
    /// C string returned by the vtable's `label`; outlives every call.
    private let labelStorage: UnsafeMutablePointer<CChar>
    var label: UnsafePointer<CChar> { UnsafePointer(labelStorage) }
    private let lock = NSLock()
    /// Position of the sequential header reads.
    private var position: Int64 = 0
    private var failure: Error?

    init(virtual: VirtualSafetensors, label: String) {
        self.virtual = virtual
        labelStorage = strdup(label) ?? strdup("expert")
    }

    deinit {
        free(labelStorage)
    }

    func tell() -> Int64 {
        lock.withLock { position }
    }

    func seek(to offset: Int64, whence: Int32) -> Int32 {
        lock.lock()
        defer { lock.unlock() }
        switch whence {
        case 0:  // SEEK_SET
            position = offset
        case 1:  // SEEK_CUR
            position += offset
        case 2:  // SEEK_END
            position = Int64(virtual.size) + offset
        default:
            return -1
        }
        guard position >= 0, position <= Int64(virtual.size) else { return -1 }
        return 0
    }

    /// A sequential read at the current position, as the header walk uses.
    func read(into buffer: UnsafeMutableRawPointer, count: Int) -> Int {
        let offset = lock.withLock { position }
        let copied = copy(into: buffer, count: count, offset: offset)
        lock.withLock { position = offset + Int64(copied) }
        return copied
    }

    /// A positioned read, as every tensor load uses.
    func read(into buffer: UnsafeMutableRawPointer, count: Int, offset: Int) -> Int {
        copy(into: buffer, count: count, offset: Int64(offset))
    }

    private func copy(into buffer: UnsafeMutableRawPointer, count: Int, offset: Int64) -> Int {
        guard count >= 0 else { return 0 }
        guard count > 0 else { return 0 }
        do {
            return try virtual.copy(into: buffer, offset: offset, length: count)
        } catch {
            // MLX throws on the short count; remember why for the caller.
            lock.withLock {
                if failure == nil { failure = error }
            }
            return 0
        }
    }

    var failed: Bool {
        lock.withLock { failure != nil }
    }

    var firstFailure: Error? {
        lock.withLock { failure }
    }
}

// The vtable. C function pointers cannot capture, so every callback resolves
// the reader from its descriptor.
private func readerBox(_ context: UnsafeMutableRawPointer?) -> ReaderBox {
    Unmanaged<ReaderBox>.fromOpaque(context!).takeUnretainedValue()
}

private func readerIsOpen(_ context: UnsafeMutableRawPointer?) -> Bool { true }

private func readerGood(_ context: UnsafeMutableRawPointer?) -> Bool {
    readerBox(context).failed == false
}

private func readerTell(_ context: UnsafeMutableRawPointer?) -> Int {
    Int(readerBox(context).tell())
}

private func readerSeek(_ context: UnsafeMutableRawPointer?, _ offset: Int64, _ whence: Int32) -> Int32 {
    readerBox(context).seek(to: offset, whence: whence)
}

private func readerRead(
    _ context: UnsafeMutableRawPointer?, _ data: UnsafeMutablePointer<CChar>?, _ count: Int
) -> Int {
    guard let data else { return 0 }
    return readerBox(context).read(into: UnsafeMutableRawPointer(data), count: count)
}

private func readerReadAtOffset(
    _ context: UnsafeMutableRawPointer?, _ data: UnsafeMutablePointer<CChar>?, _ count: Int,
    _ offset: Int
) -> Int {
    guard let data else { return 0 }
    return readerBox(context).read(into: UnsafeMutableRawPointer(data), count: count, offset: offset)
}

/// A reader never writes; the vtable shares its layout with writers.
private func readerWrite(
    _ context: UnsafeMutableRawPointer?, _ data: UnsafePointer<CChar>?, _ count: Int
) -> Int {
    0
}

private func readerLabel(_ context: UnsafeMutableRawPointer?) -> UnsafePointer<CChar>? {
    readerBox(context).label
}

private func readerFree(_ context: UnsafeMutableRawPointer?) {
    Unmanaged<ReaderBox>.fromOpaque(context!).release()
}

extension ExpertReader.ReaderError: LocalizedError {
    var errorDescription: String? {
        switch self {
        case .failed(let detail): "The expert reader failed: \(detail)."
        }
    }
}

// Storage reads: headers, every I/O backend, the virtual safetensors file a
// reader walks like a real file, truncation, and the checksum index.

import Foundation
import XCTest
@testable import HyperdriveCore

final class StorageTests: XCTestCase {
    private var fixtures: [URL] = []

    override func tearDown() {
        for url in fixtures { try? FileManager.default.removeItem(at: url) }
        fixtures.removeAll()
        super.tearDown()
    }

    private func fixture(_ make: () -> Fixture) -> Fixture {
        let fixture = make()
        fixtures.append(fixture.url)
        return fixture
    }

    private func plan(
        _ store: WeightStore, experts: Int = 8, hidden: Int = 128, intermediate: Int = 256, bias: Bool = false
    ) throws -> ExpertPlan {
        try ExpertPlanner.plan(PlanInput(
            tensors: store.tensors,
            descriptors: Fixtures.descriptors(experts: experts, hidden: hidden, intermediate: intermediate, bias: bias),
            quantizing: false, modelBytes: store.bytes, architectureHint: nil))
    }

    /// Reads `length` bytes at `offset` of `virtual`, requiring the full count.
    private func read(_ virtual: VirtualSafetensors, _ offset: Int64, _ length: Int) throws -> [UInt8] {
        var buffer = [UInt8](repeating: 0, count: length)
        let got = try buffer.withUnsafeMutableBytes { raw in
            try virtual.copy(into: raw.baseAddress!, offset: offset, length: length)
        }
        XCTAssertEqual(got, length)
        return buffer
    }

    func testHeadersParseAndBytesReadExactlyThroughEveryBackend() throws {
        let fixture = fixture {
            Fixtures.block(experts: 8, hidden: 128, intermediate: 256, bits: 4, bias: ["gate_proj"])
        }
        let names = Set(fixture.tensors.keys)
        for mode in [IOMode.pread, .preadNoCache, .mmap, .automatic] {
            let store = try fixture.store(mode: mode)
            XCTAssertEqual(Set(store.tensors.keys), names, "\(mode)")
            XCTAssertEqual(store.bytes, Int64(try fixture.url.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0))
            let weight = try XCTUnwrap(store.tensors["model.layers.0.mlp.switch_mlp.gate_proj.weight"])
            let bytes = try store.read(weight.range)
            XCTAssertEqual([UInt8](bytes), fixture.tensors["model.layers.0.mlp.switch_mlp.gate_proj.weight"]?.bytes, "\(mode)")
            XCTAssertEqual(store.headerDigests.count, 1)
            XCTAssertNotEqual(store.headerDigests[0], 0)
            XCTAssertEqual(store.mode, mode)
        }
        XCTAssertEqual(IOMode.automatic.resolved, .pread)
        XCTAssertEqual(IOMode.preadNoCache.resolved, .preadNoCache)
    }

    func testVirtualFileReadsLikeARealSafetensorsFile() throws {
        let fixture = fixture {
            Fixtures.block(
                experts: 8, hidden: 128, intermediate: 256, bits: 4, bias: ["gate_proj", "up_proj", "down_proj"])
        }
        let store = try fixture.store()
        let plan = try plan(store, bias: true)
        let unit = ExpertUnit(group: 0, expert: 5)
        let virtual = store.virtualFile(plan.unitTensors(unit), checksums: true)

        // A loader reads the header length, then the header.
        let prefix = try read(virtual, 0, 8)
        let length = prefix.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
        let headerData = Data(try read(virtual, 8, Int(length)))
        let header = try JSONSerialization.jsonObject(with: headerData) as? [String: [String: Any]]
        XCTAssertEqual(Set((header ?? [:]).keys), [
            "gate_proj.weight", "gate_proj.scales", "up_proj.weight", "up_proj.scales",
            "down_proj.weight", "down_proj.scales",
        ])
        XCTAssertEqual(header?["gate_proj.weight"]?["dtype"] as? String, "U32")
        XCTAssertEqual(header?["gate_proj.weight"]?["shape"] as? [Int], [256, 16])
        XCTAssertEqual(header?["down_proj.scales"]?["shape"] as? [Int], [128, 8])
        XCTAssertEqual(virtual.dataStart, 8 + Int64(length))
        XCTAssertEqual(virtual.dataStart, 8 + Int64(headerData.count))
        XCTAssertEqual(virtual.size, virtual.dataStart + virtual.dataBytes)

        // Then each tensor at its offset, relative to the data block as the
        // format defines them: the bytes are the checkpoint's, and every
        // segment hashes to the hash of the expert's own tensor bytes.
        let block = "model.layers.0.mlp.switch_mlp"
        let experts = 8
        for (index, segment) in virtual.segments.enumerated() {
            let offsets = header?[segment.name]?["data_offsets"] as? [Int]
            XCTAssertEqual(offsets, [Int(segment.start), Int(segment.start + segment.length)])
            XCTAssertEqual(offsets?.last, index == virtual.segments.count - 1 ? Int(virtual.dataBytes) : Int(virtual.segments[index + 1].start))
            let expected = Self.slice(fixture.tensors["\(block).\(segment.name)"]!, expert: 5, experts: experts)
            XCTAssertEqual(try read(virtual, virtual.dataStart + segment.start, Int(segment.length)), expected)
            XCTAssertEqual(virtual.digest(of: index), XXHash64.digest(Data(expected)))
        }
    }

    /// The bytes of one expert's row within a stacked tensor.
    private static func slice(_ tensor: SafetensorsWriter.Tensor, expert: Int, experts: Int) -> [UInt8] {
        let stride = tensor.bytes.count / experts
        return Array(tensor.bytes[(stride * expert) ..< (stride * expert + stride)])
    }

    func testChunkedReadsHashTheSameAsOneRead() throws {
        let fixture = fixture { Fixtures.block(experts: 4, hidden: 64, intermediate: 32, bits: 4) }
        let store = try fixture.store()
        let plan = try plan(store, experts: 4, hidden: 64, intermediate: 32)
        let unit = ExpertUnit(group: 0, expert: 1)
        let whole = store.virtualFile(plan.unitTensors(unit), checksums: true)
        let chunked = store.virtualFile(plan.unitTensors(unit), checksums: true)
        for segment in whole.segments {
            _ = try read(whole, whole.dataStart + segment.start, Int(segment.length))
            var offset = chunked.dataStart + segment.start
            let end = offset + segment.length
            var size = 3
            while offset < end {
                let count = Int(min(Int64(size), end - offset))
                _ = try read(chunked, offset, count)
                offset += Int64(count)
                size = size % 11 + 1
            }
        }
        for index in whole.segments.indices {
            XCTAssertEqual(chunked.digest(of: index), whole.digest(of: index))
            XCTAssertNotEqual(whole.digest(of: index), 0)
        }
        // Without checksums there is nothing to report.
        let plain = store.virtualFile(plan.unitTensors(unit), checksums: false)
        _ = try read(plain, plain.dataStart, Int(plain.segments[0].length))
        XCTAssertNil(plain.digest(of: 0))
    }

    func testOneReadSpanningHeaderAndDataResolvesAcrossBoth() throws {
        let fixture = fixture { Fixtures.block(experts: 2, hidden: 64, intermediate: 32, bits: 4) }
        let store = try fixture.store()
        let plan = try plan(store, experts: 2, hidden: 64, intermediate: 32)
        let virtual = store.virtualFile(plan.unitTensors(ExpertUnit(group: 0, expert: 1)))
        let everything = try read(virtual, 0, Int(virtual.size))
        XCTAssertEqual(Array(everything[0 ..< virtual.header.count]), [UInt8](virtual.header))
        let first = virtual.segments[0]
        XCTAssertEqual(Array(everything[Int(virtual.dataStart + first.start) ..< Int(virtual.dataStart + first.start) + 8]),
                       [UInt8](try store.read(ByteRange(file: first.range.file, offset: first.range.offset, length: 8))))
        // Reading past the end returns only what exists.
        var buffer = [UInt8](repeating: 0, count: 64)
        let got = try buffer.withUnsafeMutableBytes { raw in
            try virtual.copy(into: raw.baseAddress!, offset: virtual.size - 4, length: 64)
        }
        XCTAssertEqual(got, 4)
    }

    func testTruncatedFileFailsHeaderValidation() throws {
        let fixture = fixture { Fixtures.block(experts: 2, hidden: 64, intermediate: 32, bits: 4) }
        let whole = try Data(contentsOf: fixture.url)
        XCTAssertThrowsError(try WeightStore(files: [DataFile(whole.prefix(whole.count - 1000))])) { error in
            guard case StorageError.corrupt(let detail) = error else { return XCTFail("\(error)") }
            XCTAssertTrue(detail.contains("beyond its end"), detail)
        }
        // A header cut in half and a file with no header at all.
        let full = SafetensorsWriter.file(["a": .tensor([1000], .uint8, seed: 1)])
        // A file that ends inside its header cannot honor the header length.
        XCTAssertThrowsError(try WeightStore(files: [DataFile(full.prefix(20))])) { error in
            XCTAssertEqual(error as? StorageError, .corrupt("data has an invalid safetensors header length"))
        }
        XCTAssertThrowsError(try WeightStore(files: [DataFile(Data([1, 2, 3]))])) { error in
            XCTAssertEqual(error as? StorageError, .corrupt("data has no safetensors header"))
        }
        // An absurd header length.
        var bogus = Data(count: 8)
        var huge = UInt64(1 << 50).littleEndian
        withUnsafeBytes(of: &huge) { bogus.replaceSubrange(0 ..< 8, with: $0) }
        bogus.append(Data(repeating: 0, count: 64))
        XCTAssertThrowsError(try WeightStore(files: [DataFile(bogus)])) { error in
            XCTAssertEqual(error as? StorageError, .corrupt("data has an invalid safetensors header length"))
        }
    }

    func testShortReadInsideAnExpertIsReported() throws {
        let fixture = fixture { Fixtures.block(experts: 2, hidden: 64, intermediate: 32, bits: 4) }
        let whole = try Data(contentsOf: fixture.url)
        let store = try WeightStore(files: [PositionedFile(url: fixture.url)])
        let plan = try plan(store, experts: 2, hidden: 64, intermediate: 32)
        // A file that ends inside the last tensor of the checkpoint, which is
        // one of expert 1's tensors.
        let cut = VirtualSafetensors(
            tensors: plan.unitTensors(ExpertUnit(group: 0, expert: 1)), files: [DataFile(whole.prefix(whole.count - 40))],
            checksums: false)
        var failure: Error?
        for segment in cut.segments {
            var buffer = [UInt8](repeating: 0, count: Int(segment.length))
            do {
                _ = try buffer.withUnsafeMutableBytes { raw in
                    try cut.copy(into: raw.baseAddress!, offset: cut.dataStart + segment.start, length: Int(segment.length))
                }
            } catch {
                failure = error
                break
            }
        }
        guard let failure, case StorageError.shortRead(let detail) = failure else {
            return XCTFail("\(String(describing: failure))")
        }
        XCTAssertTrue(detail.contains("up_proj.weight"), detail)
    }

    func testConcurrentReadsOfDifferentTensorsHashCorrectly() throws {
        // A lazy loader evaluates every tensor on its own I/O thread: the
        // segments of one expert are read at once, out of order.
        let fixture = fixture { Fixtures.block(experts: 4, hidden: 64, intermediate: 32, bits: 4) }
        let store = try fixture.store()
        let plan = try plan(store, experts: 4, hidden: 64, intermediate: 32)
        let unit = ExpertUnit(group: 0, expert: 3)
        let virtual = store.virtualFile(plan.unitTensors(unit), checksums: true)
        let expected = try ExpertChecksums.build(store, plan)
        let group = DispatchGroup()
        for index in virtual.segments.indices.reversed() {
            group.enter()
            DispatchQueue.global().async {
                let segment = virtual.segments[index]
                _ = try? self.read(virtual, virtual.dataStart + segment.start, Int(segment.length))
                group.leave()
            }
        }
        XCTAssertEqual(group.wait(timeout: .now() + 10), .success)
        for index in virtual.segments.indices {
            XCTAssertEqual(virtual.digest(of: index), expected.digest(unit, virtual.segments[index].name))
        }
        // Reading part of a tensor that was never read from its start leaves
        // it unverifiable rather than wrongly verified.
        let partial = store.virtualFile(plan.unitTensors(unit), checksums: true)
        let last = partial.segments[partial.segments.count - 1]
        _ = try read(partial, partial.dataStart + last.start + 16, 16)
        XCTAssertNil(partial.digest(of: partial.segments.count - 1))
        // A tensor read twice from its start verifies both times.
        let twice = store.virtualFile(plan.unitTensors(unit), checksums: true)
        let first = twice.segments[0]
        _ = try read(twice, twice.dataStart + first.start, Int(first.length))
        XCTAssertEqual(twice.digest(of: 0), expected.digest(unit, first.name))
        _ = try read(twice, twice.dataStart + first.start, Int(first.length))
        XCTAssertEqual(twice.digest(of: 0), expected.digest(unit, first.name))
    }

    func testChecksumIndexDetectsAModifiedExpert() throws {
        let fixture = fixture { Fixtures.block(experts: 4, hidden: 64, intermediate: 32, bits: 4) }
        let store = try fixture.store()
        let plan = try plan(store, experts: 4, hidden: 64, intermediate: 32)
        var progress: [Int] = []
        let index = try ExpertChecksums.build(store, plan) { done, total in
            XCTAssertEqual(total, 4)
            progress.append(done)
        }
        XCTAssertEqual(progress, [1, 2, 3, 4])
        XCTAssertEqual(index.tensors.count, 4 * 6)
        XCTAssertTrue(index.matches(store))
        XCTAssertEqual(index.files.first?.size, store.bytes)
        // The index agrees with a direct hash of the bytes on disk.
        let unit = ExpertUnit(group: 0, expert: 2)
        let tensors = plan.unitTensors(unit)
        for (name, info) in tensors.map({ ($0.name, $0.info) }) {
            XCTAssertEqual(index.digest(unit, name), XXHash64.digest(try store.read(info.range)))
        }

        // Flip one byte of the down weight of expert 2: a verified read of that
        // tensor hashes differently from the index.
        let down = tensors[4].info.range
        var bytes = [UInt8](try Data(contentsOf: fixture.url))
        bytes[Int(down.offset + 9)] ^= 0x5A
        try Data(bytes).write(to: fixture.url)
        let modified = try fixture.store()
        let verified = modified.virtualFile(tensors, checksums: true)
        for segment in verified.segments {
            _ = try read(verified, verified.dataStart + segment.start, Int(segment.length))
        }
        XCTAssertNotEqual(verified.digest(of: 4), index.digest(unit, "down_proj.weight"))
        for other in verified.segments.indices where other != 4 {
            XCTAssertEqual(verified.digest(of: other), index.digest(unit, verified.segments[other].name))
        }
        // The header did not change, so the index still matches the files...
        XCTAssertTrue(index.matches(modified))
        // ...but a different size does.
        XCTAssertFalse(index.matches(try WeightStore(files: [DataFile(Data(bytes) + Data([0]))])))

        let url = FileManager.default.temporaryDirectory.appending(path: "index-\(UUID()).json")
        try index.save(to: url)
        XCTAssertEqual(ChecksumIndex.load(from: url), index)
        XCTAssertNil(ChecksumIndex.load(from: url.appending(path: "missing")))
        try FileManager.default.removeItem(at: url)
    }
}

final class RoutingTests: XCTestCase {
    func testSlotsMapRoutesToDistinctExpertsInOrderOfFirstUse() {
        let (order, slots) = Routing.slots([3, 9, 3, 0, 9, 3], experts: 10)
        XCTAssertEqual(order, [3, 9, 0])
        XCTAssertEqual(slots, [0, 1, 0, 2, 1, 0])
    }

    func testOutOfRangeRoutesClampToTheLastExpert() {
        // Routers never emit these; the clamp mirrors the resident gather.
        let (order, slots) = Routing.slots([50, 1, 60], experts: 4)
        XCTAssertEqual(order, [3, 1])
        XCTAssertEqual(slots, [0, 1, 0])
        let (negative, _) = Routing.slots([UInt32.max], experts: 4)
        XCTAssertEqual(negative, [3])
    }

    func testRowsGroupRoutesPerLocalExpertForTheDecodePath() {
        let (_, slots) = Routing.slots([3, 9, 3, 0, 9, 3], experts: 10)
        let (rows, routeRow) = Routing.rows(slots: slots, experts: 3)
        XCTAssertEqual(rows, [[0, 2, 5], [1, 4], [3]])
        XCTAssertEqual(routeRow, [0, 3, 1, 5, 4, 2])
        // Every route points at a row inside its own expert's block of rows.
        var offset = 0
        for (local, expertRows) in rows.enumerated() {
            for (position, route) in expertRows.enumerated() {
                XCTAssertEqual(slots[route], local)
                XCTAssertEqual(routeRow[route], offset + position)
            }
            offset += expertRows.count
        }
    }

    func testUnitIsHashableAndDescribesItself() {
        XCTAssertEqual(ExpertUnit(group: 1, expert: 2), ExpertUnit(group: 1, expert: 2))
        XCTAssertNotEqual(ExpertUnit(group: 1, expert: 2), ExpertUnit(group: 2, expert: 1))
        XCTAssertEqual(ExpertUnit(group: 1, expert: 2).description, "layer-group 1 expert 2")
        XCTAssertEqual(ChecksumIndex.key(ExpertUnit(group: 1, expert: 2), "gate_proj.weight"), "1/2/gate_proj.weight")
    }

    func testTensorDTypesHaveSizesAndKnowFloatingPoint() {
        XCTAssertEqual(TensorDType.uint32.byteSize, 4)
        XCTAssertEqual(TensorDType.bfloat16.byteSize, 2)
        XCTAssertTrue(TensorDType.float16.isFloating)
        XCTAssertFalse(TensorDType.uint8.isFloating)
        XCTAssertEqual(TensorDType.allCases.count, 13)
    }
}

final class XXHashTests: XCTestCase {
    func testReferenceVectors() {
        XCTAssertEqual(XXHash64.digest(Data()), 0xEF46_DB37_51D8_E999)
        XCTAssertEqual(XXHash64.digest(Data("a".utf8)), 0xD24E_C4F1_A98C_6E5B)
        XCTAssertEqual(XXHash64.digest(Data("abc".utf8)), 0x44BC_2CF5_AD77_0999)
        XCTAssertEqual(XXHash64.digest(Data("hello world".utf8)), 0x45AB_6734_B21E_6968)
        // Bytes ((i * 7919 + 13) % 251) for i in 0..<n: the 4-byte tail and
        // the stripe path, as computed by the reference implementation.
        let vectors: [(Int, UInt64)] = [
            (4, 0x7B61_5EFA_4735_A167), (5, 0x1B61_74FA_B1BA_44B1), (12, 0xE4D9_332D_6DA2_031A),
            (32, 0xD9A2_EC4E_C296_8DCF), (33, 0xCEF6_8733_5EBB_FFB5), (63, 0xEC9A_ACBE_9790_C5EC),
            (100, 0xE992_C8A3_4ECD_A99F), (1000, 0xC32B_2C17_440A_8BD5), (10000, 0x22EC_E419_E7DF_F343),
        ]
        for (count, expected) in vectors {
            let bytes = [UInt8]((0 ..< count).map { UInt8(($0 * 7919 + 13) % 251) })
            XCTAssertEqual(XXHash64.digest(Data(bytes)), expected, "length \(count)")
        }
        XCTAssertEqual(XXHash64.digest(Data(repeating: 7, count: 100), seed: 42), XXHash64.digest(Data(repeating: 7, count: 100), seed: 42))
        XCTAssertNotEqual(XXHash64.digest(Data(repeating: 7, count: 100), seed: 42), XXHash64.digest(Data(repeating: 7, count: 100)))
    }

    func testStreamingInOddChunksEqualsOneShot() {
        let bytes = [UInt8](unsafeUninitializedCapacity: 70_001) { buffer, count in
            for i in 0 ..< 70_001 { buffer[i] = UInt8(truncatingIfNeeded: i * 31 + 7) }
            count = 70_001
        }
        let one = XXHash64.digest(Data(bytes))
        var hasher = XXHash64()
        var offset = 0
        var chunk = 1
        bytes.withUnsafeBufferPointer { pointer in
            while offset < bytes.count {
                let take = min(chunk, bytes.count - offset)
                hasher.update(pointer.baseAddress! + offset, count: take)
                offset += take
                chunk = chunk % 7 + 1
            }
        }
        XCTAssertEqual(hasher.finalize(), one)
        XCTAssertEqual(hasher.count, 0)
    }
}

// Diagnostic transport only. The native attention implementation has no file IPC.
import Foundation

@main struct ReplayTiles {
    static func main() throws {
        guard CommandLine.arguments.count == 2 else { fatalError("usage: replay-tiles models-directory") }
        let attention = try TiledAttention(directory: URL(fileURLWithPath: CommandLine.arguments[1]))
        var caches: [Int: AttentionCache] = [:]
        while let line = readLine() {
            try autoreleasepool {
                let io = URL(fileURLWithPath: line, isDirectory: true)
                func read<T>(_ name: String, _: T.Type) throws -> [T] {
                    let bytes = try Data(contentsOf: io.appendingPathComponent(name))
                    guard bytes.count.isMultiple(of: MemoryLayout<T>.stride) else { throw TiledAttention.Failure.invalidDimensions }
                    return bytes.withUnsafeBytes { b in
                        stride(from: 0, to: b.count, by: MemoryLayout<T>.stride).map { b.loadUnaligned(fromByteOffset: $0, as: T.self) }
                    }
                }
                let local = FileManager.default.fileExists(atPath: io.appendingPathComponent("local").path)
                let q = try read("q", Float.self), k = try read("k", Float.self), v = try read("v", Float.self)
                let out: [Float]
                if FileManager.default.fileExists(atPath: io.appendingPathComponent("layer").path) {
                    let spec = try read("layer", Int32.self)
                    guard spec.count == 2 else { throw TiledAttention.Failure.invalidDimensions }
                    let layer = Int(spec[0])
                    if spec[1] == 0 { caches[layer] = AttentionCache(local: local) }
                    guard caches[layer]?.length == Int(spec[1]) else { throw TiledAttention.Failure.invalidDimensions }
                    out = try caches[layer]!.attend(attention, q: q, k: k, v: v)
                } else {
                    out = try attention(q: q, k: k, v: v, positions: read("positions", Int32.self).map(Int.init), local: local)
                }
                try out.withUnsafeBytes { try Data($0).write(to: io.appendingPathComponent("out"), options: .withoutOverwriting) }
            }
            print("ok")
            fflush(stdout)
        }
    }
}

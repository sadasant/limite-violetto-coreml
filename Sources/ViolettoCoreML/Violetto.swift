import CryptoKit
import Foundation
import ViolettoTokenizer

/// Greedy, single-user inference. Each call to `generate` starts with a fresh KV cache.
public final class Violetto {
    public enum Failure: Error { case invalidManifest, corruptFile(String), invalidBudget, promptTooLong, nonfiniteScore }
    public enum Stop: String, Codable { case eos, length }
    public struct Generation: Encodable {
        public let promptTokens: Int
        public let generatedIDs: [Int]
        public let stop: Stop
    }
    private let tokenizer: ViolettoTokenizer
    private let pipeline: ViolettoPipeline

    public init(modelDirectory: URL) throws {
        struct Manifest: Decodable {
            let revision, checkpoint_sha256, compute: String
            let layers, capacity: Int
            let sha256: [String:String]
        }
        let root = modelDirectory.standardizedFileURL
        let m = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: root.appendingPathComponent("manifest.json")))
        guard m.revision == "190ee8d9c6777b7c5f8e7592cc00caf495a90ca7", m.layers == 48, m.capacity == 2048, m.compute == "cpuOnly",
              m.checkpoint_sha256 == "9dc7e89e30acf473629f98ac3ade535fb05cc044fe7e399b78d0bc957283a5f5",
              m.sha256["tokenizer.json"] == "296e081e2f5ecf9d87814aa9b0f4b12d670ed2b2e2be6c84e01a9466c953afb7",
              m.sha256["rope.f32"] == "1db4beddc11b99677b1f801e78f43b7ec8ab3b78fece54ceb2c18ef934533910" else { throw Failure.invalidManifest }
        // This is the local builder's integrity manifest, not a signature. Hash
        // every model file before opening any compiled model. Ignore Finder metadata.
        let keys: [URLResourceKey] = [.isRegularFileKey,.isSymbolicLinkKey]
        guard let files = FileManager.default.enumerator(at: root, includingPropertiesForKeys: keys,
                                                         options: .producesRelativePathURLs) else { throw Failure.invalidManifest }
        var seen = Set<String>()
        for case let url as URL in files {
            let kind = try url.resourceValues(forKeys: Set(keys))
            guard kind.isSymbolicLink != true else { throw Failure.invalidManifest }
            if kind.isRegularFile != true || url.lastPathComponent == ".DS_Store" { continue }
            let name = url.relativePath
            if name == "manifest.json" { continue }
            guard let expected = m.sha256[name] else { throw Failure.corruptFile(name) }
            let f = try FileHandle(forReadingFrom: url)
            defer { try? f.close() }
            var h = SHA256()
            while let bytes = try f.read(upToCount: 1024*1024), !bytes.isEmpty { h.update(data: bytes) }
            guard h.finalize().map({ String(format: "%02x", $0) }).joined() == expected else { throw Failure.corruptFile(name) }
            seen.insert(name)
        }
        guard seen == Set(m.sha256.keys) else { throw Failure.invalidManifest }
        tokenizer = try ViolettoTokenizer(tokenizerJSON: root.appendingPathComponent("tokenizer.json"))
        pipeline = try ViolettoPipeline(directory: root, layers: 48)
    }

    public func generate(_ prompt: String, maxNewTokens: Int = 2048,
                         onText: (String) throws -> Void) throws -> Generation {
        guard maxNewTokens >= 0 else { throw Failure.invalidBudget }
        let ids = tokenizer.encodeUserPrompt(prompt)
        guard ids.count <= 2048 else { throw Failure.promptTooLong }
        var chunk = ids, generated: [Int] = [], decoder = tokenizer.makeStreamDecoder()
        let request = pipeline.request()
        var stop = Stop.length
        for _ in 0..<min(maxNewTokens, 2048-ids.count) {
            let scores = try pipeline.forward(chunk, request: request)
            var best = 0
            for i in 0..<tokenizer.vocabularySize {
                guard scores[i].isFinite else { throw Failure.nonfiniteScore }
                if scores[i] > scores[best] { best = i }
            }
            generated.append(best)
            if best == ViolettoTokenizer.modelEOS { stop = .eos; break }
            let text = try decoder.append(best)
            if !text.isEmpty { try onText(text) }
            chunk = [best]
        }
        let tail = decoder.finish()
        if !tail.isEmpty { try onText(tail) }
        return Generation(promptTokens: ids.count, generatedIDs: generated, stop: stop)
    }
}

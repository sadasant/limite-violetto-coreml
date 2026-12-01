import CoreML
import Foundation

/// CPU-only decoder. The four-layer configuration returns the raw shard output
/// for qualification; only the 48-layer configuration has a language head.
final class ViolettoPipeline {
    enum Failure: Error { case invalidBundle, invalidInput, invalidRequest, capacity, missingOutput(String) }
    private let embedding: MLModel, head: MLModel?, attention: TiledAttention
    private let stages: [(MLModel, MLModel)]
    private let rope: [Float]

    final class Request {
        fileprivate let owner: ViolettoPipeline
        fileprivate var cache: [AttentionCache]
        fileprivate(set) var length = 0
        fileprivate var valid = true
        fileprivate init(_ owner: ViolettoPipeline) {
            self.owner = owner
            cache = owner.stages.indices.map { AttentionCache(local: $0 % 4 != 3) }
        }
    }
    func request() -> Request { Request(self) }

    init(directory: URL, layers: Int) throws {
        guard layers == 4 || layers == 48 else { throw Failure.invalidBundle }
        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        func load(_ name: String) throws -> MLModel {
            try MLModel(contentsOf: directory.appendingPathComponent(name + ".mlmodelc"), configuration: config)
        }
        embedding = try load("embedding")
        head = layers == 48 ? try load("head") : nil
        attention = try TiledAttention(directory: directory)
        stages = try (0..<layers).map { i in
            (try load(String(format: "before_attention_%02d", i)), try load(String(format: "after_attention_%02d", i)))
        }
        let bytes = try Data(contentsOf: directory.appendingPathComponent("rope.f32"))
        guard bytes.count == 2 * 2048 * 128 * 4 else { throw Failure.invalidBundle }
        rope = bytes.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }

    private typealias Features = [String: MLFeatureValue]
    private func predict(_ model: MLModel, _ inputs: Features) throws -> MLFeatureProvider {
        try model.prediction(from: MLDictionaryFeatureProvider(dictionary: inputs))
    }
    private func read(_ provider: MLFeatureProvider, _ name: String, _ count: Int) throws -> [Float] {
        guard let a = provider.featureValue(for: name)?.multiArrayValue, a.dataType == .float32,
              a.count == count else { throw Failure.missingOutput(name) }
        return MLShapedArray<Float32>(a).scalars
    }
    private func feature(_ values: ArraySlice<Float>, _ shape: [Int]) -> MLFeatureValue {
        MLFeatureValue(shapedArray: MLShapedArray<Float32>(scalars: Array(values), shape: shape))
    }

    /// Transpose two compact outer axes, keeping each head's 128 channels together.
    private func swap(_ values: [Float], _ a: Int, _ b: Int) -> [Float] {
        if a == 1 || b == 1 { return values }
        var output = [Float](repeating: 0, count: values.count)
        for i in 0..<a { for j in 0..<b {
            let src = (i*b+j)*128, dst = (j*a+i)*128
            output.replaceSubrange(dst..<dst+128, with: values[src..<src+128])
        }}
        return output
    }

    func forward(_ ids: [Int], request: Request) throws -> [Float] {
        guard request.owner === self, request.valid else { throw Failure.invalidRequest }
        guard !ids.isEmpty, request.length == 0 || ids.count == 1,
              ids.allSatisfy({ (0..<151667).contains($0) }) else { throw Failure.invalidInput }
        guard ids.count <= 2048 - request.length else { throw Failure.capacity }
        do {
            let output = try run(ids, request)
            request.length += ids.count
            return output
        } catch {
            request.valid = false  // a prefix of the layers may have advanced
            throw error
        }
    }

    private func run(_ ids: [Int], _ request: Request) throws -> [Float] {
        let n = ids.count, start = request.length
        // Bound the large row-wise projection intermediates. Attention always
        // receives the entire logical prompt; these are not cached prompt chunks.
        let slices = stride(from: 0, to: n, by: 64).map { $0..<min($0+64,n) }
        var x: [Float] = [], ve: [Float] = []
        for s in slices {
            let a = try MLMultiArray(shape: [1, NSNumber(value: s.count)], dataType: .int32)
            for (j,id) in ids[s].enumerated() { a[j] = NSNumber(value: id) }
            let e = try predict(embedding, ["ids": MLFeatureValue(multiArray: a)])
            x += try read(e, "x", s.count * 1280); ve += try read(e, "ve", s.count * 256)
        }
        var taps = [0:x]
        for (i, pair) in stages.enumerated() {
            x = try autoreleasepool {
                var q: [Float] = [], k: [Float] = [], v: [Float] = [], gates: [Float] = [], mixed: [Float] = []
                let mixer = i == 24 || i == 47
                func part(_ a: [Float], _ s: Range<Int>, _ dims: [Int]) -> MLFeatureValue {
                    let w = dims.reduce(1, *)
                    return feature(a[s.lowerBound*w..<s.upperBound*w], [1,s.count] + dims)
                }
                for s in slices {
                    var inputs = ["x": part(x,s,[1280])]
                    if i % 3 == 1 { inputs["ve"] = part(ve,s,[2,128]) }
                    if i % 4 != 3 {
                        let lo = (start+s.lowerBound)*128, hi = (start+s.upperBound)*128, d = 2048*128
                        inputs["cos"] = feature(rope[lo..<hi], [1,s.count,1,128])
                        inputs["sin"] = feature(rope[d+lo..<d+hi], [1,s.count,1,128])
                    }
                    if mixer {
                        inputs["tap0"] = part(taps[0]!,s,[1280]); inputs["tap_other"] = part(taps[i == 24 ? 12 : 23]!,s,[1280])
                    }
                    let pre = try predict(pair.0, inputs)
                    q += try read(pre,"q",s.count*1280); k += try read(pre,"k",s.count*256); v += try read(pre,"v",s.count*256)
                    gates += try read(pre,"attn_input",s.count*1280)
                    if mixer { mixed += try read(pre,"residual",s.count*1280) }
                }
                let raw = try request.cache[i].attend(attention, q: swap(q,n,10), k: swap(k,n,2), v: swap(v,n,2))
                let output = swap(raw,10,n)
                var y: [Float] = []
                for s in slices {
                    let post = try predict(pair.1, ["attention": part(output,s,[10,128]), "v": part(v,s,[2,128]),
                                                    "attn_input": part(gates,s,[1280]), "residual": part(mixer ? mixed : x,s,[1280])])
                    y += try read(post,"y",s.count*1280)
                }
                return y
            }
            if i == 11 || i == 22 { taps[i+1] = x }
        }
        guard let head else { return x }
        return try read(predict(head, ["x":feature(x.suffix(1280),[1,1,1280])]), "scores", 151680)
    }
}

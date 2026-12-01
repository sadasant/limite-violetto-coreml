import CoreML
import Foundation

/// One layer of one request. Keep BF16 values losslessly in Float carriers.
struct AttentionCache {
    private var keys: [Float] = [], values: [Float] = []
    private(set) var length = 0
    let local: Bool

    init(local: Bool) { self.local = local }

    mutating func attend(_ attention: TiledAttention, q: [Float], k: [Float], v: [Float]) throws -> [Float] {
        let n = k.count / 256
        guard n > 0, length == 0 || n == 1, length + n <= 2048,
              k.count == n * 256, v.count == k.count, q.count == n * 1280 else {
            throw TiledAttention.Failure.invalidDimensions
        }
        func append(_ old: [Float], _ new: [Float]) -> [Float] {
            guard !old.isEmpty else { return new }
            let o = old.count / 2, t = new.count / 2
            var a: [Float] = []
            a.reserveCapacity(old.count + new.count)
            for h in 0..<2 {
                a.append(contentsOf: old[h*o..<(h+1)*o])
                a.append(contentsOf: new[h*t..<(h+1)*t])
            }
            return a
        }
        let activeK = append(keys, k), activeV = append(values, v)
        let nk = activeK.count / 256
        let y = try attention(q: q, k: activeK, v: activeV, positions: Array(nk-n..<nk), local: local)
        // A long fresh prefill uses all keys with a per-query mask. Only then
        // discard old rows. The following call supplies the 1,025th (new) key.
        func retained(_ data: [Float]) -> [Float] {
            guard local && nk > 1024 else { return data }
            let h = nk * 128, keep = 1024 * 128
            return Array(data[h-keep..<h]) + data.suffix(keep)
        }
        keys = retained(activeK); values = retained(activeV); length += n
        return y
    }
}

/// CPU attention on compact, head-major BF16 values widened to Float. A tile
/// sees 512 consecutive physical cache entries; eviction happens before this
/// call, so the first key in a local decode tile need not be token zero.
final class TiledAttention {
    private let decode: MLModel
    private let prefill: MLModel

    init(directory: URL) throws {
        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        decode = try MLModel(contentsOf: directory.appendingPathComponent("attention1.mlmodelc"), configuration: config)
        prefill = try MLModel(contentsOf: directory.appendingPathComponent("attention16.mlmodelc"), configuration: config)
    }

    private func feature(_ data: [Float], _ shape: [Int]) -> MLFeatureValue {
        MLFeatureValue(shapedArray: MLShapedArray<Float32>(scalars: data, shape: shape))
    }

    private func bf16(_ x: Float) -> Float {
        let bits = x.bitPattern
        return Float(bitPattern: (bits &+ 0x7fff &+ ((bits >> 16) & 1)) & 0xffff0000)
    }

    enum Failure: Error { case invalidDimensions, invalidOutput }

    func callAsFunction(q: [Float], k: [Float], v: [Float], positions: [Int], local: Bool) throws -> [Float] {
        let nq = positions.count, nk = k.count / 256
        guard (1...2048).contains(nq), (1...2048).contains(nk), positions.allSatisfy({ (0..<nk).contains($0) }),
              q.count == nq * 1280, k.count == nk * 256, k.count == v.count else { throw Failure.invalidDimensions }
        let rows = nq == 1 ? 1 : 16
        let model = nq == 1 ? decode : prefill

        func packed(_ values: [Float], _ start: Int, _ count: Int) -> MLFeatureValue {
            let main = count / 4 * 4
            var data = [Float](repeating: 0, count: 2 * 515 * 128)
            for h in 0..<2 {
                let src = (h * nk + start) * 128, dst = h * 515 * 128
                data.replaceSubrange(dst..<dst+main*128, with: values[src..<src+main*128])
                let end = dst + 512 * 128
                data.replaceSubrange(end..<end+(count-main)*128, with: values[src+main*128..<src+count*128])
            }
            return feature(data, [1, 2, 515, 128])
        }
        let tiles = stride(from: 0, to: nk, by: 512).map { start in
            let n = min(512, nk - start)
            return (start, n, packed(k, start, n), packed(v, start, n))
        }

        var out = [Float](repeating: 0, count: q.count)
        for offset in stride(from: 0, to: nq, by: rows) {
            let count = min(nq - offset, rows)
            var queries = [Float](repeating: 0, count: rows * 1280)
            for h in 0..<10 {
                let src = (h * nq + offset) * 128, dst = h * rows * 128
                queries.replaceSubrange(dst..<dst+count*128, with: q[src..<src+count*128])
            }
            let query = feature(queries, [1, 10, rows, 128])
            var peak = [Float](repeating: -1e30, count: rows * 10)
            var sum = [Float](repeating: 0, count: peak.count)
            var product = [Float](repeating: 0, count: queries.count)
            for (start, n, key, value) in tiles {
                var mask = [Float](repeating: 0, count: rows * 515)
                var used = false
                for row in 0..<count {
                    let pos = positions[offset + row]
                    let first = max(0, local ? pos - 1024 - start : 0), last = min(n-1, pos-start)
                    if first > last { continue }
                    used = true
                    let main = n / 4 * 4
                    for i in first...last { mask[row * 515 + (i < main ? i : 512 + i - main)] = 1 }
                }
                if !used { continue }
                let inputs = ["q": query, "k": key, "v": value, "mask": feature(mask, [1, 1, rows, 515]),
                              "previous": feature(peak, [1, 10, rows, 1])]
                let result = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: inputs))
                func read(_ name: String, _ size: Int) throws -> [Float] {
                    guard let a = result.featureValue(for: name)?.multiArrayValue, a.dataType == .float32,
                          a.count == size else { throw Failure.invalidOutput }
                    return MLShapedArray<Float32>(a).scalars
                }
                let high = try read("peak", peak.count), den = try read("denominator", sum.count)
                var lanes = try read("lanes", product.count * 4)
                let tail = try read("tail", peak.count * 3), main = n / 4 * 4
                for i in peak.indices {
                    var total = den[i]
                    for t in 0..<(n-main) {
                        let e = expf(tail[3*i+t])
                        total += e
                        let weight = bf16(e), src = ((i/rows/5)*nk + start + main+t)*128
                        for d in 0..<128 { lanes[(i*128+d)*4] += weight * v[src+d] }
                    }
                    let factor = expf(peak[i] - high[i])
                    sum[i] = total.addingProduct(sum[i], factor)
                    for j in 128*i..<128*(i+1) {
                        let l = 4*j, num = ((lanes[l]+lanes[l+1])+lanes[l+2])+lanes[l+3]
                        // The source scales the old destination before the next GEMM.
                        product[j] = product[j] * factor + num
                    }
                }
                peak = high
            }
            for h in 0..<10 {
                for row in 0..<count {
                    let i = h * rows + row, dst = (h * nq + offset + row) * 128
                    guard sum[i] > 0 && sum[i].isFinite else { throw Failure.invalidOutput }
                    let inv = 1 / sum[i]
                    for j in 0..<128 {
                        out[dst+j] = bf16(product[i * 128 + j] * inv)
                    }
                }
            }
        }
        return out
    }
}

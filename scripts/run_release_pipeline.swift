// The executable receives only token IDs and a converted model. Reference
// tensors are read separately by the comparator, never by the Swift decoder.
import Foundation

@main struct ReplayPipeline {
    struct Series: Decodable { let name: String; let chunks: [[Int]] }

    static func main() throws {
        let argv = CommandLine.arguments
        guard argv.count == 5, let layers = Int(argv[2]) else { fatalError("usage: replay model layers inputs.json new-output-directory") }
        let model = try ViolettoPipeline(directory: URL(fileURLWithPath: argv[1]), layers: layers)
        let series = try JSONDecoder().decode([Series].self, from: Data(contentsOf: URL(fileURLWithPath: argv[3])))
        let out = URL(fileURLWithPath: argv[4], isDirectory: true)
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: false)
        for s in series {
            guard !s.name.isEmpty && s.name.allSatisfy({ $0.isLetter || $0.isNumber }) else { throw ViolettoPipeline.Failure.invalidInput }
            let request = model.request()
            for (step, ids) in s.chunks.enumerated() {
                let name = "\(s.name)_s\(step)"
                try autoreleasepool {
                    let result = try model.forward(ids, request: request)
                    try result.withUnsafeBytes { try Data($0).write(to: out.appendingPathComponent(name), options: .withoutOverwriting) }
                }
                print(name, request.length); fflush(stdout)
            }
        }
    }
}

import Foundation
import ViolettoCoreML

let usage = "usage: violetto [--json] [--max-new-tokens N] MODEL_DIRECTORY 'user prompt'"
var args = Array(CommandLine.arguments.dropFirst()), json = false, limit = 2048
if args == ["--help"] { print(usage); exit(0) }
while let flag = args.first, flag.hasPrefix("--") {
    args.removeFirst()
    switch flag {
    case "--json": json = true
    case "--max-new-tokens":
        guard let s = args.first, let n = Int(s), n >= 0 else { fputs(usage + "\n", stderr); exit(2) }
        args.removeFirst(); limit = n
    default: fputs(usage + "\n", stderr); exit(2)
    }
}
guard args.count == 2 else { fputs(usage + "\n", stderr); exit(2) }
do {
    let start = ProcessInfo.processInfo.systemUptime
    let model = try Violetto(modelDirectory: URL(fileURLWithPath: args[0], isDirectory: true))
    let ready = ProcessInfo.processInfo.systemUptime
    var textOutput = "", firstText: Double?
    let result = try model.generate(args[1], maxNewTokens: limit) { text in
        if firstText == nil { firstText = ProcessInfo.processInfo.systemUptime - ready }
        if json { textOutput += text } else { try FileHandle.standardOutput.write(contentsOf: Data(text.utf8)) }
    }
    if json {
        struct Output: Encodable {
            let generation: Violetto.Generation, text: String
            let loadSeconds, generationSeconds: Double
            let firstTextSeconds: Double?
        }
        let output = Output(generation: result, text: textOutput, loadSeconds: ready-start,
                            generationSeconds: ProcessInfo.processInfo.systemUptime-ready, firstTextSeconds: firstText)
        try FileHandle.standardOutput.write(contentsOf: JSONEncoder().encode(output) + Data([10]))
    } else {
        fputs("\n\(result.generatedIDs.count) generated tokens; stop: \(result.stop.rawValue)\n", stderr)
    }
} catch {
    fputs("violetto: \(error)\n", stderr); exit(1)
}

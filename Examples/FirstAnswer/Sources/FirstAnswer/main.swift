import Foundation
import ViolettoCoreML

guard CommandLine.arguments.count == 2 else {
    fputs("usage: FirstAnswer MODEL_DIRECTORY\n", stderr)
    exit(2)
}

do {
    let directory = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
    let model = try Violetto(modelDirectory: directory)
    let result = try model.generate("Compute 17 * 23.") { text in
        try FileHandle.standardOutput.write(contentsOf: Data(text.utf8))
    }
    fputs("\n\(result.generatedIDs.count) generated tokens; stop: \(result.stop.rawValue)\n", stderr)
} catch {
    fputs("FirstAnswer: \(error)\n", stderr)
    exit(1)
}

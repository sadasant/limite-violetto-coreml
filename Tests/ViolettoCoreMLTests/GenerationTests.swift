import Foundation
import ViolettoCoreML
import XCTest

final class GenerationTests: XCTestCase {
    func testReportsCorruptFileRelativeToModelUnderVar() throws {
        // macOS exposes /var via /private/var. Both spellings must use the same manifest keys.
        let root = URL(fileURLWithPath: "/var/tmp", isDirectory: true).appendingPathComponent(UUID().uuidString)
        let files = FileManager.default
        try files.createDirectory(at: root, withIntermediateDirectories: false)
        defer { try? files.removeItem(at: root) }
        let repo = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        try files.copyItem(at: repo.appendingPathComponent("evidence/12-mac-v1/second-mac/build-manifest.json"),
                           to: root.appendingPathComponent("manifest.json"))
        try Data([0]).write(to: root.appendingPathComponent("rope.f32"))
        XCTAssertThrowsError(try Violetto(modelDirectory: root)) { error in
            guard case Violetto.Failure.corruptFile("rope.f32") = error else { return XCTFail("\(error)") }
        }
    }

    func testBudgetsAndFreshRequestAfterInterruptedStream() throws {
        guard let path = ProcessInfo.processInfo.environment["VIOLETTO_MODEL_DIRECTORY"] else {
            throw XCTSkip("Set VIOLETTO_MODEL_DIRECTORY to a locally built 48-layer model")
        }
        let model = try Violetto(modelDirectory: URL(fileURLWithPath: path, isDirectory: true))
        let full = String(repeating: " a", count: 2013) // 2,048 IDs with the pinned chat template
        let exhausted = try model.generate(full) { _ in XCTFail("No token budget remains") }
        XCTAssertEqual(exhausted.promptTokens, 2048)
        XCTAssertEqual(exhausted.stop, .length)
        XCTAssertTrue(exhausted.generatedIDs.isEmpty)
        XCTAssertThrowsError(try model.generate(full + " a") { _ in }) { error in
            guard case Violetto.Failure.promptTooLong = error else { return XCTFail("\(error)") }
        }
        XCTAssertThrowsError(try model.generate("", maxNewTokens: -1) { _ in }) { error in
            guard case Violetto.Failure.invalidBudget = error else { return XCTFail("\(error)") }
        }

        enum Interrupted: Error { case byCaller }
        XCTAssertThrowsError(try model.generate("Find all integer solutions of x^2 = 49.") { _ in
            throw Interrupted.byCaller
        }) { error in
            guard case Interrupted.byCaller = error else { return XCTFail("\(error)") }
        }
        var text = ""
        let next = try model.generate("Compute 17 * 23.", maxNewTokens: 2) { text += $0 }
        XCTAssertEqual(next.promptTokens, 44)
        XCTAssertEqual(next.generatedIDs, [151665, 1654])
        XCTAssertEqual(next.stop, .length)
        XCTAssertEqual(text, "<think>We")
    }
}

import Foundation
import XCTest
import ViolettoTokenizer

final class ViolettoTokenizerTests: XCTestCase {
    private static let root = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    private static let tokenizer = Result {
        try ViolettoTokenizer(tokenizerJSON: root.appendingPathComponent("sources/model/tokenizer.json"))
    }

    private struct Frozen: Decodable {
        struct Case: Decodable {
            struct Message: Decodable { let role: String; let content: String }
            let messages: [Message]
            let formatted_prompt: String
            let input_ids: [Int]
        }
        let cases: [Case]
    }

    private struct Upstream: Decodable {
        struct Chat: Decodable {
            let prompt: String
            let ids: [Int]
            let decoded: String
        }
        struct Decode: Decodable {
            let ids: [Int]
            let keep: String
            let skip: String
        }
        let emptyChatTemplate: String
        let modelEOS: Int
        let tokenizerEOS: Int
        let vocabularySize: Int
        let chat: [Chat]
        let decode: [Decode]
    }

    private func upstream() throws -> Upstream {
        let url = try XCTUnwrap(Bundle.module.url(forResource: "upstream-parity", withExtension: "json"))
        return try JSONDecoder().decode(Upstream.self, from: Data(contentsOf: url))
    }

    func testThreeFrozenChatPrompts() throws {
        let tokenizer = try Self.tokenizer.get()
        let file = Self.root.appendingPathComponent("evidence/01-reference/local-input-validation.json")
        let frozen = try JSONDecoder().decode(Frozen.self, from: Data(contentsOf: file))
        XCTAssertEqual(frozen.cases.count, 3)
        for example in frozen.cases {
            XCTAssertEqual(example.messages.map(\.role), ["user"])
            let prompt = try XCTUnwrap(example.messages.first).content
            XCTAssertEqual(tokenizer.formattedUserPrompt(prompt), example.formatted_prompt)
            XCTAssertEqual(tokenizer.encodeUserPrompt(prompt), example.input_ids, prompt)
            XCTAssertEqual(try tokenizer.decode(example.input_ids, skipSpecialTokens: false), example.formatted_prompt)
        }
    }

    func testPinnedUpstreamChatParity() throws {
        let tokenizer = try Self.tokenizer.get()
        let oracle = try upstream()
        XCTAssertEqual(ViolettoTokenizer.modelEOS, oracle.modelEOS)
        XCTAssertEqual(ViolettoTokenizer.tokenizerEOS, oracle.tokenizerEOS)
        XCTAssertEqual(tokenizer.vocabularySize, oracle.vocabularySize)
        let template = oracle.emptyChatTemplate.components(separatedBy: "<|im_start|>user\n")
        XCTAssertEqual(template.count, 2)
        for example in oracle.chat {
            let expectedTemplate = template.joined(separator: "<|im_start|>user\n" + example.prompt)
            // Swift String equality is canonical, unlike upstream text/IDs and their bytes.
            XCTAssertEqual(Array(tokenizer.formattedUserPrompt(example.prompt).utf8), Array(expectedTemplate.utf8))
            let ids = tokenizer.encodeUserPrompt(example.prompt)
            XCTAssertEqual(ids, example.ids, example.prompt.debugDescription)
            XCTAssertEqual(Array(try tokenizer.decode(ids, skipSpecialTokens: false).utf8), Array(example.decoded.utf8))
        }
    }

    func testPinnedUpstreamBatchAndStreamDecodeParity() throws {
        let tokenizer = try Self.tokenizer.get()
        for example in try upstream().decode {
            for (skip, expected) in [(false, example.keep), (true, example.skip)] {
                XCTAssertEqual(Array(try tokenizer.decode(example.ids, skipSpecialTokens: skip).utf8), Array(expected.utf8))
                var stream = tokenizer.makeStreamDecoder(skipSpecialTokens: skip)
                var decoded = ""
                for id in example.ids { decoded += try stream.append(id) }
                decoded += stream.finish()
                XCTAssertEqual(Array(decoded.utf8), Array(expected.utf8), "IDs: \(example.ids)")
            }
        }
    }

    func testCompletedReferenceStreams() throws {
        struct Answers: Decodable {
            struct Case: Decodable {
                let prompt: String
                let prompt_ids, generated_ids: [Int]
                let decoded_response: String
            }
            let cases: [Case]
        }
        let file = Self.root.appendingPathComponent("evidence/09-generation-reference/greedy-primary.json")
        let answers = try JSONDecoder().decode(Answers.self, from: Data(contentsOf: file))
        let tokenizer = try Self.tokenizer.get()
        for example in answers.cases {
            XCTAssertEqual(tokenizer.encodeUserPrompt(example.prompt), example.prompt_ids)
            XCTAssertEqual(example.generated_ids.last, ViolettoTokenizer.modelEOS)
            var decoder = tokenizer.makeStreamDecoder(skipSpecialTokens: false)
            var text = ""
            for id in example.generated_ids { text += try decoder.append(id) }
            text += decoder.finish()
            XCTAssertEqual(Array(text.utf8), Array(example.decoded_response.utf8))
        }
    }

    func testStreamsOnlyCompleteScalarsAndFlushesIncompleteSuffix() throws {
        let tokenizer = try Self.tokenizer.get()
        var stream = tokenizer.makeStreamDecoder()
        // 378 encodes E2 80; 235 supplies 8D, completing U+200D.
        XCTAssertEqual(try stream.append(145233), "👩")
        XCTAssertEqual(try stream.append(378), "")
        XCTAssertEqual(try stream.append(ViolettoTokenizer.modelEOS), "")
        XCTAssertEqual(try stream.append(235), "\u{200D}")
        XCTAssertEqual(try stream.append(145851), "💻")
        XCTAssertEqual(try stream.append(378), "")
        XCTAssertEqual(stream.finish(), "�")
        XCTAssertEqual(stream.finish(), "")
        XCTAssertEqual(try stream.append(145851), "💻")
    }

    func testRejectsIDsOutsideTheVocabulary() throws {
        let tokenizer = try Self.tokenizer.get()
        for id in [-1, tokenizer.vocabularySize] {
            XCTAssertThrowsError(try tokenizer.decode([id])) {
                XCTAssertEqual($0 as? ViolettoTokenizer.TokenizerError, .invalidTokenID(id))
            }
            var stream = tokenizer.makeStreamDecoder()
            XCTAssertThrowsError(try stream.append(id)) {
                XCTAssertEqual($0 as? ViolettoTokenizer.TokenizerError, .invalidTokenID(id))
            }
        }
    }
}

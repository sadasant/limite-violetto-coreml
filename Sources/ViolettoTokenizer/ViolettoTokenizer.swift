import Foundation

/// The tokenizer and single-user generation template for Limite Violetto revision `190ee8d9`.
/// The chat API accepts one text message, with the fixed upstream system prompt and assistant
/// generation prefix. It does not take history, custom system messages, tools, or multimodal input.
public struct ViolettoTokenizer: Sendable {
    /// The pinned release's generation stop ID (`<|endoftext|>`), not the chat turn delimiter.
    public static let modelEOS = 151643
    /// The pinned release's tokenizer metadata EOS (`<|endoftext|>`).
    public static let tokenizerEOS = 151643

    public enum TokenizerError: Error, Equatable {
        case unsupportedTokenizer
        case invalidTokenID(Int)
    }

    private struct Definition: Decodable {
        struct Model: Decodable {
            let type: String
            let vocab: [String: Int]
            let merges: [[String]]
        }

        struct AddedToken: Decodable {
            let id: Int
            let content: String
            let special: Bool
        }

        struct Pretokenizer: Decodable {
            struct Rule: Decodable { let pattern: [String: String]? }
            let pretokenizers: [Rule]
        }

        let model: Model
        let pre_tokenizer: Pretokenizer
        let added_tokens: [AddedToken]
    }

    private struct Pair: Hashable, Sendable {
        let left: Int
        let right: Int

        init(_ left: Int, _ right: Int) {
            self.left = left
            self.right = right
        }
    }

    // GPT-2 ByteLevel alphabet: visible bytes map to themselves, the rest to U+0100 onward.
    private static let byteAlphabet: [Unicode.Scalar] = {
        var extra = 256
        return (0..<256).map { byte in
            switch byte {
            case 33...126, 161...172, 174...255: return Unicode.Scalar(byte)!
            default:
                defer { extra += 1 }
                return Unicode.Scalar(extra)!
            }
        }
    }()

    private let byteIDs: [Int]
    private let tokenBytes: [[UInt8]]
    private let merges: [Pair: (rank: Int, id: Int)]
    private let addedIDs: [String: Int]
    private let specials: Set<Int>
    private let split: NSRegularExpression
    private let addedSplit: NSRegularExpression

    /// Number of valid token IDs, excluding padded embedding rows.
    public var vocabularySize: Int { tokenBytes.count }

    /// Pass the pinned `sources/model/tokenizer.json`, or the same file bundled by the caller.
    /// This is not a general Hugging Face tokenizer loader.
    public init(tokenizerJSON: URL) throws {
        let definition = try JSONDecoder().decode(Definition.self, from: Data(contentsOf: tokenizerJSON))
        let vocab = definition.model.vocab
        guard definition.model.type == "BPE", vocab.count == 151643,
              definition.added_tokens.count == 24,
              let pattern = definition.pre_tokenizer.pretokenizers.first?.pattern?["Regex"] else {
            throw TokenizerError.unsupportedTokenizer
        }

        let inverseAlphabet = Dictionary(uniqueKeysWithValues: Self.byteAlphabet.enumerated().map { ($1, UInt8($0)) })
        byteIDs = try Self.byteAlphabet.map { scalar in
            guard let id = vocab[String(scalar)] else { throw TokenizerError.unsupportedTokenizer }
            return id
        }
        var bytes = [[UInt8]](repeating: [], count: vocab.count + definition.added_tokens.count)
        for (token, id) in vocab {
            let decoded = token.unicodeScalars.compactMap { inverseAlphabet[$0] }
            guard (0..<vocab.count).contains(id), bytes[id].isEmpty,
                  !decoded.isEmpty, decoded.count == token.unicodeScalars.count else {
                throw TokenizerError.unsupportedTokenizer
            }
            bytes[id] = decoded
        }
        var literals = [String: Int]()
        var specialIDs = Set<Int>()
        for token in definition.added_tokens {
            guard (vocab.count..<bytes.count).contains(token.id), bytes[token.id].isEmpty,
                  !token.content.isEmpty, literals[token.content] == nil else {
                throw TokenizerError.unsupportedTokenizer
            }
            bytes[token.id] = Array(token.content.utf8)
            literals[token.content] = token.id
            if token.special { specialIDs.insert(token.id) }
        }

        var ranks = [Pair: (rank: Int, id: Int)](minimumCapacity: definition.model.merges.count)
        var available = Set(byteIDs)
        for (rank, rule) in definition.model.merges.enumerated() {
            guard rule.count == 2, let left = vocab[rule[0]], let right = vocab[rule[1]],
                  let id = vocab[rule[0] + rule[1]], available.contains(left), available.contains(right),
                  available.insert(id).inserted else { throw TokenizerError.unsupportedTokenizer }
            ranks[Pair(left, right)] = (rank, id)
        }

        tokenBytes = bytes
        merges = ranks
        addedIDs = literals
        specials = specialIDs
        split = try NSRegularExpression(pattern: pattern)
        addedSplit = try NSRegularExpression(pattern: literals.keys.sorted { $0.count > $1.count }
            .map { NSRegularExpression.escapedPattern(for: $0) }.joined(separator: "|"))
    }

    /// Renders the upstream template for one user message with `add_generation_prompt=true`.
    public func formattedUserPrompt(_ prompt: String) -> String {
        "<|endoftext|><|im_start|>system\nYou are a helpful assistant.\n"
            + "Please reason step by step, and put your final answer within \\boxed{}.<|im_end|>\n"
            + "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n"
    }

    /// Encodes exactly the upstream single-user chat, without truncation or implicit tokens.
    public func encodeUserPrompt(_ prompt: String) -> [Int] {
        let text = formattedUserPrompt(prompt) as NSString
        let range = NSRange(location: 0, length: text.length)
        var ids = [Int]()
        var start = 0
        for match in addedSplit.matches(in: text as String, range: range) {
            encodeOrdinaryText(text.substring(with: NSRange(location: start, length: match.range.location - start)), into: &ids)
            ids.append(addedIDs[text.substring(with: match.range)]!)
            start = NSMaxRange(match.range)
        }
        encodeOrdinaryText(text.substring(from: start), into: &ids)
        return ids
    }

    private func encodeOrdinaryText(_ text: String, into output: inout [Int]) {
        // Added tokens are isolated before NFC. Keep match ranges in UTF-16, since a Split
        // match can end inside a Swift extended grapheme (for example, a letter plus ZWJ).
        // Use ICU NFC: Foundation's precomposed mapping can compose a supplementary
        // scalar as if it were its low 16 bits (for example, U+1000C5 followed by U+0301).
        let normalized = text.applyingTransform(StringTransform("NFC"), reverse: false)! as NSString
        var start = 0
        for match in split.matches(in: normalized as String, range: NSRange(location: 0, length: normalized.length)) {
            if start < match.range.location {
                merge(normalized.substring(with: NSRange(location: start, length: match.range.location - start)), into: &output)
            }
            merge(normalized.substring(with: match.range), into: &output)
            start = NSMaxRange(match.range)
        }
        if start < normalized.length { merge(normalized.substring(from: start), into: &output) }
    }

    private func merge(_ text: String, into output: inout [Int]) {
        var ids = text.utf8.map { byteIDs[Int($0)] }
        while ids.count > 1 {
            var best: Pair?
            var bestRank = Int.max
            var replacement = 0
            for i in 1..<ids.count {
                let pair = Pair(ids[i - 1], ids[i])
                if let rule = merges[pair], rule.rank < bestRank {
                    best = pair
                    bestRank = rule.rank
                    replacement = rule.id
                }
            }
            guard let best else { break }

            // The rank table only consumes earlier outputs, so new pairs cannot outrank
            // this pair. All nonoverlapping occurrences can be merged left to right.
            var read = 0
            var write = 0
            while read < ids.count {
                if read + 1 < ids.count && Pair(ids[read], ids[read + 1]) == best {
                    ids[write] = replacement
                    read += 2
                } else {
                    ids[write] = ids[read]
                    read += 1
                }
                write += 1
            }
            ids.removeLast(ids.count - write)
        }
        output.append(contentsOf: ids)
    }

    /// Decodes generated IDs with upstream UTF-8 replacement semantics. Reasoning markers are
    /// ordinary added tokens, not special tokens. Invalid IDs, including padded rows, throw.
    public func decode(_ ids: [Int], skipSpecialTokens: Bool = true) throws -> String {
        var bytes = [UInt8]()
        for id in ids { bytes += try decodedBytes(id, skipSpecialTokens: skipSpecialTokens) }
        return String(decoding: bytes, as: UTF8.self)
    }

    public func makeStreamDecoder(skipSpecialTokens: Bool = true) -> StreamDecoder {
        StreamDecoder(tokenizer: self, skipSpecialTokens: skipSpecialTokens)
    }

    private func decodedBytes(_ id: Int, skipSpecialTokens: Bool) throws -> [UInt8] {
        guard tokenBytes.indices.contains(id) else { throw TokenizerError.invalidTokenID(id) }
        return skipSpecialTokens && specials.contains(id) ? [] : tokenBytes[id]
    }

    /// A decoder for one stream. Each result is a text delta, not the full decoded prefix.
    public struct StreamDecoder: Sendable {
        private let tokenizer: ViolettoTokenizer
        private let skipSpecialTokens: Bool
        private var pending = [UInt8]()

        fileprivate init(tokenizer: ViolettoTokenizer, skipSpecialTokens: Bool) {
            self.tokenizer = tokenizer
            self.skipSpecialTokens = skipSpecialTokens
        }

        /// Emits complete UTF-8 and holds only an incomplete, still-valid trailing scalar.
        public mutating func append(_ id: Int) throws -> String {
            pending += try tokenizer.decodedBytes(id, skipSpecialTokens: skipSpecialTokens)
            var split = pending.count
            var lead = split - 1
            while lead >= 0 && split - lead < 4 && pending[lead] & 0xC0 == 0x80 { lead -= 1 }
            if lead >= 0 {
                let width: Int
                let first = pending[lead]
                switch first {
                case 0xC2...0xDF: width = 2
                case 0xE0...0xEF: width = 3
                case 0xF0...0xF4: width = 4
                default: width = 1
                }
                if split - lead < width {
                    if lead + 1 == split {
                        split = lead
                    } else {
                        // An overlong, surrogate, or out-of-range prefix is already invalid.
                        let second = pending[lead + 1]
                        if !(first == 0xE0 && second < 0xA0 || first == 0xED && second >= 0xA0
                            || first == 0xF0 && second < 0x90 || first == 0xF4 && second >= 0x90) {
                            split = lead
                        }
                    }
                }
            }
            let delta = String(decoding: pending.prefix(split), as: UTF8.self)
            pending.removeFirst(split)
            return delta
        }

        /// Flushes unfinished UTF-8 as a replacement character and resets the stream.
        public mutating func finish() -> String {
            defer { pending.removeAll(keepingCapacity: true) }
            return String(decoding: pending, as: UTF8.self)
        }
    }
}

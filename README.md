# Violetto · Core ML research

A reproducible research record for running [Paradigma Limite 1B – Violetto](https://huggingface.co/paradigma-inc/limite-1b-violetto) on Apple Silicon: a portable PyTorch reference, a sharded Core ML implementation, and the experiments explaining their numerical differences.

**Recorded CPU comparisons pass on the pinned local host. GPU correctness remains unqualified.** This repository preserves the September 22–24, 2026 investigation; the October 7 cleanup did not rerun inference or certify a clean installation.

[Setup and reproduction](docs/setup.md) · [Evidence](evidence/README.md) · [Research roadmap](docs/roadmap.md) · [Archive and integrity](docs/archive.md) · [Licenses and attribution](LICENSE.md)

**Try the Mac CPU candidate.** All 48 layers can be [built from the public checkpoint](docs/setup.md#build-the-swift-cpu-candidate-from-public-inputs). Once built, the Swift library and CLI need neither Python nor network access. On a virtual Apple M4 Pro, the [full model passed all 46 score comparisons](evidence/10-mac-pipeline/REPORT.md) through the 2,048-token limit, with all 46 winners matching pinned Transformers. One 16-token CLI run measured 0.84 tokens/s after first text. This is a CPU correctness result, not an optimized GPU or Neural Engine implementation.

**v1 qualification in progress:** the [corrected quadratic completion](evidence/12-mac-v1/REPORT.md) matches all 703 upstream tokens, text and EOS. The [preceding build](evidence/10-mac-pipeline/REPORT.md#completed-answers-three-correct-results-two-exact-streams) got every final answer right but only two of three streams exactly right. Rebuild both the Swift executable and the model directory for the scalar attention correction.

```sh
swift build -c release
.build/release/violetto --max-new-tokens 2 "$R/candidate/model" 'Compute 17 * 23.'
```

For a SwiftPM client, depend on `ViolettoCoreML`. Each `generate` call starts a fresh request; the callback receives decoded UTF-8 text, without the terminal EOS. The result includes the generated IDs (including EOS when emitted) and distinguishes `.eos` from `.length`. `modelDirectory` must point to the 48-layer builder's `model/` directory on the Mac; its manifest is checked before loading.

```swift
import Foundation
import ViolettoCoreML

let model = try Violetto(modelDirectory: modelDirectory)
let result = try model.generate("Compute 17 * 23.", maxNewTokens: 2) {
    print($0, terminator: "")
}
print(result.stop)
```

**December 1 release check:** the historical portable CPU runner reproduced 27/27 archived score vectors, but 0/30 vectors passed against Paradigma’s pinned Transformers implementation on Mac CPU. In a diagnostic run, substituting upstream’s CPU attention operation reproduced all 30 vectors byte for byte. The 674-token Core ML result remains a match to the historical reference only. See the [attention trace and reproduction commands](evidence/07-upstream-reference/REPORT.md).

**Earlier attention-only diagnostic:** replacing all 48 attention calls in Transformers reproduced all 30 upstream score vectors byte for byte through 520 tokens. The [shape screen](evidence/08-coreml-attention/REPORT.md#from-a-single-prompt-to-cached-decoding) records the passing and failing graphs. An [upstream-only test](evidence/07-upstream-reference/REPORT.md#the-upstream-reference-depends-on-how-the-tokens-are-submitted) shows why the Swift API submits one unpadded prompt and then one cached token at a time: the same input IDs need not give the same scores under different call schedules.

**Swift tokenizer:** the `ViolettoTokenizer` SwiftPM product encodes one user message with the release template and decodes streamed token IDs without Python. It does not run the model. On macOS, `swift test -c release` checks the three prompt ID arrays and streams all three [completed upstream answers](evidence/09-generation-reference/REPORT.md) back to the exact reference UTF-8 bytes.

```swift
import Foundation
import ViolettoTokenizer

let tokenizer = try ViolettoTokenizer(tokenizerJSON: URL(fileURLWithPath: "sources/model/tokenizer.json"))
let promptIDs = tokenizer.encodeUserPrompt("Compute 17 * 23.")  // 44 tokens
var decoder = tokenizer.makeStreamDecoder()
// For each generated ID: try decoder.append(id); after the last ID: decoder.finish().
```

## What the evidence supports

| Path | Recorded result | Limits |
|---|---|---|
| Portable PyTorch CPU | Local full-prefix/cache checks pass; roughly 12–15 tokens/s in the earlier practical pilot | Original NVIDIA runtime parity is unavailable; MPS cache remains unqualified |
| Core ML CPU baseline | 54 short comparisons, 97 partition checkpoints, six capacity/window comparisons through 2,048 tokens, and a complete 674-token response pass | Comparison is against the qualified local reference |
| Promoted Core ML CPU | Conditional-score integration passes the original gates and all 674 response tokens; 17.3–18.1% lower decode latency in the bounded eight-trial comparison | Still substantially slower than the earlier portable CPU measurements; no universal speed claim |
| Persistent compiled CPU cache | Saved fresh-process reopen readiness of 13.9–14.3 seconds versus 240.4 seconds through package loading | Cache-conditioned startup, not a cold-machine measurement or a decode improvement |
| Core ML GPU policy | Full-model screen fails all 15 score comparisons; later probes isolate rounding and reciprocal differences | `CPU_AND_GPU` permits devices; actual placement is unverified; GPU is not adopted |
| Neural Engine / clean installation / production | Not qualified | No readiness claim |

The [CPU promotion decision](evidence/05g-integration/decision.json), [practical comparison](evidence/05-practical/REPORT.md), and [GPU residual report](evidence/06g-gpu-residual/REPORT.md) contain the supporting scope and caveats. Frozen acceptance criteria and historical failed attempts remain in the evidence export.

## Start here

For code and evidence review, only Python 3.12+ and Git are needed:

```sh
python3 scripts/verify_repository.py
```

For the recorded numerical environment, use **Apple M4, 32 GiB, macOS 26.5.2, CPython 3.12.9, Torch 2.7.0, and coremltools 9.0**. The [setup guide](docs/setup.md) explains the hash-pinned environment, checkpoint retrieval, bounded tests, and the native guards required before Core ML execution.

After installing the environment and verifying the checkpoint, the practical CPU entry point is:

```sh
.venv/bin/python -m portable.generate 'Compute 17 * 23.' \
  --device cpu --max-new-tokens 1024 \
  --sample --seed 0 --stop-at-tokenizer-eos
```

That explicit stop option adds tokenizer EOS 151643 to the published EOS 151645. Their discrepancy is [recorded](evidence/03-portable/eos-observation.json), not resolved. The total context budget is 2,048 tokens; length-limited output is incomplete.

**The historical Core ML runner is archive-dependent.** Models, native binaries, tensor fixtures, and host-bound compiled identity manifests are intentionally absent from Git. Use the [archive restoration instructions](docs/archive.md) and an explicit qualified candidate selection. The historical package-runner default selects an unqualified candidate. The new Swift candidate above does not use that archive.

## Repository map

| Location | Purpose |
|---|---|
| [`portable/`](portable/) | Strict weight mapping, local-reference attention/cache behavior, generation CLI |
| [`coreml_port/`](coreml_port/) | Core ML graphs, ordered arithmetic, runtime, identity checks, native guard sources |
| [`experiments/`](experiments/) | Early component experiments and source qualification |
| [`scripts/`](scripts/README.md) | Conversion, diagnostics, gate aggregation, audits, and focused tests |
| [`sources/`](sources/README.md) | Pinned upstream snapshots with retained licenses; no weights |
| [`evidence/`](evidence/README.md) | Curated reports, numerical records, criteria, and historical checksum lists |
| [`docs/`](docs/) | Setup, archival boundaries, roadmap, and cleanup verification |
| [`manifest.json`](manifest.json) | Historical research manifest; read with the archive boundary notes |

The import preserves production/research Python sources byte-for-byte, apart from a documented synthetic-test fixture adjustment. It does not change model arithmetic, inference defaults, numerical tolerances, or qualified candidates. See [cleanup validation](docs/validation.md) for checks actually run during this import.

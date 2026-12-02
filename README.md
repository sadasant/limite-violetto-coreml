# Violetto for Core ML

Run [Violetto](https://huggingface.co/paradigma-inc/limite-1b-violetto), Paradigma’s 1B math reasoning model, locally on Apple Silicon with Core ML. Includes a reproducible CPU model build, a Swift library, and a CLI. No Python at inference time.

**[Start here: build the model and ask `Compute 17 * 23.` → `391`.](#from-clone-to-your-first-answer)**

On two independently provisioned virtual M4 Pro Macs, the CPU port reproduced [three complete Transformers answers](evidence/12-mac-v1/REPORT.md) token for token.

[Setup and reproduction](docs/setup.md) · [Evidence](evidence/README.md) · [Research roadmap](docs/roadmap.md) · [Archive and integrity](docs/archive.md)

The project's original code and documentation are licensed under [Apache-2.0](LICENSE). Model assets and third-party code retain their [upstream licenses and attribution](LICENSE.md).

## From clone to your first answer

On an Apple Silicon Mac with Xcode and `uv`, clone the source:

```sh
git clone https://github.com/sadasant/limite-violetto-coreml.git
cd limite-violetto-coreml
```

Run the [one-time model build](docs/setup.md#build-the-swift-cpu-candidate-from-public-inputs) from that checkout. It downloads and verifies the pinned checkpoint, compiles the model, and builds the CLI. In the **same shell**, `$VIOLETTO_MODEL_DIRECTORY` now points to the compiled model directory (about 4.96 GB) containing `manifest.json`. No Python or network connection is needed for the rest of this guide.

First, check that the CLI can load the model and stream two tokens:

```sh
.build/release/violetto --max-new-tokens 2 "$VIOLETTO_MODEL_DIRECTORY" 'Compute 17 * 23.'
```

```text
<think>We
2 generated tokens; stop: length
```

`length` is expected here: two tokens show that inference works, not that the answer is finished. For the complete answer, omit the cap:

```sh
.build/release/violetto "$VIOLETTO_MODEL_DIRECTORY" 'Compute 17 * 23.'
```

The CLI streams text to stdout. Look for `\boxed{391}` at the end and `649 generated tokens; stop: eos` on stderr. [Generation took 948 seconds](evidence/12-mac-v1/answers/prompt0.json) on the primary M4 Pro; that is one measured run, not a speed guarantee. The combined prompt and generation limit is 2,048 tokens.

## Use the model in a Swift package

[FirstAnswer](Examples/FirstAnswer) is a standalone SwiftPM executable, not a target inside the library. Run it from the checkout root to get the same complete answer through the public Swift API:

```sh
swift run --package-path Examples/FirstAnswer -c release FirstAnswer "$VIOLETTO_MODEL_DIRECTORY"
```

To adapt it, copy its [Package.swift](Examples/FirstAnswer/Package.swift) and [main.swift](Examples/FirstAnswer/Sources/FirstAnswer/main.swift). Set the local dependency path in the manifest to your Violetto checkout. `Violetto(modelDirectory:)` verifies the compiled files before loading. Each `generate` call starts a fresh request; its callback receives decoded text without terminal EOS. The result contains the generated IDs (including EOS when emitted) and the stop reason.

**Swift tokenizer:** the `ViolettoTokenizer` SwiftPM product encodes one user message with the release template and decodes streamed token IDs without Python. It does not run the model. On macOS, `swift test -c release` checks the three prompt ID arrays and streams all three [completed upstream answers](evidence/09-generation-reference/REPORT.md) back to the exact reference UTF-8 bytes.

```swift
import Foundation
import ViolettoTokenizer

let tokenizer = try ViolettoTokenizer(tokenizerJSON: URL(fileURLWithPath: "sources/model/tokenizer.json"))
let promptIDs = tokenizer.encodeUserPrompt("Compute 17 * 23.")  // 44 tokens
var decoder = tokenizer.makeStreamDecoder()
// For each generated ID: try decoder.append(id); after the last ID: decoder.finish().
```

## Mac CPU v1 qualification

Both M4 Pro Macs generated the reference answers through EOS: 391 (649 tokens), 5 (703), and −7 or 7 (389). The primary Mac passed all 46 short and window score comparisons through 2,048 tokens and all 234 quadratic replay calls. Both passed seven model-enabled Swift tests. See the [qualification results, timings and raw answers](evidence/12-mac-v1/REPORT.md).

## What the historical evidence supports

The original portable runner passed 27/27 archived score checks but 0/30 against the [pinned Transformers reference](evidence/07-upstream-reference/REPORT.md). The 674-token results below use the historical reference, not the Swift v1 target.

Even a correct final number can hide a regression: an earlier Swift build answered the quadratic with 5, but its generated IDs diverged after the first 233. [Tracing one attention weight](evidence/10-mac-pipeline/REPORT.md#a-scalar-attention-weight-changes-eight-predictions-before-the-token-changes) led to a scalar exponential correction. The [v1 runs](evidence/12-mac-v1/REPORT.md) then matched all 703 IDs on both Macs without changing the tolerance. The [attention screen](evidence/08-coreml-attention/REPORT.md#from-a-single-prompt-to-cached-decoding) and [call-schedule comparison](evidence/07-upstream-reference/REPORT.md#the-upstream-reference-depends-on-how-the-tokens-are-submitted) record the earlier experiments.

| Path | Recorded result | Limits |
|---|---|---|
| Portable PyTorch CPU | Local full-prefix/cache checks pass; roughly 12–15 tokens/s in the earlier practical pilot | Original NVIDIA runtime parity is unavailable; MPS cache remains unqualified |
| Core ML CPU baseline | 54 short comparisons, 97 partition checkpoints, six capacity/window comparisons through 2,048 tokens, and a complete 674-token response pass | Comparison is against the qualified local reference |
| Promoted Core ML CPU | Conditional-score integration passes the original gates and all 674 response tokens; 17.3–18.1% lower decode latency in the bounded eight-trial comparison | Still substantially slower than the earlier portable CPU measurements; no universal speed claim |
| Persistent compiled CPU cache | Saved fresh-process reopen readiness of 13.9–14.3 seconds versus 240.4 seconds through package loading | Cache-conditioned startup, not a cold-machine measurement or a decode improvement |
| Core ML GPU policy | Full-model screen fails all 15 score comparisons; later probes isolate rounding and reciprocal differences | `CPU_AND_GPU` permits devices; actual placement is unverified; GPU is not adopted |
| Neural Engine / clean installation / production | Not qualified | No readiness claim |

The [CPU promotion decision](evidence/05g-integration/decision.json), [practical comparison](evidence/05-practical/REPORT.md), and [GPU residual report](evidence/06g-gpu-residual/REPORT.md) contain the supporting scope and caveats. Frozen acceptance criteria and historical failed attempts remain in the evidence export.

## Reproduce the historical baselines

For code and evidence review, only Python 3.12+ and Git are needed:

```sh
python3 scripts/verify_repository.py
```

For the historical numerical environment, use **Apple M4, 32 GiB, macOS 26.5.2, CPython 3.12.9, Torch 2.7.0, and coremltools 9.0**. The [setup guide](docs/setup.md) separates this archive-dependent environment from the public v1 build.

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
| [`Sources/`](Sources/) and [`Examples/FirstAnswer/`](Examples/FirstAnswer/) | Swift v1 runtime, tokenizer, CLI, and standalone client |
| [`portable/`](portable/) | Strict weight mapping, local-reference attention/cache behavior, generation CLI |
| [`coreml_port/`](coreml_port/) | Core ML graphs, ordered arithmetic, runtime, identity checks, native guard sources |
| [`experiments/`](experiments/) | Early component experiments and source qualification |
| [`scripts/`](scripts/README.md) | Conversion, diagnostics, gate aggregation, audits, and focused tests |
| [`sources/`](sources/README.md) | Pinned upstream snapshots with retained licenses; no weights |
| [`evidence/`](evidence/README.md) | Curated reports, numerical records, criteria, and historical checksum lists |
| [`docs/`](docs/) | Setup, archival boundaries, roadmap, and cleanup verification |
| [`manifest.json`](manifest.json) | Historical research manifest; read with the archive boundary notes |

The import preserves production/research Python sources byte-for-byte, apart from a documented synthetic-test fixture adjustment. It does not change model arithmetic, inference defaults, numerical tolerances, or qualified candidates. See [cleanup validation](docs/validation.md) for checks actually run during this import.

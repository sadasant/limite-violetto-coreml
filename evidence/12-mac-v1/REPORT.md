# Mac CPU v1 qualification

**Pass, December 2, 2026.** Two independent virtual Apple M4 Pro Macs built the 48-layer model from Paradigma's public snapshot and reproduced all three frozen greedy answers through EOS. Tested source: `e77398b4eaf44bb4fe3ddbd00d2f5d9dc106ba1f`. The [primary build record](build.json) identifies the host, source hashes, converter versions and local manifest. Its runtime contains 100 compiled Core ML programs and occupies 4,962,466,771 logical bytes. No compiled models or weights are distributed here.

| Frozen user prompt | Final answer | IDs through EOS on each Mac | Native captures |
|---|---|---:|---|
| Compute 17 × 23 | 391 | 649 | [Primary](answers/prompt0.json) · [second](second-mac/answers/prompt0.json) |
| Sum the roots of x² − 5x + 6 = 0 | 5 | 703 | [Primary](answers/prompt1.json) · [second](second-mac/answers/prompt1.json) |
| Find the integer solutions of x² = 49 | −7 and 7 | 389 | [Primary](answers/prompt2.json) · [second](second-mac/answers/prompt2.json) |

Both CLIs received the actual prompt text and ran without Python. Every generated ID, the complete UTF-8 response and EOS 151643 matched the [independent Transformers fixture](../09-generation-reference/greedy-primary.json), not just the final box. See the [primary](answers/results.json) and [second-Mac comparisons](second-mac/answers/results.json). The [preceding build](../10-mac-pipeline/REPORT.md#a-scalar-attention-weight-changes-eight-predictions-before-the-token-changes) matched only the first 233 quadratic IDs. Neither the reference nor the tolerance changed.

## Score and runtime checks

On the 6-vCPU, 14-GiB primary Mac, [12/12 short](short.json) and [34/34 longer-schedule](long.json) score vectors passed, including local eviction and cached decode at token 2,048. All 46 winners matched and the worst error was 0.00000191. A [234-call quadratic replay](quadratic.json) passed at every step (worst 0.00000382), including the tied prediction at index 233. No valid score exceeded the 0.04 limit. [Seven release Swift tests](swift-tests.txt) passed with the actual model, including interruption, fresh state and token-budget enforcement.

On a separate [12-vCPU, 28-GiB Mac](second-mac/host.txt), the same sources produced a [fresh 100-program build](second-mac/build-manifest.json) using an independently downloaded and verified public snapshot, not model files from the primary Mac. [All six prefill/decode vectors](second-mac/scores.json) passed (worst 0.00000191, all winners equal), and [all seven model-enabled Swift tests](second-mac/swift-tests.txt) passed. The long-window suite ran on the primary only. The second Mac's three CLI outputs were recovered from the original processes after a transport interruption: the [outer exit stamp was lost](second-mac/run-notes.txt); the saved outputs were independently compared with the reference. [Build and run timings](second-mac/timings.txt) include 296.06 s for conversion/compilation, excluding dependency setup and download.

Both Macs used macOS 26.3.1 (25D2128), Xcode 26.1.1 and CPU-only Core ML. One separate [16-token primary CLI run](cli-16.json) measured 4.98 s to verify/load, 15.69 s from load completion to first text and 0.84 tokens/s for the next 15 IDs. [macOS `time -l`](cli-16-time.txt) reported 6,793,478,144 bytes maximum RSS and 6,061,536,320 bytes peak memory footprint. This was a fresh process with uncontrolled filesystem cache, not a cold-boot benchmark.

## Reproduce from the public weights

Follow [the setup guide](../../docs/setup.md#build-the-swift-cpu-candidate-from-public-inputs) to build and run the model-enabled tests and complete answers. For the score suites, use the same `$R`, an unused reference/output directory per suite, and the pinned Python for both reference and comparison:

```sh
export HF_HUB_OFFLINE=1
xcrun swiftc -O Sources/ViolettoCoreML/{TiledAttention,ViolettoPipeline}.swift scripts/run_release_pipeline.swift -o "$R/replay"
check_scores() {
    suite=$1; shift
    "$R/hf/bin/python" scripts/check_release_pipeline.py reference "$R/upstream" "$R/ref-$suite" --series "$@" &&
    "$R/replay" "$R/candidate/model" 48 "$R/ref-$suite/inputs.json" "$R/native-$suite" &&
    "$R/hf/bin/python" scripts/check_release_pipeline.py compare "$R/ref-$suite" "$R/native-$suite" 48 "$R/$suite.json"
}
check_scores short prompt0 prompt1 prompt2 p1 p7
check_scores long p32 p128 p512 p1023 p1026 p2047
check_scores quadratic quadratic233
```

Qualification is limited to the named hardware and the documented schedule: one full, unpadded user prompt followed by cached single-token updates, within 2,048 prompt-plus-generated tokens. It does not establish arbitrary-prompt exactness, arbitrary prompt partitions, GPU/ANE support, or parity with the original NVIDIA runtime. The historical portable CPU baseline and its 674-token answer remain separate.

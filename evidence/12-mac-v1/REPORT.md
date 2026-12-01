# Mac CPU v1 qualification

Candidate source: `e77398b4eaf44bb4fe3ddbd00d2f5d9dc106ba1f`. The primary Mac rebuilt the complete candidate from the SHA-pinned public weights. The [build record](build.json) identifies the host, source hashes, converter versions and local manifest. The runtime contains 100 compiled Core ML programs and occupies 4,962,466,771 logical bytes. No compiled models or weights are distributed here.

The corrected CLI produced the [quadratic completion](answers/prompt1.json) from the prompt alone: **703/703 generated IDs, exact decoded text, final answer 5, EOS 151643**. The [preceding build](../10-mac-pipeline/REPORT.md#a-scalar-attention-weight-changes-eight-predictions-before-the-token-changes) had only 233 matching IDs and took 879 tokens. The reference, token history contract and tolerance did not change.

The remaining qualification checks apply to this exact model and runtime; a passing result for an older build is not a substitute.

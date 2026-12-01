# Research roadmap

**The Mac release target is Paradigma’s pinned Transformers CPU implementation.** [Core ML attention in all 48 layers](../evidence/08-coreml-attention/REPORT.md#from-a-single-prompt-to-cached-decoding) reproduced 30/30 frozen score vectors with the rest of the model in Transformers. The historical runner and its 674-token response remain a separate baseline.

**v1 call contract:** submit the complete, unpadded prompt once, then decode one token per cached call, with at most 2,048 prompt and generated tokens combined. Compare scores with upstream running that same schedule: max absolute error ≤0.04 over all 151,667 valid tokens and matching top-1 when the reference margin exceeds 0.08. Stop greedy generation at the pinned upstream EOS (151643) or the token budget. [Upstream scores depend on the call schedule](../evidence/07-upstream-reference/REPORT.md#the-upstream-reference-depends-on-how-the-tokens-are-submitted); v1 does not promise invariant scores across arbitrary partitions. The historical validator is unchanged.

## Mac CPU v1 qualification

| Deliverable | Status |
|---|---|
| Frozen reference | [Three upstream completions](../evidence/09-generation-reference/REPORT.md) with every token ID, decoded text and EOS. [Window fixtures](../evidence/10-mac-pipeline/upstream-boundaries.json) cover local eviction, global attention and the 2,048-token limit. |
| Reproducible full CPU model | [Public build instructions](setup.md#build-the-swift-cpu-candidate-from-public-inputs) for all 48 layers and 100 compiled programs. The builder checks upstream SHA-256 identities; the runtime verifies the local file manifest. Weights and binaries are not in Git. |
| Python-free inference | [Swift library, CLI and client example](../README.md). Seven release tests passed on the primary Mac with a real model, including fresh state, interruption and budget checks. |
| Named hardware evidence | [Virtual M4 Pro results](../evidence/10-mac-pipeline/REPORT.md): 46/46 uninstrumented short and window score vectors pass, with startup, throughput and memory measurements. These tests do not qualify GPU, ANE, original NVIDIA behavior, or other Apple hardware. |
| Exact completed streams | **Blocked:** [three mathematically correct answers, two exact streams](../evidence/10-mac-pipeline/answers/results.json). The quadratic diverges after 233 matching IDs. Passing the bounded score suite is not a substitute for this check. |

To qualify a correction, first reproduce the quadratic divergence on the identical token history and find the first arithmetic difference. Retest the corrected operation on real activations, then the uninstrumented 46-row suite, the model-enabled Swift tests and all three complete CLI outputs. Repeat the candidate from public inputs on a second named Mac. Do not change the frozen upstream answers or score limits to obtain a pass.

## Historical GPU investigation

The next numerical experiment proposed in September was a **separate, bounded scaled reciprocal correction** for the warm layer2 key-normalization error. It was planned, not implemented, when the archived investigation ended.

The [06g report](../evidence/06g-gpu-residual/REPORT.md) and [machine-readable next experiment](../evidence/06g-gpu-residual/next-experiment.json) are the detailed handoff. With identical projection and denominator, one quotient crosses from exactly −169.5 to −169.49998474121094; rounding changes a key from −170 to −169 before quantization. Saved-tensor substitution removes that local key difference. It does not prove that a native correction restores full-model GPU outputs.

1. Freeze a power-of-two wrapper for positive finite FP32 denominators in `[4,64]`: scale the denominator by 1/8, the seed by 8, apply the already bounded helper, and scale the corrected result by 1/8.
2. Verify scaling, neighbor mapping, directed power/guard boundaries, out-of-domain fallback, and exact CPU preservation with a rational nearest-even oracle.
3. Test the actual rank-4 native supplied-seed component under both compute policies.
4. Apply only that additional site in a separate group0 candidate. Require unchanged CPU endpoints and all eight states, then measure the key-cache and downstream residuals on the same fixtures.
5. Audit raw arrays and preserve both qualified CPU cohorts before considering any full-model expansion.

Cold drift, standalone seed reproduction, actual device placement, and full GPU numerical/lifecycle/partition/boundary/generation gates remain open. No GPU speedup claim follows from the local counterfactual. ANE work and original NVIDIA-runtime parity are also unqualified.

For practical inference, the portable CPU path remains preferable in the retained measurements. A separate future packaging effort could make clean-machine setup easier, but this import intentionally preserves the existing experiment structure and arithmetic.

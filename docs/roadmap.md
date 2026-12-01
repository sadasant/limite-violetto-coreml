# Research roadmap

**The Mac release target is Paradigma’s pinned Transformers CPU implementation.** [Core ML attention in all 48 layers](../evidence/08-coreml-attention/REPORT.md#from-a-single-prompt-to-cached-decoding) reproduced 30/30 frozen score vectors with the rest of the model in Transformers. The historical runner and its 674-token response remain a separate baseline.

**v1 call contract:** submit the complete, unpadded prompt once, then decode one token per cached call, with at most 2,048 prompt and generated tokens combined. Compare scores with upstream running that same schedule: max absolute error ≤0.04 over all 151,667 valid tokens and matching top-1 when the reference margin exceeds 0.08. Stop greedy generation at the pinned upstream EOS (151643) or the token budget. [Upstream scores depend on the call schedule](../evidence/07-upstream-reference/REPORT.md#the-upstream-reference-depends-on-how-the-tokens-are-submitted); v1 does not promise invariant scores across arbitrary partitions. The historical validator is unchanged.

Remaining deliverables:

1. A prompt/decode reference suite with explicit call schedules, tokenizer/template IDs, EOS and expected finished answers. Cover tiny inputs, eviction at the 1,025-key local span, global-attention layers and the 2,048-token capacity limit.
2. A reusable attention graph for those schedules in an uninstrumented four-layer shard, then a complete CPU model reproducibly built from the public weight snapshot. Rerun score, cache, lifecycle and completed-generation checks on the **complete model**, without the Torch host. Fixed-shape diagnostic models are not the distribution.
3. A Swift library, CLI and example that tokenize, load verified artifacts, maintain request state, stream output and stop at EOS or the documented limit without a Python runtime.
4. A clean-machine replay on a second named Mac; a model/build manifest, licenses, checksums, measured startup/memory/decode performance and a statement of supported hardware and limitations. No GPU/ANE or NVIDIA parity claim.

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

# Mac v1 non-attention components

**Isolated fixture gate passed.** Native Swift Core ML `.cpuOnly` predictions agreed byte for byte with all 44 embedding and layers 0–3 decoder output tensors. The tied head passed the unchanged 0.04 valid-score limit and the top-1 margin rule on both requests. The two later MUDD layer pairs (24 and 47, including final RMS) independently matched all 24 actual output tensors. This does not qualify a chained model, the other decoder layers, or longer prompt widths.

| Fixture | Call | Valid scores checked | Head max absolute error | Scores over 0.04 | Top-1 (both) |
|---|---|---:|---:|---:|---:|
| `Compute 17 * 23.` | one 44-token prefill | 151,667 | 0.000568158 | 0 | 151665 |
| upstream prefill winner `<think>` (151665) | one decode against the prefill's cache | 151,667 | 0.001093347 | 0 | 1654 |

The [first-four results](isolated-first-four.json) and [MUDD results](isolated-mixers.json) retain counts, errors and full output hashes. Each native component consumes actual upstream boundary tensors, including Q/K/V and raw SDPA when applicable, not another converted component's outputs. The prompt score hash agrees with [phase 07](../07-upstream-reference/primary.json) before recording the cached decode. Measurements were on Apple Silicon (virtual M4 Pro; 6 vCPUs, 14 GiB), macOS 26.3.1 (25D2128), Xcode 26.1.1, Python 3.12.9, Torch 2.11.0 CPU (four threads), Transformers 5.6.2 and coremltools 9.0.

## Why the arithmetic matters

Ordinary FP32 projections with BF16 output rounding failed the isolated decoder gate. On actual upstream 44-row QKV inputs, a separately measured float64 dot followed by BF16 rounding also differed from the native Torch BF16 primitive (16/5/4/7 entries for layers 0–3). The historical ordered dot reproduced all measured QKV projections, including the two layer-3 decode values missed by native FP32. Keeping the fused projection boundaries and switching the large decoder projections to ordered arithmetic cleared all after-attention mismatches on this fixture, but ordinary Core ML RMS still missed one layer-2 key value and one layer-3 query value. The final builder uses ordered RMS and disables the converter's divide-to-multiply pass, preserving real division without an external divisor input. Neither discrepancy survives in the final graphs.

**A one-entry discrepancy can fail the release gate.** In the prior ordered-dot/ordinary-RMS candidate, the first differing stage was `before_attention_02`. In a fresh otherwise pinned upstream prefill, replacing only its K tensor at the layer-2 SDPA call changed 390 of 151,667 valid scores by more than 0.04; max error 0.135774612. Replacing only the layer-3 Q in a separate fresh request gave 1,182 such scores, max error 0.169335842. Both kept top-1. For each intervention, the replaced tensor was the actual native Swift capture, the original SDPA input was verified against the stored expected tensor, and all other arguments/operations remained upstream. The probe used no subsequent decode and did not replace the cache write. [Negative control score hashes and counts](prior-stage-substitution.json).

## Build and replay

From revision `4751ada`, follow the [phase-07 snapshot and `$R/hf` environment setup](../07-upstream-reference/REPORT.md#reproduce-on-an-arm64-mac), then install `coremltools==9.0` into that environment. No historical files or weights in the working tree need modification. Build from the verified public snapshot, not a compiled historical artifact:

```sh
"$R/hf/bin/python" scripts/convert_mac_v1_nonattention.py "$R/upstream" "$R/packages" --max-prefill 44
HF_HUB_OFFLINE=1 "$R/hf/bin/python" scripts/validate_mac_v1_nonattention.py "$R/upstream" "$R/packages" "$R/replay"
```

The first command writes `embedding.mlpackage`, `head.mlpackage` and `before_attention_NN.mlpackage`/`after_attention_NN.mlpackage` for `NN=00` through `03`. The second creates a new work directory with the recorded tensors, compiled packages, native replay output and `results.json`; nonzero exit is a failed gate. To build or validate others, supply exact component names after the positional paths. For example, both commands accept `before_attention_24 after_attention_24 before_attention_47 after_attention_47`; the builder accepts those names before `--max-prefill`. The MUDD replay used bound 2048 but **actual width only 44 or 1**. It did not measure time or memory at 2048. The ten uncompiled first-four packages occupied about 1.8 GiB; the embedding and tied head are separate packages containing copies of the same pinned token weights.

## Swift feature contract

The components are stateless, batch one. `T` is the actual number of positions in the call (entire prompt, then 1). Entries are FP32 carriers for BF16 values, except Int32 IDs and the FP32 scores. Do not pad rows or pass previous-layer KV to these components. No scalar divisor feature is required.

| Package | Inputs | Outputs |
|---|---|---|
| `embedding` | `ids` [1,T], Int32 | `x` [1,T,1280], `ve` [1,T,2,128] |
| `before_attention_NN` | `x` [1,T,1280]; `ve` [1,T,2,128] only on value-embedding layers; `cos`, `sin` [1,T,1,128] only on RoPE layers | `q` [1,T,10,128], `k`, `v` [1,T,2,128], `attn_input` [1,T,1280] |
| `after_attention_NN` | raw `attention` [1,T,10,128], **current** `v` [1,T,2,128], `attn_input`, `residual` (both [1,T,1280]) | `y` [1,T,1280] |
| `head` | already normalized last-position `x` [1,1,1280] | `scores` [1,1,151680]; only IDs below 151667 are valid |

For 00/02 supply `x,cos,sin`; for 01 supply `x,ve,cos,sin`; for 03 supply only `x`. RoPE factors must be in the pinned upstream interleaved, odd-sine-sign convention. For ordinary layers, pass the original `x` as `residual`. Before layers 24 and 47 also require `tap0` (normalized embedding) and `tap_other` (output of layer 11 for layer 24, or layer 22 for layer 47, zero-based); those before packages emit their own `residual`. The layer-47 `y` includes final RMS, so do not normalize it a second time for the head.

Use an explicit Int32 `MLMultiArray` for the embedding input. Bridging `MLShapedArray<Int32>` to `MLFeatureValue` delivered token 0 for the singleton input 151665 on the satellite despite correct raw input data; the explicit `MLMultiArray` path reproduced both embedding outputs byte for byte.

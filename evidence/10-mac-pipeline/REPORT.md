# Mac CPU candidate: native pipeline qualification

The first four connected decoder layers pass the [12-row token-input test](four-short.json). On a clean Apple M4 Pro (Virtual), 6 vCPUs, 14 GiB, macOS 26.3.1 (25D2128), Xcode 26.1.1, the Swift process received only token IDs and the compiled weights. Every FP32 carrier for the fourth layer’s BF16 output matched upstream byte for byte. This includes all positions of three full chat prompts and their first decode, and fresh 1- and 7-token prefixes with cached updates. It is a shard test, not completed generation or full-model qualification.

## Attention across the local window and capacity

The same two Core ML packages serve all query and key lengths: one query row for decode, 16 for prefill, with 512-key tiles. Three extra physical slots preserve the scalar remainder instead of padding it into the vector exponential. The Swift runtime applies causal/local masks, carries the running maximum, rescaled product and denominator between tiles, and rounds the final result to BF16. Only the large row-wise projections are batched in groups of up to 64 positions; a whole user prompt is still **one** attention prefill, not several cached calls.

The [unmodified upstream capture](upstream-boundaries.json) records 36 local and 12 global layers. After the 1,025th token, local decode drops key 0; global decode still sees it. In a fresh 2,047-token prefill the local layers instead see all 2,047 keys with a per-query mask. The following decode sees 1,025 local and 2,048 global keys. The [row replay](attention-samples.json) compared 76,800 real BF16 attention elements in two layers, drawn from tiny prefixes, eviction and capacity. None differed.

With upstream retaining the active keys and values, [all 13 complete score vectors](attention-boundaries.json) matched their upstream hashes with no local BF16 differences in 624 calls. The rest of this diagnostic still runs in Transformers. The four-layer token-input test above uses a separate Swift KV cache. No arbitrary-input-partition, GPU, or ANE claim follows.

## Rebuild from public inputs

On an arm64 Mac, create `$R/hf` and download `$R/upstream` with the [pinned environment and snapshot commands](../07-upstream-reference/REPORT.md#reproduce-on-an-arm64-mac). The builder additionally needs coremltools 9.0. Use a fresh output directory. Weights, packages, and host-compiled artifacts are not tracked in Git.

```sh
export HF_HUB_OFFLINE=1
grep '^coremltools==' requirements-investigation.lock > "$R/coreml.lock"
uv pip install --python "$R/hf/bin/python" --no-deps --require-hashes -r "$R/coreml.lock"
"$R/hf/bin/python" scripts/build_release_model.py "$R/upstream" "$R/candidate" --layers 4
xcrun swiftc -O Sources/ViolettoCoreML/{TiledAttention,ViolettoPipeline}.swift scripts/run_release_pipeline.swift -o "$R/replay"
"$R/hf/bin/python" scripts/check_release_pipeline.py reference "$R/upstream" "$R/ref" --series prompt0 prompt1 prompt2 p1 p7
"$R/replay" "$R/candidate/model" 4 "$R/ref/inputs.json" "$R/native"
"$R/hf/bin/python" scripts/check_release_pipeline.py compare "$R/ref" "$R/native" 4 "$R/four.json"
```

For a complete **candidate** use `--layers 48` and pass `48` to both the runner and comparator. The head returns 151,680 scores; compare the first 151,667 using max absolute error ≤0.04 and require the same winner for upstream margins above 0.08. Model compilation or a passing first token does not satisfy this gate. The model directory contains a local build manifest, compiled Core ML programs, the bounded RoPE table and tokenizer. The manifest checks local build integrity, not third-party authenticity.

To reproduce the separate attention-only tests (new directories):

```sh
"$R/hf/bin/python" scripts/check_release_boundaries.py "$R/upstream" "$R/upstream-boundaries.json" --samples "$R/samples"
"$R/hf/bin/python" scripts/build_release_attention.py "$R/tiles"
xcrun swiftc -O Sources/ViolettoCoreML/TiledAttention.swift scripts/run_release_tiles.swift -o "$R/tiles/replay-tiles"
G=scripts/check_release_tiles.py
"$R/hf/bin/python" "$G" "$R/tiles" "$R/rows.json" samples "$R/samples"
"$R/hf/bin/python" "$G" "$R/tiles" "$R/attention.json" screen "$R/upstream" "$R/upstream-boundaries.json" --starts 1 7 1023 1026 2047
```

For the equivalent Swift cache check, add `--swift-cache` to `screen` and use a new report name. The native predictor then receives **only the new K/V rows** at each layer; it cannot read the reference cache or the next token. Both evaluations use the same pinned upstream score hashes.

# Mac CPU candidate: native pipeline qualification

The [48-layer build](full-build.json) at `a5bcb60` passed [12/12 short](full-short.json) and [34/34 long](full-long.json) full-model score checks. The uninstrumented Swift process received only token IDs, including fresh 1,023-, 1,026- and 2,047-token prefills and cached decode at 2,048. Of 6,976,682 valid scores **none** exceeded 0.04; the largest absolute error was 0.00000191 and all 46 winners matched. This is tolerance parity, not byte equality, arbitrary-partition parity or a test of every possible prompt. The model was rebuilt from the public snapshot in a new hash-locked environment. Its manifest covers 502 files, including 100 compiled Core ML programs; the whole runtime directory occupies 4,962,478,892 logical bytes. Independently compiled directories need not have identical file hashes.

On this 6-vCPU, 14-GiB virtual M4 Pro, one [standalone release CLI call](cli-16.json) reproduced the first 16 greedy IDs of `Compute 17 * 23.` and stopped for length. It took 27.00 s to verify and load the directory, 10.25 s from load completion to first text, and 17.90 s for the next 15 IDs (0.84 tokens/s). `/usr/bin/time -l` reported 6,895,861,760 bytes maximum RSS and 6,055,785,664 bytes peak memory footprint. This is one fresh process with uncontrolled filesystem cache, not a cold-machine benchmark. It ran with an empty inherited environment except `HOME` and `PATH=/usr/bin:/bin`. Separately, all seven release Swift tests passed with `VIOLETTO_MODEL_DIRECTORY` set to this exact build, including interruption, fresh state on the same model and rejection at 2,049 input tokens.

The first four connected decoder layers pass the [12-row token-input test](four-short.json). On a clean Apple M4 Pro (Virtual), 6 vCPUs, 14 GiB, macOS 26.3.1 (25D2128), Xcode 26.1.1, the Swift process received only token IDs and the compiled weights. Every FP32 carrier for the fourth layer’s BF16 output matched upstream byte for byte. This includes all positions of three full chat prompts and their first decode, and fresh 1- and 7-token prefixes with cached updates. It is a shard test, not completed generation or full-model qualification.

## Completed answers: three correct results, two exact streams

On the same public-weight build, the standalone CLI generated all three answers to EOS 151643. Counts below include EOS. The [comparison](answers/results.json) uses the [pinned upstream fixture](../09-generation-reference/greedy-primary.json); each native JSON contains the actual generated IDs, streamed text, stop reason and timings. Correct arithmetic is distinct from exact generation.

| Prompt | Native answer | Native / reference tokens | Matching prefix |
|---|---|---:|---:|
| [17 × 23](answers/prompt0.json) | 391 | 649 / 649 | 649, exact text |
| [Sum of roots](answers/prompt1.json) | 5 | 879 / 703 | 233, different text |
| [Integer solutions of x² = 49](answers/prompt2.json) | −7 and 7 | 389 / 389 | 389, exact text |

At zero-based generated index 233 in the quadratic, native chose ID 1969 and upstream chose ID 1184. This fails the exact-stream gate even though both runs finish and give 5. It is not evidence of a tokenizer or EOS failure. Repeat using `scripts/check_release_answers.py` as in the [setup guide](../../docs/setup.md#build-the-swift-cpu-candidate-from-public-inputs); its exit status is nonzero when any complete stream differs.

### A scalar attention weight changes eight predictions before the token changes

On the same 58-token prefill followed by 233 single-token reference updates, the [first 225 full score vectors pass, then nine fail](quadratic/before.json). At index 225 the models still choose the same token, but 4,311 scores exceed 0.04. At index 233 upstream ties IDs 1184 and 1969 at 21.8740425; Swift instead gives 1184 a score of 21.8560600. The [isolated head](quadratic/isolated-head.json) selects 1184 on exact upstream hidden states. Changing tie-breaking cannot restore parity.

The [boundary trace](quadratic/comparison.json) reproduced all 234 uninstrumented native score vectors exactly. No observed layer boundary differed through step 224. At step 225 (283 keys), the first difference was raw attention in layer 34. Reassembling all 283 exact K/V rows and replaying them with the exact query reproduces the discrepancy without the rest of the model. The [operation trace](quadratic/row-results.json) compared actual one-key-masked Torch kernel scores, the wheel's vector exponential plus platform scalar exponential, and a tapped copy of the native tile. Both reconstructions reproduced their respective BF16 attention outputs. All 2,830 centered scores and all ten denominators matched. At head 0, key 280, native MIL `exp` gave 0.4892578423 instead of 0.4892578125, changing the BF16 numerator weight from 0.48828125 to 0.490234375. Sixteen of the 1,280 raw attention elements changed.

The corrected tile returns the last zero to three centered scores and the four vector-product lanes to Swift. Swift uses platform `expf` for those scalar keys, adds the rounded products to lane zero and then folds the lanes in source order. Replaying that exact query and its cache with the new tile reduced **16/1,280 differences to zero**. Both `attention1` and `attention16` must be rebuilt with their matching Swift runtime. To replay the connected test, use `--series quadratic233` in the reference command below, then replay and compare at 48 layers. The score comparator alone does not verify an exact stream on an upstream tie.

## Attention across the local window and capacity

The same two Core ML packages serve all query and key lengths: one query row for decode, 16 for prefill, with 512-key tiles. Three extra physical slots preserve the scalar remainder instead of padding it into the vector exponential. The Swift runtime applies causal/local masks, carries the running maximum, rescaled product and denominator between tiles, and rounds the final result to BF16. Only the large row-wise projections are batched in groups of up to 64 positions; a whole user prompt is still **one** attention prefill, not several cached calls.

The [unmodified upstream capture](upstream-boundaries.json) records 36 local and 12 global layers. After the 1,025th token, local decode drops key 0; global decode still sees it. In a fresh 2,047-token prefill the local layers instead see all 2,047 keys with a per-query mask. The following decode sees 1,025 local and 2,048 global keys. The [row replay](attention-samples.json) compared 76,800 real BF16 attention elements in two layers, drawn from tiny prefixes, eviction and capacity. None differed.

With upstream retaining the active keys and values, [all 13 complete score vectors](attention-boundaries.json) matched their upstream hashes with no local BF16 differences in 624 calls. A second run with [Swift retaining its own KV cache](attention-swift-cache.json) reproduced the same 13 vectors, again with zero attention differences in 624 calls. The rest of both diagnostics runs in Transformers. No arbitrary-input-partition, GPU, or ANE claim follows.

## First complete build: runnable, not qualified

The original four-layer build passed the short test above but only [9 of 34 longer-schedule hidden-state comparisons](four-long-before-xsa.json). On the 128-token prefill, the first differing position was 47. Replaying the original components **on exact upstream inputs**, the outputs of post-attention layers 1, 2 and 3 had respectively 95, 1 and 108 unequal entries. On the 44-token chat prefill, the [independent second Mac](../11-second-mac/REPORT.md) instead found its first difference in post-attention layer 6. These are zero-based layer indices. The head alone receiving upstream hidden states passed; this does not qualify the scores of the connected model.

Both Macs compiled all 100 Core ML programs (4.6 GiB compiled) without the historical archive. Both failed the full-model score gate on all six chat calls. On the second Mac all six winners matched, despite errors as high as 0.254. The Python-free `violetto --json --max-new-tokens 2` returned IDs `[151665,1654]`, text `<think>We` and `stop: length` for `Compute 17 * 23.` on the first Mac. It rejected a negative limit and a manifest with missing files. None of these checks is a completed native answer.

On the first Mac only the one-token prefill passed in the [12-row full-model short screen](full-short-before-xsa.json). All nine [32-token pilot endpoints](p32-before-xsa.json) failed. The eighth cached update also failed the winner rule: upstream chose 3555 with margin 0.08814; Swift chose 22603. Compare within each host; native scores did not always have the same hash across the two virtual Macs.

## Ordered post-attention correction passes the four-layer window test

The post-attention projection subtracts a component along the current value vector (XSA). Computing that vector's L2 norm in four sequential lanes and its dot product with the pinned CPU sum order, rather than generic Core ML reductions, removed all 204 isolated output mismatches in layers 1–3 on the 128-token prefill. Layer 6 on the 44-token prompt was also exact in a direct replay on the first Mac. No output values, weights or acceptance limits were fitted to the examples.

With only that correction, the connected four-layer pipeline passed [34/34 long-schedule comparisons](four-long.json) and reproduced the [12/12 short results](four-short.json) without a changed byte. This includes all 2,047 positions of a fresh prefill and its decode at 2,048. These hashes cover the fourth layer's output, **not** token scores or generated answers. To repeat the longer suite use `--series p32 p128 p512 p1023 p1026 p2047` in the reference command below. To replay isolated components at the original failure, pass `--series p128` to `scripts/validate_mac_v1_nonattention.py`; it feeds the same projection batches of at most 64 rows as Swift.

On the same 44-token chat prompt, the XSA correction alone still left 230 unequal entries in the output of layer 19, even with exact upstream inputs. This layer also computes a per-head gate with a 128-channel dot product. [The single-operation replay](gate19.json) changed only that projection to the ordered BF16 dot used for the backbone projections, removing all 230 differences on prefill and preserving exact decode. The converter uses the same operation for this gate in every layer. To reproduce, build and replay `after_attention_19` on `--series prompt0` before and after the gate change.

## One head score still exceeded the limit

With both decoder corrections but the previous head, the full model passed [11/12 short rows](full-short-before-head.json), including all six chat calls. At `p1_s2`, just one valid score exceeded the limit (0.05626726 versus 0.04). Supplying the exact upstream final hidden state to the old native head reproduced the entire failing score vector byte for byte. This is a head error; it does not require altering the attention or cache. The same independent head test on the 1,023-token prefill found one score off by 0.04920411.

Changing the head's projection to the same ordered dot before BF16 rounding brought the worst difference on these two inputs to 0.00000191. The [eight isolated head replays](head-projection.json) include a fresh chat prefill, tiny cached decode, 128-token prefill/decode, and 1,023-token prefill. Each kept the original vocabulary and sigmoid softcap. A separate check of the ordered dot in Torch matched every reference raw BF16 logit on all eight inputs. Run the full pipeline with `--series p1` to reproduce the connected regression before and after this change.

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

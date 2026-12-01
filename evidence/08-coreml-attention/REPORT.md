# Native Core ML attention against the pinned Mac CPU reference

The [source-exponential retest](#the-native-exponential-restores-the-frozen-score-vector) supersedes the initial no-go for this prompt. All results here are **attention substitutions**, not qualification of a complete Core ML model.

**Initial result:** do not promote either original graph. On the frozen 44-token prompt `Compute 17 * 23.`, substituting only native Core ML attention in the pinned Transformers model was sufficient to exceed the release limit. Both variants still selected the same first token as upstream. This is a next-token score failure, not a test of the eventual answer to the arithmetic problem.

| Core ML CPU implementation | Layer-0 BF16 entries different / 56,320 | Max layer-0 error | Valid next-token scores outside ±0.04 / 151,667 | Max score error |
|---|---:|---:|---:|---:|
| Built-in scaled dot-product attention | 4,890 | 0.125 | 3,812 | 0.236000 |
| Round unnormalized weights to BF16; divide after the value product | 53 | 0.0625 | 697 | 0.209141 |

The [isolated replay](replay.json) and [48-call score comparison](impact.json) reproduced byte for byte after rebuilding both packages in a second directory and running fresh processes on the **same** Apple M4 Pro (Virtual), 6 vCPUs, 14 GiB, macOS 26.3.1 (25D2128), Xcode 26.1.1 (17B100). This is not second-machine qualification. The historical CPU runner and its 674-token result remain separate and unchanged.

## What ran

- The [probe](../../scripts/probe_release_attention.py) exports two fixed-shape FP32 ML Programs with coremltools 9.0 and no Python model load. A [Swift predictor](../../scripts/replay_attention.swift) loads the compiled models with `.cpuOnly`. It consumes the actual BF16 query, key and value arrays losslessly widened to FP32. Both graphs expand the two KV heads to ten query heads and apply the causal mask. The built-in operation is prescaled to give Violetto’s 0.1 score scale; the explicit graph scales the dot product directly. Both results are rounded to BF16 by Torch at the comparison boundary.
- Controls exercise unequal head/channel values, the causal prefix mean at every position, and both weights of a two-key query with scores `[0,1]`. Pinned Torch CPU attention reproduces the original layer-0 fixture exactly. The corrected Core ML graph differs in **only one entry** from the earlier *explicit Torch approximation*, which is not the release reference.
- For score impact, the unmodified model first had to reproduce the [phase-07 upstream hash](../07-upstream-reference/primary.json). In each candidate run, the same model calls the corresponding Core ML graph at all 48 attention sites; everything else stays in Transformers. All 151,667 valid token entries are compared. The unchanged gates are max error ≤ 0.04 and the same winner if the reference margin exceeds 0.08. The winning ID was 151665 for all three runs. This hybrid diagnostic is not a full Core ML conversion or a distributable Swift inference runtime.

## Smallest remaining observation

Keep the original queries and keys but replace the values with identity rows, so each output channel reads out one key’s weight. Exactly two outputs still differ after BF16 rounding. At zero-based head 2, query position 2, key 0, Core ML gives **0.216796875** and upstream gives **0.2158203125**. Only three keys are visible at this position. The other mismatch is head 1, query 15, key 7. Keep the original 44-token tensor geometry when replaying: shortening it can change the kernel’s arithmetic.

This rules out accumulation of multiple nonzero values as the *only* explanation. It does not distinguish the Q·K reduction, exponential approximation, numerator rounding, denominator sum, or reciprocal. To resume, trace those intermediates for the three-key row against the pinned CPU kernel; require a fix to pass this prompt’s **score** gate before returning to cached decode, sliding windows, full conversion or packaging. No threshold was relaxed.

## Reproduce

Use the [phase-07 Mac setup](../07-upstream-reference/REPORT.md#reproduce-on-an-arm64-mac) through the public snapshot download. It provides `$R/portable` (locked converter) and `$R/hf` (Torch 2.11.0, Transformers 5.6.2). No historical compiled cache, symlink to the weights, or private archive is needed. Start at the repository root with fresh output paths:

```sh
export HF_HUB_OFFLINE=1
G=scripts/probe_release_attention.py
"$R/portable/bin/python" "$G" build "$R/graphs"
"$R/hf/bin/python" "$G" fixture "$R/upstream" "$R/layer0.npz"
"$R/hf/bin/python" "$G" replay "$R/graphs" "$R/layer0.npz" "$R/replay.json"
"$R/hf/bin/python" "$G" impact "$R/graphs" "$R/upstream" "$R/impact.json"
```

With the original phase-07 NPZ, skip `fixture`; `replay` needs no checkpoint. It checks the archive SHA-256 before prediction. `replay` exits zero when the comparison ran and controls passed, **not** when the candidates are exact. `impact` writes its report and exits **1** when neither candidate meets the score gate. On the tested Mac the SHA-256 values were `a29cdfa6c2c13d24a9d9db3ea61924f59e7623c684e959039deb2d9b59e37745` (replay) and `1b3081f0d71b9392897fd9816da0e7cc5ec98e44bcbe62235e1f4806b6aff557` (impact).

## The three-key discrepancy starts in the dot product

On a fresh M4 Pro virtual Mac of the same specification, changing **only the order of the query–key dot-product additions** fixed both identity-value failures and all 53 layer-0 errors on the original values. It did not pass the final score gate. [Numerical trace](row-trace.json) · [Score retest and first remaining differences](row-impact.json).

| Head 2, query 2, key 0 | Previous Core ML split graph | Pinned Torch CPU | Core ML with ordered QK |
|---|---:|---:|---:|
| Scaled key-0 score | 10.29868221 | 10.29868221 | 10.29868221 |
| Maximum scaled score (key 1) | 11.50330448 | 11.50330830 | 11.50330830 |
| Key-0 exponential | 0.299805224 | 0.299804091 | 0.299804091 |
| Key-0 BF16 numerator | 0.30078125 | 0.298828125 | 0.298828125 |
| Normalized BF16 output with identity values | 0.216796875 | 0.2158203125 | 0.2158203125 |

The raw dot differs even for key 0, but **its scaled score is identical**. It is the error in the *maximum* that survives subtraction and puts the exponential across the BF16 midpoint of 0.2998046875. Matching [PyTorch’s four partial sums and final addition order](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/aten/src/ATen/native/cpu/BlasKernel.cpp#L80-L101) fixed all 9,900 active layer-0 dots and all BF16 numerator weights; 5,506 active exponentials still differed in FP32. This is a bounded arithmetic result, not general equivalence to flash attention.

The [trace](../../scripts/trace_release_row.py) isolates each score in the actual Torch CPU kernel by allowing only one key: the returned log-sum-exp is then the dot at unit scale. The exponential and sum are reconstructions using [the installed wheel’s vector functions](../../scripts/trace_flash_exp.cpp), the original mask and the [upstream query tile size](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/aten/src/ATen/native/cpu/FlashAttentionKernel.cpp). Both reconstructed tensors match all 56,320 native BF16 outputs. In the actual kernel, cancelling the inferred numerator against the max key produced zero on both target rows; the neighboring BF16 numerator did not. On the Core ML side, exposing intermediate tensors preserved both tested outputs for each graph.

| Core ML attention across all 48 layers; everything else upstream | Layer-0 differences | Max score error | Valid scores outside ±0.04 |
|---|---:|---:|---:|
| Split baseline | 53 | 0.209141 | 697 |
| Ordered query–key dot (QK) | 0 | 0.140829 | 528 |
| Ordered QK and weighted-value product (PV) | 1 | 0.251318 | 4,988 |

The QK-only graph first differs in **layer 5**, at `[0,9,38,82]`. All rounded numerator weights match. The reciprocal is identical, but the weighted-value product is not. Substituting just the source-order product restores the upstream value there. Applying that product order in Core ML throughout the model, however, **worsens** the score error and exposes a layer-0 normalization mismatch at `[0,0,23,50]`: the product is exact, but the sum is 1.1179869175 instead of 1.1179870367. Summing the *same Core ML exponentials* in upstream order recovers the latter value; substituting the reference reciprocal restores the expected output of −7.65625 rather than −7.6875. That observation is not a passing end-to-end denominator fix.

**Decision:** no full rebuild. Both ordered variants fail the unchanged 0.04 gate, although the winning token is unchanged. The next bounded experiment would change only the denominator summation order in the graph with both ordered products, check that layer-0 cell, then retest all scores before testing new shapes.

To reproduce after generating `$R/layer0.npz` above:

```sh
export HF_HUB_OFFLINE=1
G=scripts/trace_release_row.py
"$R/portable/bin/python" "$G" build "$R/row-graphs"
"$R/hf/bin/python" "$G" trace "$R/row-graphs" "$R/layer0.npz" "$R/row-trace.json"
"$R/hf/bin/python" "$G" impact "$R/row-graphs" "$R/upstream" "$R/row-impact.json"
```

`impact` exits **1** for the observed numerical failure. Two builds in separate directories and fresh prediction processes on this Mac reproduced both JSON reports byte for byte. The original phase-08 replay also reproduced its unchanged JSON.

## The denominator sum fixes layer 0, not the release gate

Changing only the denominator addition order in `ordered_qk_pv` restored the predicted layer-0 output `[0,0,23,50]` from −7.6875 to **−7.65625**. The [denominator replay](denominator-trace.json) checked all 440 head/position sums against an independent four-lane sum of the same Core ML exponentials. All 440 matched (278 matched before); 79 still differed from the totals computed with Torch exponentials. All 56,320 final BF16 attention entries in this layer matched upstream. The graph taps confirmed the exponentials, rounded numerator weights and weighted-value products were unchanged from the control.

| Native Core ML attention, `Compute 17 * 23.` | First differing layer (zero-based) | Max next-token score error | Valid scores outside ±0.04 |
|---|---:|---:|---:|
| Ordered QK and PV; original sum | 0 | 0.251318 | 4,988 |
| Same graph; ordered sum | 9 | 0.169336 | 1,386 |

In the [48-layer score retest](denominator-impact.json), both graphs selected upstream’s top token but failed the unchanged full-vector gate. The QK-only experiment above remains the lowest measured maximum error on this prompt (0.140829). No full-model candidate was built or promoted.

**The next mismatch is in the exponential, not the order of this sum.** At layer 9, head 8, query 11, all 12 active exponential inputs agree. Eight FP32 exponentials differ. For key 10 the same input, −1.2831859588623047, gives 0.2771528959274292 in Core ML and 0.2771528661251068 in the pinned Torch kernel reconstruction. Replacing just that term brings the sum from 1.3643481731414795 to the reference 1.36434805393219; none of the other individual replacements does. The weighted-value product matches, and replacing the reciprocal restores the expected BF16 output at channel 59 (−7.59375 instead of −7.5625). This explains one output, not the remaining score vector. To test an exponential change, use the same graph, row and 48-layer gate before changing shapes or building the model.

Reproduction on a fresh M4 Pro (Virtual), 14 GiB, 6 vCPUs, macOS 26.3.1 (25D2128), Xcode 26.1.1. With the same fixture and pinned environments as above:

```sh
export HF_HUB_OFFLINE=1
G=scripts/trace_release_row.py
"$R/portable/bin/python" "$G" --denominator build "$R/sum-graphs"
"$R/hf/bin/python" "$G" --denominator trace "$R/sum-graphs" "$R/layer0.npz" "$R/denominator-trace.json"
"$R/hf/bin/python" "$G" --denominator impact "$R/sum-graphs" "$R/upstream" "$R/denominator-impact.json"
```

`impact` writes the comparison and exits **1** for this numerical failure. Two independent builds on this Mac reproduced both JSON files byte for byte. The control reproduced the complete previously recorded score row and first mismatch.

## The native exponential restores the frozen score vector

The [Core ML exponential](../../scripts/flash_exp_mil.py) applies the pinned ARM kernel's range reduction and polynomial to groups of four FP32 inputs. When **any** lane is exceptional, including a masked key, all four lanes use the SLEEF fallback. The graph uses compensated FP32 arithmetic at the source's fused operations. The Torch wheel is used only for comparison; no oracle exponentials feed the predictor.

On the same M4 Pro (Virtual), macOS 26.3.1 (25D2128), Xcode 26.1.1, `.cpuOnly`, this changed the layer-9 witness exactly as predicted: key 10 returned 0.2771528661251068, the denominator became 1.36434805393219, and channel 59 rounded to −7.59375. The [instrumented comparison](exponential-impact.json) covers all layers on their live inputs. It compares exponentials against the wheel on the **same centered inputs**, and final BF16 attention against an independent native SDPA call. Plain and instrumented packages agreed on all 48 outputs for each variant.

| `Compute 17 * 23.` | Ordered-sum control | Source exponential |
|---|---:|---:|
| Different FP32 exponentials vs wheel | 265,159 | 0 |
| Different FP32 denominators vs wheel | 4,424 | 0 |
| Different BF16 attention entries vs SDPA | 9 | 0 |
| Max valid-vocabulary error / entries outside ±0.04 | 0.169336 / 1,386 | 0 / 0 |

Two builds in separate directories produced byte-identical reports. Reproduce in the pinned environments above:

```sh
export HF_HUB_OFFLINE=1
G=scripts/trace_release_row.py
"$R/portable/bin/python" "$G" --exponential build "$R/exp-graphs"
"$R/hf/bin/python" "$G" --exponential impact "$R/exp-graphs" "$R/upstream" "$R/exponential-impact.json"
```

## From a single prompt to cached decoding

The [shape screen](../../scripts/check_release_shapes.py) builds a fixed graph per distinct query/key shape and checks **every layer** and **every valid score**. Reference and candidate have separate request caches. Each unmodified upstream vector must first reproduce its phase-07 full-vector hash. The Swift graph reads only Q/K/V; the surrounding model, cache management and final BF16 cast still run in Transformers. This is not a prescription to ship a package per context length.

The [single-key-tile runs](single-tile.json) matched all 21 complete upstream vectors: all three chat prompts plus eight forced updates after both the 32- and 128-token prefixes. Zero local BF16 attention entries differed across those 1,008 calls. Non-multiples of four use separate scalar tails for the exponential, denominator and value product. This result measures the frozen cases, not universal scalar-libm equivalence.

At 513 keys the CPU kernel starts a second key tile. It carries the previous unnormalized product and denominator forward, rescaled to the running maximum. The [separate multiply/add control](two-tile.json) passed 8/9 score rows in the 512-token series but exceeded the limit on update 8 (0.052102, four valid scores outside ±0.04). The first local discrepancy, at 519 keys, was one BF16 entry at layer 44, head 7, channel 67; substituting the system scalar exponential for the rescale factor restores that entry. At 520 keys, layer 46, head 6, channel 10, rounding the denominator multiply-add once gives 18.045149 instead of 18.045147 and restores the expected output. Tapped and plain graphs agreed on each observed discrepancy. Neither counterfactual alone is a full-score pass.

Reproduce the short series and the failing two-tile control with fresh paths:

```sh
G=scripts/check_release_shapes.py
"$R/portable/bin/python" "$G" build "$R/small" --series p32 p128 prompt0 prompt1 prompt2
"$R/hf/bin/python" "$G" screen "$R/small" --series p32 p128 prompt0 prompt1 prompt2 --snapshot "$R/upstream" --report "$R/single-tile.json"
"$R/portable/bin/python" "$G" build "$R/control" --series p512 --separate-merge
"$R/hf/bin/python" "$G" screen "$R/control" --series p512 --snapshot "$R/upstream" --report "$R/two-tile.json"
```

The last command writes the report and exits **1**. The corrected two-tile graph applies the bounded SLEEF exponential to the rescale factor and a compensated fused multiply-add to the running denominator. The [512-token retest](merged.json) returned **9/9 complete score vectors byte-identical to upstream**, with no BF16 attention differences even at 519 and 520 keys. To reproduce:

```sh
"$R/portable/bin/python" "$G" build "$R/merged" --series p512
"$R/hf/bin/python" "$G" screen "$R/merged" --series p512 --snapshot "$R/upstream" --report "$R/merged.json"
```

**Same-schedule result: 30/30 full score hashes matched across 1,440 native attention calls.** This includes the previously disputed `p32_s8` winner and crosses the CPU kernel’s 512-key tile boundary, **not** the model’s 1,025-key local-attention span. No long-window, arbitrary partition, completed generation, full-model conversion, second-machine or performance qualification follows. The [upstream partition check](../07-upstream-reference/REPORT.md#the-upstream-reference-depends-on-how-the-tokens-are-submitted) explains the remaining API decision before full-model integration.

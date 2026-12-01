# Independent second-Mac verification: 0/6 full score vectors pass

On December 1, 2026, a fresh `mac.large` macOS 26 satellite rebuilt all 48 layers of `origin/main` at `053aebb27546c829a3e497eabb1bca6cd3e2ded6` from the public snapshot at `190ee8d9c6777b7c5f8e7592cc00caf495a90ca7`. No parent packages, weights, captures or caches were used. The comparator exited **1**; the candidate is not qualified, and the final Python-free CLI was not run.

## Token-input gate

The unmodified native Swift runner received the compiled model and [token IDs](inputs.json), not expected outputs. Each fresh prefill was followed by one cached decode with the fixed token 151665. A separate process ran the SHA-digest-verified upstream Transformers CPU implementation (CPython 3.12.9, Torch 2.11.0, Transformers 5.6.2, four Torch threads, SDPA, `dtype='auto'`, evaluation/inference mode). All three reference prefill vectors reproduced their archived full-vector hashes. The decode vectors were computed by that same pinned runtime, not from a different reference.

The limit is maximum absolute error ≤0.04 across all 151,667 valid scores and the same winner for an upstream margin greater than 0.08. The exact values, margins, winners and complete 151,680-score vector hashes are in [scores.json](scores.json).

| Prompt | Call | Max absolute error | Count >0.04 | Native and upstream winner |
| --- | --- | ---: | ---: | ---: |
| 0 | Prefill (44 tokens) | 0.202744484 | 857 | 151665 |
| 0 | First decode | 0.215098858 | 162 | 1654 |
| 1 | Prefill (58 tokens) | 0.161621332 | 691 | 151665 |
| 1 | First decode | 0.218159676 | 1173 | 1654 |
| 2 | Prefill (48 tokens) | 0.253997326 | 2945 | 151665 |
| 2 | First decode | 0.117537022 | 106 | 1654 |

## Earliest observed divergence on prompt 0

The normalized embedding and every captured boundary through zero-based layer 5 were byte-exact. The layer 6 normalized attention input, Q/K/V and raw attention output were also byte-exact. The first unequal boundary was **the output of `after_attention_06` (the seventh decoder layer)**: 224 of 56,320 FP32 carriers for BF16 values differ, with max absolute error **32** (Swift 7552 vs upstream 7584 at zero-based flattened index 42243). The trace localizes the first difference to the post-attention stage, not an individual operation inside it.

[The trace script](trace_prompt0.py) adds observers to a temporary Swift source copy and wraps the existing upstream SDPA call without replacing its implementation. It checks that both traced final score vectors reproduce the uninstrumented gate vectors byte for byte and that the upstream prefill matches its archived hash. [Boundary captures](boundaries.json) record shapes as element counts, hashes and error statistics; at layer 47 the comparable boundary includes final RMSNorm because it is part of the native layer-47 output.

## Machine and reproduction

[Host capture](host.txt): Apple M4 Pro (Virtual), VirtualMac2,1, `kern.hv_vmm_present=1`, arm64, 12 vCPUs, 28 GiB RAM, macOS 26.3.1 (25D2128), Xcode 26.1.1 (17B100). [Measurements](measurements.txt): building the 100 programs took 278.93 s and produced a 4.6 GiB compiled model; the six-call Swift replay took 53.54 s with 9.62 GiB maximum RSS (322 MiB reported separately as peak memory footprint by macOS `time -l`). `ViolettoPipeline.init` took 2.02 s in a single subsequent instrumented prompt-only process; the filesystem cache was not cleared, so this is not a cold-start measurement.

Install the fresh reference environment and download the public snapshot as in [phase 07](../07-upstream-reference/REPORT.md#reproduce-on-an-arm64-mac); use the `hf` environment only. Install Core ML Tools 9.0 from the [phase-10 lock instructions](../10-mac-pipeline/REPORT.md#rebuild-from-public-inputs). This run used a fresh `HF_HOME` and `UV_NO_CACHE=1`; see [installed versions](versions.txt). With `R` set to the fresh run directory, execute:

```sh
export HF_HUB_OFFLINE=1
"$R/hf/bin/python" scripts/build_release_model.py "$R/upstream" "$R/candidate" --layers 48
xcrun swiftc -O Sources/ViolettoCoreML/{TiledAttention,ViolettoPipeline}.swift scripts/run_release_pipeline.swift -o "$R/replay"
"$R/hf/bin/python" scripts/check_release_pipeline.py reference "$R/upstream" "$R/ref" --series prompt0 prompt1 prompt2
/usr/bin/time -l "$R/replay" "$R/candidate/model" 48 "$R/ref/inputs.json" "$R/native"
"$R/hf/bin/python" scripts/check_release_pipeline.py compare "$R/ref" "$R/native" 48 "$R/scores.json"
# Run separately after the expected comparator exit 1:
"$R/hf/bin/python" evidence/11-second-mac/trace_prompt0.py "$R"
```

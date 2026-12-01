# Release decision: do not promote the historical reference as upstream-equivalent

On December 1, 2026, the historical portable CPU implementation reproduced **27/27 archived score vectors byte for byte**, but **0/30** vectors passed the existing score tolerance against Paradigma's published Transformers implementation on the same Apple Silicon CPU. The saved 674-token Core ML result is still evidence of agreement with the historical local reference, not with this upstream runtime.

**Use the pinned Transformers CPU outputs as the Mac release target.** The [attention trace](#layer-0-attention-explains-the-bounded-disagreement) localizes the historical disagreement and reproduces the target in PyTorch, not Core ML. Neither screen used CUDA, Metal, Core ML or the Neural Engine. A difference in a next-token score does not show that the models would answer a math problem differently.

## What was compared

- One Mac satellite: Apple M4 Pro (Virtual), 6 vCPUs, 14 GiB, macOS 26.3.1 (25D2128), arm64. Each model ran on CPU, four Torch threads, in its own fresh process. The archived host was an M4 on 26.5.2; the raw hash cross-check is what connects the runs.
- Historical candidate: unmodified `portable/model.py`, CPython 3.12.9, the hash-locked investigation environment (Torch 2.7.0, Transformers 5.6.2). Upstream reference: the [pinned Paradigma implementation](https://huggingface.co/paradigma-inc/limite-1b-violetto/tree/190ee8d9c6777b7c5f8e7592cc00caf495a90ca7), CPython 3.12.9, Torch 2.11.0, Transformers 5.6.2, `dtype='auto'`, SDPA, dynamic cache, evaluation/inference mode. The [upstream model card](https://huggingface.co/paradigma-inc/limite-1b-violetto/blob/190ee8d9c6777b7c5f8e7592cc00caf495a90ca7/README.md) qualifies H100; running that code on Mac CPU is not reproducing an H100 result.
- Both loaded the identical 2,070,811,520-byte checkpoint. [Snapshot pins](snapshot.json) cover the weights and all upstream code, configuration and tokenizer inputs used. The upstream loader reported no missing, unexpected or mismatched weights or errors. Its loaded parameters included 405 FP32 and 194 BF16 tensors after projection fusion and weight tying.
- Inputs were frozen historical fixtures, not chosen from these results: the [pilot token stream](../05-practical/torch-pilot-1/results.json) with 32-, 128- and 512-token prefixes followed by eight forced decode tokens each (27 rows), plus the [three canonical chat prompts](../01-reference/local-input-validation.json) (three prefill rows). The script checked that **both tokenizers produced the original input IDs**. The updated template handles assistant history differently and upstream EOS is now 151643, not 151645. Neither sampling nor EOS decided any input to this screen.
- Each row is the next-token softcapped score vector. Hash all 151,680 FP32 entries to compare to the archive. For the cross-runtime gate, compare **all 151,667 valid token entries**, not only the winner or the probability of the forced token. Use the [existing CPU score limit](../03-portable/calibration-cpu.json): maximum absolute error ≤ 0.04 and matching top-1 whenever the upstream top-two margin exceeds 0.08. Do not recalibrate against the candidate.

## Observed differences

| Check | Result |
|---|---|
| Portable vs archived portable, all rows with public full-vector hashes | 27/27 byte-exact |
| Portable vs upstream, valid-vocabulary maximum absolute error | 0/30 pass; per-row maxima range from 0.050355 to 0.291013 |
| Top-1 match | 29/30; the one changed winner also fails the margin rule |
| Three fresh chat prefills | All select `<think>`; max errors 0.135775, 0.223475, 0.253997 |
| Portable rerun under the upstream Torch 2.11.0 environment | All 30 portable vectors byte-identical to Torch 2.7.0; same comparison JSON |
| Independent fresh upstream process | Reproduced all 30 upstream hashes and the same comparison JSON |
| Documented procedure from a fresh source tree on the same Mac | Downloaded the public snapshot, installed both environments and reproduced the entire report byte for byte; not a second-machine test |
| Comparator positive control, portable capture vs itself | 30/30 pass |

At `p32_s8` (40 fixed input tokens), upstream selected token **3555** (`" What"`) and the historical runner selected **22603** (`" Compute"`); upstream margin **0.088141**. At `p32_s3`, the largest observed discrepancy was on token 144336: **7.171651** upstream vs **7.462664** portable. These are fixed-stream measurements, not free-running text.

[Per-row evidence](primary.json) includes scores at maximum error, both top IDs, margins and each complete vector's hash. Report SHA-256: `8a5ad96a9680ecaeddbd188b511d4162ae9e13e56e362650bd97bbcfa636aa44`. Raw vectors can be regenerated without the private archive. The separate compressed run export (`violetto-reference-scores.npz`, SHA-256 `163cfefb143d4107719d4327b07d4d5107431d3bea5b0aaa344ef4f4a18fc506`) contains keys `upstream_<case>` and `portable_<case>` matching the JSON row names.

## Reproduce on an arm64 Mac

From the repository root, use `uv` and a fresh working directory. The download is public, about 2.07 GB. The upstream capture checks every listed file before running the pinned model code offline; use a new snapshot directory, not one containing other code. The portable loader expects its weights at `sources/model/model.safetensors` and checks their hash itself.

```sh
set -eu
R=$(mktemp -d)
uv python install 3.12.9
uv venv -p 3.12.9 "$R/portable"
uv pip install --python "$R/portable/bin/python" --require-hashes -r requirements-investigation.lock
uv venv -p 3.12.9 "$R/hf"
grep -vE '^(torch|coremltools)==' requirements-investigation.lock > "$R/shared.lock"
uv pip install --python "$R/hf/bin/python" --require-hashes --no-deps -r "$R/shared.lock"
uv pip install --python "$R/hf/bin/python" 'torch==2.11.0' 'setuptools==81.0.0'
uv pip check --python "$R/hf/bin/python"

"$R/hf/bin/python" - "$R/upstream" <<'PY'
import json, sys
from pathlib import Path
from huggingface_hub import snapshot_download
pins = json.loads(Path('evidence/07-upstream-reference/snapshot.json').read_text())
snapshot_download(pins['model'], revision=pins['revision'], local_dir=sys.argv[1],
                  allow_patterns=list(pins['sha256']))
PY
if [ ! -e sources/model/model.safetensors ]; then
  ln -s "$R/upstream/model.safetensors" sources/model/model.safetensors
fi

export HF_HUB_OFFLINE=1
G=scripts/check_upstream_reference.py
"$R/portable/bin/python" "$G" capture portable "$R/portable.npz"
"$R/hf/bin/python" "$G" capture upstream "$R/upstream.npz" --snapshot "$R/upstream"
"$R/hf/bin/python" "$G" compare "$R/upstream.npz" "$R/portable.npz" "$R/primary.json"
```

`compare` writes a report and exits **1** for the observed numerical failure. Capture and comparison outputs refuse to overwrite existing files. To repeat the version control, capture `portable` again with `"$R/hf/bin/python"` under a new filename and compare it to the upstream capture. Compare the portable capture to itself for the passing control. No private compiled identities, Core ML packages, or tensor captures are inputs.

## Layer 0 attention explains the bounded disagreement

On a fresh M4 Pro virtual Mac of the same specification, the 44 input tokens for `Compute 17 * 23.` reproduced both pinned score hashes before any substitution. The normalized embedding and the actual layer-0 queries, keys and values entering attention were byte-identical. The first difference was the **attention output**, before the attention gate or output projection: 4,888 of 56,320 BF16 values differed (maximum absolute error 0.125). The profiler recorded `aten::_scaled_dot_product_flash_attention_for_cpu` on the upstream call, with causal masking, grouped query attention, scale 0.1 and no dropout. The historical path computes explicit FP32 scores, softmax and weighted values before casting the result to BF16.

Only the attention operation was substituted in the diagnostic process. The historical source, model weights and both release tolerances were untouched. [Full trace and score hashes](trace.json):

| Historical runner with… | Layer-0 attention entries different | Decoder layers byte-exact vs upstream | Maximum final score error |
|---|---:|---:|---:|
| No substitution | 4,888 | 0/48 | 0.135775 |
| Native PyTorch SDPA in layer 0 only | 0 | 1/48; divergence resumes in layer 1 | 0.168042 |
| Native PyTorch SDPA in every layer | 0 | 48/48 | 0 |
| Explicit exponentials, BF16 numerator weights and FP32 denominator in every layer | 52 | 0/48 | 0.169336 |

The distinction is more than a spelling of the same softmax: the [pinned CPU kernel](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/aten/src/ATen/native/cpu/FlashAttentionKernel.cpp#L641-L741) keeps a higher-precision sum, stores reduced-precision **unnormalized** exponential weights for the value product, then normalizes the accumulated output. Expressing that order with ordinary Torch operations eliminates most layer-0 discrepancies, but **does not pass** the 0.04 end-to-end limit. This experiment does not attribute the remaining 52 values to one particular reduction or exponential implementation.

As a separate control, substituting the native call in the historical runner reproduced **all 30 complete upstream score hashes** from `primary.json`: three fresh chat prefills and the 32/128/512-token pilot prefixes with eight forced updates each. A repeat from a fresh process gave byte-identical trace JSON. This is not evidence for longer windows, arbitrary prefill partitions, sampled generation, a different CPU backend, or a Core ML graph. The substitution rejects unsupported input shapes rather than dropping a window mask.

To reproduce after setting up `$R` above, run `HF_HUB_OFFLINE=1 "$R/hf/bin/python" scripts/trace_upstream_prefill.py "$R/upstream" "$R/trace.json"`. No private captures are required. The optional run export `violetto-layer0-attention.npz` (SHA-256 `2463ba52061aca7f8e2f37f55ba9223b985d9b864fccab15ec55e56d7e594e64`) stores the actual `q`, `k`, `v`, expected `attention`, and `input_ids`. Tensor axes are batch, position, head, channel; the BF16 values are stored losslessly as FP32. An isolated CPU SDPA call reading the export reproduced all 56,320 expected values byte for byte.

**Next release gate:** test a standalone Core ML attention operation on those fixed inputs. Compare its output to the upstream tensor before building any full-model candidate. Then cover decode, the sliding-window boundary and full-model generation. Substituting a Torch kernel in Python is a diagnostic, not a deployable fix. The 674-token historical fixture remains a separate baseline.

## The upstream reference depends on how the tokens are submitted

The [historical partition validator](../../scripts/audit_coreml_partitions.py) compares each continued request with an independent **full-prefix** computation. But the approved [30-row reference](primary.json) measures what Transformers actually returns on **cached** decode. These are different targets even with identical weights, token IDs, CPU, Torch version, dtype and thread count. This matters to the public API: buffering a prompt and processing it once need not give the same scores as passing its tokens to the model incrementally.

The [upstream-only check](../../scripts/check_upstream_partitions.py) ran both schedules on the frozen 32-token pilot stream and two pre-existing partition fixtures. Both used `use_cache=True`; only one kept its previous KV state. All nine cached pilot vectors reproduced their phase-07 hashes. Two fresh processes on the same virtual M4 Pro reproduced the entire [49-endpoint comparison](upstream-partitions.json) byte for byte. No Core ML predictors, substitutions or sampling were involved.

| Frozen input | Fresh request vs continued request | What differs |
|---|---|---|
| 32-token pilot, eight forced updates | 40 tokens at once vs 32 + eight singles | Token 760 scores 8.90976906 vs 9.13823700. The winner is unchanged, but 261 valid scores differ by more than 0.08. |
| `tiny_33` at 8 tokens | 8 at once vs eight singles | Max difference 0.509871; the preceding seven endpoints are byte-exact. At 17 and 18 tokens even the winning IDs differ. |
| `irregular_127` at its last endpoint | 127 at once vs 1 + 2 + 4 + 7 + 16 + 32 + 65 | Max difference 0.454932. |

**35 of 49 endpoints have at least one pair of disjoint ±0.04 acceptance intervals.** The 40-token example alone rules out one score vector being within 0.04 of both references. It does not rule out matching each schedule separately. Proposed v1 contract: submit the complete prompt once, then use one cached call per new token, as in upstream generation. Compare Core ML against the same calls; do not advertise chunk-independent scores. Keep the historical full-prefix validator and its evidence unchanged. No new contract or tolerance change has been adopted here.

To reproduce after the public-snapshot setup above:

```sh
HF_HUB_OFFLINE=1 "$R/hf/bin/python" scripts/check_upstream_partitions.py "$R/upstream" "$R/upstream-partitions.json"
```

Exit **1** means the two acceptance intervals are disjoint at one or more endpoints; the report records both raw vector hashes, the scores at maximum error, and both winning IDs.

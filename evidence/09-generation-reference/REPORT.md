# Violetto v1 completed answers: pinned upstream Transformers CPU

**3/3 pass.** On December 1, 2026, the pinned upstream model greedily produced
the correct boxed answer to each of the three frozen chat prompts, then emitted
EOS 151643 (`<|endoftext|>`). None hit the length limit or gave an incorrect
answer. This is an independent Transformers CPU reference, not a result for
Swift, Core ML, the historical portable runner, or the upstream H100 runtime.

| Case and frozen user prompt | Expected | Observed final box | Prompt + generated = total | Stop | Verdict |
| --- | --- | --- | ---: | --- | --- |
| `prompt0`: Compute 17 * 23. | 391 | `\boxed{391}` | 44 + 649 = 693 | EOS 151643 | Pass |
| `prompt1`: Solve x^2 - 5x + 6 = 0 and give the sum of its roots. | 5 (roots 2 and 3) | `\boxed{5}` | 58 + 703 = 761 | EOS 151643 | Pass |
| `prompt2`: Find all integer solutions of x^2 = 49. | −7 and 7 | `\boxed{x = -7 \text{ or } x = 7}` | 48 + 389 = 437 | EOS 151643 | Pass |

The verdicts compare the boxed values in the decoded final answer after
`</think>` to the expected answers, then require actual EOS. A correct box
without EOS at the limit is incomplete; an incorrect box with EOS is a
completed but incorrect answer. The reported counts include the generated EOS,
which was the last token in each stream. `<|im_end|>` (151645) is not an EOS
for this upstream revision and did not appear in the generated streams.

[Raw capture](greedy-primary.json) includes every prompt and generated token
ID, full decoded continuations, final answer text, and runtime/input identities.
The pinned tokenizer exactly reproduced all three [frozen prompt ID
arrays](../01-reference/local-input-validation.json). The runner sent each
complete prompt in one forward, then sent one generated token per forward using
the previous dynamic KV cache. It checked the cache length at every call and
reproduced all three [phase-07 upstream prefill score hashes](../07-upstream-reference/primary.json).
Selection was argmax over the 151,667 valid tokenizer IDs (lowest ID on ties),
not sampling from the model's default generation config. The combined budget
was 2,048 tokens per request, with no early stop on a box or reasoning marker.
The terminal token is recorded, not fed back into the cache.

## Reproduce and repeat

Base checkout: `4751adaf02ed23f00e677f65e4298a4e9aa08951` plus this checkpoint.
Measured on one macOS 26 satellite: Apple M4 Pro (Virtual), `VirtualMac2,1`,
arm64, 6 vCPUs, 14 GiB, macOS 26.3.1 (25D2128). Runtime: CPython 3.12.9,
Torch 2.11.0, Transformers 5.6.2, Tokenizers 0.22.2, four Torch CPU threads,
`dtype='auto'`, SDPA, evaluation/inference mode. No accelerator was used.

From the repository root on an arm64 Mac, install the upstream part of the
[phase-07 stack](../07-upstream-reference/REPORT.md#reproduce-on-an-arm64-mac)
and download the 2.07 GB public [snapshot](../07-upstream-reference/snapshot.json)
at revision `190ee8d9c6777b7c5f8e7592cc00caf495a90ca7`:

```sh
set -eu
R=$(mktemp -d)
uv python install 3.12.9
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

export HF_HUB_OFFLINE=1
for run in greedy-primary greedy-repeat; do
  "$R/hf/bin/python" scripts/capture_upstream_answers.py "$R/upstream" "$R/$run.json"
done
cmp "$R/greedy-primary.json" "$R/greedy-repeat.json"
shasum -a 256 "$R"/greedy-*.json
```

The [capture script](../../scripts/capture_upstream_answers.py) uses the
phase-07 loader to check the snapshot hashes before executing its pinned code
offline. The output path must not exist. A successful command means a capture
was written, not that the answer passed; the verdicts above were reviewed from
the raw text and stop records.

The second capture started a fresh Python process, reloaded the model and
repeated all three requests on the same machine. `cmp` exited 0; both JSON files
had SHA-256 `9bb090b05e961b5458589627e6ee6a615f071b4e56ee358366fdd84c88cf92ee`,
so only one copy is retained. On another host, machine metadata may differ even
when IDs match. This verifies these three greedy streams and this call schedule,
not sampled decoding, other prefill partitions, cross-machine repeatability, or
generation near the 2,048-token limit.

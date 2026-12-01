"""Freeze same-schedule upstream scores and observe the local/global KV boundary."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from check_upstream_reference import PINS, PROMPTS, VALID_VOCAB, load_upstream


def schedules():
    prompt = json.loads(PROMPTS.read_text())['cases'][0]['input_ids']
    stream = (prompt * 24)[:1026] + [100] * 1022
    for length, updates in ((1, 3), (7, 1), (1023, 3), (1026, 0), (2047, 1)):
        yield length, [stream[:length], *([tok] for tok in stream[length:length + updates])]


def capture(snapshot, samples=None):
    import torch
    import torch.nn.functional as F
    import transformers
    import numpy as np
    if (torch.__version__, transformers.__version__) != ('2.11.0', '5.6.2'):
        raise ValueError('Use the pinned upstream runtime')
    torch.set_num_threads(4)
    model = load_upstream(snapshot)
    sdpa = F.scaled_dot_product_attention
    rows = []
    if samples:
        samples.mkdir(exist_ok=False)
    with torch.inference_mode():
        for start, chunks in schedules():
            cache, ids = None, []
            for step, chunk in enumerate(chunks):
                ids.extend(chunk)
                case = f'p{start}_s{step}'
                geometry = []
                def observe(q, k, v, **kwargs):
                    layer = len(geometry)
                    local = layer not in model.config.global_layers
                    span = model.config.sliding_window
                    nq, nk = q.size(2), k.size(2)
                    if span != 1025 or nq != len(chunk) or nk != (min(len(ids), span) if local and step else len(ids)):
                        raise ValueError((layer, span, nq, nk, case))
                    mask = kwargs.get('attn_mask')
                    if mask is not None:
                        pos = torch.arange(nk-nq, nk)[:, None]
                        allowed = torch.arange(nk) <= pos
                        if local:
                            allowed &= torch.arange(nk) > pos-span
                        if mask.dtype != torch.bool or not torch.equal(mask[0, 0], allowed):
                            raise ValueError(f'Unexpected upstream mask at {case}/{layer}')
                    elif nq > 1 and (not kwargs['is_causal'] or local and nk > span):
                        raise ValueError(f'Missing upstream mask at {case}/{layer}')
                    geometry.append((('local' if local else 'global'), nk, 'explicit' if mask is not None else 'causal' if kwargs['is_causal'] else 'none'))
                    out = sdpa(q, k, v, **kwargs)
                    if samples and layer in (0, 3):
                        # Preserve selected real query rows and the complete keys/values.
                        # Gold comes from the full, unaltered query matrix, never a re-query.
                        pick = sorted({0, nq//2, nq-1, *(x for x in (511, 512, 1023, 1024, 1025) if x < nq)})
                        np.savez(samples/f'{case}_l{layer}.npz', indices=pick, length=nq,
                                 q=q[:, :, pick].float().numpy(), k=k[:, [0,-1]].float().numpy(),
                                 v=v[:, [0,-1]].float().numpy(), out=out[:, :, pick].float().numpy())
                    return out
                with patch.object(F, 'scaled_dot_product_attention', observe):
                    result = model(input_ids=torch.tensor([chunk]), past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache, scores = result.past_key_values, result.logits.flatten()
                if len(geometry) != 48 or scores.shape != (151680,) or scores.dtype != torch.float32 or not scores.isfinite().all():
                    raise ValueError(f'Incomplete reference at {case}')
                vals, ix = scores[:VALID_VOCAB].topk(2)
                rows.append(dict(case=case, query_length=len(chunk), context=len(ids),
                                 ids_sha256=hashlib.sha256(np.array(ids,dtype='<i4').tobytes()).hexdigest(),
                                 scores_sha256=hashlib.sha256(scores.numpy().tobytes()).hexdigest(),
                                 top1=int(ix[0]), margin=float(vals[0]-vals[1]),
                                 geometry=[dict(kind=kind, keys=nk, mask=mask, layers=count)
                                           for (kind,nk,mask),count in sorted(Counter(geometry).items())]))
                print(case, geometry[0], geometry[3], flush=True)
    return dict(revision=json.loads(PINS.read_text())['revision'], torch=torch.__version__,
                transformers=transformers.__version__, threads=torch.get_num_threads(), rows=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('snapshot', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--samples', type=Path)
    args = p.parse_args()
    result = capture(args.snapshot, args.samples)
    with args.output.open('x') as f:
        f.write(json.dumps(result, indent=2, allow_nan=False) + '\n')

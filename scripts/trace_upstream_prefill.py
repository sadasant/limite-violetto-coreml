"""Localize the phase-07 divergence on prompt 0, without modifying either model."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

from check_upstream_reference import PROMPTS, PINS, VALID_VOCAB, fixtures, load_upstream
from portable import model as historical


def digest(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def difference(a, b):
    if a.shape != b.shape or a.dtype != b.dtype or not (a.isfinite().all() and b.isfinite().all()):
        raise ValueError('Incompatible or nonfinite captures')
    return {'elements': a.numel(), 'unequal': (a != b).sum().item(),
            'max_abs': (a.float() - b.float()).abs().max().item(), 'byte_exact': digest(a) == digest(b)}


def upstream_trace(snapshot, ids):
    model = load_upstream(snapshot)
    tap = {}
    sdpa = F.scaled_dot_product_attention

    def traced(q, k, v, **kwargs):
        if 'attention' in tap:
            return sdpa(q, k, v, **kwargs)
        if kwargs != dict(attn_mask=None, dropout_p=0.0, scale=0.1, is_causal=True, enable_gqa=True):
            raise ValueError('Unexpected upstream first-layer attention policy')
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            y = sdpa(q, k, v, **kwargs)
        tap['kernel'] = [e.key for e in prof.key_averages() if '_scaled_dot_product' in e.key]
        for name, t in zip(('q', 'k', 'v', 'attention'), (q, k, v, y), strict=True):
            tap[name] = t.transpose(1, 2)
        return y

    def entry(_, args):
        tap['embedding_norm'] = args[0]

    def layer(module, _, out):
        tap[f'layer_{module.self_attn.layer_idx}'] = out[0]

    with ExitStack() as hooks:
        hooks.enter_context(model.model.layers[0].register_forward_pre_hook(entry))
        for block in model.model.layers:
            hooks.enter_context(block.register_forward_hook(layer))
        hooks.enter_context(patch.object(F, 'scaled_dot_product_attention', traced))
        tap['scores'] = model(input_ids=ids, use_cache=True, logits_to_keep=1).logits
    return tap


def native_sdpa(q, k, v, pos, window, scale, groups, minimum):
    # Only the measured short-prefill / single-token decode geometry. Do not
    # substitute this maskless call for chunked or sliding-window execution.
    nq, nk = q.size(1), k.size(1)
    if (nq != 1 and nq != nk) or not torch.equal(pos, torch.arange(nk-nq, nk)):
        raise ValueError('Not a fresh prefill or a single end-position decode')
    if window >= 0 and nk > window + 1:
        raise ValueError('This diagnostic does not implement sliding-window eviction')
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                          enable_gqa=True, scale=scale, is_causal=nq > 1).transpose(1, 2)


def split_attention(q, k, v, pos, window, scale, groups, minimum):
    # Single-key-block experiment: round unnormalized exponentials, but sum
    # their FP32 values. Ordinary Torch reductions, not a CPU kernel replica.
    if q.size(1) != k.size(1) or k.size(1) > 512:
        raise ValueError('Single-block prefill only')
    k, v = (t.repeat_interleave(groups, 2).float() for t in (k, v))
    dots = torch.einsum('bthd,bshd->bhts', q.float(), k) * scale
    masked = dots.masked_fill(~historical.attention_mask(pos, k.size(1), window), -torch.inf)
    e = (masked - masked.amax(-1, keepdim=True)).exp()
    product = e.bfloat16().float() @ v.transpose(1, 2)
    return (product * e.sum(-1, keepdim=True).reciprocal()).transpose(1, 2).bfloat16()


@torch.inference_mode()
def trace(snapshot):
    torch.set_num_threads(4)
    cases = json.loads(PROMPTS.read_text())['cases']
    ids = torch.tensor([cases[0]['input_ids']])
    baseline = {r['case']: r for r in json.loads(PINS.with_name('primary.json').read_text())['rows']}
    ref = upstream_trace(snapshot, ids)
    model = historical.load_model()
    old = historical.attend_min_rows
    result = {'prompt': cases[0]['messages'], 'input_ids': ids[0].tolist(), 'torch': torch.__version__,
              'torch_revision': torch.version.git_version, 'threads': torch.get_num_threads(),
              'upstream_score_sha256': digest(ref['scores']), 'upstream_kernel': ref['kernel'], 'runs': {}}
    if digest(ref['scores']) != baseline['prompt0_s0']['upstream_sha256']:
        raise ValueError('Upstream tracing did not reproduce the pinned score row')
    for mode in ('unchanged', 'native_first_layer', 'native_all_layers', 'split_all_layers'):
        tap = {}
        count = 0

        def attention(*args):
            nonlocal count
            op = old
            if mode == 'native_all_layers' or (mode == 'native_first_layer' and count == 0):
                op = native_sdpa
            elif mode == 'split_all_layers':
                op = split_attention
            y = op(*args)
            if count == 0:
                for name, t in zip(('q', 'k', 'v', 'attention'), (*args[:3], y), strict=True):
                    tap[name] = t
            count += 1
            return y

        with patch.object(historical, 'attend_min_rows', attention):
            h = model(ids, model.new_cache(), capture=tap.__setitem__)
            tap['scores'] = model.scores(h[:, -1:])
        if count != 48:
            raise ValueError('Incomplete decoder trace')
        layers = [difference(tap[f'layer_{i}'], ref[f'layer_{i}']) for i in range(count)]
        row = {name: difference(tap[name], ref[name]) for name in ('embedding_norm', 'q', 'k', 'v', 'attention')}
        row.update(layer0=layers[0], first_nonexact_layer=next((i for i, v in enumerate(layers) if not v['byte_exact']), None),
                   exact_layer_outputs=sum(v['byte_exact'] for v in layers), score_sha256=digest(tap['scores']),
                   scores=difference(tap['scores'][..., :VALID_VOCAB], ref['scores'][..., :VALID_VOCAB]))
        result['runs'][mode] = row
    if result['runs']['unchanged']['score_sha256'] != baseline['prompt0_s0']['portable_sha256']:
        raise ValueError('Historical tracing did not reproduce the pinned score row')

    # Controls outside the localization prompt: compare every complete raw
    # score vector to the *previously recorded* independent upstream hash.
    hashes = {}
    with patch.object(historical, 'attend_min_rows', native_sdpa):
        for name, chunks in fixtures():
            cache = model.new_cache()
            for i, chunk in enumerate(chunks):
                h = model(torch.tensor([chunk]), cache)
                hashes[f'{name}_s{i}'] = digest(model.scores(h[:, -1:]))
    if hashes.keys() != baseline.keys():
        raise ValueError('Different fixtures from the original gate')
    result['native_score_hashes'] = hashes
    result['native_exact_vectors'] = sum(v == baseline[k]['upstream_sha256'] for k, v in hashes.items())
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('snapshot', type=Path)
    p.add_argument('report', type=Path)
    args = p.parse_args()
    result = trace(args.snapshot)
    with args.report.open('x') as f:
        f.write(json.dumps(result, indent=2) + '\n')
    for name, row in result['runs'].items():
        print(name, 'exact layers:', row['exact_layer_outputs'], 'max score error:', row['scores']['max_abs'])
    print('Native exact vectors:', result['native_exact_vectors'], '/', len(result['native_score_hashes']))

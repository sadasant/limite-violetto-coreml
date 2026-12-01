"""Screen native Core ML attention on complete frozen prompt/cache series."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from check_upstream_reference import PINS, VALID_VOCAB, fixtures, load_upstream
from probe_release_attention import build, predict


MODE = 'ordered_flash_exp'


def screen(directory, snapshot, series):
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(4)
    reference = {r['case']: r for r in json.loads(PINS.with_name('primary.json').read_text())['rows']}
    sdpa = F.scaled_dot_product_attention
    model = load_upstream(snapshot)
    rows = []
    with torch.inference_mode():
        for name, chunks in series:
            ref_cache = cache = None
            nk = 0
            for step, chunk in enumerate(chunks):
                nq = len(chunk)
                nk += nq
                key = f'{name}_s{step}'
                ids = torch.tensor([chunk])
                def run(state):
                    result = model(input_ids=ids, past_key_values=state, use_cache=True, logits_to_keep=1)
                    return result.logits.flatten(), result.past_key_values
                want, ref_cache = run(ref_cache)
                digest = hashlib.sha256(want.numpy().tobytes()).hexdigest()
                if digest != reference[key]['upstream_sha256']:
                    raise ValueError(f'Upstream did not reproduce {key}')
                differences = []
                def replace(q, k, v, **kwargs):
                    if kwargs.pop('attn_mask', None) is not None or kwargs != dict(dropout_p=0., scale=0.1, is_causal=nq>1, enable_gqa=True):
                        raise ValueError(f'Unsupported mask or attention policy: {kwargs}')
                    out = predict(directory/f'{nq}x{nk}', MODE, q, k, v, lengths=(nq, nk))
                    upstream = sdpa(q, k, v, **kwargs)
                    differences.append(int((out != upstream).sum()))
                    return out
                with patch.object(F, 'scaled_dot_product_attention', replace):
                    actual, cache = run(cache)
                if len(differences) != 48 or actual.shape != want.shape or not actual.isfinite().all():
                    raise ValueError(f'Invalid score test at {key}')
                delta = (actual[:VALID_VOCAB] - want[:VALID_VOCAB]).abs()
                top = int(actual[:VALID_VOCAB].argmax())
                row = dict(case=key, queries=nq, keys=nk, calls=len(differences),
                           attention_differences= {i: n for i, n in enumerate(differences) if n},
                           sha256=hashlib.sha256(actual.numpy().tobytes()).hexdigest(), upstream_sha256=digest,
                           max_abs=float(delta.max()), above_limit=int((delta > 0.04).sum()), top1=top,
                           passed=float(delta.max()) <= 0.04 and (top == reference[key]['upstream_top1'] or reference[key]['upstream_margin'] <= 0.08))
                rows.append(row)
                print(key, row['max_abs'], 'pass' if row['passed'] else 'FAIL', flush=True)
    return dict(passed=all(r['passed'] for r in rows), rows=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['build', 'screen'])
    p.add_argument('directory', type=Path)
    p.add_argument('--series', nargs='+', required=True, choices=['prompt0', 'prompt1', 'prompt2', 'p32', 'p128', 'p512'])
    p.add_argument('--separate-merge', action='store_true', help='Build the control with native exp and separate multiply/add between tiles')
    p.add_argument('--snapshot', type=Path)
    p.add_argument('--report', type=Path)
    a = p.parse_args()
    series = [(n, c) for n, c in fixtures() if n in a.series]
    if a.command == 'build':
        for _, chunks in series:
            nk = 0
            for chunk in chunks:
                nq = len(chunk)
                nk += nq
                build(a.directory/f'{nq}x{nk}', (MODE,), nq=nq, nk=nk, compensated_merge=not a.separate_merge)
    else:
        if a.separate_merge:
            p.error('--separate-merge applies to build; screen takes the graphs in directory')
        if not a.snapshot or not a.report:
            p.error('screen requires --snapshot and --report')
        result = screen(a.directory, a.snapshot, series)
        with a.report.open('x') as f:
            f.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
        raise SystemExit(0 if result['passed'] else 1)

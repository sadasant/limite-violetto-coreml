"""Check native tiled attention on real rows or across all layers and scores."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from check_release_boundaries import schedules
from check_upstream_reference import VALID_VOCAB, load_upstream


@contextmanager
def runner(directory):
    with subprocess.Popen([directory/'replay-tiles', directory], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        def predict(q, k, v, positions, local, layer=None):
            with TemporaryDirectory() as tmp:
                io = Path(tmp)
                for name, a in [('q', q), ('k', k), ('v', v)]:
                    a.tofile(io/name)
                if layer is None:
                    np.array(positions, dtype='<i4').tofile(io/'positions')
                else:
                    np.array(layer, dtype='<i4').tofile(io/'layer')
                if local:
                    (io/'local').touch()
                proc.stdin.write(tmp + '\n')
                proc.stdin.flush()
                if proc.stdout.readline().strip() != 'ok':
                    raise RuntimeError('Native predictor did not complete')
                return np.fromfile(io/'out', dtype='<f4').reshape(q.shape)
        try:
            yield predict
        finally:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError('Native predictor failed')


def samples(predict, directory):
    rows = []
    for file in sorted(directory.glob('*.npz')):
        with np.load(file) as t:
            nk = t['k'].shape[2]
            got = predict(t['q'], t['k'], t['v'], t['indices'] + nk - int(t['length']), file.stem.endswith('l0'))
            mismatch = np.argwhere(got != t['out'])
            rows.append(dict(case=file.stem, elements=got.size, unequal=len(mismatch), first=mismatch[:1].tolist()))
    if not rows:
        raise ValueError('No samples')
    return dict(passed=not any(r['unequal'] for r in rows), rows=rows)


def screen(predict, snapshot, frozen, starts, swift_cache):
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(4)
    model = load_upstream(snapshot)
    sdpa = F.scaled_dot_product_attention
    refs = {r['case']:r for r in json.loads(frozen.read_text())['rows']}
    rows = []
    with torch.inference_mode():
        for n, chunks in schedules():
            if n not in starts:
                continue
            state = reference = None
            for step, chunk in enumerate(chunks):
                case = f'p{n}_s{step}'
                def run(cache):
                    out = model(input_ids=torch.tensor([chunk]), past_key_values=cache, use_cache=True, logits_to_keep=1)
                    return out.logits.flatten(), out.past_key_values
                want, reference = run(reference)
                def digest(t): return hashlib.sha256(t.numpy().tobytes()).hexdigest()
                if digest(want) != refs[case]['scores_sha256']:
                    raise ValueError(f'Upstream did not reproduce {case}')
                diffs = []
                def replace(q, k, v, **kw):
                    local = len(diffs) not in model.config.global_layers
                    nq, nk = q.size(2), k.size(2)
                    # Explicit masks in pinned Transformers expand the two KV heads to ten.
                    first = nk-nq if swift_cache else 0
                    arr = predict(q.float().numpy(), k[:, [0,-1], first:].float().numpy(), v[:, [0,-1], first:].float().numpy(),
                                  range(nk-nq, nk), local, (len(diffs), refs[case]['context'] - nq) if swift_cache else None)
                    y = torch.from_numpy(arr).bfloat16()
                    diffs.append(int((y != sdpa(q,k,v,**kw)).sum()))
                    return y
                with patch.object(F, 'scaled_dot_product_attention', replace):
                    got, state = run(state)
                if len(diffs) != 48 or got.shape != want.shape or not got.isfinite().all():
                    raise ValueError(f'Invalid run: {case}')
                delta = (got[:VALID_VOCAB] - want[:VALID_VOCAB]).abs()
                top = int(got[:VALID_VOCAB].argmax())
                rows.append(dict(case=case, calls=len(diffs), attention_differences={i:d for i,d in enumerate(diffs) if d},
                                 scores_sha256=digest(got), upstream_sha256=digest(want), top1=top, max_abs=float(delta.max()),
                                 above_limit=int((delta>.04).sum()), passed=float(delta.max()) <= .04 and
                                 (top == refs[case]['top1'] or refs[case]['margin'] <= .08)))
                print(case, rows[-1], flush=True)
    return dict(cache='swift' if swift_cache else 'transformers', passed=all(r['passed'] for r in rows), rows=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('report', type=Path)
    c = p.add_subparsers(dest='mode', required=True)
    c.add_parser('samples').add_argument('samples', type=Path)
    s = c.add_parser('screen')
    s.add_argument('snapshot', type=Path)
    s.add_argument('frozen', type=Path)
    s.add_argument('--starts', type=int, nargs='+', choices=[n for n,_ in schedules()], required=True)
    s.add_argument('--swift-cache', action='store_true', help='Supply only current K/V and carry state in Swift')
    a = p.parse_args()
    with runner(a.directory) as predictor:
        result = samples(predictor, a.samples) if a.mode == 'samples' else screen(predictor, a.snapshot, a.frozen, a.starts, a.swift_cache)
    with a.report.open('x') as f:
        f.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
    raise SystemExit(0 if result['passed'] else 1)

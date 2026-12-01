"""Compare two call schedules in unmodified pinned upstream; no Core ML involved."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from check_upstream_reference import PINS, ROOT, VALID_VOCAB, fixtures, load_upstream


@torch.inference_mode()
def compare(snapshot):
    torch.set_num_threads(4)
    model = load_upstream(snapshot)
    pins = {r['case']: r['upstream_sha256'] for r in json.loads(PINS.with_name('primary.json').read_text())['rows']}
    series = {n: chunks for n, chunks in fixtures() if n == 'p32'}
    archived = json.loads((ROOT/'evidence/03b-cache/cpu-partitions-v3.json').read_text())
    for case in archived['cases']:
        if case['name'] in ('tiny_33', 'irregular_127'):
            chunks, start = [], 0
            for size in case['partitions']:
                chunks.append(case['input_ids'][0][start:start+size])
                start += size
            assert start == len(case['input_ids'][0])
            series[case['name']] = chunks

    rows = []
    for name, chunks in series.items():
        ids, cache = [], None
        for step, chunk in enumerate(chunks):
            ids.extend(chunk)
            # A fresh request and the actual continued request differ only in how
            # they received exactly these token IDs. Neither resamples a token.
            def run(tokens, state):
                out = model(input_ids=torch.tensor([tokens]), past_key_values=state, use_cache=True, logits_to_keep=1)
                row = out.logits.flatten()
                if row.dtype != torch.float32 or row.shape != (151680,) or not row.isfinite().all():
                    raise ValueError('Invalid score vector')
                return row, out.past_key_values
            full, _ = run(ids, None)
            cached, cache = run(chunk, cache)
            full_sha, cached_sha = (hashlib.sha256(t.numpy().tobytes()).hexdigest() for t in (full, cached))
            key = f'{name}_s{step}'
            if key in pins and pins[key] != cached_sha:
                raise ValueError(f'Continued upstream did not reproduce {key}')
            delta = (full[:VALID_VOCAB] - cached[:VALID_VOCAB]).abs()
            i = int(delta.argmax())
            rows.append(dict(series=name, prefix=len(ids), chunk=len(chunk), full_sha256=full_sha, cached_sha256=cached_sha,
                             token_at_max=i, full_score=float(full[i]), cached_score=float(cached[i]), max_abs=float(delta[i]),
                             disjoint_intervals=int((delta > 2*0.04).sum()), full_top1=int(full[:VALID_VOCAB].argmax()),
                             cached_top1=int(cached[:VALID_VOCAB].argmax())))
    return dict(torch=torch.__version__, threads=torch.get_num_threads(), tolerance=0.04, rows=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('snapshot', type=Path)
    p.add_argument('report', type=Path)
    a = p.parse_args()
    result = compare(a.snapshot)
    with a.report.open('x') as f:
        f.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
    failures = sum(bool(r['disjoint_intervals']) for r in result['rows'])
    print(f'{failures}/{len(result["rows"])} endpoints have disjoint acceptance intervals')
    raise SystemExit(1 if failures else 0)

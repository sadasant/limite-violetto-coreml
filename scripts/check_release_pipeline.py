"""Compare tokens-in Swift inference with the same call schedule in upstream Transformers."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from check_release_boundaries import schedules
from check_upstream_reference import PINS, VALID_VOCAB, fixtures, load_upstream


def suite():
    for name, chunks in fixtures():
        if name.startswith('prompt'):
            chunks = chunks + [[151665]]  # upstream winner for all three prefills
        yield name, chunks
    for n, chunks in schedules():
        yield f'p{n}', chunks
    # Same inputs through the first unequal generated ID, not a second prefill
    # of the concatenated history. The 234th prediction is at index 233.
    fixture = PINS.parent.parent/'09-generation-reference/greedy-primary.json'
    quadratic = next(c for c in json.loads(fixture.read_text())['cases'] if c['case'] == 'prompt1')
    yield 'quadratic233', [quadratic['prompt_ids']] + [[t] for t in quadratic['generated_ids'][:233]]


def reference(args):
    import torch
    torch.set_num_threads(4)
    model = load_upstream(args.snapshot)
    hashes = {r['case']: r['upstream_sha256'] for r in json.loads(PINS.with_name('primary.json').read_text())['rows']}
    bounds = PINS.parent.parent/'10-mac-pipeline/upstream-boundaries.json'
    hashes.update({r['case']:r['scores_sha256'] for r in json.loads(bounds.read_text())['rows']})
    hashes['quadratic233_s0'] = hashes['prompt1_s0']
    hashes['quadratic233_s233'] = '74abfb50ca57f5d9d19af3db5a990bd9799023cffea93b4f27f10b8a073a6080'
    args.directory.mkdir(exist_ok=False)
    series = [dict(name=name, chunks=chunks) for name, chunks in suite() if name in args.series]
    (args.directory/'inputs.json').write_text(json.dumps(series) + '\n')
    with torch.inference_mode():
        with model.model.layers[3].register_forward_hook(lambda mod, inputs, result: hidden.append(result[0])):
            for s in series:
                state = None
                for i, chunk in enumerate(s['chunks']):
                    hidden = []
                    name = f'{s["name"]}_s{i}'
                    r = model(input_ids=torch.tensor([chunk]), past_key_values=state, use_cache=True, logits_to_keep=1)
                    state, scores = r.past_key_values, r.logits.flatten().numpy()
                    if name in hashes and hashlib.sha256(scores.tobytes()).hexdigest() != hashes[name]:
                        raise ValueError(f'Upstream failed to reproduce {name}')
                    if len(hidden) != 1 or hidden[0].shape != (1,len(chunk),1280):
                        raise ValueError('Unexpected fourth-layer output')
                    hidden[0].float().numpy().tofile(args.directory/(name+'.4'))
                    scores.tofile(args.directory/(name+'.48'))
                print(s['name'], flush=True)


def compare(args):
    rows = []
    series = json.loads((args.directory/'inputs.json').read_text())
    errors = [] if series else ['No series in inputs.json']
    for s in series:
        if not s['chunks']:
            errors.append(f"Series {s['name']} has no chunks")
        for i, chunk in enumerate(s['chunks']):
            name = f'{s["name"]}_s{i}'
            actual = np.fromfile(args.native/name, dtype='<f4')
            gold = np.fromfile(args.directory/(name+f'.{args.layers}'), dtype='<f4')
            if actual.shape != gold.shape or gold.size != (len(chunk)*1280 if args.layers == 4 else 151680):
                raise ValueError(f'Unexpected shape at {name}')
            if not (np.isfinite(actual).all() and np.isfinite(gold).all()):
                raise ValueError(f'Nonfinite output at {name}')
            row = dict(case=name, sha256=hashlib.sha256(actual.tobytes()).hexdigest(), upstream_sha256=hashlib.sha256(gold.tobytes()).hexdigest())
            if args.layers == 48:
                actual, gold = actual[:VALID_VOCAB], gold[:VALID_VOCAB]
            delta = np.abs(actual - gold)
            row.update(max_abs=float(delta.max()), unequal=int(np.count_nonzero(delta)))
            if args.layers == 4:
                row['passed'] = row['unequal'] == 0
            else:
                top, ref = int(actual.argmax()), int(gold.argmax())
                margin = float(gold[ref] - np.partition(gold,-2)[-2])
                row.update(top1=top, upstream_top1=ref, margin=margin, above_limit=int(np.sum(delta>.04)),
                           passed=row['max_abs'] <= .04 and (margin <= .08 or top == ref))
            rows.append(row)
    passed = not errors and all(r['passed'] for r in rows)
    report = dict(layers=args.layers, passed=passed, rows=rows)
    if errors:
        report['errors'] = errors
        print(*errors, sep='\n', file=sys.stderr)
    with args.report.open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')
    if rows:
        print(f"{sum(r['passed'] for r in rows)}/{len(rows)} score vectors passed")
    return passed


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    r = sub.add_parser('reference')
    r.add_argument('snapshot', type=Path)
    r.add_argument('directory', type=Path)
    r.add_argument('--series', nargs='+', choices=[n for n,_ in suite()], required=True)
    c = sub.add_parser('compare')
    c.add_argument('directory', type=Path)
    c.add_argument('native', type=Path)
    c.add_argument('layers', type=int, choices=(4,48))
    c.add_argument('report', type=Path)
    args = p.parse_args()
    if args.command == 'reference': reference(args)
    else: raise SystemExit(0 if compare(args) else 1)

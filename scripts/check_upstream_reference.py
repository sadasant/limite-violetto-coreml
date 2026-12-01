"""Capture fixed Violetto CPU scores in isolated runtimes, then compare them."""
import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PILOT = ROOT / 'evidence/05-practical/torch-pilot-1/results.json'
PROMPTS = ROOT / 'evidence/01-reference/local-input-validation.json'
PINS = ROOT / 'evidence/07-upstream-reference/snapshot.json'
VALID_VOCAB = 151667


def fixtures():
    pilot = json.loads(PILOT.read_text())
    stream = pilot['stream_ids']
    for trial in pilot['trials']:
        if trial['repeat'] == 0:
            n = trial['prefix_length']
            yield f'p{n}', [stream[:n]] + [[stream[n+i]] for i in range(8)]
    for i, case in enumerate(json.loads(PROMPTS.read_text())['cases']):
        yield f'prompt{i}', [case['input_ids']]


def load_upstream(snapshot):
    from transformers import AutoModelForCausalLM

    for name, digest in json.loads(PINS.read_text())['sha256'].items():
        with (snapshot / name).open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != digest:
                raise ValueError(f'Unverified upstream file: {name}')
    model, loading_info = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=True,
        dtype='auto', attn_implementation='sdpa', output_loading_info=True,
    )
    if any(loading_info.values()):
        raise ValueError(f'Incomplete upstream checkpoint load: {loading_info}')
    return model.eval()


def capture(backend, output, snapshot):
    import torch
    import transformers
    from transformers import AutoTokenizer

    torch.set_num_threads(4)
    if backend == 'upstream':
        model = load_upstream(snapshot)
        tokenizer = AutoTokenizer.from_pretrained(snapshot, config=model.config, local_files_only=True)
    else:
        from portable.model import load_model
        from portable.generate import tokenizer as load_tokenizer
        model = load_model('cpu')
        tokenizer = load_tokenizer()

    for case in json.loads(PROMPTS.read_text())['cases']:
        ids = tokenizer.apply_chat_template(case['messages'], add_generation_prompt=True,
                                            tokenize=True, return_tensors='pt', return_dict=True)
        if ids['input_ids'].tolist() != [case['input_ids']]:
            raise ValueError('Chat template/tokenizer changed the input IDs')

    scores = {}
    with torch.inference_mode():
        for name, chunks in fixtures():
            cache = None if backend == 'upstream' else model.new_cache()
            for i, chunk in enumerate(chunks):
                ids = torch.tensor([chunk])
                if backend == 'upstream':
                    result = model(input_ids=ids, use_cache=True, past_key_values=cache, logits_to_keep=1)
                    cache, row = result.past_key_values, result.logits
                else:
                    row = model.scores(model(ids, cache)[:, -1:])
                if row.shape != (1, 1, 151680) or row.dtype != torch.float32 or not row.isfinite().all():
                    raise ValueError(f'Invalid score row at {name}/{i}')
                scores[f'{name}_s{i}'] = row.flatten().numpy().copy()
            print(name, 'captured', flush=True)
    with output.open('xb') as f:
        np.savez(f, **scores)
    print(platform.platform(), platform.python_version(), backend, 'torch', torch.__version__,
          'transformers', transformers.__version__, 'EOS', model.config.eos_token_id)


def compare(upstream, portable, report):
    archive = {f"p{t['prefix_length']}_s{s['step']}": s['scores_sha256']
               for t in json.loads(PILOT.read_text())['trials'] if t['repeat'] == 0 for s in t['steps']}
    expected = {f'{name}_s{i}' for name, chunks in fixtures() for i in range(len(chunks))}
    rows = []
    with np.load(upstream) as ref, np.load(portable) as candidate:
        if set(ref.files) != expected or set(candidate.files) != expected:
            raise ValueError('Missing or unexpected capture rows')
        for key in ref.files:
            a, b = ref[key], candidate[key]
            for v in (a, b):
                if v.dtype != np.float32 or v.shape != (151680,) or not np.isfinite(v).all():
                    raise ValueError(f'Invalid score row at {key}')
            ah, bh = (hashlib.sha256(v.tobytes()).hexdigest() for v in (a, b))
            a, b = a[:VALID_VOCAB], b[:VALID_VOCAB]
            pos = int(np.argmax(np.abs(a - b)))
            delta = float(abs(a[pos] - b[pos]))
            top, other = int(a.argmax()), int(b.argmax())
            margin = float(a[top] - np.partition(a, -2)[-2])
            rows.append(dict(case=key, max_abs=delta, token_at_max=pos,
                             upstream_score=float(a[pos]), portable_score=float(b[pos]),
                             upstream_top1=top, portable_top1=other, upstream_margin=margin,
                             upstream_sha256=ah, portable_sha256=bh,
                             archived_portable_exact=(bh == archive[key]) if key in archive else None,
                             passed=delta <= 0.04 and (top == other or margin <= 0.08)))
    result = dict(passed=all(r['passed'] for r in rows), rows=rows)
    with report.open('x') as f:
        f.write(json.dumps(result, indent=2) + '\n')
    print(f"{sum(r['passed'] for r in rows)}/{len(rows)} pass; "
          f"{sum(r['archived_portable_exact'] is True for r in rows)}/{len(archive)} archive hashes match")
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    c = commands.add_parser('capture')
    c.add_argument('backend', choices=['portable', 'upstream'])
    c.add_argument('output', type=Path)
    c.add_argument('--snapshot', type=Path, help='directory with the pinned upstream files')
    c = commands.add_parser('compare')
    for arg in ('upstream', 'portable', 'report'):
        c.add_argument(arg, type=Path)
    args = parser.parse_args()
    if args.command == 'compare':
        sys.exit(compare(args.upstream, args.portable, args.report))
    if args.backend == 'upstream' and args.snapshot is None:
        parser.error('upstream capture requires --snapshot')
    capture(args.backend, args.output, args.snapshot)

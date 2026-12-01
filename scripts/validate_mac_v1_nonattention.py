"""Replay isolated Mac v1 components with real pinned Transformers CPU boundaries."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
import transformers

from check_upstream_reference import PINS, ROOT, VALID_VOCAB, load_upstream
from check_release_pipeline import suite


def write_case(root, phase, component, inputs, outputs):
    # Mirror the native projection batch width without partitioning upstream attention.
    n = next(iter(inputs.values())).shape[1]
    if n > 64:
        for start in range(0, n, 64):
            write_case(root, f'{phase}-{start}', component,
                       {k: v[:, start:start+64] for k, v in inputs.items()},
                       {k: v[:, start:start+64] for k, v in outputs.items()})
        return
    path = root / phase / component
    path.mkdir(parents=True)
    spec = {}
    for key, prefix, tensors in (('inputs', 'input', inputs), ('outputs', 'expected', outputs)):
        spec[key] = []
        for name, tensor in tensors.items():
            t = tensor.to(torch.int32 if name == 'ids' else torch.float32).contiguous().numpy()
            t.tofile(path / f'{prefix}-{name}.bin')
            spec[key].append(dict(name=name, shape=list(t.shape), dtype=t.dtype.name))
    (path / 'case.json').write_text(json.dumps(spec) + '\n')


@torch.inference_mode()
def capture(snapshot, work, layers, series='prompt0'):
    torch.set_num_threads(4)
    if (torch.__version__, transformers.__version__) != ('2.11.0', '5.6.2'):
        raise ValueError('Capture requires the phase-07 Torch and Transformers versions')
    model = load_upstream(snapshot)
    original_sdpa = F.scaled_dot_product_attention
    phase = 'prefill'
    active = None
    at_layer = {}
    projected = {}
    history = {}
    final_hidden = None
    final_after_inputs = None

    def enter(layer, args):
        nonlocal active
        i = layer.self_attn.layer_idx
        if i in layers:
            active = i
            at_layer[i] = args

    def leave(layer, _, output):
        nonlocal active, final_after_inputs
        i = layer.self_attn.layer_idx
        if i + 1 in model.model.retained_taps:
            history[i + 1] = output[0]
        if i not in layers:
            return
        attention = layer.self_attn
        x, attn_input, ve, cos, sin, *_, residual = at_layer.pop(i)
        q, k, v, raw_attention = projected.pop(i)
        args = dict(x=x)
        if attention.has_ve:
            args['ve'] = ve
        if attention.applies_rope:
            args.update(cos=cos, sin=sin)
        taps = model.config.tap_indices(i)
        outputs = dict(q=q, k=k, v=v, attn_input=attn_input)
        if taps is not None:
            assert taps[0] == 0 and taps[2] == i
            args.update(tap0=history[0], tap_other=history[taps[1]])
            outputs['residual'] = residual
        else:
            assert residual is x
        write_case(work, phase, f'before_attention_{i:02d}', args, outputs)
        after_inputs = dict(attention=raw_attention, v=v, attn_input=attn_input, residual=residual)
        if i == len(model.model.layers) - 1:
            final_after_inputs = after_inputs
        else:
            write_case(work, phase, f'after_attention_{i:02d}', after_inputs, dict(y=output[0]))
        if i == 0:
            history[0] = x
            write_case(work, phase, 'embedding', dict(ids=ids), dict(x=x, ve=ve))
        active = None

    def trace_sdpa(q, k, v, *args, **kwargs):
        y = original_sdpa(q, k, v, *args, **kwargs)
        if active is not None:
            t = q.shape[2]
            assert active not in projected and k.shape[2] == v.shape[2] == len(chunks[0]) + (phase == 'decode')
            projected[active] = tuple(a[:, :, -t:, :].transpose(1, 2) for a in (q, k, v, y))
        return y

    def save_final(_, __, output):
        nonlocal final_hidden
        final_hidden = output[:, -1:]
        if final_after_inputs is not None:
            write_case(work, phase, f'after_attention_{len(model.model.layers) - 1:02d}',
                       final_after_inputs, dict(y=output))

    chunks = dict(suite())[series]
    ids = torch.tensor([chunks[0]])
    pins = json.loads(PINS.with_name('primary.json').read_text())['rows']
    expected = next(r['upstream_sha256'] for r in pins if r['case'] == series + '_s0')
    score_hashes = {}
    with ExitStack() as hooks:
        hooks.enter_context(patch.object(F, 'scaled_dot_product_attention', trace_sdpa))
        hooks.enter_context(model.model.norm.register_forward_hook(save_final))
        for layer in model.model.layers:
            hooks.enter_context(layer.register_forward_pre_hook(enter))
            hooks.enter_context(layer.register_forward_hook(leave))
        cache = None
        for phase in ('prefill', 'decode'):
            row = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
            write_case(work, phase, 'head', dict(x=final_hidden), dict(scores=row.logits))
            score_hashes[phase] = hashlib.sha256(row.logits.contiguous().numpy().tobytes()).hexdigest()
            cache = row.past_key_values
            if phase == 'prefill':
                if score_hashes[phase] != expected:
                    raise ValueError('Prompt does not reproduce the phase-07 upstream CPU reference')
                ids = torch.tensor([chunks[1]])
    return dict(series=series, prefill_ids=chunks[0], decode_id=ids.item(),
                upstream_score_sha256=score_hashes, torch=torch.__version__, torch_revision=torch.version.git_version,
                transformers=transformers.__version__, python=platform.python_version(), platform=platform.platform(),
                torch_threads=torch.get_num_threads(), snapshot_revision=json.loads(PINS.read_text())['revision'])


def compare_case(case):
    rows = {}
    for tensor in json.loads((case / 'case.json').read_text())['outputs']:
        name = tensor['name']
        ref, actual = (np.fromfile(case / f'{key}-{name}.bin', '<f4').reshape(tensor['shape'])
                       for key in ('expected', 'actual'))
        if not (np.isfinite(ref).all() and np.isfinite(actual).all()):
            raise ValueError(f'Nonfinite output for {case}/{name}')
        valid_ref, valid_actual = (ref.ravel(), actual.ravel())
        if name == 'scores':
            valid_ref, valid_actual = valid_ref[:VALID_VOCAB], valid_actual[:VALID_VOCAB]
        delta = np.abs(valid_ref - valid_actual)
        row = dict(elements=delta.size, unequal=int(np.count_nonzero(delta)), max_abs=float(delta.max()),
                   rmse=float(np.sqrt(np.mean(delta.astype('float64') ** 2))),
                   expected_sha256=hashlib.sha256(ref.tobytes()).hexdigest(),
                   actual_sha256=hashlib.sha256(actual.tobytes()).hexdigest())
        if name == 'scores':
            top = np.argsort(valid_ref)[-2:]
            margin = float(valid_ref[top[-1]] - valid_ref[top[-2]])
            row.update(expected_top1=int(top[-1]), actual_top1=int(valid_actual.argmax()), margin=margin,
                       above_0_04=int(np.count_nonzero(delta > 0.04)))
            row['pass'] = row['max_abs'] <= 0.04 and (margin <= 0.08 or row['expected_top1'] == row['actual_top1'])
        else:
            # Test value equality (signed zeros are interchangeable), not a tolerance fitted to this graph.
            row['pass'] = row['unequal'] == 0
        rows[name] = row
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('snapshot', type=Path)
    p.add_argument('packages', type=Path)
    p.add_argument('work', type=Path, help='new work directory for captures, compiled models and results.json')
    p.add_argument('components', nargs='*', help='optional named components; default checks layers 0–3, embedding and head')
    p.add_argument('--series', choices=('prompt0','prompt1','prompt2','p32','p128','p512'), default='prompt0')
    args = p.parse_args()
    args.work, args.packages = args.work.resolve(), args.packages.resolve()
    args.work.mkdir(parents=True)
    components = args.components or ['embedding', 'head', *(
        f'{stage}_{i:02d}' for i in range(4) for stage in ('before_attention', 'after_attention'))]
    layers = sorted({0} | {int(name.rsplit('_', 1)[1]) for name in components if '_attention_' in name})
    if any(i not in range(48) for i in layers):
        p.error('Expected a decoder layer index between 0 and 47')
    report = dict(reference=capture(args.snapshot.resolve(), args.work, layers, args.series), compute_units='cpuOnly',
                  scope='isolated; every input from pinned upstream, not from the previous Core ML component', rows={})
    replayer = args.work / 'replay'
    subprocess.run(['xcrun', 'swiftc', '-O', str(ROOT / 'scripts/validate_mac_v1_nonattention.swift'),
                    '-o', str(replayer)], check=True)
    for name in components:
        subprocess.run(['xcrun', 'coremlcompiler', 'compile', str(args.packages / f'{name}.mlpackage'),
                        str(args.work)], check=True)
        cases = [p / name for p in sorted(args.work.glob('prefill*')) if (p / name).is_dir()]
        cases.append(args.work / 'decode' / name)
        subprocess.run([str(replayer.resolve()), str(args.work / f'{name}.mlmodelc'), *map(str, cases)], check=True)
        report['rows'][name] = {case.parent.name: compare_case(case) for case in cases}
        print(name, {phase: {k: (v['unequal'], v['max_abs']) for k, v in rows.items()}
                     for phase, rows in report['rows'][name].items()}, flush=True)
    report['pass'] = all(v['pass'] for r in report['rows'].values() for s in r.values() for v in s.values())
    (args.work / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
    return 0 if report['pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())

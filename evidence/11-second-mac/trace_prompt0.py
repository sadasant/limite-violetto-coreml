"""Trace native stage boundaries without changing the gate's models or inputs.

Run with the pinned Python on the Mac from the repository root:
  python evidence/11-second-mac/trace_prompt0.py RUN_DIRECTORY
RUN_DIRECTORY is the fresh directory from the full gate, with candidate/model,
upstream, ref, and native. Creates RUN_DIRECTORY/trace and a boundary report.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from check_upstream_reference import PINS, load_upstream


def native_trace(run, work, inputs):
    # Keep the observer in a temporary copy; use the gate's compiled packages.
    sources = ROOT / 'Sources/ViolettoCoreML'
    pipeline = (sources / 'ViolettoPipeline.swift').read_text()
    pipeline = pipeline.replace('    private let rope: [Float]', '''    private let rope: [Float]
    static var traceDirectory: URL!
    private func capture(_ name: String, _ values: [Float]) throws {
        try values.withUnsafeBytes { try Data($0).write(
            to: Self.traceDirectory.appendingPathComponent(name), options: .withoutOverwriting) }
    }''')
    for anchor, prefix in (
        ('        var taps = [0:x]', '        try capture("embedding", x)\n'),
        ('                var y: [Float] = []', '''                try capture("layer_\\(i)_attn_input", gates)
                try capture("layer_\\(i)_q", q)
                try capture("layer_\\(i)_k", k)
                try capture("layer_\\(i)_v", v)
                try capture("layer_\\(i)_attention", output)
'''),
        ('            if i == 11 || i == 22', '            try capture("layer_\\(i)_y", x)\n'),
    ):
        if pipeline.count(anchor) != 1:
            raise ValueError(f'Unexpected Swift source at {anchor}')
        pipeline = pipeline.replace(anchor, prefix + anchor)
    (work / 'ViolettoPipeline.swift').write_text(pipeline)
    replay = (ROOT / 'scripts/run_release_pipeline.swift').read_text()
    anchor = '        let model = try ViolettoPipeline'
    if replay.count(anchor) != 1:
        raise ValueError('Unexpected Swift replay source')
    replay = replay.replace(anchor, '''        ViolettoPipeline.traceDirectory = URL(fileURLWithPath: argv[4])
        let start = ProcessInfo.processInfo.systemUptime
''' + anchor)
    anchor = '        let series = try JSONDecoder()'
    if replay.count(anchor) != 1:
        raise ValueError('Unexpected Swift replay input reader')
    replay = replay.replace(anchor, '''        print("model_init_seconds", ProcessInfo.processInfo.systemUptime - start)
''' + anchor)
    (work / 'Replay.swift').write_text(replay)
    subprocess.run(['xcrun', 'swiftc', '-O', sources / 'TiledAttention.swift',
                    work / 'ViolettoPipeline.swift', work / 'Replay.swift', '-o', work / 'replay'], check=True)
    (work / 'inputs.json').write_text(json.dumps([{'name': 'prompt0', 'chunks': [inputs]}]))
    with (work / 'native-run.txt').open('x') as log:
        subprocess.run(['/usr/bin/time', '-l', work / 'replay', run / 'candidate/model', '48',
                        work / 'inputs.json', work / 'native'], stdout=log, stderr=log, check=True)


def upstream_trace(run, ids):
    torch.set_num_threads(4)
    model = load_upstream(run / 'upstream')
    capture = {}
    sdpa = F.scaled_dot_product_attention
    i = 0

    def traced(q, k, v, *args, **kwargs):
        nonlocal i
        out = sdpa(q, k, v, *args, **kwargs)
        for name, value in zip(('q', 'k', 'v', 'attention'), (q, k, v, out), strict=True):
            capture[f'layer_{i}_{name}'] = value.transpose(1, 2)
        i += 1
        return out

    def layer_input(mod, args):
        idx = mod.self_attn.layer_idx
        if idx == 0:
            capture['embedding'] = args[0]
        capture[f'layer_{idx}_attn_input'] = args[1]

    def layer_output(mod, _, result):
        idx = mod.self_attn.layer_idx
        if idx != 47:
            capture[f'layer_{idx}_y'] = result[0]

    def final_norm(_, _args, result):
        capture['layer_47_y'] = result

    with torch.inference_mode(), ExitStack() as stack:
        for layer in model.model.layers:
            stack.enter_context(layer.register_forward_pre_hook(layer_input))
            stack.enter_context(layer.register_forward_hook(layer_output))
        stack.enter_context(model.model.norm.register_forward_hook(final_norm))
        stack.enter_context(patch.object(F, 'scaled_dot_product_attention', traced))
        scores = model(input_ids=torch.tensor([ids]), use_cache=True, logits_to_keep=1).logits
    if i != 48:
        raise ValueError(f'Expected one native SDPA call per layer; got {i}')
    capture['prompt0_s0'] = scores
    return capture


def digest(value):
    return hashlib.sha256(value).hexdigest()


def trace(run):
    ids, = next(s['chunks'][:1] for s in json.loads((run / 'ref/inputs.json').read_text())
                if s['name'] == 'prompt0')
    if len(ids) != 44:
        raise ValueError('Expected the 44-token prompt0')
    work = run / 'trace'
    work.mkdir()
    native_trace(run, work, ids)
    reference = upstream_trace(run, ids)
    scores = reference['prompt0_s0'].float().numpy().tobytes()
    native_scores = (work / 'native/prompt0_s0').read_bytes()
    pinned = next(r['upstream_sha256'] for r in json.loads(PINS.with_name('primary.json').read_text())['rows']
                  if r['case'] == 'prompt0_s0')
    if digest(scores) != pinned or scores != (run / 'ref/prompt0_s0.48').read_bytes():
        raise ValueError('Tracing changed upstream scores')
    if native_scores != (run / 'native/prompt0_s0').read_bytes():
        raise ValueError('Tracing changed native scores')

    names = ['embedding'] + [f'layer_{i}_{point}' for i in range(48) for point in
                             ('attn_input', 'q', 'k', 'v', 'attention', 'y')] + ['prompt0_s0']
    if set(names) != set(reference):
        raise ValueError('Missing upstream captures')
    rows = []
    for name in names:
        a = np.fromfile(work / 'native' / name, dtype='<f4')
        b = reference[name].float().contiguous().numpy().reshape(-1)
        if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError(f'Incompatible captures at {name}')
        row = dict(boundary=name, elements=b.size, unequal=int(np.count_nonzero(a != b)),
                   max_abs=float(np.abs(a-b).max()), sha256=digest(a.tobytes()), upstream_sha256=digest(b.tobytes()))
        if row['unequal']:
            j = int(np.abs(a-b).argmax())
            row.update(max_index=j, actual=float(a[j]), upstream=float(b[j]))
        rows.append(row)
    report = dict(first_nonexact=next(r for r in rows if r['sha256'] != r['upstream_sha256']), rows=rows)
    (work / 'boundaries.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['first_nonexact'], indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    trace(parser.parse_args().run.resolve())

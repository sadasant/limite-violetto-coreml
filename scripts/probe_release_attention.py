"""Test two native Core ML CPU attention graphs on the frozen 44-token release fixture."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from check_upstream_reference import PINS, PROMPTS, VALID_VOCAB, load_upstream


MODES = ('native', 'split')
Q = (1, 10, 44, 128)
KV = (1, 2, 44, 128)
FIXTURE_HASH = '2463ba52061aca7f8e2f37f55ba9223b985d9b864fccab15ec55e56d7e594e64'


def four_lane_dot(mb, q, k, *, keep_lanes=False):
    # BF16 inputs widened to FP32. Preserve the four partial sums and their
    # left-to-right final add in the pinned CPU no-downcast GEMM.
    blocks, tail = divmod(q.shape[-1], 4)
    if keep_lanes and (not blocks or tail):
        raise ValueError('Partial sums require whole groups of four')
    def split(x):
        if blocks + tail == 1:
            return [x]
        if not tail:
            return mb.split(x=x, axis=-1, num_splits=blocks)
        if not blocks:
            return mb.split(x=x, axis=-1, num_splits=tail)
        main, rest = mb.split(x=x, axis=-1, split_sizes=[4 * blocks, tail])
        return [*(mb.split(x=main, axis=-1, num_splits=blocks) if blocks > 1 else [main]),
                *(mb.split(x=rest, axis=-1, num_splits=tail) if tail > 1 else [rest])]
    q4, k4 = split(q), split(k)
    def term(a, b):
        return mb.mul(x=mb.expand_dims(x=a, axes=[-2]), y=mb.expand_dims(x=b, axes=[-3]))
    if not blocks:
        value = term(q4[0], k4[0])
        for a, b in zip(q4[1:], k4[1:], strict=True):
            value = mb.add(x=value, y=term(a, b))
        return mb.squeeze(x=value, axes=[-1])
    lanes = None
    for a, b in zip(q4[:blocks], k4[:blocks], strict=True):
        part = term(a, b)
        lanes = part if lanes is None else mb.add(x=lanes, y=part)
    if keep_lanes:
        return lanes
    a, b, c, d = mb.split(x=lanes, axis=-1, num_splits=4)
    for u, v in zip(q4[blocks:], k4[blocks:], strict=True):
        a = mb.add(x=a, y=term(u, v))
    return mb.squeeze(x=mb.add(x=mb.add(x=mb.add(x=a, y=b), y=c), y=d), axes=[-1])


def round_weights(mb, weights):
    # Finite-range BF16 rounding as in coreml_port.graphs.Q. For these weights
    # in [0,1], index paired exact powers of two, not reciprocals.
    safe = mb.maximum(x=weights, y=np.float32(2.0 ** -100))
    log2 = mb.mul(x=mb.log(x=safe, epsilon=0.0), y=np.float32(1 / np.log(2)))
    index = mb.cast(x=mb.clip(x=mb.add(x=mb.floor(x=log2), y=100.0), alpha=0.0, beta=100.0), dtype='int32')
    steps = np.arange(-107, -6, dtype=np.float32)
    up = mb.gather(x=np.exp2(-steps), indices=index)
    down = mb.gather(x=np.exp2(steps), indices=index)
    return mb.mul(x=mb.round(x=mb.mul(x=weights, y=up)), y=down)


def flash_weights(mb, centered):
    from flash_exp_mil import exponential
    n = centered.shape[-1]
    blocks, tail = divmod(n, 4)
    if blocks and tail:
        main, rest = mb.split(x=centered, axis=-1, split_sizes=[4*blocks, tail])
    else:
        main = rest = centered
    if blocks:
        main = exponential(mb, main)
        lanes, *more = mb.split(x=main, axis=-1, num_splits=blocks) if blocks > 1 else [main]
        for block in more:
            lanes = mb.add(x=lanes, y=block)
        a, b, c, d = mb.split(x=lanes, axis=-1, num_splits=4)
        total = mb.add(x=mb.add(x=a, y=c), y=mb.add(x=b, y=d))
    else:
        total = 0.
    if not tail:
        return main, total
    # Scalar libm exp after the last full vector; test ordinary MIL exp here.
    rest = mb.exp(x=rest)
    for scalar in ([rest] if tail == 1 else mb.split(x=rest, axis=-1, num_splits=tail)):
        total = mb.add(x=total, y=scalar)
    return mb.concat(values=[main, rest], axis=-1) if blocks else rest, total


def build(directory, modes=MODES, taps=False, nq=44, nk=44, compensated_merge=True):
    import coremltools as ct
    from coremltools.converters.mil.mil import Builder as mb

    directory.mkdir(parents=True, exist_ok=False)
    subprocess.run(['xcrun', 'swiftc', '-O', Path(__file__).with_name('replay_attention.swift'),
                    '-o', directory / 'replay'], check=True)
    if (nq, nk) != (44, 44) and modes != ('ordered_flash_exp',):
        raise ValueError('Historical probes are fixed at 44x44')
    if nq not in (1, nk) or not 8 <= nk <= 2048 or (nk > 512 and nq != 1):
        raise ValueError('Only unwindowed prefixes up to 512, or one-token decode up to 2048')
    allowed = np.tri(nq, nk, k=nk-nq, dtype=bool).reshape(1, 1, nq, nk)
    shapes = [(1, 10, nq, 128), (1, 2, nk, 128), (1, 2, nk, 128)]
    for mode in modes:
        @mb.program(input_specs=[mb.TensorSpec(shape=s) for s in shapes], opset_version=ct.target.macOS15)
        def graph(q, k, v):
            heads = np.arange(10, dtype=np.int32) // 5
            k = mb.gather(x=k, axis=1, indices=heads)
            v = mb.gather(x=v, axis=1, indices=heads)
            if mode == 'native':
                # MIL supplies its own 1/sqrt(head_dim) factor.
                q = mb.mul(x=q, y=np.float32(0.1 * np.sqrt(128)))
                return mb.scaled_dot_product_attention(query=q, key=k, value=v, attn_mask=allowed, name='attention')

            if nk > 512:
                # Flash attention carries an unnormalized product and denominator
                # across key tiles. Normalizing each tile independently is not equivalent.
                sizes = [512]*(nk//512) + ([nk%512] if nk%512 else [])
                peak = total = product = None
                trace = []
                for tile, (kt, vt) in enumerate(zip(mb.split(x=k, axis=2, split_sizes=sizes), mb.split(x=v, axis=2, split_sizes=sizes), strict=True)):
                    scaled = mb.mul(x=four_lane_dot(mb, q, kt), y=0.1)
                    high = mb.reduce_max(x=scaled, axes=[-1], keep_dims=True)
                    if peak is not None:
                        high = mb.maximum(x=high, y=peak)
                    w, t = flash_weights(mb, mb.sub(x=scaled, y=high))
                    pv = four_lane_dot(mb, round_weights(mb, w), mb.transpose(x=vt, perm=[0, 1, 3, 2]))
                    if taps:
                        for key, x in [('high', high), ('total', t), ('pv', pv), ('w', w)]:
                            trace.append(mb.identity(x=x, name=f'{key}{tile}'))
                    if peak is not None:
                        from flash_exp_mil import fused, sleef_exp
                        shift = mb.sub(x=peak, y=high)
                        adjust = sleef_exp(mb, shift) if compensated_merge else mb.exp(x=shift)
                        if taps:
                            trace.append(mb.identity(x=adjust, name=f'adjust{tile}'))
                        t = fused(mb, adjust, total, t) if compensated_merge else mb.add(x=t, y=mb.mul(x=total, y=adjust))
                        pv = mb.add(x=mb.mul(x=product, y=adjust), y=pv)
                    peak, total, product = high, t, pv
                inv = mb.inverse(x=total, epsilon=0.)
                output = mb.mul(x=product, y=inv, name='attention')
                if taps:
                    return (output, *trace, mb.identity(x=total, name='total'), mb.identity(x=product, name='product'), mb.identity(x=inv, name='reciprocal'))
                return output

            dot = mb.matmul(x=q, y=k, transpose_y=True) if mode == 'split' else four_lane_dot(mb, q, k)
            dots = mb.mul(x=dot, y=0.1)
            scores = mb.select(cond=allowed, a=dots, b=-np.float32(1e30))
            centered = mb.sub(x=scores, y=mb.reduce_max(x=scores, axes=[-1], keep_dims=True))
            if mode == 'ordered_flash_exp':
                weights, total = flash_weights(mb, centered)
            else:
                weights = mb.exp(x=centered)
            if mode == 'ordered_qk_pv_sum':
                # CPU flash adds consecutive vectors to four FP32 lanes. Masked
                # keys have exp=0, including the unused tail of the first tile.
                lanes, *blocks = mb.split(x=weights, axis=-1, num_splits=nk//4)
                for block in blocks:
                    lanes = mb.add(x=lanes, y=block)
                a, b, c, d = mb.split(x=lanes, axis=-1, num_splits=4)
                total = mb.add(x=mb.add(x=a, y=c), y=mb.add(x=b, y=d))
            elif mode != 'ordered_flash_exp':
                total = mb.reduce_sum(x=weights, axes=[-1], keep_dims=True)
            reduced = round_weights(mb, weights)
            inv = mb.inverse(x=total, epsilon=0.0)
            if mode in ('ordered_qk_pv', 'ordered_qk_pv_sum', 'ordered_flash_exp'):
                product = four_lane_dot(mb, reduced, mb.transpose(x=v, perm=[0, 1, 3, 2]))
            else:
                product = mb.matmul(x=reduced, y=v)
            output = mb.mul(x=product, y=inv, name='attention')
            if taps:
                return (output, *(mb.identity(x=x, name=n) for x, n in zip(
                    (dot, dots, centered, weights, reduced, total, inv, product),
                    ('dot', 'scaled', 'centered', 'exponential', 'rounded', 'total', 'reciprocal', 'product'), strict=True)))
            return output

        package = directory / f'{mode}.mlpackage'
        model = ct.convert(graph, convert_to='mlprogram', minimum_deployment_target=ct.target.macOS15,
                           compute_precision=ct.precision.FLOAT32, skip_model_load=True)
        model.save(str(package))
        subprocess.run(['xcrun', 'coremlcompiler', 'compile', package, directory], check=True)


def predict(directory, mode, q, k, v, capture=None, lengths=(44, 44)):
    import torch
    nq, nk = lengths
    shapes = [(1, 10, nq, 128), (1, 2, nk, 128), (1, 2, nk, 128)]
    with TemporaryDirectory() as tmp:
        io = Path(tmp)
        for name, tensor, shape in zip(('q', 'k', 'v'), (q, k, v), shapes, strict=True):
            if tensor.shape != shape or tensor.dtype != torch.bfloat16 or not tensor.isfinite().all():
                raise ValueError(f'Unsupported {name} tensor')
            tensor.float().contiguous().numpy().tofile(io / (name + '.f32'))
        subprocess.run([directory / 'replay', directory / f'{mode}.mlmodelc', io], check=True)
        raw = np.fromfile(io / 'attention.f32', dtype='<f4').reshape(shapes[0])
        if capture is not None:
            names = ('dot', 'scaled', 'centered', 'exponential', 'rounded', 'total', 'reciprocal', 'product')
            if nk > 512:
                names = sorted(f.stem for f in io.glob('*.f32') if f.stem not in ('q', 'k', 'v', 'attention'))
            for name in names:
                capture[name] = np.fromfile(io / (name + '.f32'), dtype='<f4').reshape(1, 10, nq, -1)
    if not np.isfinite(raw).all():
        raise ValueError('Nonfinite Core ML result')
    # Match the reference output dtype at the graph boundary, identically for both modes.
    return torch.from_numpy(raw).bfloat16()


def check_controls(directory, mode):
    import torch
    q, k = (torch.zeros(s, dtype=torch.bfloat16) for s in (Q, KV))
    # Causal prefix mean of 2*t is t. Offsets distinguish head and channel layouts.
    t = torch.arange(44).reshape(1, 1, -1, 1)
    offset = 96 * torch.arange(2).reshape(1, -1, 1, 1) + torch.arange(128) % 17
    v = (2 * t + offset).bfloat16()
    got = predict(directory, mode, q, k, v)
    if not torch.equal(got, (t + offset).repeat_interleave(5, 1).bfloat16()):
        raise ValueError(f'{mode}: causal mask, layout or head grouping failed')
    q[:, :, 1, 0], k[:, :, 1, 0] = 10, 1
    v.zero_()
    v[:, :, 1, 1:], v[:, :, 0, 0] = 1, 1
    # Position 1 attends to scores [0,1]. Check both the max and non-max weights.
    pair = predict(directory, mode, q, k, v)[:, :, 1].float()
    if (pair[:, :, 0] - 0.268941).abs().max() > 0.005 or (pair[:, :, 1:] - 0.731059).abs().max() > 0.005:
        raise ValueError(f'{mode}: non-default scale or unequal weights failed')


def summarize(got, want):
    import torch
    if got.shape != want.shape or got.dtype != want.dtype or not (got.isfinite().all() and want.isfinite().all()):
        raise ValueError('Incompatible outputs')
    delta = (got.float() - want.float()).abs()
    return dict(elements=got.numel(), unequal=int(torch.count_nonzero(delta)), max_abs=float(delta.max()),
                sha256=hashlib.sha256(got.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest())


def export_fixture(snapshot, output):
    import torch
    from trace_upstream_prefill import upstream_trace
    ids = torch.tensor([json.loads(PROMPTS.read_text())['cases'][0]['input_ids']])
    with torch.inference_mode():
        tap = upstream_trace(snapshot, ids)
    with output.open('xb') as f:
        np.savez_compressed(f, **{k: tap[k].float().contiguous().numpy() for k in ('q', 'k', 'v', 'attention')},
                            input_ids=ids.numpy())
    if hashlib.sha256(output.read_bytes()).hexdigest() != FIXTURE_HASH:
        raise ValueError('Export did not reproduce the pinned phase-07 fixture')


def replay(directory, fixture):
    import torch
    import torch.nn.functional as F
    from trace_upstream_prefill import split_attention
    if hashlib.sha256(fixture.read_bytes()).hexdigest() != FIXTURE_HASH:
        raise ValueError('Not the frozen phase-07 export')
    with np.load(fixture) as f:
        q, k, v, want = (torch.from_numpy(f[name]).bfloat16().transpose(1, 2) for name in ('q', 'k', 'v', 'attention'))
    def sdpa(values):
        return F.scaled_dot_product_attention(q, k, values, is_causal=True, scale=0.1, enable_gqa=True)

    oracle = sdpa(v)
    if not torch.equal(oracle, want):
        raise ValueError('Native Torch did not reproduce the supplied fixture')
    rows = {}
    for mode in MODES:
        check_controls(directory, mode)
        actual = predict(directory, mode, q, k, v)
        rows[mode] = summarize(actual, want)
        if mode == 'split':
            explicit = split_attention(*(x.transpose(1, 2) for x in (q, k, v)), torch.arange(44), -1, 0.1, 5, 0)
            rows[mode]['vs_explicit_torch'] = summarize(actual, explicit.transpose(1, 2))
    # Each key has one nonzero value coordinate. An output discrepancy here
    # cannot be due solely to combining different nonzero value contributions.
    basis = torch.zeros_like(v)
    basis[:, :, :, :44] = torch.eye(44)
    got, ref = predict(directory, 'split', q, k, basis), sdpa(basis)
    bad = (got != ref).nonzero().tolist()
    basis_result = dict(**summarize(got, ref), first_differences=[
        dict(bhqd=i, coreml=float(got[tuple(i)]), upstream=float(ref[tuple(i)])) for i in bad[:8]])
    return dict(fixture_sha256=FIXTURE_HASH, torch=torch.__version__, controls_passed=True, layer0=rows,
                split_with_identity_values=basis_result)


def impact(directory, snapshot, modes=MODES, observe=None):
    import torch
    import torch.nn.functional as F
    model = load_upstream(snapshot)
    ids = torch.tensor([json.loads(PROMPTS.read_text())['cases'][0]['input_ids']])
    pinned = next(r for r in json.loads(PINS.with_name('primary.json').read_text())['rows'] if r['case'] == 'prompt0_s0')

    def run():
        return model(input_ids=ids, use_cache=True, logits_to_keep=1).logits.flatten()

    with torch.inference_mode():
        ref = run()
        if ref.shape != (151680,) or hashlib.sha256(ref.numpy().tobytes()).hexdigest() != pinned['upstream_sha256']:
            raise ValueError('Unmodified upstream did not reproduce the frozen score row')
        rows = {}
        for mode in modes:
            calls = 0

            def replace(q, k, v, **kwargs):
                nonlocal calls
                if kwargs != dict(attn_mask=None, dropout_p=0.0, scale=0.1, is_causal=True, enable_gqa=True):
                    raise ValueError(f'Unsupported policy: {kwargs}')
                calls += 1
                actual = predict(directory, mode, q, k, v)
                if observe is not None:
                    observe(mode, calls - 1, q, k, v, actual)
                return actual

            with patch.object(F, 'scaled_dot_product_attention', replace):
                scores = run()
            if calls != 48:
                raise ValueError(f'Expected 48 Core ML predictions, got {calls}')
            row = summarize(scores[:VALID_VOCAB], ref[:VALID_VOCAB])
            top = int(scores[:VALID_VOCAB].argmax())
            errors = (scores[:VALID_VOCAB] - ref[:VALID_VOCAB]).abs()
            rows[mode] = dict(**row, calls=calls, top1=top, above_limit=int((errors > 0.04).sum()),
                              token_at_max=int(errors.argmax()), passed=row['max_abs'] <= 0.04 and
                              (top == pinned['upstream_top1'] or pinned['upstream_margin'] <= 0.08))
    return dict(case='prompt0_s0', upstream_sha256=pinned['upstream_sha256'],
                upstream_top1=pinned['upstream_top1'], upstream_margin=pinned['upstream_margin'], modes=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest='command', required=True)
    export = cmds.add_parser('fixture')
    export.add_argument('snapshot', type=Path)
    export.add_argument('output', type=Path)
    for op in ('build', 'replay', 'impact'):
        c = cmds.add_parser(op)
        c.add_argument('directory', type=Path)
        if op != 'build':
            c.add_argument('input', type=Path, help='phase-07 fixture.npz for replay; pinned snapshot for impact')
            c.add_argument('report', type=Path)
    a = p.parse_args()
    if a.command == 'build':
        build(a.directory)
    elif a.command == 'fixture':
        import torch
        torch.set_num_threads(4)
        export_fixture(a.snapshot, a.output)
    else:
        import torch
        torch.set_num_threads(4)
        report = (replay if a.command == 'replay' else impact)(a.directory, a.input)
        with a.report.open('x') as f:
            f.write(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report, indent=2))
        if a.command == 'impact' and not any(r['passed'] for r in report['modes'].values()):
            raise SystemExit(1)

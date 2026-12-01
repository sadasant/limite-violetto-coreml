"""Trace the two frozen identity-value failures and test a changed QK reduction on Mac CPU."""
import argparse
from contextlib import contextmanager
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch

from probe_release_attention import FIXTURE_HASH, build, check_controls, impact, predict, summarize


MODES = ('split', 'ordered_qk', 'ordered_qk_pv')
SUM_MODES = ('ordered_qk_pv', 'ordered_qk_pv_sum')
EXP_MODES = ('ordered_qk_pv_sum', 'ordered_flash_exp')


@contextmanager
def wheel_exp():
    package = Path(torch.__file__).parent
    with TemporaryDirectory() as tmp:
        lib = Path(tmp) / 'exp.dylib'
        subprocess.run(['xcrun', 'clang++', '-std=c++17', '-O2', '-fno-fast-math', '-DAT_BUILD_ARM_VEC256_WITH_SLEEF',
                        '-I' + str(package/'include'), '-L' + str(package/'lib'), '-Wl,-rpath,' + str(package/'lib'),
                        '-ltorch_cpu', '-lc10', '-dynamiclib', Path(__file__).with_name('trace_flash_exp.cpp'), '-o', lib], check=True)
        fn = ctypes.CDLL(str(lib)).flash_exp
        fn.argtypes = [ctypes.c_void_p] * 3
        fn.restype = None

        def apply(centered):
            if centered.shape != (1, 10, 44, 44) or centered.dtype != torch.float32 or not centered.is_contiguous():
                raise ValueError('Wrong wheel probe input')
            exp = torch.zeros_like(centered)
            total = torch.empty(1, 10, 44, 1)
            fn(centered.data_ptr(), exp.data_ptr(), total.data_ptr())
            return exp, total
        yield apply


def kernel_trace(q, k, v, check_keys=()):
    op = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default
    def flash(values, mask=None, scale=0.1):
        return op(q, k, values, 0.0, True, attn_mask=mask, scale=scale)

    # With a single visible key, logsumexp = score + log(1) = score.
    # Same Q/K, strides, causal policy and tile geometry as the live kernel.
    columns = []
    for j in range(44):
        mask = torch.full((44, 44), -torch.inf)
        mask[:, j] = 0.0
        columns.append(flash(v, mask, scale=1.0)[1])
    dot = torch.stack(columns, -1)
    scaled = (dot * 0.1).masked_fill(torch.ones(44, 44, dtype=torch.bool).triu(1), -torch.inf)
    centered = (scaled - scaled.amax(-1, keepdim=True)).contiguous()
    with wheel_exp() as apply:
        exp, total = apply(centered)
    rounded = exp.bfloat16().float()
    reciprocal = 1.0 / total
    # Independent check on the actual numerator rounding: if the proposed
    # weight is exact, (+1 at key j) and (-weight at the max key) cancel.
    # A wrong adjacent BF16 candidate must leave a measurable nonzero output.
    for h, t, j in check_keys:
        probe = torch.zeros_like(v)
        best = scaled[0, h, t].argmax()
        weight = rounded[0, h, t, j].bfloat16()
        probe[0, h//5, j, :2] = 1
        probe[0, h//5, best, 0] = -weight
        probe[0, h//5, best, 1] = -torch.nextafter(weight, torch.tensor(torch.inf, dtype=weight.dtype))
        result = flash(probe)[0][0, h, t, :2]
        if result[0] != 0 or result[1] == 0:
            raise ValueError(f'Kernel failed numerator cancellation test: {result}')
    return dict(dot=dot, scaled=scaled, centered=centered, exponential=exp, rounded=rounded, total=total, reciprocal=reciprocal)


def four_lane_product(weight, v):
    terms = weight.unsqueeze(-1) * v.repeat_interleave(5, dim=1).float().unsqueeze(2)
    lanes = terms[..., :4, :]
    for i in range(4, 44, 4):
        lanes = lanes + terms[..., i:i+4, :]
    a, b, c, d = lanes.unbind(-2)
    return ((a + b) + c) + d


@torch.inference_mode()
def trace(directory, fixture):
    if hashlib.sha256(fixture.read_bytes()).hexdigest() != FIXTURE_HASH:
        raise ValueError('Wrong fixture')
    with np.load(fixture) as f:
        q, k, v, want = (torch.from_numpy(f[n]).bfloat16().transpose(1, 2) for n in ('q', 'k', 'v', 'attention'))
    basis = torch.zeros_like(v)
    basis[..., :44] = torch.eye(44)
    op = torch.nn.functional.scaled_dot_product_attention
    expected = op(q, k, basis, is_causal=True, enable_gqa=True, scale=0.1)
    keys = ((2, 2, 0), (1, 15, 7))
    kernel = kernel_trace(q, k, v, keys)
    def stages(arrays, answer):
        rows = {}
        for h, t, j in keys:
            row = {n: float(a[0, h, t, 0 if a.shape[-1] == 1 else j]) for n, a in arrays.items() if n != 'product'}
            row['active_scaled_scores'] = arrays['scaled'][0, h, t, :t+1].tolist()
            row['normalized_bf16'] = float(answer[0, h, t, j])
            rows[f'h{h}_q{t}_k{j}'] = row
        return rows
    def reconstruct(values):
        return (four_lane_product(kernel['rounded'], values) * kernel['reciprocal']).bfloat16()
    result = dict(fixture_sha256=FIXTURE_HASH, kernel=stages(kernel, expected),
                  reconstructed=summarize(reconstruct(v), want), reconstructed_basis=summarize(reconstruct(basis), expected), modes={})
    for mode in MODES:
        taps = {}
        got = predict(directory/'taps', mode, q, k, basis, taps)
        actual = predict(directory/'plain', mode, q, k, v)
        if not torch.equal(got, predict(directory/'plain', mode, q, k, basis)):
            raise ValueError('Adding taps changed identity-value outputs')
        if not torch.equal(actual, predict(directory/'taps', mode, q, k, v)):
            raise ValueError('Adding taps changed actual layer-0 output')
        check_controls(directory/'plain', mode)
        valid = np.tri(44, dtype=bool)
        mismatches = {n: int(np.count_nonzero((a != kernel[n].numpy())[..., valid])) for n, a in taps.items() if a.shape[-1] == 44}
        result['modes'][mode] = dict(rows=stages(taps, got), different_active_intermediates=mismatches,
                                    layer0=summarize(actual, want), basis=summarize(got, expected))
    return result


def source_order_sum(e):
    lanes = np.zeros_like(e[..., :4])
    for j in range(0, e.shape[-1], 4):
        lanes += e[..., j:j+4]
    return (lanes[..., 0] + lanes[..., 2]) + (lanes[..., 1] + lanes[..., 3])


@torch.inference_mode()
def trace_denominator(directory, fixture):
    if hashlib.sha256(fixture.read_bytes()).hexdigest() != FIXTURE_HASH:
        raise ValueError('Wrong fixture')
    with np.load(fixture) as f:
        q, k, v, want = (torch.from_numpy(f[n]).bfloat16().transpose(1, 2) for n in ('q', 'k', 'v', 'attention'))
    ref = kernel_trace(q, k, v)
    idx = (0, 0, 23, 50)  # Frozen first difference for ordered_qk_pv, row-impact.json.
    denom_idx = idx[:-1] + (0,)
    result = dict(fixture_sha256=FIXTURE_HASH, bhqd=idx, reference_output=float(want[idx]),
                  reference_sum=float(ref['total'][denom_idx]), modes={})
    previous = None
    for mode in SUM_MODES:
        check_controls(directory/'plain', mode)
        taps = {}
        actual = predict(directory/'taps', mode, q, k, v, taps)
        if not torch.equal(actual, predict(directory/'plain', mode, q, k, v)):
            raise ValueError('Adding taps changed the layer-0 output')
        if previous is not None:
            for name in ('dot', 'scaled', 'centered', 'exponential', 'rounded', 'product'):
                if not np.array_equal(taps[name], previous[name]):
                    raise ValueError(f'Changing the denominator also changed {name}')
        previous = taps
        # Replay the original row lengths, including rows on either side of
        # the query-tile boundary, independently of the MIL graph compiler.
        source_sums = np.empty_like(taps['total'])
        for t in range(44):
            e = taps['exponential'][0, :, t, :32 if t < 32 else 44]
            source_sums[0, :, t, 0] = source_order_sum(e)
        result['modes'][mode] = dict(target_output=float(actual[idx]), target_sum=float(taps['total'][denom_idx]),
            total_rows=source_sums.size, sums_different_from_ordered_inputs=int((source_sums != taps['total']).sum()),
            sums_different_from_torch=int((ref['total'].numpy() != taps['total']).sum()), layer0=summarize(actual, want))
    return result


def retest(directory, snapshot, modes=MODES):
    first = {}
    sdpa = torch.nn.functional.scaled_dot_product_attention

    def observe(mode, layer, q, k, v, actual):
        if mode == 'split' or mode in first:
            return
        want = sdpa(q, k, v, enable_gqa=True, scale=0.1, is_causal=True)
        bad = (actual != want).nonzero()
        if not len(bad):
            return
        idx = tuple(bad[0].tolist())
        taps = {}
        if not torch.equal(actual, predict(directory/'taps', mode, q, k, v, taps)):
            raise ValueError('Tapped graph changed the first disagreement')
        ref = kernel_trace(q, k, v)
        pv = four_lane_product(ref['rounded'], v)
        if not torch.equal((pv * ref['reciprocal']).bfloat16(), want):
            raise ValueError('Source reconstruction did not reproduce the first divergent layer')
        a, b = taps['product'][idx], taps['reciprocal'][idx[:-1] + (0,)]
        x, y = float(pv[idx]), float(ref['reciprocal'][idx[:-1] + (0,)])
        def rounded(product, inv):
            return float(torch.tensor(float(product) * float(inv), dtype=torch.float32).bfloat16())
        if rounded(a, b) != float(actual[idx]):
            raise ValueError('Captured product and reciprocal do not explain the output')
        e = taps['exponential'][idx[:-1]][:32 if idx[2] < 32 else 44]
        ordered_sum = source_order_sum(e)
        first[mode] = dict(layer=layer, unequal=len(bad), bhqd=idx, upstream=float(want[idx]), coreml=float(actual[idx]),
                           rounded_weight_differences=int((ref['rounded'].numpy() != taps['rounded']).sum()),
                           coreml_product=float(a), ref_product=x, coreml_reciprocal=float(b), ref_reciprocal=y,
                           coreml_sum=float(taps['total'][idx[:-1] + (0,)]), ref_sum=float(ref['total'][idx[:-1] + (0,)]),
                           source_order_sum_of_coreml_exps=float(ordered_sum),
                           substitute_ref_product=rounded(x, b), substitute_ref_reciprocal=rounded(a, y))
        if mode == 'ordered_qk_pv_sum':
            active = idx[2] + 1
            centered = taps['centered'][idx[:-1]][:active]
            source_exp = ref['exponential'][idx[:-1]].numpy()
            changed = []
            for j in np.flatnonzero(e[:active] != source_exp[:active]):
                swapped = e.copy()
                swapped[j] = source_exp[j]
                changed.append(dict(key=int(j), centered=float(centered[j]), coreml_exp=float(e[j]),
                                    ref_exp=float(source_exp[j]), substituted_sum=float(source_order_sum(swapped))))
            first[mode].update(active_keys=active, different_exponent_inputs=int(np.count_nonzero(
                centered != ref['centered'][idx[:-1]].numpy()[:active])), differing_exponentials=changed)

    result = impact(directory/'plain', snapshot, modes, observe)
    result['first_attention_difference'] = first
    return result


def retest_exp(directory, snapshot):
    sdpa = torch.nn.functional.scaled_dot_product_attention
    layers = {m: [] for m in EXP_MODES}
    witness = {}
    for mode in EXP_MODES:
        check_controls(directory/'plain', mode)
    with wheel_exp() as reference:
        def observe(mode, layer, q, k, v, actual):
            taps = {}
            if not torch.equal(actual, predict(directory/'taps', mode, q, k, v, taps)):
                raise ValueError('Graph taps changed the attention output')
            centered = torch.from_numpy(taps['centered']).masked_fill(torch.ones(44, 44, dtype=torch.bool).triu(1), -torch.inf)
            exp, total = reference(centered)
            want = sdpa(q, k, v, is_causal=True, enable_gqa=True, scale=0.1)
            layers[mode].append(dict(layer=layer, exp_unequal=int((taps['exponential'] != exp.numpy()).sum()),
                                     sum_unequal=int((taps['total'] != total.numpy()).sum()), attention_unequal=int((actual != want).sum())))
            if layer == 9:
                idx = (0, 8, 11)
                witness[mode] = dict(centered=float(centered[idx][10]), exp=float(taps['exponential'][idx][10]),
                                     wheel_exp=float(exp[idx][10]), total=float(taps['total'][idx][0]),
                                     output=float(actual[idx][59]), upstream=float(want[idx][59]))
        result = impact(directory/'plain', snapshot, EXP_MODES, observe)
    result.update(layers=layers, layer9_h8_q11_k10_d59=witness)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['build', 'trace', 'impact'])
    p.add_argument('directory', type=Path)
    p.add_argument('input', nargs='?', type=Path)
    p.add_argument('report', nargs='?', type=Path)
    variants = p.add_mutually_exclusive_group()
    variants.add_argument('--denominator', action='store_true', help='Compare the ordered-product control and changed sum only')
    variants.add_argument('--exponential', action='store_true', help='Compare the ordered-sum control and changed exp (build/impact)')
    a = p.parse_args()
    if a.exponential and a.command == 'trace':
        p.error('Use impact for the exponential trace through all layers')
    modes = EXP_MODES if a.exponential else SUM_MODES if a.denominator else MODES
    torch.set_num_threads(4)
    if a.command == 'build':
        for name in ('taps', 'plain'):
            build(a.directory/name, modes, taps=name == 'taps')
    else:
        if not (a.input and a.report):
            p.error('trace/impact require an input and output report')
        if a.command == 'impact':
            r = retest_exp(a.directory, a.input) if a.exponential else retest(a.directory, a.input, modes)
        else:
            r = (trace_denominator if a.denominator else trace)(a.directory, a.input)
        with a.report.open('x') as f:
            f.write(json.dumps(r, indent=2, allow_nan=False) + '\n')
        print(json.dumps(r, indent=2))
        if a.command == 'impact' and not any(row['passed'] for row in r['modes'].values()):
            raise SystemExit(1)

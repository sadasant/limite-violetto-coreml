"""Build stateless Mac v1 shards from the SHA-256-pinned public checkpoint."""
import argparse
import hashlib
import json

import coremltools as ct
import numpy as np
from safetensors import safe_open
import torch
from torch import nn
from torch.nn import functional as F

from check_upstream_reference import PINS
from coreml_port.graphs import Q
from coreml_port.ordered_linear import linear as ordered_linear
from coreml_port.ordered_norm import raw_norm
from coreml_port.ordered_xsa import ordered_xsa_dot, ordered_xsa_normalize
from portable.model import checkpoint_key


def norm(x):
    return Q(raw_norm(x, x.shape[-1]))


def read_weights(file, names):
    return [file.get_tensor(checkpoint_key(name)[0]) for name in names]


class Embedding(nn.Module):
    def __init__(self, file):
        super().__init__()
        for name, weight in zip(('tokens', 'values'), read_weights(
            file, ('embed_tokens.weight', 'value_embeds.weight')
        ), strict=True):
            self.register_buffer(name, weight.float())

    def forward(self, ids):
        return norm(F.embedding(ids, self.tokens)), F.embedding(ids, self.values).reshape(1, -1, 2, 128)


class Head(nn.Module):
    def __init__(self, file):
        super().__init__()
        self.register_buffer('weight', read_weights(file, ['embed_tokens.weight'])[0].float())

    def forward(self, x):
        return 23 * torch.sigmoid((Q(ordered_linear(x, self.weight)) + 5) / 7.5)


class BeforeAttention(nn.Module):
    def __init__(self, file, config, i):
        super().__init__()
        self.ve = i in config['ve_layers']
        self.rope = i not in config['global_layers'] or not config['global_nope']
        self.mixer = str(i) in config['mudd_tap_idx']
        prefix = f'layers.{i}.'
        scale, *weights = read_weights(file, [prefix + name for name in (
            'scales.qkv', 'self_attn.q_proj.weight', 'self_attn.k_proj.weight', 'self_attn.v_proj.weight',
        )])
        self.register_buffer('qkv', (scale * torch.cat(weights)).bfloat16().float())
        if self.ve:
            self.register_buffer('vg', read_weights(file, [prefix + 'self_attn.ve_gate'])[0].bfloat16().float())
        if self.mixer:
            for name in ('dense1', 'dense2', 'bias', 'dense2_mlp', 'bias_mlp'):
                raw = read_weights(file, ['mudd.' + name])[0]
                self.register_buffer(name, (raw if name == 'dense1' else raw[i]).bfloat16().float())

    @staticmethod
    def mix(inner, x, tap0, tap_other, weight, bias):
        w = Q(Q(F.linear(inner, weight)) + bias)
        return Q(Q(Q(w[..., 0:1] * tap0) + Q(w[..., 1:2] * tap_other)) + Q(w[..., 2:3] * x))

    @staticmethod
    def rotate(x, cos, sin, heads):
        flipped = x.reshape(1, -1, heads, 64, 2).flip(-1).reshape(1, -1, heads, 128)
        return Q(Q(cos * x) + Q(sin * flipped))

    def forward(self, x, *inputs):
        if self.ve:
            ve, *inputs = inputs
        if self.rope:
            cos, sin, *inputs = inputs
        if self.mixer:
            tap0, tap_other = inputs
            inner = Q(F.gelu(Q(F.linear(norm(x), self.dense1))))
            attn_input = norm(self.mix(inner, x, tap0, tap_other, self.dense2, self.bias))
            residual = self.mix(inner, x, tap0, tap_other, self.dense2_mlp, self.bias_mlp)
        else:
            attn_input = norm(x)
        q, k, v = Q(ordered_linear(attn_input, self.qkv)).split((1280, 256, 256), dim=-1)
        q, k, v = (state.reshape(1, -1, heads, 128) for state, heads in zip((q, k, v), (10, 2, 2)))
        if self.ve:
            gate = Q(2 * Q(torch.sigmoid(Q(F.linear(attn_input[..., :12], self.vg)))))
            v = Q(v + Q(gate.unsqueeze(-1) * ve))
        q, k = norm(q), norm(k)
        if self.rope:
            q, k = self.rotate(q, cos, sin, 10), self.rotate(k, cos, sin, 2)
        outputs = (q, k, v, attn_input)
        return (*outputs, residual) if self.mixer else outputs


class AfterAttention(nn.Module):
    def __init__(self, file, config, i):
        super().__init__()
        self.xsa = i in config['xsa_layers']
        self.final = i == config['num_hidden_layers'] - 1
        prefix = f'layers.{i}.'
        names = dict(ag='self_attn.attn_gate', up='mlp.up_proj.weight', gate='mlp.gate_proj.weight',
                     down='mlp.down_proj.weight', resid_attn='scales.resid_attn', post_attn='scales.post_attn',
                     resid_mlp='scales.resid_mlp', post_mlp='scales.post_mlp')
        for name, raw in zip(names, read_weights(file, [prefix + key for key in names.values()]), strict=True):
            self.register_buffer(name, raw.bfloat16().float())
        self.register_buffer('gate_up', torch.cat((self.gate, self.up)))
        del self.gate, self.up
        scale, weight = read_weights(file, [prefix + 'scales.o', prefix + 'self_attn.o_proj.weight'])
        self.register_buffer('o', (scale * weight).bfloat16().float())
        if self.xsa:
            alpha = read_weights(file, [prefix + 'self_attn.xsa_alpha'])[0].tanh()
            self.register_buffer('alpha', alpha.reshape(1, 1, 2, 5, 1))

    def forward(self, attention, v, attn_input, residual):
        y = attention
        if self.xsa:
            y = y.reshape(1, -1, 2, 5, 128)
            vn = ordered_xsa_normalize(v).unsqueeze(3)
            credit = ordered_xsa_dot(y, vn)
            y = Q(y - Q(self.alpha * credit * vn)).reshape(1, -1, 10, 128)
        gate = Q(2 * Q(torch.sigmoid(Q(ordered_linear(attn_input[..., :128], self.ag)))))
        y = Q(y * gate.unsqueeze(-1)).reshape(1, -1, 1280)
        out = Q(ordered_linear(y, self.o))
        mixed = Q(Q(self.resid_attn * residual) + Q(self.post_attn * out))
        gate, up = Q(ordered_linear(norm(mixed), self.gate_up)).split(3328, dim=-1)
        mlp = Q(ordered_linear(Q(Q(F.silu(gate)) * up), self.down))
        result = Q(Q(self.resid_mlp * mixed) + Q(self.post_mlp * mlp))
        return norm(result) if self.final else result


def compile_package(component, file, config, output, max_prefill):
    t = ct.RangeDim(1, max_prefill, default=1)
    if component == 'embedding':
        graph = Embedding(file)
        specs = [('ids', (1, t), np.int32)]
        outputs = ['x', 've']
    elif component == 'head':
        graph = Head(file)
        specs = [('x', (1, 1, 1280), np.float32)]
        outputs = ['scores']
    else:
        stage, layer = component.rsplit('_', 1)
        i = int(layer)
        shapes = dict(x=(1, t, 1280), ve=(1, t, 2, 128), cos=(1, t, 1, 128), sin=(1, t, 1, 128),
                      attention=(1, t, 10, 128), v=(1, t, 2, 128), attn_input=(1, t, 1280),
                      residual=(1, t, 1280), tap0=(1, t, 1280), tap_other=(1, t, 1280))
        if stage == 'before_attention':
            graph = BeforeAttention(file, config, i)
            names = ['x'] + (['ve'] if graph.ve else []) + (['cos', 'sin'] if graph.rope else [])
            outputs = ['q', 'k', 'v', 'attn_input']
            if graph.mixer:
                names += ['tap0', 'tap_other']
                outputs += ['residual']
        else:
            graph = AfterAttention(file, config, i)
            names = ['attention', 'v', 'attn_input', 'residual']
            outputs = ['y']
        specs = [(name, shapes[name], np.float32) for name in names]
    sample = tuple(torch.zeros(tuple(3 if dim is t else dim for dim in shape),
                               dtype=torch.int32 if dtype == np.int32 else torch.float32)
                   for _, shape, dtype in specs)
    traced = torch.jit.trace(graph.eval(), sample, check_trace=False)
    pipeline = ct.PassPipeline.DEFAULT
    # For RMS, round the quotient itself rather than multiplying by a pre-rounded 1/width.
    pipeline.remove_passes({'common::divide_to_multiply'})
    model = ct.convert(traced, inputs=[ct.TensorType(name=n, shape=s, dtype=d) for n, s, d in specs],
                       outputs=[ct.TensorType(name=n, dtype=np.float32) for n in outputs],
                       convert_to='mlprogram', compute_precision=ct.precision.FLOAT32,
                       pass_pipeline=pipeline,
                       minimum_deployment_target=ct.target.macOS15, skip_model_load=True)
    path = output / f'{component}.mlpackage'
    model.save(str(path))
    print(path, flush=True)


@torch.inference_mode()
def main():
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('components', nargs='*')
    parser.add_argument('--max-prefill', type=int, default=2048)
    args = parser.parse_args()
    if args.max_prefill < 44:
        parser.error('--max-prefill must accommodate the 44-token fixture')
    weights = args.snapshot / 'model.safetensors'
    configuration = args.snapshot / 'config.json'
    pins = json.loads(PINS.read_text())['sha256']
    for path in (weights, configuration):
        with path.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != pins[path.name]:
                raise ValueError(f'Unverified upstream file: {path}')
    config = json.loads(configuration.read_text())
    layers = [[f'{stage}_{i:02d}' for stage in ('before_attention', 'after_attention')]
              for i in range(config['num_hidden_layers'])]
    components = ['embedding', 'head', *(name for pair in layers for name in pair)]
    requested = args.components or components[:10]
    if not set(requested) <= set(components):
        parser.error(f'Unknown components: {set(requested) - set(components)}')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with safe_open(weights, framework='pt', device='cpu') as file:
        for name in requested:
            compile_package(name, file, config, args.output, args.max_prefill)


if __name__ == '__main__':
    main()

"""Build the Mac CPU candidate in a new directory using only the public snapshot."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from check_upstream_reference import PINS


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def build(snapshot, output, layers):
    if platform.system() != 'Darwin' or platform.machine() != 'arm64' or platform.python_version() != '3.12.9':
        raise ValueError('Build on arm64 macOS with CPython 3.12.9')
    versions = {k: version(k) for k in ('torch', 'coremltools', 'transformers')}
    if versions != dict(torch='2.11.0', coremltools='9.0', transformers='5.6.2'):
        raise ValueError(f'Unexpected converter environment: {versions}')
    pins = json.loads(PINS.read_text())
    for name, digest in pins['sha256'].items():
        if sha(snapshot/name) != digest:
            raise ValueError(f'Wrong snapshot file: {name}')
    output.mkdir(parents=True, exist_ok=False)
    packages, runtime = output/'packages', output/'model'
    runtime.mkdir()
    here = Path(__file__).resolve().parent
    tiles = output/'tiles'
    subprocess.run([sys.executable, here/'build_release_attention.py', tiles], check=True)
    packages.mkdir()
    for src in sorted(tiles.glob('*.ml*')):
        src.rename((runtime if src.suffix == '.mlmodelc' else packages)/src.name)
    tiles.rmdir()
    # Release converter memory between groups rather than retaining 48 layers of traces.
    for i in range(0, layers, 4):
        names = ['embedding', 'head'] if i == 0 else []
        names += [f'{stage}_{j:02d}' for j in range(i,i+4) for stage in ('before_attention','after_attention')]
        subprocess.run([sys.executable, here/'convert_mac_v1_nonattention.py', snapshot, packages,
                        *names, '--max-prefill', '64'], check=True)
        for name in names:
            subprocess.run(['xcrun','coremlcompiler','compile',packages/(name+'.mlpackage'),runtime], check=True)
        print(f'Compiled layers {i}–{i+3}', flush=True)
    import torch
    from types import SimpleNamespace
    from portable.model import upstream
    config = SimpleNamespace(**json.loads((snapshot/'config.json').read_text()))
    cos, sin = upstream.build_rope_factors(config,torch.arange(2048)[None])
    torch.cat([cos,sin]).float().numpy().tofile(runtime/'rope.f32')
    # Independently computed using model.model.rotary_emb in the pinned upstream runtime.
    if sha(runtime/'rope.f32') != '1db4beddc11b99677b1f801e78f43b7ec8ab3b78fece54ceb2c18ef934533910':
        raise ValueError('RoPE table differs from upstream')
    shutil.copyfile(snapshot/'tokenizer.json',runtime/'tokenizer.json')
    manifest = dict(revision=pins['revision'], checkpoint_sha256=pins['sha256']['model.safetensors'], layers=layers,
                    capacity=2048, compute='cpuOnly', versions=versions, macOS=platform.mac_ver()[0],
                    xcode=subprocess.check_output(['xcodebuild','-version'],text=True).strip(),
                    sha256={str(p.relative_to(runtime)):sha(p) for p in sorted(runtime.rglob('*')) if p.is_file()})
    (runtime/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('snapshot', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--layers', type=int, choices=(4,48), default=48)
    a = p.parse_args()
    build(a.snapshot,a.output,a.layers)

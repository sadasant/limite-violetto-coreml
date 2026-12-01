"""Build reusable CPU attention tiles for prefill and single-token decode."""
import argparse
from pathlib import Path
import subprocess

import coremltools as ct
from coremltools.converters.mil.mil import Builder as mb
import numpy as np

from probe_release_attention import flash_weights, four_lane_dot, round_weights


def convert(directory, rows):
    # Last three physical slots hold the scalar remainder after full groups of
    # four. Padding these into a vector changes both exp and the reduction tree.
    n = 515
    shapes = [(1, 10, rows, 128), (1, 2, n, 128), (1, 2, n, 128),
              (1, 1, rows, n), (1, 10, rows, 1)]

    @mb.program(input_specs=[mb.TensorSpec(shape=s) for s in shapes], opset_version=ct.target.macOS15)
    def graph(q, k, v, mask, previous):
        heads = np.arange(10, dtype=np.int32) // 5
        dots = mb.mul(x=four_lane_dot(mb, q, mb.gather(x=k, axis=1, indices=heads)), y=0.1)
        visible = mb.greater(x=mask, y=0.)
        scores = mb.select(cond=visible, a=dots, b=-1e30)
        high = mb.maximum(x=mb.reduce_max(x=scores, axes=[-1], keep_dims=True), y=previous, name='peak')
        centered = mb.select(cond=visible, a=mb.sub(x=scores, y=high), b=-1e30)
        main, tail = mb.split(x=centered, axis=-1, split_sizes=[512, 3])
        weights, total = flash_weights(mb, main)
        main_v, _ = mb.split(x=v, axis=2, split_sizes=[512, 3])
        vt = mb.transpose(x=mb.gather(x=main_v, axis=1, indices=heads), perm=[0, 1, 3, 2])
        lanes = four_lane_dot(mb, round_weights(mb, weights), vt, keep_lanes=True)
        # Torch uses platform scalar expf on the tail. Swift completes lane 0
        # with those weights before folding the four numerator lanes.
        return high, mb.identity(x=total, name='denominator'), mb.identity(x=lanes, name='lanes'), mb.identity(x=tail, name='tail')

    package = directory / f'attention{rows}.mlpackage'
    ct.convert(graph, convert_to='mlprogram', minimum_deployment_target=ct.target.macOS15,
               compute_precision=ct.precision.FLOAT32, skip_model_load=True).save(str(package))
    subprocess.run(['xcrun', 'coremlcompiler', 'compile', package, directory], check=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    args = p.parse_args()
    args.directory.mkdir(parents=True, exist_ok=False)
    for rows in (1, 16):
        convert(args.directory, rows)

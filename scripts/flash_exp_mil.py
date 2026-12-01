"""Nonpositive FP32, four-lane exponential for the Mac CPU attention probe.

Fast path: PyTorch 70d99e998b4955e0049d13a98d77ae1b14db1f45,
vec128_float_neon.h, vexpq_f32_u20 (Arm optimized-routines expf).
Slow path and compensated arithmetic: see coreml_port/source_exp.py and
sources/sleef-pinned/LICENSE.txt. See evidence/08-coreml-attention/NOTICE.md.
"""
import numpy as np


def fused(mb, a, b, c):
    # Same finite-domain compensated FP32 formula as coreml_port.source_exp.
    def add(a, b): return mb.add(x=a, y=b)
    def sub(a, b): return mb.sub(x=a, y=b)
    def mul(a, b): return mb.mul(x=a, y=b)
    ta, tb = mul(a, 4097.), mul(b, 4097.)
    ah, bh = sub(ta, sub(ta, a)), sub(tb, sub(tb, b))
    al, bl = sub(a, ah), sub(b, bh)
    p = mul(a, b)
    err = sub(mul(al, bl), sub(sub(sub(p, mul(ah, bh)), mul(al, bh)), mul(ah, bl)))
    s = add(p, c)
    bb = sub(s, p)
    rem = add(sub(p, sub(s, bb)), sub(c, bb))
    return add(s, add(err, rem))


def pow2(mb, n):
    powers = np.exp2(np.arange(-126, 1, dtype=np.float32))
    return mb.gather(x=powers, indices=mb.cast(x=mb.add(x=n, y=126.), dtype='int32'))


def sleef_exp(mb, x):
    d = mb.maximum(x=x, y=-104.)
    n = mb.round(x=mb.mul(x=d, y=1.4426950408889634))
    r = fused(mb, n, -0.693145751953125, d)
    r = fused(mb, n, -1.428606765330187e-6, r)
    p = 0.00019852761761285365
    for c in (0.0013930435525253415, 0.008333360776305199, 0.041666485369205475, 0.1666666716337204, 0.5):
        p = fused(mb, p, r, c)
    half = mb.floor(x=mb.mul(x=n, y=0.5))
    base = mb.add(x=1., y=fused(mb, mb.mul(x=r, y=r), p, r))
    value = mb.mul(x=mb.mul(x=base, y=pow2(mb, half)), y=pow2(mb, mb.sub(x=n, y=half)))
    return mb.select(cond=mb.less(x=x, y=-104.), a=0., b=value)


def exponential(mb, x):
    def add(a, b): return mb.add(x=a, y=b)
    def sub(a, b): return mb.sub(x=a, y=b)
    def mul(a, b): return mb.mul(x=a, y=b)
    def fma(a, b, c): return fused(mb, a, b, c)

    # A masked lane also triggers SLEEF for its *unmasked neighbors*. Select
    # per contiguous group of four, not per element. Clip discarded paths
    # before the integer table lookup so masked values cannot index it.
    bound = np.float32(float.fromhex('0x1.5d5e2ap+6'))
    groups = mb.reshape(x=x, shape=[*x.shape[:-1], x.shape[-1] // 4, 4])
    slow = mb.less(x=mb.reduce_min(x=groups, axes=[-1], keep_dims=True), y=-bound)
    u = mb.maximum(x=x, y=-bound)
    t = mul(u, float.fromhex('0x1.715476p+0'))
    lo = mb.floor(x=t)
    # vrndaq_f32: nearest, ties away from zero (t is nonpositive).
    n = mb.select(cond=mb.greater(x=sub(t, lo), y=0.5), a=add(lo, 1.), b=lo)
    r = fma(n, -float.fromhex('0x1.62e4p-1'), u)
    r = fma(n, -float.fromhex('0x1.7f7d1cp-20'), r)
    r2 = mul(r, r)
    p = fma(r, float.fromhex('0x1.0e4020p-7'), float.fromhex('0x1.573e2ep-5'))
    q = fma(r, float.fromhex('0x1.555e66p-3'), float.fromhex('0x1.fffdb6p-2'))
    q = fma(p, r2, q)
    poly = fma(q, r2, mul(float.fromhex('0x1.ffffecp-1'), r))
    # In the fast path scale is a power of two, so scale*(1+poly) needs
    # only one significand rounding in the normal range.
    fast = mul(pow2(mb, n), add(1., poly))
    return mb.reshape(x=mb.select(cond=slow, a=mb.reshape(x=sleef_exp(mb, x), shape=groups.shape),
                                  b=mb.reshape(x=fast, shape=groups.shape)), shape=x.shape)

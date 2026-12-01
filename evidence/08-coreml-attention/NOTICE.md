# Exponential probe source notices

[`flash_exp_mil.py`](../../scripts/flash_exp_mil.py) re-expresses the nonpositive-input path of [`vexpq_f32_u20` in PyTorch](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/aten/src/ATen/cpu/vec/vec128/vec128_float_neon.h) using Core ML operators. PyTorch credits [Arm optimized-routines `expf.c`](https://github.com/ARM-software/optimized-routines/blob/69d38dd8e3ee8bdde2f674ecc2d99af10fd27996/math/aarch64/advsimd/expf.c) for the fast polynomial. The vector fallback reuses the bounded SLEEF port in [`source_exp.py`](../../coreml_port/source_exp.py); see its [source notice](../../coreml_port/NOTICE.md) and [Boost license](../../sources/sleef-pinned/LICENSE.txt).

Arm source: Copyright (c) 2019–2026, Arm Limited. Distributed here under the [MIT option](https://github.com/ARM-software/optimized-routines/blob/69d38dd8e3ee8bdde2f674ecc2d99af10fd27996/LICENSE):

Copyright (c) 1999-2022, Arm Limited.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

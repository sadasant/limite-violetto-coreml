// Diagnostic only: apply the pinned Torch wheel's actual ARM vector exp and
// sum primitives to the centered, masked rows reconstructed from its CPU SDPA.
#include <ATen/cpu/vec/functional.h>

extern "C" void flash_exp(const float* centered, float* exps, float* totals) {
  using Vec = at::vec::Vectorized<float>;
  static_assert(Vec::size() == 4);
  for (int h = 0; h < 10; ++h) {
    for (int q = 0; q < 44; ++q) {
      const int row = h * 44 + q;
      const int offset = row * 44;
      // For the first query tile, the causal kernel stops after key 31.
      const int keys = q < 32 ? 32 : 44;
      Vec sum(0.0f);
      for (int j = 0; j < keys; j += 4) {
        auto e = Vec::loadu(centered + offset + j).fexp_u20();
        e.store(exps + offset + j);
        sum += e;
      }
      totals[row] = at::vec::vec_reduce_all<float>([](Vec a, Vec b) { return a + b; }, sum);
    }
  }
}

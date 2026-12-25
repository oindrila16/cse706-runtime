// hello.cpp - a tiny C++ file to prove the Emscripten toolchain works.
// It uses SIMD (4 floats at a time) and threads (std::thread).
#include <emscripten/emscripten.h>
#include <wasm_simd128.h>
#include <thread>
#include <vector>

extern "C" {

// Adds two float arrays: out[i] = a[i] + b[i].
// Uses 128-bit SIMD, so it handles 4 floats per step.
EMSCRIPTEN_KEEPALIVE
void add_arrays(const float* a, const float* b, float* out, int n) {
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    v128_t va = wasm_v128_load(a + i);
    v128_t vb = wasm_v128_load(b + i);
    wasm_v128_store(out + i, wasm_f32x4_add(va, vb));
  }
  for (; i < n; i++) {  // leftovers if n is not a multiple of 4
    out[i] = a[i] + b[i];
  }
}

// Adds up 1 + 2 + ... + n using `threads` threads (each runs in a Web Worker).
// Returns the total so JavaScript can check it.
EMSCRIPTEN_KEEPALIVE
double parallel_sum(int n, int threads) {
  std::vector<double> partial(threads, 0.0);
  std::vector<std::thread> workers;
  for (int t = 0; t < threads; t++) {
    workers.emplace_back([&partial, t, n, threads] {
      for (int i = t + 1; i <= n; i += threads) partial[t] += i;
    });
  }
  for (auto& w : workers) w.join();
  double total = 0;
  for (double p : partial) total += p;
  return total;
}

}  // extern "C"

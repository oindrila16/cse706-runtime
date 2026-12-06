// matmul.cpp - matrix multiplication C = A x B on the CPU, compiled to WebAssembly.
//
// A has M rows and K columns, B has K rows and N columns, so C has M rows and N columns.
// Every matrix is stored row by row in one long list of floats ("row-major"):
// the number in row r, column c of A is A[r * K + c].
#include <emscripten/emscripten.h>
#include <wasm_simd128.h>
#include <thread>
#include <vector>

// Works out rows row_begin .. row_end-1 of C.
// For each row of C it walks along a row of A and adds (A value) x (row of B).
// The inner loop uses SIMD, so it updates 4 numbers of C in one step.
static void matmul_rows(const float* A, const float* B, float* C,
                        int K, int N, int row_begin, int row_end) {
  for (int i = row_begin; i < row_end; i++) {
    float* c_row = C + i * N;
    for (int j = 0; j < N; j++) c_row[j] = 0.0f;

    for (int k = 0; k < K; k++) {
      const float a = A[i * K + k];
      const v128_t a4 = wasm_f32x4_splat(a);  // the value a, copied 4 times
      const float* b_row = B + k * N;

      int j = 0;
      for (; j + 4 <= N; j += 4) {  // 4 columns at a time
        v128_t c4 = wasm_v128_load(c_row + j);
        v128_t b4 = wasm_v128_load(b_row + j);
        wasm_v128_store(c_row + j, wasm_f32x4_add(c4, wasm_f32x4_mul(a4, b4)));
      }
      for (; j < N; j++) {  // leftover columns when N is not a multiple of 4
        c_row[j] += a * b_row[j];
      }
    }
  }
}

extern "C" {

// C = A x B using `threads` threads. Each thread (a Web Worker in the browser)
// gets its own block of rows of C, so no two threads ever write the same number.
EMSCRIPTEN_KEEPALIVE
void matmul(const float* A, const float* B, float* C, int M, int K, int N, int threads) {
  if (M <= 0 || N <= 0) return;
  if (threads < 1) threads = 1;
  if (threads > M) threads = M;  // never more threads than rows

  if (threads == 1) {  // no workers needed
    matmul_rows(A, B, C, K, N, 0, M);
    return;
  }

  const int rows_per_thread = (M + threads - 1) / threads;  // rounded up
  std::vector<std::thread> workers;
  for (int t = 0; t < threads; t++) {
    const int begin = t * rows_per_thread;
    const int end = (begin + rows_per_thread < M) ? begin + rows_per_thread : M;
    if (begin >= end) break;
    workers.emplace_back(matmul_rows, A, B, C, K, N, begin, end);
  }
  for (auto& w : workers) w.join();  // wait until every thread is finished
}

}  // extern "C"
// matmul.cpp - matrix multiplication C = A x B on the CPU, compiled to WebAssembly.
//
// A has M rows and K columns, B has K rows and N columns, so C has M rows and N columns.
// Every matrix is stored row by row in one long list of floats ("row-major"):
// the number in row r, column c of A is A[r * K + c].
#include <emscripten/emscripten.h>
#include <wasm_simd128.h>
#include <thread>
#include <vector>
#include <climits>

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

// ---- Week three: start the multiply and return at once ----
//
// matmul() above makes the caller wait until every thread is finished. In the
// browser the caller is the page's main thread, so the page (and the GPU work it
// is driving) is frozen for that time. For CPU + GPU co-execution we need the
// main thread free while the CPU threads work, so the job is split in two calls:
//
//   matmul_start(...)  starts the threads and returns straight away.
//                      Each thread adds 1 to *done when its rows are finished.
//   matmul_finish()    tidies up the threads. Call it once *done == threads.
//
// TypeScript waits for *done without blocking (see src/mm-wasm.ts).
// Only one started job may run at a time.

static std::vector<std::thread> g_running;

static void rows_then_signal(const float* A, const float* B, float* C, int K, int N,
                             int row_begin, int row_end, int* done) {
  matmul_rows(A, B, C, K, N, row_begin, row_end);
  __atomic_fetch_add(done, 1, __ATOMIC_SEQ_CST);  // "my rows are ready"
  // Wake anyone waiting on *done (TypeScript's Atomics.waitAsync).
  __builtin_wasm_memory_atomic_notify(done, UINT_MAX);
}

// Returns how many threads were started. Wait until *done reaches that number.
// Week seven bug fix: returns -1 if the last job wasn't finished yet. Before, a second
// start added its threads to the same list as the first job's and mixed them up.
EMSCRIPTEN_KEEPALIVE
int matmul_start(const float* A, const float* B, float* C, int M, int K, int N, int threads, int* done) {
  if (!g_running.empty()) return -1;
  *done = 0;
  if (M <= 0 || N <= 0) return 0;
  if (threads < 1) threads = 1;
  if (threads > M) threads = M;

  const int rows_per_thread = (M + threads - 1) / threads;
  for (int t = 0; t < threads; t++) {
    const int begin = t * rows_per_thread;
    const int end = (begin + rows_per_thread < M) ? begin + rows_per_thread : M;
    if (begin >= end) break;
    g_running.emplace_back(rows_then_signal, A, B, C, K, N, begin, end, done);
  }
  return (int)g_running.size();
}

// Joins the finished threads so their workers go back to the pool for next time.
EMSCRIPTEN_KEEPALIVE
void matmul_finish() {
  for (auto& w : g_running) w.join();
  g_running.clear();
}

}  // extern "C"

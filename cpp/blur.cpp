// blur.cpp - Gaussian blur of a picture on the CPU, compiled to WebAssembly.
//
// Every pixel becomes a weighted average of its neighbours, up to RADIUS pixels away. It is
// done in two passes, which gives the same answer as one big square window but needs far less work:
//   1. across: average along the row      2. down: average those results along the column
//
// Pixels are 4 bytes (red, green, blue, alpha). The weights are whole numbers that add up to 256,
// so everything is exact whole-number arithmetic. That means the CPU, the GPU and the plain
// TypeScript version must give exactly the same picture, down to the last bit.
#include <emscripten/emscripten.h>
#include <wasm_simd128.h>
#include <climits>
#include <cstdint>
#include <thread>
#include <vector>

static const int RADIUS = 8;             // the same as in src/blur/image.ts
static const int TAPS = 2 * RADIUS + 1;  // pixels averaged in each pass

static inline int clamp(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

// Pass 1 for one row. Past the edge of the picture, the edge pixel is used again.
// The largest possible sum is 255 x 256 = 65280, so 16 bits are enough.
static void across(const uint8_t* row, uint16_t* out, const uint8_t* weights, int W) {
  int x = 0;
  while (x < W) {
    if (x >= RADIUS && x + RADIUS + 4 <= W) {  // away from the edges: 4 pixels (16 bytes) at a time
      v128_t lo = wasm_i64x2_splat(0), hi = lo;
      for (int k = 0; k < TAPS; k++) {
        const v128_t p = wasm_v128_load(row + (x + k - RADIUS) * 4);
        const v128_t w = wasm_u8x16_splat(weights[k]);
        lo = wasm_i16x8_add(lo, wasm_u16x8_extmul_low_u8x16(p, w));
        hi = wasm_i16x8_add(hi, wasm_u16x8_extmul_high_u8x16(p, w));
      }
      wasm_v128_store(out + x * 4, lo);
      wasm_v128_store(out + x * 4 + 8, hi);
      x += 4;
    } else {
      for (int c = 0; c < 4; c++) {
        uint32_t sum = 0;
        for (int k = 0; k < TAPS; k++) sum += weights[k] * row[clamp(x + k - RADIUS, 0, W - 1) * 4 + c];
        out[x * 4 + c] = (uint16_t)sum;
      }
      x++;
    }
  }
}

// Pass 2 for one row: `rows` are the TAPS rows of pass 1 around it.
// Adding 32768 before dividing by 65536 (>> 16) rounds to the nearest whole number.
static void down(const uint16_t* const* rows, uint8_t* out, const uint8_t* weights, int W) {
  const int n = W * 4;
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    v128_t a = wasm_i32x4_splat(32768), b = a, c = a, d = a;
    for (int k = 0; k < TAPS; k++) {
      const v128_t w = wasm_u16x8_splat(weights[k]);
      const v128_t p = wasm_v128_load(rows[k] + i), q = wasm_v128_load(rows[k] + i + 8);
      a = wasm_i32x4_add(a, wasm_u32x4_extmul_low_u16x8(p, w));
      b = wasm_i32x4_add(b, wasm_u32x4_extmul_high_u16x8(p, w));
      c = wasm_i32x4_add(c, wasm_u32x4_extmul_low_u16x8(q, w));
      d = wasm_i32x4_add(d, wasm_u32x4_extmul_high_u16x8(q, w));
    }
    const v128_t ab = wasm_u16x8_narrow_i32x4(wasm_u32x4_shr(a, 16), wasm_u32x4_shr(b, 16));
    const v128_t cd = wasm_u16x8_narrow_i32x4(wasm_u32x4_shr(c, 16), wasm_u32x4_shr(d, 16));
    wasm_v128_store(out + i, wasm_u8x16_narrow_i16x8(ab, cd));
  }
  for (; i < n; i++) {
    uint32_t sum = 32768;
    for (int k = 0; k < TAPS; k++) sum += (uint32_t)weights[k] * rows[k][i];
    out[i] = (uint8_t)(sum >> 16);
  }
}

// Works out rows begin .. end-1 of the input. `scratch` holds the last TAPS rows of pass 1, so
// each row goes through pass 1 only once and the numbers stay in the CPU's fast cache.
static void blur_rows(const uint8_t* in, uint8_t* out, uint16_t* scratch, const uint8_t* weights,
                      int W, int in_rows, int first, int begin, int end) {
  int ready = begin - RADIUS < 0 ? 0 : begin - RADIUS;  // the next row that needs pass 1
  for (int y = begin; y < end; y++) {
    for (; ready <= y + RADIUS && ready < in_rows; ready++) {
      across(in + (size_t)ready * W * 4, scratch + (size_t)(ready % TAPS) * W * 4, weights, W);
    }
    const uint16_t* rows[TAPS];
    for (int k = 0; k < TAPS; k++) {
      rows[k] = scratch + (size_t)(clamp(y + k - RADIUS, 0, in_rows - 1) % TAPS) * W * 4;
    }
    down(rows, out + (size_t)(y - first) * W * 4, weights, W);
  }
}

static std::vector<std::thread> g_running;

extern "C" {

// Bytes of scratch memory each thread needs for pictures W pixels wide.
EMSCRIPTEN_KEEPALIVE
int blur_scratch_bytes(int W) { return TAPS * W * 4 * (int)sizeof(uint16_t); }

// Starts the threads and returns at once, like matmul_start() in matmul.cpp.
//   in, in_rows   the rows the job can see (its own rows plus up to RADIUS neighbours on each side)
//   first, rows   which of those rows to work out; the results go to `out`
// Returns the number of threads started, or -1 if a job is still running. Wait until *done
// reaches that number, then call blur_finish().
EMSCRIPTEN_KEEPALIVE
int blur_start(const uint8_t* in, uint8_t* out, uint8_t* scratch, const uint8_t* weights,
               int W, int in_rows, int first, int rows, int threads, int* done) {
  if (!g_running.empty()) return -1;
  __atomic_store_n(done, 0, __ATOMIC_SEQ_CST);
  if (W <= 0 || rows <= 0) return 0;
  threads = clamp(threads, 1, rows);

  const int per_thread = (rows + threads - 1) / threads;  // rounded up
  for (int t = 0; t * per_thread < rows; t++) {
    const int begin = first + t * per_thread;
    const int end = begin + per_thread < first + rows ? begin + per_thread : first + rows;
    uint16_t* mine = (uint16_t*)(scratch + (size_t)t * blur_scratch_bytes(W));
    g_running.emplace_back([=] {
      blur_rows(in, out, mine, weights, W, in_rows, first, begin, end);
      __atomic_fetch_add(done, 1, __ATOMIC_SEQ_CST);        // "my rows are ready"
      __builtin_wasm_memory_atomic_notify(done, UINT_MAX);  // wake TypeScript's Atomics.waitAsync
    });
  }
  return (int)g_running.size();
}

// Joins the finished threads so their workers go back to the pool for next time.
EMSCRIPTEN_KEEPALIVE
void blur_finish() {
  for (auto& w : g_running) w.join();
  g_running.clear();
}

}  // extern "C"

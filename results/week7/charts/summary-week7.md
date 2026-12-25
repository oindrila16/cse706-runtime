# CSE706 week seven results

## Guideline: when to split and when not to

- The GPU is only fast when it works steadily. The same multiply (n = 1024) took 6.27 ms back to back, 18.9 ms after a 20 ms pause and 8.42 ms after a CPU-only run. The results below are for steady work.
- Overheads: the GPU spends at least half its time on the shader itself only from n = 1024; Wasm reaches that from n = 128. Below that, overheads take most of the time.
- Fixed cost per call: GPU 0.501 ms vs Wasm 0.058 ms; top speed: GPU 387 vs Wasm 108 GFLOP/s.
- Adaptive learning costs the time of 585 normal runs at n = 128, 189 normal runs at n = 256, 251 normal runs at n = 512, 240 normal runs at n = 1024, 41.4 normal runs at n = 2048, so a job that runs only a few times is better off with a fixed choice.
- With all 10 CPU threads, GPU only beats CPU only from n = 512; below that, use the CPU.
- A split never beat the best single engine by 5% or more. Splitting does not pay off on this machine at these sizes.
- While both run at once, the GPU runs 1.92x and the CPU 1.09x slower than alone (median). This eats much of the gain from splitting. Possible reasons: they share memory and power, and the GPU rests while the CPU finishes.
- Under background CPU load, adaptive used GPU only in 40 of 40 runs (9.53 ms). GPU only itself took 17.4 ms in one block and 13.2 ms in another, so the machine's speed was drifting. These blocks can't show that adaptive is faster than GPU only. They do show that CPU only suffers most (34.1 ms).

## Bug checks

15 tests, 1655 cases, 0 failures (Chrome 159, 10 CPU threads, 2026-12-25; fuzz 1000, stress 1000).

| Group | Test | Passed | Finding |
|---|---|---|---|
| regression | Bug 1: compare() catches NaN anywhere | 8 of 8 | - |
| regression | Bug 2: tiny/huge shares keep both sides busy | 442 of 442 | share 1% of 32 rows -> 1 GPU row (was 0) |
| policy | Real 1024 case: a slow calibration run no longer traps the runtime in split mode | 1 of 1 | old policy: still split after 200 runs (avg 9.9 ms); new: gpu-only from run 136 (avg 6.4 ms over the last 20) |
| policy | Real 2048 case: fewer costly probes once GPU only is clearly best | 1 of 1 | probes in 200 runs: old 17, new 4; time lost vs always GPU only: old 2.19 s, new 1.91 s |
| policy | Bug 10: a GPU that slows down after other work no longer misleads the runtime | 20 of 20 | GPU only is best here (6.3 ms): the old policy chose it at once and stayed in 0 of 20 tries (avg 9.7 ms a run), the new one in 20 (avg 8.0 ms, trials included) |
| policy | Real 512 case: a split that is best is kept | 1 of 1 | ends in split at 51% GPU; 19 runs spent on trials in 60 |
| policy | Tiny 3-row matrix: the policy stays sane | 50 of 50 | - |
| fuzz | Random sizes, shares and thread counts vs the reference | 1000 of 1000 | worst error was 0.1% of the allowed tolerance |
| special | Zeros, overflow, NaN, infinity x 0 and tiny numbers agree with the reference | 15 of 15 | GPU flushes denormal numbers to zero; split flushes denormal numbers to zero |
| seam | Rows on both sides of the GPU/CPU seam are right | 70 of 70 | - |
| fault | Two GPU jobs at once: the second gets a clear error | 1 of 1 | "a GPU job is already running: wait for it before starting another" |
| fault | Two Wasm jobs at once: the second gets a clear error | 1 of 1 | "a Wasm job is already running: wait for it before starting another" |
| fault | Wasm out of memory: clear error, nothing leaked, still works after | 1 of 1 | "Wasm out of memory: matrices too big"; small block address before 70976, after 70976 |
| fault | GPU lost: the CPU takes over, then the GPU comes back | 3 of 3 | lost noticed: yes, CPU fallback right: yes, GPU back after initGpu: yes |
| stress | Many runs in a row: right answers, Wasm memory stays flat | 41 of 41 | 1000 runs in 0.8 s; small block address moved by 0 bytes (limit 1 MB) |

## Overheads

Chrome 159, 10 CPU threads, 2026-12-25.

### Fixed cost and top speed of each engine

| Engine | Fixed cost per call | Top speed | Fit R² |
|---|---|---|---|
| WebGPU | 0.501 ms | 387 GFLOP/s | 0.943 |
| Wasm, 1 thread | 0.014 ms | 25.7 GFLOP/s | 0.992 |
| Wasm, 10 threads | 0.058 ms | 108 GFLOP/s | 0.964 |

### GPU: median ms per step

| Size | Total | Shader (useful work) | Waiting for the GPU | Upload A, B | Read C back | Other |
|---|---|---|---|---|---|---|
| 16 | 0.640 | 0.000 (0%) | 0.417 (65%) | 0.038 (6%) | 0.185 (29%) | 0.000 (0%) |
| 32 | 0.655 | 0.000 (0%) | 0.420 (64%) | 0.045 (7%) | 0.195 (30%) | 0.000 (0%) |
| 64 | 0.660 | 0.000 (0%) | 0.417 (63%) | 0.045 (7%) | 0.185 (28%) | 0.012 (2%) |
| 128 | 0.693 | 0.000 (0%) | 0.425 (61%) | 0.072 (10%) | 0.193 (28%) | 0.003 (0%) |
| 256 | 0.870 | 0.066 (8%) | 0.424 (49%) | 0.170 (20%) | 0.205 (24%) | 0.005 (1%) |
| 512 | 1.84 | 0.524 (28%) | 0.433 (23%) | 0.600 (33%) | 0.285 (15%) | 0.002 (0%) |
| 1024 | 6.20 | 4.26 (69%) | 0.603 (10%) | 0.765 (12%) | 0.565 (9%) | 0.005 (0%) |
| 2048 | 39.6 | 33.8 (85%) | 0.536 (1%) | 3.51 (9%) | 1.71 (4%) | 0.067 (0%) |

Shader times below about 0.066 ms show as 0, because the browser rounds the GPU's clock.

### Wasm, 10 threads: median ms per step

| Size | Total | Threads computing (useful work) | Copy A, B in | Copy C out | Start threads | Other |
|---|---|---|---|---|---|---|
| 16 | 0.050 | 0.013 (25%) | 0.000 (0%) | 0.015 (30%) | 0.020 (40%) | 0.003 (5%) |
| 32 | 0.053 | 0.015 (29%) | 0.000 (0%) | 0.015 (29%) | 0.017 (33%) | 0.005 (10%) |
| 64 | 0.078 | 0.028 (35%) | 0.000 (0%) | 0.020 (26%) | 0.020 (26%) | 0.010 (13%) |
| 128 | 0.127 | 0.073 (57%) | 0.005 (4%) | 0.027 (22%) | 0.020 (16%) | 0.002 (2%) |
| 256 | 0.440 | 0.365 (83%) | 0.015 (3%) | 0.035 (8%) | 0.020 (5%) | 0.005 (1%) |
| 512 | 2.47 | 2.28 (92%) | 0.055 (2%) | 0.105 (4%) | 0.025 (1%) | 0.005 (0%) |
| 1024 | 18.4 | 17.8 (97%) | 0.210 (1%) | 0.385 (2%) | 0.030 (0%) | 0.010 (0%) |
| 2048 | 135 | 133 (98%) | 0.822 (1%) | 1.44 (1%) | 0.055 (0%) | 0.000 (0%) |

### One-off and runtime costs

- Getting the GPU and compiling the shader: 1.02 ms (once per page).
- Loading Wasm and starting its workers: 13.7 ms (once per page).
- The adaptive controller's arithmetic: 0.22 µs per run.
- Calibration at n = 128: 71.7 ms, the time of 585 runs on the best single engine.
- Calibration at n = 256: 84.2 ms, the time of 189 runs on the best single engine.
- Calibration at n = 512: 424 ms, the time of 251 runs on the best single engine.
- Calibration at n = 1024: 1482 ms, the time of 240 runs on the best single engine.
- Calibration at n = 2048: 1636 ms, the time of 41.4 runs on the best single engine.

### Does the GPU keep its speed?

The same GPU-only multiply at n = 1024, median ms.

| What came just before | Total | Shader only |
|---|---|---|
| back to back | 6.27 | 4.26 |
| after a 20 ms pause | 18.9 | 9.14 |
| after a CPU-only run | 8.42 | 5.80 |

## When does splitting pay off?

Chrome 159, 10 CPU threads, 2026-12-25.

### Model inputs

GPU: fixed cost 0.575 ms, 385 GFLOP/s.

| CPU threads | CPU fixed cost | CPU speed | GPU slow-down while splitting | CPU slow-down while splitting |
|---|---|---|---|---|
| 1 | 0.015 ms | 26.1 GFLOP/s | 1.92x | 1.04x |
| 2 | 0.013 ms | 45.4 GFLOP/s | 1.87x | 1.09x |
| 4 | 0.046 ms | 71.4 GFLOP/s | 1.92x | 1.13x |
| 10 | 0.101 ms | 109 GFLOP/s | 1.97x | 1.09x |

### Winners

| CPU threads | Size | CPU only ms | GPU only ms | Measured winner | Plain model | Model with slow-down |
|---|---|---|---|---|---|---|
| 1 | 128 | 0.175 | 0.525 | CPU only, 0.175 ms | CPU only, 0.176 ms | CPU only, 0.176 ms |
| 1 | 256 | 1.36 | 0.700 | GPU only, 0.700 ms | GPU only, 0.662 ms | GPU only, 0.662 ms |
| 1 | 512 | 10.3 | 1.67 | GPU only, 1.67 ms | GPU only, 1.27 ms | GPU only, 1.27 ms |
| 1 | 1024 | 81.1 | 6.33 | GPU only, 6.33 ms | Split 93%, 5.85 ms | GPU only, 6.16 ms |
| 1 | 2048 | 645 | 40.6 | GPU only, 40.6 ms | Split 94%, 42.6 ms | GPU only, 45.3 ms |
| 2 | 128 | 0.105 | 0.520 | CPU only, 0.105 ms | CPU only, 0.105 ms | CPU only, 0.105 ms |
| 2 | 256 | 0.760 | 0.700 | GPU only, 0.700 ms | GPU only, 0.662 ms | GPU only, 0.662 ms |
| 2 | 512 | 5.65 | 1.72 | GPU only, 1.72 ms | GPU only, 1.27 ms | GPU only, 1.27 ms |
| 2 | 1024 | 49.4 | 6.27 | GPU only, 6.27 ms | Split 89%, 5.62 ms | GPU only, 6.16 ms |
| 2 | 2048 | 378 | 40.4 | GPU only, 40.4 ms | Split 90%, 40.9 ms | GPU only, 45.3 ms |
| 4 | 128 | 0.105 | 0.520 | CPU only, 0.105 ms | CPU only, 0.105 ms | CPU only, 0.105 ms |
| 4 | 256 | 0.510 | 0.715 | CPU only, 0.510 ms | CPU only, 0.516 ms | CPU only, 0.516 ms |
| 4 | 512 | 3.56 | 1.71 | GPU only, 1.71 ms | Split 73%, 1.17 ms | GPU only, 1.27 ms |
| 4 | 1024 | 32.5 | 6.33 | GPU only, 6.33 ms | Split 83%, 5.30 ms | GPU only, 6.16 ms |
| 4 | 2048 | 244 | 40.6 | GPU only, 40.6 ms | Split 84%, 38.6 ms | GPU only, 45.3 ms |
| 10 | 128 | 0.135 | 0.530 | CPU only, 0.135 ms | CPU only, 0.139 ms | CPU only, 0.139 ms |
| 10 | 256 | 0.455 | 0.705 | CPU only, 0.455 ms | CPU only, 0.409 ms | CPU only, 0.409 ms |
| 10 | 512 | 2.56 | 1.69 | GPU only, 1.69 ms | Split 63%, 1.11 ms | GPU only, 1.27 ms |
| 10 | 1024 | 19.4 | 6.27 | GPU only, 6.27 ms | Split 76%, 4.93 ms | GPU only, 6.16 ms |
| 10 | 2048 | 152 | 40.5 | GPU only, 40.5 ms | Split 78%, 35.5 ms | GPU only, 45.3 ms |

The plain model picked the measured winner in 10 of 20 cases; with slow-down factors, 20 of 20.

### Interference

n = 1024, 40 rounds per phase, 10 busy workers in the middle phase.

| Phase | Adaptive | Fixed best-before | CPU only | GPU only | Adaptive / best option |
|---|---|---|---|---|---|
| quiet-before | 6.81 | 6.28 | 20.8 | 6.28 | 1.09x |
| busy | 9.53 | 17.4 | 34.1 | 13.2 | 0.72x |
| quiet-after | 14.1 | 13.1 | 21.4 | 6.31 | 2.24x |

"Fixed best-before" was GPU only, so that column and the GPU only column time the same work in two blocks. Their difference is drift, not a real gain, so don't quote the last column as a win or a loss.

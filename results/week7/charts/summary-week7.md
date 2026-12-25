# CSE706 week seven results

## Guideline: when to split and when not to

- Overheads: the GPU spends at least half its time on the shader itself only from n = 32; Wasm reaches that from n = 256. Below that, fixed costs decide the time.
- Fixed cost per call: GPU 0.884 ms vs Wasm 0.118 ms; top speed: GPU 350 vs Wasm 123 GFLOP/s.
- Adaptive calibration costs about 22.2 runs' worth of time (n = 2048), so a job that runs only a few times is better off with a fixed choice.
- With all 10 CPU threads, GPU only beats CPU only from n = 512; below that, use the CPU.
- A split won in 11 of 20 cases: n = 256 with 1 thread (50% GPU, 1.40x faster than the best single engine); n = 512 with 1 thread (75% GPU, 1.17x faster than the best single engine); n = 1024 with 1 thread (90% GPU, 1.21x faster than the best single engine); n = 512 with 2 threads (90% GPU, 1.08x faster than the best single engine); n = 1024 with 2 threads (75% GPU, 1.18x faster than the best single engine); n = 2048 with 2 threads (90% GPU, 1.07x faster than the best single engine); n = 512 with 4 threads (75% GPU, 1.19x faster than the best single engine); n = 2048 with 4 threads (90% GPU, 1.05x faster than the best single engine); n = 512 with 10 threads (75% GPU, 1.18x faster than the best single engine); n = 1024 with 10 threads (50% GPU, 1.33x faster than the best single engine); n = 2048 with 10 threads (90% GPU, 1.06x faster than the best single engine).
- While both run at once, the GPU runs 1.17x and the CPU 1.00x slower than alone (median). They compete for memory and power, which eats much of the gain from splitting.
- Under background CPU load, adaptive ran at 0.95x the best option for that phase, while the fixed split chosen before the load ran at 1.00x.

## Bug checks

14 tests, 1635 cases, 0 failures (Chrome 159, 10 CPU threads, 2026-12-25; fuzz 1000, stress 1000).

| Group | Test | Passed | Finding |
|---|---|---|---|
| regression | Bug 1: compare() catches NaN anywhere | 8 of 8 | - |
| regression | Bug 2: tiny/huge shares keep both sides busy | 442 of 442 | share 1% of 32 rows -> 1 GPU row (was 0) |
| policy | Real 1024 case: a slow calibration run no longer traps the runtime in split mode | 1 of 1 | old policy: still split after 60 runs (avg 10.0 ms); new: gpu-only from run 23 (avg 6.7 ms over the last 20) |
| policy | Real 2048 case: fewer costly probes once GPU only is clearly best | 1 of 1 | probes in 200 runs: old 17, new 4; time lost vs always GPU only: old 2.19 s, new 0.88 s |
| policy | Real 512 case: a split that is best is kept | 1 of 1 | ends in split at 51% GPU; 5 end checks in 60 runs |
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
| WebGPU | 0.884 ms | 350 GFLOP/s | 0.819 |
| Wasm, 1 thread | 0.036 ms | 25.4 GFLOP/s | 0.939 |
| Wasm, 10 threads | 0.118 ms | 123 GFLOP/s | 0.976 |

### GPU: median ms per step

| Size | Total | Shader (useful work) | Upload A, B | Read C back | Buffers | Other |
|---|---|---|---|---|---|---|
| 16 | 1.17 | 0.572 (49%) | 0.078 (7%) | 0.497 (43%) | 0.005 (0%) | 0.018 (1%) |
| 32 | 1.07 | 0.708 (66%) | 0.075 (7%) | 0.290 (27%) | 0.005 (0%) | 0.000 (0%) |
| 64 | 1.32 | 0.837 (63%) | 0.080 (6%) | 0.400 (30%) | 0.000 (0%) | 0.005 (0%) |
| 128 | 1.56 | 0.950 (61%) | 0.133 (9%) | 0.467 (30%) | 0.000 (0%) | 0.007 (0%) |
| 256 | 1.33 | 0.800 (60%) | 0.257 (19%) | 0.255 (19%) | 0.002 (0%) | 0.018 (1%) |
| 512 | 1.93 | 1.00 (52%) | 0.620 (32%) | 0.310 (16%) | 0.000 (0%) | 0.000 (0%) |
| 1024 | 6.70 | 5.10 (76%) | 0.900 (13%) | 0.688 (10%) | 0.000 (0%) | 0.010 (0%) |
| 2048 | 40.6 | 34.4 (85%) | 4.35 (11%) | 1.90 (5%) | 0.005 (0%) | 0.000 (0%) |

### Wasm, 10 threads: median ms per step

| Size | Total | Threads computing (useful work) | Copy A, B in | Copy C out | Start threads | Other |
|---|---|---|---|---|---|---|
| 16 | 0.092 | 0.038 (41%) | 0.000 (0%) | 0.020 (22%) | 0.023 (24%) | 0.012 (14%) |
| 32 | 0.118 | 0.042 (36%) | 0.000 (0%) | 0.032 (28%) | 0.035 (30%) | 0.008 (6%) |
| 64 | 0.143 | 0.055 (39%) | 0.000 (0%) | 0.040 (28%) | 0.040 (28%) | 0.008 (5%) |
| 128 | 0.183 | 0.090 (49%) | 0.008 (4%) | 0.040 (22%) | 0.030 (16%) | 0.015 (8%) |
| 256 | 0.403 | 0.308 (76%) | 0.015 (4%) | 0.045 (11%) | 0.025 (6%) | 0.010 (2%) |
| 512 | 2.31 | 2.12 (91%) | 0.055 (2%) | 0.108 (5%) | 0.025 (1%) | 0.010 (0%) |
| 1024 | 16.9 | 16.3 (96%) | 0.212 (1%) | 0.395 (2%) | 0.030 (0%) | 0.000 (0%) |
| 2048 | 129 | 126 (98%) | 0.825 (1%) | 1.55 (1%) | 0.060 (0%) | 0.025 (0%) |

### One-off and runtime costs

- Getting the GPU and compiling the shader: 4.08 ms (once per page).
- Loading Wasm and starting its workers: 12.3 ms (once per page).
- The adaptive controller's arithmetic: 0.05 µs per run.
- Calibration at n = 128: 7.84 ms, the time of 43.6 runs on the best single engine.
- Calibration at n = 256: 10.2 ms, the time of 25.8 runs on the best single engine.
- Calibration at n = 512: 29.7 ms, the time of 14.4 runs on the best single engine.
- Calibration at n = 1024: 134 ms, the time of 9.97 runs on the best single engine.
- Calibration at n = 2048: 891 ms, the time of 22.2 runs on the best single engine.

## When does splitting pay off?

Chrome 159, 10 CPU threads, 2026-12-25.

### Model inputs

GPU: fixed cost 0.600 ms, 326 GFLOP/s.

| CPU threads | CPU fixed cost | CPU speed | GPU slow-down while splitting | CPU slow-down while splitting |
|---|---|---|---|---|
| 1 | 0.333 ms | 28.6 GFLOP/s | 1.91x | 0.92x |
| 2 | 0.042 ms | 54.4 GFLOP/s | 1.13x | 1.02x |
| 4 | 0.097 ms | 80.1 GFLOP/s | 1.21x | 0.99x |
| 10 | 0.129 ms | 118 GFLOP/s | 1.03x | 1.01x |

### Winners

| CPU threads | Size | CPU only ms | GPU only ms | Measured winner | Plain model | Model with slow-down |
|---|---|---|---|---|---|---|
| 1 | 128 | 0.455 | 1.17 | CPU only, 0.455 ms | CPU only, 0.480 ms | CPU only, 0.480 ms |
| 1 | 256 | 2.04 | 1.29 | Split 50%, 0.925 ms | GPU only, 0.703 ms | GPU only, 0.703 ms |
| 1 | 512 | 9.06 | 4.10 | Split 75%, 3.50 ms | GPU only, 1.42 ms | GPU only, 1.42 ms |
| 1 | 1024 | 72.8 | 15.6 | Split 90%, 12.9 ms | Split 92%, 6.74 ms | GPU only, 7.20 ms |
| 1 | 2048 | 592 | 41.1 | GPU only, 41.1 ms | Split 92%, 49.2 ms | GPU only, 53.4 ms |
| 2 | 128 | 0.120 | 0.505 | CPU only, 0.120 ms | CPU only, 0.119 ms | CPU only, 0.119 ms |
| 2 | 256 | 0.645 | 0.705 | CPU only, 0.645 ms | CPU only, 0.659 ms | CPU only, 0.659 ms |
| 2 | 512 | 4.70 | 1.71 | Split 90%, 1.58 ms | Split 76%, 1.30 ms | GPU only, 1.42 ms |
| 2 | 1024 | 40.5 | 13.6 | Split 75%, 11.5 ms | Split 85%, 6.28 ms | GPU only, 7.20 ms |
| 2 | 2048 | 337 | 42.0 | Split 90%, 39.4 ms | Split 86%, 46.1 ms | GPU only, 53.4 ms |
| 4 | 128 | 0.145 | 0.510 | CPU only, 0.145 ms | CPU only, 0.149 ms | CPU only, 0.149 ms |
| 4 | 256 | 0.600 | 0.800 | CPU only, 0.600 ms | CPU only, 0.516 ms | CPU only, 0.516 ms |
| 4 | 512 | 3.22 | 1.96 | Split 75%, 1.65 ms | Split 69%, 1.25 ms | GPU only, 1.42 ms |
| 4 | 1024 | 27.0 | 11.5 | GPU only, 11.5 ms | Split 79%, 5.90 ms | GPU only, 7.20 ms |
| 4 | 2048 | 211 | 42.0 | Split 90%, 39.8 ms | Split 80%, 43.1 ms | Split 77%, 50.0 ms |
| 10 | 128 | 0.160 | 0.550 | CPU only, 0.160 ms | CPU only, 0.165 ms | CPU only, 0.165 ms |
| 10 | 256 | 0.450 | 0.765 | CPU only, 0.450 ms | CPU only, 0.413 ms | CPU only, 0.413 ms |
| 10 | 512 | 2.46 | 1.96 | Split 75%, 1.66 ms | Split 58%, 1.17 ms | Split 58%, 1.20 ms |
| 10 | 1024 | 18.5 | 13.8 | Split 50%, 10.4 ms | Split 72%, 5.44 ms | Split 71%, 5.54 ms |
| 10 | 2048 | 136 | 41.5 | Split 90%, 39.2 ms | Split 73%, 39.4 ms | Split 73%, 40.5 ms |

The plain model picked the measured winner in 16 of 20 cases; with slow-down factors, 13 of 20.

### Interference

n = 1024, 20 rounds per phase, 10 busy workers in the middle phase.

| Phase | Adaptive | Fixed best-before | CPU only | GPU only | Adaptive / best option |
|---|---|---|---|---|---|
| quiet-before | 8.54 | 10.2 | 18.3 | 9.85 | 0.87x |
| busy | 12.2 | 12.8 | 24.8 | 14.8 | 0.95x |
| quiet-after | 13.5 | 14.1 | 26.1 | 13.9 | 0.97x |

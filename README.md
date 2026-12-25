# CSE706 week seven starter

Builds on week six. This week answers the three faculty points: check bugs, measure overheads,
and say when CPU + GPU splitting pays off and when it doesn't.

1. **Bug fixes** (each has a "Week seven bug fix" comment in the code):
   - `src/matrix.ts` `compare()` missed a NaN unless it was the last number.
   - `src/split.ts` `gpuRowsFor()` could give one side 0 rows for a 1% or 99% "split".
   - `src/split.ts` the CPU's time included the GPU's upload, which pushed the adaptive split toward the GPU.
   - `src/mm-gpu.ts` two GPU jobs at once crashed; a lost GPU was never noticed (now the CPU takes over).
   - `src/mm-wasm.ts` + `cpp/matmul.cpp` two Wasm jobs at once mixed up threads; errors leaked Wasm memory.
   - `build-wasm.sh` `-sABORTING_MALLOC=0`: out of memory used to crash Wasm instead of giving an error.
   - `src/adaptive.ts` (from the first real-GPU results) GPU only was timed once and never again while
     splitting, so one slow run kept the 1024 case splitting; and probes every 10 runs cost a lot at 2048.
     Now calibration uses the median of 3, the runtime re-checks the faster single engine every 10 split runs,
     and waits longer between probes that lose (10, 20, 40, 80).
   - `src/adaptive.ts`, `src/when.ts`, `src/overheads.ts`, `src/demo.ts` (from the first real week seven results)
     the GPU takes several GPU-only runs in a row to reach full speed. Taking turns with the CPU made it look about
     twice as slow at 1024, so the runtime could leave GPU only, and the studies timed it unfairly. Now every
     option is repeated until its time stops falling before it is judged or timed (`src/steady.ts`).
     `src/old-policy.ts` keeps the first week seven rules, only so the bug checks can compare old and new.
2. `src/check-bugs.ts` and **Run bug checks**: regression tests, fuzz test, special values, split seam,
   faults (two jobs at once, out of memory, GPU lost) and a stress/leak test. Saves `week7-bugs.json`.
3. `src/overheads.ts` and **Run overhead study**: times every step of a GPU and a Wasm multiply, fits
   time = fixed cost + work / speed, measures the runtime's own costs, and checks
   if the GPU keeps its speed after a pause or a CPU run. Saves `week7-overheads.json`.
4. `src/when.ts` and **Run when-to-split study**: a decision map (size x CPU threads) compared with a model,
   and an interference test (busy background workers in the middle). Saves `week7-when.json`.
5. `scripts/make-charts-week7.mjs` (`npm run charts7`): reads `results/week7/` and writes 5 charts and
   `summary-week7.md` with a when / when-not guideline.

The page design and the live demo box (`index.html`, `src/style.css`, `src/log.ts`, `src/ui.ts`, `src/demo.ts`,
`src/fonts/`) are included, so copying this starter over the project keeps the new look.

## Run it

```sh
npm install
sh build-wasm.sh     # C++ changed this week
npm run dev          # press the three week-seven buttons, one at a time
mkdir -p results/week7
mv ~/Downloads/week7-*.json results/week7/
npm run charts7
open results/week7/charts
```

---

# CSE706 week six starter

Builds on week five. This week is the written report. Nothing in the runtime changes; the new pieces are:

1. `report/report.md`: the report template. Every section has notes on what to write (inside `<!-- -->`,
   never printed) and `TODO` lines to replace.
2. `report/figures/architecture.svg`: a design diagram of the runtime for the Design section.
3. `scripts/make-report.mjs` (`npm run report`): fills the template's `{{figure:...}}`, `{{table:...}}`,
   `{{key-numbers}}` and `{{machine}}` markers from `results/final/charts/` (made by `npm run charts`),
   numbers the figures and tables, and writes `report/build/report.html` and, using Chrome, `report/build/report.pdf`.
   It ends by listing the TODOs still left and the word count.

## Run it

```sh
npm install
npm run charts       # if results/final/charts is missing or out of date
npm run report
open report/build/report.pdf
```

---

# CSE706 week five starter

Builds on week four. This week is the final measurement run on the MacBook Air M5, plus charts:

1. `src/final.ts` and the **Run final benchmarks** button: runs the week-two, week-three and week-four
   benchmarks one after the other, 3 times ("repeats"), with a 60-second cool-down before each.
   It refuses to start on battery, counts how often the tab was hidden, keeps the screen on, and
   downloads one JSON file per benchmark (`final-r<repeat>-<matmul|split|adaptive>.json`).
   Settings go in the address: `http://localhost:5173/?repeats=1&cooldown=5&sizes=128,256` for a quick try.
2. `src/bench.ts`, `src/bench-split.ts`, `src/bench-adaptive.ts`: each now accepts a list of sizes.
3. `scripts/make-charts.mjs` (`npm run charts`): reads `results/final/*.json` and writes, into `results/final/charts/`,
   four charts (SVG + PNG, 16:9), `summary.md` (tables, key numbers, run conditions) and one CSV per benchmark.
   Within a repeat it takes the median of the timed runs; across repeats it shows the median and the low-high range.

The C++ code, `build-wasm.sh` and the week-four runtime are unchanged.

## Run it

```sh
npm install
npm run dev          # open the http://localhost:5173/ link it prints, press "Run final benchmarks"
mkdir -p results/final
mv ~/Downloads/final-r*.json results/final/
npm run charts
open results/final/charts
```

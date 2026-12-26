# Image blur, the second task

A 17 x 17 Gaussian blur of a picture, done by the CPU (C++/WebAssembly), the GPU (WebGPU), both at
once, or the adaptive runtime. It has its own page, so the matrix multiply page and its results stay as they were.

- `blur.html`, `src/blur/main.ts`, `demo.ts`: the page, http://localhost:5173/blur.html
- `cpp/blur.cpp`, `src/blur/wasm.ts`: the CPU version. `src/blur/gpu.ts`: the GPU version.
- `src/blur/job.ts`, `split.ts`: gives the GPU the top rows and the CPU the rest. A blurred row needs the
  8 rows above and below it, so each side also reads up to 8 input rows of the other side.
- `src/blur/adaptive.ts`: uses the rules in `src/adaptive.ts` without any change.
- `src/blur/checks.ts`: all engines must give exactly the same picture as plain TypeScript (0 wrong pixels allowed).
- `src/blur/study.ts`: the timing tests. Saves `blur-results.json`.

Run `npm run dev`, open the page, press **Run blur tests**. For a quick try, open
`/blur.html?sizes=256,512&repeats=1`. `build-blur.sh` is only needed after changing `cpp/blur.cpp`.

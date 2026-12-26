---
title: "Adaptive CPU-GPU Co-Execution of Matrix Multiplication in the Browser"
authors: "TODO: Your Name and Teammate Name"
course: "CSE706, TODO: semester and year"
date: "TODO: submission date"
---

<!--
HOW THIS FILE WORKS
- Write in plain Markdown. Lines inside these arrow brackets are notes for you; they never show in the PDF.
- Replace every TODO. `npm run report` lists the TODOs that are left.
- Lines like {{table:baseline|...}} and {{figure:...|...}} are filled in by `npm run report`
  from results/final/charts. Leave them on a line of their own.
- Never type numbers from the tables by hand into the text without checking them against the table.
-->

## Abstract

<!-- 150 to 200 words, written LAST. Four sentences in this order:
1. The problem: browsers now have both multi-threaded WebAssembly and WebGPU, but a page has to choose where work runs.
2. What you built: a runtime that splits one matrix multiply between the CPU (Wasm) and the GPU (WebGPU) and adapts the split.
3. The main result, with one number (from "Key numbers" in summary.md).
4. What it means, or the main limit. -->

TODO: abstract.

## 1. Introduction

<!-- About one page. Answer, in this order:
- Why does this matter? Web apps (ML in the browser, image processing, simulations) do heavy maths. The browser offers two engines for it.
- What is the gap? Most libraries pick ONE engine. Which one is faster depends on the device, the size, and what else is running.
- What did you do? One paragraph on the runtime.
- What are your contributions? A short numbered list, for example:
  1. A browser runtime that runs one matrix multiply on Wasm threads and WebGPU at the same time.
  2. An adaptive controller that picks the split from measured speeds, with no offline tuning.
  3. A measurement of fixed and adaptive splits on real hardware, with repeats.
- One sentence on how the report is organised. -->

TODO: introduction.

## 2. Background

<!-- Explain each term the way you would to a classmate from another lab. A short paragraph each:
- WebAssembly (Wasm): what it is, why C++ compiled to Wasm is faster than plain JavaScript/TypeScript.
- Wasm SIMD and threads: 128-bit vectors; threads are Web Workers sharing one SharedArrayBuffer.
  Why the page needs COOP/COEP headers ("cross-origin isolation").
- WebGPU and WGSL: GPU compute from a web page; a compute shader; workgroups; tiling in workgroup memory.
- Matrix multiplication: 2 n^3 floating-point operations; GFLOP/s = 2 n^3 / time.
Cite the WebAssembly and WebGPU specifications (see References). -->

TODO: background.

## 3. Related work

<!-- 4 to 6 short paragraphs, one per idea, each with a citation. Ideas to look up (in Google Scholar):
- CPU-GPU co-execution on native systems (e.g. StarPU, Qilin, OpenCL work-splitting papers).
- Static vs dynamic load balancing.
- ML in the browser: TensorFlow.js and ONNX Runtime Web (they have Wasm and WebGPU back ends but pick one).
- Studies of WebAssembly performance vs native code.
End with one sentence saying how your work differs. -->

TODO: related work.

## 4. Design

<!-- Explain the IDEA, not the code. Start with the figure, then walk through it. -->

{{figure:architecture|How the runtime splits one matrix multiply between the GPU and the CPU, and adapts the split.}}

<!-- Then cover, a short subsection each:
4.1 Row splitting: the GPU computes the first g rows of C, the CPU the rest; why rows (no extra merge work: each side writes its own rows).
4.2 The CPU side: C++ with SIMD, rows shared over a thread pool, started without blocking the page (Atomics.waitAsync).
4.3 The GPU side: 16 x 16 tiled WGSL shader; buffers reused between runs.
4.4 The adaptive controller: after each run, measure rows per millisecond on each side, smooth it
    (EMA with weight 0.3), move the share towards equal finishing times, at most 10 points per step,
    ignore changes under 1 point; clamp to 1-99%.
4.5 The policy: after 5 split runs, switch to CPU only or GPU only if that is more than 5% faster;
    try a split again every 10 runs in case things change.
Give the rule for the new share as an equation, for example:
    s_new = r_gpu / (r_gpu + r_cpu)
where r_gpu and r_cpu are the smoothed rows-per-millisecond of each side. -->

TODO: design.

## 5. Implementation

<!-- Half a page. Tools and versions (Emscripten, Vite, TypeScript, Chrome version from the table below),
build flags that matter (-O3, -msimd128, -pthread, pool size), how correctness was checked
(every result compared with a plain TypeScript reference, tolerance 1e-4 x K; 49 split checks and 42 adaptive checks pass).
Link your GitHub repository if your faculty allows it. -->

TODO: implementation.

## 6. Experimental setup

<!-- Someone else should be able to repeat your measurement from this section.
- Hardware: describe the machine at the level of detail your faculty expects.
- Browser and threads: filled in from your results (the line under this note).
- Sizes, warm-up runs (3), timed runs (10), median per repeat, 3 repeats, 60 s cool-down.
- Conditions: charger in, tab visible, other apps closed (Table "Run conditions" below shows this was checked).
- What "speed-up" means: CPU-only time divided by the other time. -->

Browser, CPU threads and date of the measurement run: {{machine}}.

TODO: experimental setup.

{{table:conditions|Run conditions for every result file.}}

## 7. Results

<!-- One subsection per question. For each: one sentence with the answer and its number, then the figure,
then the table, then 2-3 sentences on WHY. -->

### 7.1 How fast is each engine on its own?

TODO: one sentence answer with a number.

{{figure:1-baseline-gflops|Speed of each version on its own, in GFLOP/s (log scale).}}

{{table:baseline|Median time and speed of each version on its own.}}

TODO: explain why (memory bandwidth, SIMD width, GPU launch and copy overhead at small sizes).

### 7.2 Do fixed splits help?

TODO: one sentence answer with a number.

{{figure:2-split-speedup|Speed-up over CPU only for each fixed GPU share.}}

{{table:split|Median time for each fixed GPU share. Bold marks the fastest.}}

TODO: explain the shape of the curves.

### 7.3 Does the adaptive runtime find a good split by itself?

TODO: one sentence answer with a number.

{{figure:3-adaptive-vs-fixed|Adaptive compared with GPU only and with the best fixed split.}}

{{table:adaptive|Adaptive compared with fixed splits.}}

{{figure:4-adaptive-trace|The GPU share the runtime chose, run by run.}}

TODO: explain how quickly it settled and why it ended where it did.

<!-- Draft sentences made from your data. Rewrite them in your own words in the sections above,
then delete the next line. -->
{{key-numbers}}

## 8. Discussion and limitations

<!-- Be honest; examiners reward it. Cover at least:
- Only one machine and one browser, so results may not hold on other devices.
- Only one kernel (dense matrix multiply, float32).
- Timing in a browser: timer precision, background tabs, thermal slowdown on a fanless laptop.
- The GPU timer measures GPU work only; total time includes copies and waiting.
- The adaptive controller's settings (0.3, 10 points, 5%) were chosen by hand, not tuned.
- Anything in "Things to check" from summary.md. -->

TODO: discussion and limitations.

## 9. Future work

<!-- 3 to 5 bullets, each one sentence: more kernels (convolution, attention), more devices and browsers,
splitting by tiles instead of rows, using the controller inside an ML library. -->

TODO: future work.

## 10. Conclusion

<!-- One paragraph: what you built, the main number, the main limit. No new information. -->

TODO: conclusion.

## Contributions of each team member

<!-- Many courses ask for this. One or two lines each. -->

TODO: who did what.

## References

<!-- Number them in the order they are first cited, and cite in the text as [1], [2].
Check each one yourself before submitting; never cite a paper you have not opened. -->

1. W3C. *WebAssembly Core Specification*. https://www.w3.org/TR/wasm-core-2/
2. W3C. *WebGPU*. https://www.w3.org/TR/webgpu/
3. W3C. *WebGPU Shading Language (WGSL)*. https://www.w3.org/TR/WGSL/
4. Emscripten documentation. https://emscripten.org/docs/
5. TODO: related-work papers.

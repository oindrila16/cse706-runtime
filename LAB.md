# Extra tests (lab.html)

Adds one page and the folder `src/lab/`. No existing file is changed.

- `pause.ts`: how much slower the GPU is after a pause (pause length, GPU job, what happens in the pause, recovery).
- `smart.ts`: new adaptive rules that treat the mutual slowdown as a function of the share. The demo pages still use the old rules in `src/adaptive.ts`.
- `smart-check.ts`: tests the new rules on pretend computers. `adaptive-test.ts`: old and new rules on the real laptop.
- `shares.ts`: the decision map again, plus many shares between 70% and 95% at size 2048.
- `stats.ts`: middle half of the runs (IQR) and 95% confidence interval of the median.

Run `npm run dev` and open http://localhost:5173/lab.html. For a quick try that is not for results: `/lab.html?quick=1`.

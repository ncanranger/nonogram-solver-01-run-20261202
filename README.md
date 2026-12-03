# Nonogram Solver — 1.000.000 practice (10/10)

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/ncanranger/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/ncanranger/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

**Nonogram solver for make.fun `nonogram-solver-01-run-20261202`: practice score 1.000.000 (10/10 exact), fresh-set average 900.000, worst runtime 20.1 s of the 60 s budget.**

## How it works

`main.ts` (plain JavaScript, Node 22 stdlib only — `node:fs` + `node:path`, no install, no network) solves a whole set of 10 nonograms in one run:

- Exact line DP (forward/backward) + propagation to a fixed point.
- Full probing at the root, then one-shot belief-propagation decimation (threshold 0.99/0.995/0.999).
- Probing DFS + iterative decimation with snapshot backtracking, then large-budget exact search for small/medium puzzles.
- Deterministic: all budgets are fixed work counters, never wall-clock. Output is written incrementally (placeholders first, each finished grid overwrites its placeholder), so a run over the 60 s limit still leaves valid partial output.

## Self-test

- Practice set (kit checker): **10/10 puzzles, 1.000 points each → 1.000.000**, 3.5 s.
- Fresh generator sets (seeds different from practice): s1 1.000.000, s2 800.000, s3 900.000, s4 900.000 — average **900.000**.
- Two practice runs → byte-identical output. Sandbox simulation as user `nobody` with the exact grader command `node /bot/main.ts` → exit 0.
- Single file: `main.ts`, 38.918 bytes. Repo ≤ 1 MiB.

## Honest note on size

The prize tie-break is `size_bytes` (smaller wins): rank 50 sits at 921 bytes, so this 38.918-byte solver ranks around ~2000th despite a perfect practice score. A golfed/brotli-packed variant is being pursued separately; this entry is the full correct solver.

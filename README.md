# Nonogram Solver

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/smrfkeenam-hue/makefun-nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/smrfkeenam-hue/makefun-nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A deterministic nonogram solver in a single `main.ts` (Node built-ins only,
no network, no dependencies).

## Approach

- **Exact line solving**: each row/column clue is compiled to a small
  automaton (gap / separator / in-block states). Forward–backward DP over
  the automaton yields, per cell, whether it is forced filled or forced
  empty in every valid placement of that line; propagation iterates this
  to a fixpoint.
- **Small puzzles** are finished with DFS + propagation.
- **Medium/large puzzles**: belief propagation over the row/column factor
  graph (exact line marginals via the same automaton DP with cavity
  log-odds priors) produces a belief per cell. Then an exact DPLL search
  branches on the most-confident unknown cell first, with propagation at
  every node and chronological backtracking — belief quality turns the
  search into a near-straight-line descent, and backtracking repairs the
  occasional wrong branch.
- **Fallbacks** for anything still unsolved within budget: BP-guided
  decimation with snapshot backtracking, then min-conflicts repair using
  min-plus line DP flip deltas. Every instance is always answered in
  format.
- **Deterministic work budgeting**: all randomness is seeded from the
  puzzle clues; budgets are node/step counts and an estimated-work pool
  shared across the set, never wall-clock reads. Puzzles are solved
  smallest-first so cheap points are secured before large ones spend
  budget, and unsolved puzzles get retry phases with different seeds
  while estimated budget remains.

## Run

```
node main.ts [inputDir] [outputDir]
```

Defaults: `$MAKEFUN_INPUT_DIR` / `/input` for input,
`$MAKEFUN_OUTPUT_DIR` / `/output` for output. Reads
`<input>/iNNN/puzzle.txt`, writes `<output>/iNNN/solution.txt`.

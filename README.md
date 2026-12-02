[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/smrfkeenam-hue/makefun-nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/smrfkeenam-hue/makefun-nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

# Nonogram solver

Entry for the make.fun bounty "Build the best nonogram solver, 2 December 2026".
`main.ts` (Node 22, no dependencies) reads every instance under
`$MAKEFUN_INPUT_DIR` (default `/input`) and writes
`$MAKEFUN_OUTPUT_DIR/<id>/solution.txt` (default `/output`).

## Approach

- **Line solving**: each row/column clue is a small automaton; reachable-state
  sets are BigInt bitsets, so solving a line exactly (forward/backward DP)
  is O(n) bigint operations. Propagation runs to a fixed point.
- **Small puzzles**: line solving leaves only a few unknowns, finished by
  contradiction probing and depth-first search with propagation per node.
- **Large puzzles**: line solving forces almost nothing at 40+ a side, so
  these use belief propagation over the row/column factor graph — line
  factor marginals from a weighted forward/backward pass over the same
  automaton — with decimation (fix the most confident cells, repeat).
  Failed attempts retry with different damping, decimation rates and
  ranking noise; an exact search finishes once few cells remain free.
- **Deterministic**: effort is capped by a work budget (line-solve calls and
  BP sweeps), never wall-clock, and randomness is seeded from the clues, so
  repeated runs produce byte-identical output. Puzzles are solved smallest
  first, unused budget is recycled, and failures get a second pass with
  whatever budget remains.

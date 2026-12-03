# Nonogram Solver

A solver for make.fun's **"Build the best nonogram solver"** bounty
(`nonogram-solver-01-run-20261202`), written from scratch.

The competition puzzles are randomly planted grids (density ≈ 0.5) that
are guaranteed *not* to be solvable by line deduction alone. On such
puzzles plain constraint propagation settles almost nothing — on a
61×66 instance it fixes 2 of 4026 cells — so the solver combines three
layers:

1. **Exact line deduction.** A forward/backward dynamic program over a
   line's block placements computes, for every cell, how many
   placements cover it and whether some placement leaves it empty.
   Rows and columns are driven to a fixed point with a work queue.
   This layer never guesses and detects contradictions.
2. **Belief propagation.** The same DP, weighted by the crossing
   lines' messages (cavity probabilities), estimates a fill
   probability for every cell. The most confident cells are fixed in
   small batches (**decimation**), with exact propagation and a
   warm-started BP re-run after each batch.
3. **Belief-guided depth-first search.** Branches on the unknown cell
   the BP is most confident about, trying its preferred value first,
   with exact propagation at every node and occasional warm-started BP
   refreshes at shallow depths. If the first attempt (conservative
   decimation, damping 0.5) fails, a second attempt runs with
   different damping, more aggressive decimation, and restarted
   searches over deterministically perturbed beliefs.

All limits are counted in **work** (line analyses), never wall time,
and instances share one work pool split fairly across the set — so two
runs on the same input write byte-identical outputs, and every
instance is always answered in the required format, even when the
budget runs out mid-search.

## Running

```
node main.ts
```

Reads `/input/<id>/puzzle.txt`, writes `/output/<id>/solution.txt`
(`#` filled, `.` empty). For local runs the paths can be overridden
with `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`. Node built-ins only;
no dependencies, no network, no clock or randomness.

## Benchmarks

Scored with the competition's own checker (1,000 points per fully
satisfied puzzle):

| Set | Result | Whole-set wall time* |
|---|---|---|
| Kit practice set (10 puzzles, up to 65×69) | **10/10** | 16.1 s |
| Self-generated set, seed 777 (official tiers) | 9/10 | 25.5 s |
| Self-generated set, seed 31337 (official tiers) | 9/10 | 37.3 s |
| Edge cases (5×5–25×25, blank lines, all-empty, all-full, multi-solution, unsatisfiable) | 13/14† | 0.6 s |

\* Development machine (≈1.5 shared CPU); the competition allows 60 s
for the whole set on 1 CPU. Per-instance times and the full iteration
history are in the development notes (`BENCH.md`, not part of the
entry). The two unsolved instances are the largest tier (60×64 and
67×67): on roughly one in ten of those, the BP beliefs stay too flat
for decimation or the guided search to finish within the work budget.

† The one zero is a deliberately unsatisfiable instance (a row clue
longer than the width); the solver still terminates immediately and
writes a valid grid that violates only the corrupted row.

The line analyses are unit-tested against brute-force enumeration
(3,000 random lines for the exact DP, 1,500 for the weighted DP, zero
mismatches).

## License

MIT — see `LICENSE`.

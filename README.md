# Set Cover Blitz — exact minimum subsets, fast

[![make.fun · u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499](https://make.fun/badge/u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499.svg)](https://make.fun/bounty/u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499)
[![rank](https://make.fun/badge/u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499/krisl999/krisl999-set-cover-blitz/rank.svg)](https://make.fun/bounty/u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499)
[![reward](https://make.fun/badge/u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499/krisl999/krisl999-set-cover-blitz/reward.svg)](https://make.fun/bounty/u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499)

Exact solver for batches of set-cover instances (U ≤ 40 elements, M ≤ 64
subsets, T ≤ 64 instances): prints the minimum number of subsets covering
the universe, or -1 when impossible. Python 3.13, standard library only.

## How it works

- Subsets are Python-int bitmasks; parsing is one `map(int, split())` pass.
- Duplicate, empty and dominated subsets are dropped first (grouped by
  size, since equal sizes never dominate each other). Elements are
  renumbered rarest-first, so the branch element of a residual mask is
  its lowest set bit; subsets are ordered by rarity-weighted score.
- Bounds: greedy cover above; packing, size and a SWAR gain bound
  (the r largest residual gains must reach the uncovered count, with
  packed gains maintained incrementally) below.
- Search is iterative deepening on the cover size: a lean decision DFS
  with r = 1/2/3 specializations, parent-side size pruning, and an
  infeasibility memo shared across deepening rounds. Adaptive
  essential/element-dominance reductions and connected-component
  splitting handle structured instances. Several alternative routes
  (partition branching, BFS with dominance pruning, LP-dual weights,
  dynamic gain ordering) were benchmarked and rejected: their node
  cuts did not cover their per-node cost in CPython.

Local timings (CPython 3.12, solve only, exact output match on all four
public examples): edges 28 ms, practice 76 ms, large 68 ms per batch —
about 2.9x faster than the previous version (70 / 171 / 219 ms). Also
verified on 1000 random small instances against brute force, on
synthetic batches mimicking the brief's generator families, and in
file mode (`/input` → `/output`).

## I/O

On the graders it reads the single file in `/input/<id>.in` and writes
`/output/<id>.out` (honoring `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`
for local grading); locally it falls back to stdin/stdout:

```sh
python3 main.py < sample.txt
python3 test_main.py   # sample, edges, 300 random instances vs brute force
```

Verified against all four public examples (brief, edges, practice, large)
with exact output match.

# Set Cover Blitz — exact minimum subsets, fast

[![make.fun · u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499](https://make.fun/badge/u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499.svg)](https://make.fun/bounty/u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499)
[![rank](https://make.fun/badge/u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499/krisl999/krisl999-set-cover-blitz/rank.svg)](https://make.fun/bounty/u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499)
[![reward](https://make.fun/badge/u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499/krisl999/krisl999-set-cover-blitz/reward.svg)](https://make.fun/bounty/u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-set-cover-blitz-minimum-subsets-in-least-bce0e499)

Exact solver for batches of set-cover instances (U ≤ 40 elements, M ≤ 64
subsets, T ≤ 64 instances): prints the minimum number of subsets covering
the universe, or -1 when impossible. Python 3.13, standard library only.
Reads `/input/<id>.in`, writes `/output/<id>.out` (stdin/stdout fallback
for local checks).

## How it works

- Subsets are Python-int bitmasks; parsing is a table-lookup pass.
- Duplicate, empty and dominated subsets are dropped first (grouped by
  size, since equal sizes never dominate each other); impossible
  instances are caught by the union check before that. Essential sets
  are forced and dominated elements dropped on structured instances;
  disconnected components are solved separately.
- Elements are renumbered rarest-first, so the branch element of a
  residual mask is its lowest set bit; branch options store positive
  complements, so a child residual is one AND.
- Decision search "can r subsets cover u?" for r from a lower bound up.
  Bounds: greedy cover above; packing, size and a SWAR gain bound (the r
  largest residual gains must reach the uncovered count, packed gains
  maintained incrementally, biased by the SWAR high bits, with a cache)
  below. r = 1/2/3/4 are specialized with the inner levels inlined;
  children are size-pruned in the parent, sibling dominance prunes
  supersets of failed siblings (r >= 5), the branch element is chosen
  dynamically among the 12 rarest residual elements (r >= 6), a cheap
  redundancy elimination tightens the greedy cover, and the greedy
  cover's subsets are tried first at the rarest elements' branches
  when the bound gap is at least 2. There is deliberately no fail
  memo: A/B measurement showed dict inserts/lookups for failed
  residuals cost ~8% more than rechecking those subtrees.
- Later rounds added: SWAR dominance scan, one-pass renumber + branch
  tables, SWAR greedy argmax, map-iterator parsing, child ordering by
  subset-size range, gated gap narrowing (min-conflict packing bound +
  budget-capped drop-3 local search), gated dual-feasible element
  weights (residual weight sum rides in the high bits of the packed
  gains, so the extra prune is one integer compare per node), and
  exclusion branching (the i-th child branch forbids options 0..i-1,
  partitioning the search by the first tried option a cover uses).
  The duplicated dual search variants were merged back into the plain
  search, cutting source size and per-run compile time, since every
  scored run compiles the source fresh.
- Every choice was A/B-tested on practice/large/edges files plus
  synthetic hidden-style batches, with ablation of each kept item;
  alternatives (partition branching, BFS with dominance pruning,
  LP-dual weights, meet-in-the-middle, branch-on-set) were benchmarked
  and rejected.

## Local results

All four public examples (brief, edges, practice, large) match the
reference outputs exactly, re-verified for this final version in both
stdin and file mode. In-process solve is roughly edges 18 ms,
practice 48 ms, large 38 ms per batch locally (CPython 3.12; limit
1.7 s per test), down from edges 28 / practice 76 / large 68 ms in the
first submitted version. Also verified on thousands of random small
instances against brute force and on synthetic batches mimicking the
brief's generator families; `python3 test_main.py` passes.

## I/O

```sh
python3 main.py < sample.txt
python3 test_main.py
```

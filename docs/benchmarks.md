# Runtime benchmarks (Phase 3 modules)

`benchmarks/bench_phase3.py` builds a synthetic count table in a temporary
workspace, runs each Phase 3 module once and prints the wall-clock seconds as
JSON. The temporary folder is deleted at the end.

```bash
PYTHONPATH=. python benchmarks/bench_phase3.py --samples 500 --features 2000 --permutations 99
```

Synthetic data: Poisson counts with gamma-distributed feature means
(`seed=1`), 2 groups, 10 timepoints per subject, 20 source samples in 4
environments, random pH, temperature and coordinates.

## Measured on 2026-12-20 (arm64, Python 3.13.18, amplisentinel 0.2.0)

500 samples x 2000 features, 99 permutations, `source-track` with 10 bootstraps.

| Module | Before (commit `a0c1884`) | After (Session 7) |
|---|---|---|
| `sensitivity` | not measured | 1.4 s |
| `env-gradient` | 47.9 s | 3.7 s |
| `outlier-audit` | not measured | 0.4 s |
| `niche-audit` | not measured | 2.2 s |
| `source-track` | 60.7 s | 12.0 s |
| `temporal-dynamics` with `--subject-col` | not measured | 0.3 s |
| `temporal-dynamics` without `--subject-col` | 12.0 s | 2.7 s |

The "before" run shared the machine with other test processes, so its values
include some contention. Outputs of the changed modules are identical to the
previous code for the same inputs and seed; `tests/test_session7_perf_docs.py`
compares the fast paths with reference implementations and pins earlier values.

## What changed

- `env-gradient` (`_mantel_perm_test`): a symmetric permutation of rows and
  columns only rearranges the upper-triangle values, so ranks (Spearman) or raw
  values (Pearson) are computed once and each permutation is one dot product.
  The RNG stream (`rng.permutation(n)` per permutation) is unchanged.
- `source-track`: the main EM fit runs for all sinks at once and bootstrap
  replicates are drawn in the same RNG order, then fitted in blocks of at most
  1024 rows (`_em_mixture_batch`). Each row keeps its own convergence check.
- `temporal-dynamics`: pair indices and distances per subject are computed once;
  each permutation shuffles the time labels and works on whole arrays.

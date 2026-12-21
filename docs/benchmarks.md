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

## Older modules (Session 8, `benchmarks/bench_core.py`)

```bash
PYTHONPATH=. python benchmarks/bench_core.py --samples 500 --features 2000 --permutations 99
```

Same synthetic inputs as above. Measured on 2026-12-20 (arm64, Python 3.13.18,
amplisentinel 0.2.0), 500 samples x 2000 features, 99 permutations. Settings
used by the script: `alpha` depth 500 with 10 iterations; `beta` Bray-Curtis
without rarefaction; `cooccurrence` `min_prevalence=0.5`, no bootstrap;
`community-types` PAM on Bray-Curtis, `k` 2 to 4, 5 bootstraps, 3 split-half
repeats; `batch-audit` with `group` as batch column; `core-microbiome` default
grid; `workspace-compare` on two workspaces.

| Module | Seconds |
|---|---|
| `alpha` | 1.7 |
| `beta` | 0.4 |
| `cooccurrence` | 0.9 |
| `indval` | 0.3 |
| `community-types` | 0.5 |
| `batch-audit` | 1.3 |
| `core-microbiome` | 0.1 |
| `workspace-compare` | 0.03 |

## Test suite runtime profile (Session 8)

`pytest --durations=25` on the same machine: 301 tests in 55.5 s before
Session 8. The slowest single test took 3.24 s
(`test_bioinfo_dashboard_end_to_end_csrf_and_charts`); 26 tests took 0.5 s or
more, and they are spread over UI, ML export, E2E, doctor, deblur and Nextflow
runner tests.

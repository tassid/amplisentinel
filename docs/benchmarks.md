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

## Bioinformatics Suite v2 modules (`benchmarks/bench_v2.py`)

```bash
PYTHONPATH=. python benchmarks/bench_v2.py --samples 500 --features 2000 --permutations 99
```

Uses the same 500 samples x 2000 features synthetic count table (`seed=1`, 99
permutations, 128 Monte Carlo Dirichlet-CLR draws for `aldex`, 50 subjects for
`maaslin_lmm` with `min_prevalence=0.5`, 150 DPI SVG+PNG for all 7 publication
figures). Measured on 2026-12-22 (arm64, Python 3.13.18, amplisentinel 0.3.0).

| Module | Before optimization | After optimization |
|---|---|---|
| `aldex` (128 MC draws, IQLR) | 17.3 s | 3.3 s |
| `maaslin_ols` | 0.14 s | 0.13 s |
| `maaslin_lmm` (50 subjects, REML) | 110.9 s | 1.2 s |
| `varpart_2block` | 0.15 s | 0.13 s |
| `varpart_3block` | 0.17 s | 0.15 s |
| `procrustes_dist` | 0.83 s | 0.30 s |
| `richness_extrap` | 0.61 s | 0.48 s |
| `figure_pcoa` (SVG + PNG) | 0.41 s | 0.29 s |
| `figure_rarefaction` (SVG + PNG) | 0.91 s | 0.47 s |
| `figure_taxa_bar` (SVG + PNG) | 0.31 s | 0.24 s |
| `figure_volcano` (SVG + PNG) | 0.54 s | 0.33 s |
| `figure_heatmap` (SVG + PNG) | 1.02 s | 0.56 s |
| `figure_network` (SVG + PNG) | 0.28 s | 0.28 s |
| `figure_richness` (SVG + PNG) | 0.29 s | 0.29 s |
| `submission_prep` (500 samples) | 0.18 s | 0.18 s |
| `biom_convert_hdf5` | 0.43 s | 0.47 s |
| `qza_export` (`FeatureTable[Frequency]`) | 0.28 s | 0.30 s |
| `export_r_script` (`--target all`) | 0.03 s | 0.04 s |

### What changed in v2 hotspots

- `maaslin` (`_fit_single_lmm_reml`): for a random-intercept LMM with scalar
  variance ratio `lam = sigma_u^2 / sigma_e^2`, group sufficient statistics
  (`X^T X`, `X_g`, `n_g`, `X^T Y`, `Y_g`, `Y^T Y`) are computed once for all
  features and each REML profile log-likelihood evaluation uses the exact
  block-diagonal Woodbury inverse (`V(lam)^(-1) = I - Z diag(lam / (1 + lam n_g)) Z^T`)
  with Cholesky factorization of the `p x p` system. `tests/test_maaslin.py`
  verifies agreement against `statsmodels.regression.mixed_linear_model.MixedLM`.
- `aldex`: in-place Dirichlet-CLR2 (`standard_gamma` + `log2`), GIL-free C
  `argsort` + BLAS rank-sum Wilcoxon (which also yields the combined median in
  O(1) from the sorted array), in-place partition for group/dispersion medians,
  and deterministic per-draw `SeedSequence.spawn(mc_samples)` across worker
  threads with fixed-index reductions (`0..mc_samples-1`).
  `tests/test_aldex.py` verifies bit-for-bit identical TSV SHA-256 between 1
  and 4 workers.

## Test suite runtime profile (Session 8)

`pytest --durations=25` on the same machine: 301 tests in 55.5 s before
Session 8. The slowest single test took 3.24 s
(`test_bioinfo_dashboard_end_to_end_csrf_and_charts`); 26 tests took 0.5 s or
more, and they are spread over UI, ML export, E2E, doctor, deblur and Nextflow
runner tests.

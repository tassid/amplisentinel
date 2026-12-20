# Changelog

All notable changes to `amplisentinel` are documented in this file.

The format follows Keep a Changelog and uses Semantic Versioning.

## [Unreleased]

### Security
- Output `--prefix` / `prefix=` is now validated in one place (`common.safe_prefix`) for every CLI command and for the 18 bioinformatics modules that write artifacts. Values with `..`, `/`, `\`, NUL bytes or a leading `.`/`-` are refused, so artifacts can no longer be written outside `.amplisentinel/metrics`.

### Fixed
- NaN and infinite numbers are refused for every float option of the CLI (`recusado: --<option> precisa ser um número finito`) and in the dashboard number fields. Python `float()` accepts `nan` and `inf`, and NaN passes every range comparison, so checks such as `pseudocount <= 0` let it through.
- Module APIs refuse NaN/inf numeric parameters before their range checks: `common.require_finite` in `sensitivity`, `outlier-audit`, `source-track` and `temporal-dynamics`; `clr`, `beta` (Aitchison), `diff-abund` and `assembly` now refuse a NaN or infinite `pseudocount`/`beta_nti_cutoff`.
- `temporal-dynamics` refuses a non-finite `--perturbation-time` (`nan`, `inf`) and, when a perturbation time is declared, reports `samples_at_or_before`, `samples_after`, `subjects_without_pre_samples`, `subjects_without_post_samples` and `subjects_not_evaluated` instead of returning an empty resilience table without counts. The ledger event adds `resilience_subjects_evaluated`; the HTML report shows the counts.
- Every CLI option now has help text (310 options in 65 commands had none). `amplisentinel/cli_help.py` fills them in one place and prints accepted values and defaults; a test fails when a new option has no description.
- Feature tables with infinite values are refused (`tabela contém valores infinitos`) instead of crashing `sensitivity`, `source-track` and `outlier-audit` or being accepted silently by `niche-audit` and `temporal-dynamics`.
- Feature tables with repeated sample or feature labels are refused; pandas previously renamed repeated headers (`S1` to `S1.1`) without notice.
- Distance matrices that are not symmetric or have a non-zero diagonal are refused by the shared loader (`env-gradient`, `db-rda`, `mantel`) instead of being averaged silently; float noise up to 1e-6 relative is still accepted.

### Changed
- Performance, same outputs for the same inputs and seed (checked byte for byte against the previous code and pinned in tests): the Mantel permutation loop used by `env-gradient` ranks once and reduces each permutation to one dot product; `source-track` fits the main EM and all bootstrap replicates in batched blocks; the `temporal-dynamics` decay permutation test is vectorized. With 500 samples x 2000 features (`benchmarks/bench_phase3.py`, 99 permutations): `env-gradient` 47.9 s to 3.7 s, `source-track` 60.7 s to 12.0 s, `temporal-dynamics` without subjects 12.0 s to 2.7 s. See `docs/benchmarks.md`.
- `cli.build_parser()` returns the full parser; `cli.main` uses it.
- README: step by step installation for macOS (Homebrew, Colima, conda, rclone) with a check after each step, first run, fields the researcher fills in, update and common problems; shorter Linux and Windows notes.
- Project renamed to AmpliSentinel everywhere: Python package `amplisentinel`, command `amplisentinel`, variable `AMPLISENTINEL_WORKSPACE`, workspace file `amplisentinel.yaml`, data folder `.amplisentinel/`, `~/.amplisentinel/workspaces.yaml`, ledger actor `amplisentinel`, repository `tassid/amplisentinel`.

### Added
- `amplisentinel ui`: local browser dashboard on 127.0.0.1 (runs, states, Nextflow process events, metrics with rules, errors, ledger, report, and `/bioinfo` tab with allowlisted bioinformatics forms) with buttons that run the same CLI commands one at a time, recorded as `ui_command` and `ui_command_finished`. Starts the weblog receiver with it.
- Bioinformatics suite (data only, deterministic seeds, hash-chained ledger, atomic SHA-256 outputs, 62 read-only MCP tools, and inline SVG HTML report sections including volcano, stacked composition, Sloan neutral occupancy, core heatmap, ROC, calibration reliability, Baselga partitioning, Mantel correlogram, outlier leverage scatter, and source tracking bars):
  - QC, decontamination & metadata: `primers`, `qc-profile`, `seq-qc`, `asv-search`, `region-compat`, `refdb`, `decontam-py` (pure-Python Davis et al. frequency/prevalence/combined/isNotContaminant + blank profile), `outlier-audit` (Aitchison spatial-median distance, CLR PCA hat-matrix leverage, Mahalanobis D2/p & Tukey/MAD bounds), `validate-metadata`, `confounders`, `taxonomy-check`, `collapse-taxa` (rank aggregation with tracked unclassified read mass), `batch-audit` (CLR Aitchison variance partitioning, silhouette, kBET local mixing, before/after adjustment), `sensitivity` (prevalence x pseudocount & rarefaction depth stability matrix), `mixs-export`, `metadata-reconcile`.
  - Diversity, ordination, ecology & time: `clr`, `alpha`, `alpha-lmm`, `rarefaction-curve`, `beta`, `phylo` (Faith's PD, weighted/unweighted UniFrac), `core-microbiome` (prevalence-detection grid, group core & Sloan neutral model), `assembly` (`RC_bray` and phylogenetic `betaNTI` null models), `niche-audit` (Baselga Sorensen/Jaccard/Bray-Curtis turnover vs nestedness partitioning, Levins niche breadth, Pianka/Schoener overlap & taxonomic-vs-functional redundancy), `source-track` (deterministic convex EM microbial source proportions + Unknown fraction & bootstrap 95% CIs), `community-types` (PAM/Ward/UPGMA enterotypes with silhouette, CH, DB, Prediction Strength & bootstrap ARI), `between` (stratified Type I sequential PERMANOVA), `permdisp`, `db-rda` (partial db-RDA), `mantel` (Mantel, Partial Mantel & Procrustes `protest`), `env-gradient` (BIOENV best-subset correlations & Mantel correlogram with Holm/BH adjustment), `longitudinal` (paired Wilcoxon, Friedman, Kendall's W, beta volatility), `temporal-dynamics` (time-lag distance decay, lag-1 turnover, perturbation resistance/resilience & Taylor's power law), `power`, `meta-effect` (DerSimonian-Laird RE / IVW FE / LOSO).
  - Differential abundance, networks, function, MAGs & ML: `diff-abund` (`ancombc`, `clr_mw`, `clr_welch` with multi-group `global`, `pairwise` mdFDR, `dunnett`, and monotonic/umbrella `trend` tests), `da-consensus`, `indval`, `cooccurrence`, `cooccurrence-compare`, `functional` (PICRUSt2/NSTI/nitrogen panel, HUMAnN3, AMR), `pathway-enrich` (ORA hypergeometric & rank-biserial Mann-Whitney U over built-in KEGG guilds, GMT or TSV), `mags` (MIMAG), `ml-audit`, `biomarker-eval` (out-of-fold ROC-AUC DeLong/bootstrap 95% CI, PR-AUC, Brier, ECE, per-cutoff confusion counts & LOPO per-study audit).
  - Interoperability & operations: `bio-export` (BIOM v1.0 JSON, phyloseq, AnnData preserving `.qza` UUID & ledger hash), `bundle` (RO-Crate 1.1 ZIP with verified ledger, `MANIFEST.sha256`, method-derived `citations.bib`, excluding raw reads), `workspace-compare` (strictly read-only cross-project comparison digest & HTML report without merging ledgers), `doctor` (preflight audit), `measure --dry-run` / `--bioinfo-dry-run`, and opt-in `rules.yaml` groups (`permdisp`, `alpha`, `mags`, `functional`, `ml_audit`, `decontam_py`, `batch_audit`, `biomarker_eval`, `sensitivity`, `outlier_audit`).

### Fixed
- Session 5 modules: metadata loading now uses `_load_metadata_sha` (sample-indexed frame + file SHA-256) instead of a mismatched call signature; `workspace-compare` TSV row assembly fixed.
- `environment.yml`: `shap==0.54.1` moved to the pip section; that version is not on conda-forge, so `conda env create` failed.
- Ledger appends now hold a cross-process file lock, so concurrent writers (`run` with `listen` or `ui`) cannot fork the hash chain.
- On Windows the weblog receiver and the dashboard refuse a port already in use instead of binding it silently.

## [0.2.0] - 2026-11-19

### Added
- Stage 1: validated `config/runs.yaml` schema, `amplisentinel/ext/` logged tool runner, Drive reconciliation (`amplisentinel inventory --drive`), and study layout counts in `projects.tsv`.
- Stage 2: `amplisentinel fetch <RUN>` supporting Google Drive (`rclone`), ENA HTTPS with HTTP Range resume, optional `nf-core/fetchngs`, disk slack checks, and MD5 verification against ENA.
- Stage 3 and 3b: `amplisentinel run <RUN>` for `nf-core/ampliseq` `3.1.0` (samplesheet, params, environment/image digest/conda hash logging before execution) and optional `--denoiser deblur` isolated QIIME 2 experiment.
- Stage 4: `amplisentinel listen` local `127.0.0.1` HTTP weblog receiver for Nextflow process events.
- Stage 5 and 5b: `amplisentinel measure <RUN>` with `pandas` over DADA2, cutadapt, ASV lengths, taxonomy, depth, and MultiQC against `config/rules.yaml`; optional `amplisentinel decontam <RUN>` when `negative_controls` are declared.
- Stage 6: `amplisentinel publish <RUN>` (`rclone`, DVC, MLflow, remote MD5 verification) and `amplisentinel clean <RUN>` restricted to `PUBLISHED` after remote hash re-verification.
- Stage 7: `amplisentinel merge` enforcing `PUBLISHED`/`CLEANED` runs, researcher decision on multi-region conflicts, SILVA MD5 verification, and QIIME 2 `replay-supplement`.
- Stage 8: `amplisentinel between` PERMANOVA (study and diagnosis) with `scikit-bio` and fixed seed.
- Stage 9: `environment.yml`, `amplisentinel export` (recording `.qza` UUID), deterministic LOPO `amplisentinel folds`, and `amplisentinel train` (Random Forest, t-SNE, SHAP, MLflow).
- Stage 10: five new read-only MCP tools (`reconciliation`, `fetch_manifest`, `process_events`, `between_metrics`, `folds`), `amplisentinel serve-all`, and `amplisentinel launchd` plist templates.
- Stage 11: `amplisentinel report` deterministic static HTML report with literal human decisions and `.qzv` hashes.
- Stage 12: GitHub Actions CI for Linux and macOS, `CITATION.cff`, `.zenodo.json`, `CHANGELOG.md`, and release documentation.

## [0.1.0] - 2026-11-19

### Added
- Hash-chained JSONL ledger (`amplisentinel verify`), per-run state machine (`amplisentinel move`, `amplisentinel decide`), ENA inventory, per-project workspaces, and read-only MCP server (`8` initial tools).

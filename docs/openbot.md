# Using AmpliSentinel from OpenBot

[OpenBot](https://open.bot) (CopilotKit, MIT) is a local, open source agent workspace.
AmpliSentinel plugs into it as one MCP server per research project, and one Bot per project.

```
OpenBot (desktop)
 ├─ Bot "AmpliSentinel · Cervical cancer" ── http://127.0.0.1:8701/mcp  (workspace cervical-cancer)
 ├─ Bot "AmpliSentinel · Rice"            ── http://127.0.0.1:8702/mcp  (workspace rice)
 └─ Bot "AmpliSentinel · Coral"           ── http://127.0.0.1:8703/mcp  (workspace coral)
```

## 1. One server per project

Each server is locked to its workspace when it starts. No tool takes a path, so the
cervical Bot cannot read the rice project, even if asked.

```bash
amplisentinel -w ~/pesquisa/cervical-cancer mcp --http --port 8701
amplisentinel -w ~/pesquisa/rice            mcp --http --port 8702
amplisentinel -w ~/pesquisa/coral           mcp --http --port 8703
```

The server listens on 127.0.0.1 only. Use `mcp` without `--http` for clients that start
servers over stdio.

Tools (78 total, all read only, all return the source file and its sha256):

### Core pipeline, ledger, and workspace (14 tools)

| Tool | Returns |
|---|---|
| `workspace` | name, title, configured runs |
| `status` | state of every run, counts by state |
| `run_detail(run)` | state and full ledger history of one run |
| `analysis_steps(run?)` | ordered steps in plain words; with a run, what is declared and on record |
| `watch_status()` | folders under watch, last look, files by run, automatic actions and problems |
| `run_metrics(run)` | recorded metrics and the researcher's rules file |
| `inventory(study?)` | accessions, ENA layout, instruments, reads, GB per study |
| `ledger_tail(n)` | last n ledger entries |
| `ledger_verify` | hash chain check |
| `errors(run?)` | error events, literally |
| `reconciliation(run?)` | ENA x Drive reconciliation rows |
| `fetch_manifest(run)` | verified FASTQ fetch manifest of one run |
| `process_events(run)` | Nextflow weblog process events of one run |
| `between_metrics` | between-project PERMANOVA metrics |
| `folds` | deterministic LOPO ML folds |

### Bioinformatics catalog, QC, decontamination, metadata, and taxonomy (16 tools)

| Tool | Returns |
|---|---|
| `bioinfo_catalog` | catalog of all recorded bioinformatics JSON artifacts with sha256 |
| `primers_report(run)` | IUPAC primer, adapter, orientation, and 3-prime read-through counts |
| `qc_profile_report(run)` | Phred+33 cycle quartiles, expected errors, and R1/R2 overlap arithmetic |
| `seq_qc_report(run?)` | ASV length quartiles/outliers, GC%, IUPAC bases, homopolymers, duplicates |
| `asv_search_report` | cross-run ASV index counts and exact, RC, substring, or k-mer hits |
| `region_compat_report` | 16S/ITS/18S region coordinates, pairwise overlap bases, and Jaccard spans |
| `refdb_registry` | registered reference databases with MD5/SHA-256 hashes and verification status |
| `decontam_py_report(prefix?)` | pure-Python decontamination p-values, blank overlap, and read removal |
| `outlier_audit_report(prefix?)` | Aitchison distance, CLR PCA leverage, Mahalanobis D2/p, and Tukey/MAD bounds |
| `metadata_validation` | QIIME 2 types, MIxS/MIMARKS, unit, and cross-check validation counts |
| `confounders_report` | Cramer V, Bergsma V, Theil U, NMI, Fisher, and Kruskal-Wallis statistics |
| `mixs_export_report` | local BioSample/SRA submission draft checklist (never transmitted) |
| `metadata_reconcile_report` | workspace metadata vs ENA inventory discrepancies and mixed markers |
| `taxonomy_check_report(run?)` | taxonomy completeness, homonyms, organelle counts, and harmonized names |
| `profile_table_report(prefix?)` | table made from Kraken2, Bracken or MetaPhlAn reports at one rank, reads per sample, report hashes |
| `plasmids_report(prefix?)` | plasmid contigs of each sample, from geNomad or minimap2: how many, length, topology, resistance and conjugation genes, limits used |
| `collapse_taxa_report(prefix?)` | rank-collapsed taxon counts, unclassified read mass, and homonym collisions |

### Diversity, ordination, ecology, gradients, and time series (23 tools)

| Tool | Returns |
|---|---|
| `clr_report(prefix?)` | compositional CLR transform summary, prevalence filter counts, and hashes |
| `alpha_diversity` | Observed, Shannon, Simpson, Pielou, and Chao1 repeated rarefaction summary |
| `alpha_lmm_report` | mixed-effects alpha LRT (random intercept per study, chi2, p, BH q, ICC) |
| `rarefaction_curve_report` | repeated-subsampling rarefaction curves, Good coverage, and retention |
| `richness_extrap_report(prefix?)` | Chao1/iChao1/ACE estimators, Hill iNEXT q=0,1,2 curves, and species accumulation |
| `beta_diversity(metric?)` | Bray-Curtis, Jaccard, Sorensen, or Aitchison distance summary and PCoA |
| `phylo_report` | Faith PD, weighted/unweighted UniFrac summaries, tree overlap, and PCoA |
| `permdisp_metrics` | PERMDISP pseudo-F, p-value, group centroids, pairwise BH q-values, seed |
| `db_rda_report` | partial db-RDA inertia, R2, R2_adj, canonical axes, and permutation p-values |
| `varpart_report(prefix?)` | partial db-RDA variance partitioning across 2 or 3 blocks (adjusted R2 fractions) |
| `procrustes_report(prefix?)` | Procrustes superimposition and PROTEST concordance (M2, r, residuals, p-value) |
| `mantel_report` | Mantel / Partial Mantel correlation and PCoA Procrustes protest metrics |
| `env_gradient_report(prefix?)` | BIOENV best-subset correlations and Mantel correlogram with Holm/BH |
| `core_microbiome_report(prefix?)` | prevalence-detection grid, group core, and Sloan neutral model fit |
| `assembly_report(prefix?)` | Raup-Crick Bray-Curtis RC_bray and phylogenetic betaNTI null model tallies |
| `niche_audit_report(prefix?)` | Levins breadth, Pianka/Schoener overlap, Baselga partitioning, redundancy |
| `community_types_report(prefix?)` | PAM/Ward/UPGMA clustering across k, silhouette, prediction strength, ARI |
| `batch_audit_report(prefix?)` | Aitchison PERMANOVA R2, PC/taxon eta2, silhouette, kBET, before/after delta |
| `sensitivity_report(prefix?)` | prevalence x pseudocount x depth stability matrix (PERMANOVA R2, DA Jaccard) |
| `source_track_report(prefix?)` | deterministic EM source mixture proportions, Unknown share, bootstrap CIs |
| `longitudinal_report` | paired Wilcoxon, Friedman, Kendall W, per-subject deltas, beta volatility |
| `temporal_dynamics_report(prefix?)` | time-lag decay, lag-1 turnover, perturbation resilience, Taylor power law |
| `power_report` | bootstrap alpha and PERMANOVA power curves with Wilson 95% CI |

### Differential abundance, networks, function, MAGs, ML, and operations (22 tools)

| Tool | Returns |
|---|---|
| `diff_abund_report(prefix?)` | ANCOM-BC / CLR differential abundance (2-group and multi-group tests) |
| `aldex_report(prefix?)` | ALDEx2-style Monte Carlo Dirichlet-CLR DA (Welch/Wilcoxon, effect, overlap, KW) |
| `maaslin_report(prefix?)` | MaAsLin2-style multivariate GLM/LMM (TSS/CLR, LOG/AST, REML/OLS, BH FDR) |
| `da_consensus_report` | multi-method DA agreement, sign consistency, and pairwise Jaccard overlap |
| `diff_prevalence_report(prefix?)` | presence or absence of each taxon between groups (Firth logistic regression, reads per sample as covariate, BH inside each metadata column) |
| `indval_report` | stratified IndVal.g statistics, specificity, fidelity, block-permuted p/q |
| `meta_effect_report` | DerSimonian-Laird RE / IVW FE meta-analysis (pooled effect, I2, Q, tau2, LOSO) |
| `cooccurrence_report` | CLR co-occurrence network counts, centrality, and bootstrap stability |
| `cooccurrence_compare_report` | two-group network comparison (edge/hub Jaccard, permutation & Fisher-z tests) |
| `functional_report(prefix?)` | PICRUSt2, weighted NSTI, gene panels, HUMAnN3 and nf-core/metatdenovo tables, and AMR resistome summaries |
| `pathway_enrich_report(prefix?)` | ORA hypergeometric and rank-biserial Mann-Whitney U over KEGG/GMT/TSV sets |
| `mags_report` | MIMAG tier counts from CheckM2 (or CheckM, or Binette), GTDB-Tk, QUAST, and rRNA/tRNA tables |
| `ml_audit_report` | LOPO leakage counts, class balance, provenance hashes, SHAP rank stability |
| `biomarker_eval_report(prefix?)` | out-of-fold ROC-AUC DeLong/bootstrap CI, PR-AUC, Brier, ECE, per-study audit |
| `bio_export_report(prefix?)` | BIOM v1, phyloseq, and AnnData export alignment counts, UUIDs, and hashes |
| `figure_report(prefix?)` | deterministic publication figure manifests (SVG/PNG paths, sha256, palette, DPI, seed) |
| `submission_prep_report(prefix?)` | local ENA Webin / NCBI SRA & BioSample draft kit summary, MIxS checks, and FASTQ checksums |
| `submission_verify_report(prefix?)` | verification audit of prepared submission TSVs and FASTQ MD5/SHA-256/gzip integrity |
| `biom_convert_report(prefix?)` | BIOM JSON/HDF5 and TSV conversion provenance manifest, dimensions, and SHA-256 |
| `qza_export_report(prefix?)` | QIIME 2 `.qza` bidirectional import/export UUID, semantic type, and SHA-256 |
| `r_script_report(prefix?)` | reproducible R script (`phyloseq`, `mia`, `SpiecEasi`/`NetCoMi`, `vegan`) manifest |
| `bundle_report` | RO-Crate 1.1 ZIP bundle summary (ledger verification, citations, counts) |
| `doctor_report` | recorded preflight environment, tool, port, config, and ledger audit |

State changes (`move`) and decisions (`decide`) are not exposed. They stay in the CLI,
typed by the researcher.

## 2. Register the server in OpenBot

In OpenBot, MCP servers are configured at `/admin/plugins`, where their tools are also
granted to Bots. Add one entry per project with its URL, for example
`http://127.0.0.1:8701/mcp` for cervical cancer.

OpenBot treats tools from custom servers as writes, so it may ask for approval on each
call. The AmpliSentinel tools are marked `readOnlyHint: true`; if OpenBot still asks, the
approval settings per Bot are at `/bots/:id/approvals`.

## 3. One Bot per project

Create the Bot at `/bots` and grant it only the tools of its own server.

**Name:** `AmpliSentinel · Cervical cancer`

**Role description** (paste as is, changing the project name):

```
You are the AmpliSentinel interface for ONE research project: cervical-cancer.
Report only data returned by the AmpliSentinel tools: values, states, error messages,
file paths and hashes. Cite the source path for every number. Repeat error
messages literally. Compare values only against the rules returned in
`rules_in_use`; if there is no rule for a value, report the value alone.
Never suggest parameters. Never say a result is good, bad, expected or
suspicious. Never recommend a next step. Never write a decision or a
justification. For any other project, say it is outside this workspace.
```

The role description restates the rule; the guarantee comes from the tools, which
return data only.

## Notes

1. The OpenBot configuration steps above follow its README at the time of writing.
   Check `docs/configuration.md` in the OpenBot repository if a screen has moved.
2. To start every server at login on macOS, use `amplisentinel serve-all` reading
   `~/.amplisentinel/workspaces.yaml` or generate a `launchd` agent plist per
   project with `amplisentinel -w <workspace> launchd --port 8701` (template in
   [docs/launchd/com.amplisentinel.mcp.plist](launchd/com.amplisentinel.mcp.plist)).

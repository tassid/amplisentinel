# Ledger events

Every line of `.amplisentinel/ledger.jsonl` is one event. Each event has `ts`, `event`,
`actor` (`amplisentinel` or `human`), `user`, `host`, `git_commit`, `data`, `prev` and
`hash`. `actor: human` is only written by `amplisentinel decide` and by
`amplisentinel move ... -j`.

This file lists the events that the code writes today. Events of later stages are
documented here when their stage lands.

## Implemented

| Event | Written by | `data` fields |
|---|---|---|
| `workspace_created` | `amplisentinel new` | `name`, `version` |
| `init` | `amplisentinel init` | `version`, `workspace` |
| `runs_registered` | `amplisentinel init` (new runs only) | `runs` (list) |
| `state_change` | `amplisentinel move` | `run`, `from`, `to`, `justification` |
| `decision` | `amplisentinel decide` (`actor: human`) | `run`, `text` |
| `inventory_built` | `amplisentinel inventory` | `projects`, `accessions`, `not_found`, `files` (path to sha256) |
| `reconciliation_built` | `amplisentinel inventory --drive` | `runs`, `accessions`, `files`, `present_in_drive`, `equal`, `runs_without_drive_path`, `runs_with_own_data` (left out: no ENA record), `drive_listings` (per run: `drive_path`, `stdout` path and sha256, `version`), `output` (path and sha256 of `reconciliation.tsv`), `ena_cache` (path and sha256) |
| `tool_call` | any external tool, through `amplisentinel/ext/` | `command` (exact argv), `tool`, `version` (first line of `<tool> version`), `exit_code`, `stdout` and `stderr` (path and sha256) |
| `error` | an external tool that exits non-zero | `tool`, `command`, `exit_code`, `stderr` (path and sha256), plus `run` when the call belongs to a run. The text is in that file, byte for byte |
| `error` | an external tool stopped with Ctrl+C | the same fields, with `reason: interrompido (Ctrl+C)`. The run stays in the state it was in |
| `error` | `amplisentinel fetch` | `run`, `stage: fetch`, and either `files` (list of `accession`, `file`, `reason`, optional `log` path and sha256), `reason: espaço em disco` with the disk fields of `fetch_started`, or `reason: metadados do ENA` with `log`. For own files each item also has `sample` |
| `error` | `amplisentinel run`, own files changed after `fetch` | `run`, `stage: run`, `reason`, `files` (list of `file`, `reason`, `expected`, `obtained`) |
| `fetch_started` | `amplisentinel fetch` | `run`, `via` (`direct` or `fetchngs`), `source` (`auto`, `drive`, `ena`), `files`, `fastq_dir`, `resumed`, `bytes_total`, `bytes_remaining`, `disk_slack`, `disk_required`, `disk_free`. For own files: `run`, `via`, `source: samplesheet`, `files`, `samplesheet` (path and sha256), `resumed` |
| `file_verified` | `amplisentinel fetch` | `run`, `file`, `source` (`drive`, `ena`, `fetchngs`, `local`), `bytes`, `md5_expected` (ENA), `md5_obtained`, `equal`. For own files `source` is `samplesheet`, `sample` and `location` are added, `md5_expected` is the one in the sheet, and it and `equal` are null when the sheet has none |
| `fetch_completed` | `amplisentinel fetch` | `run`, `manifest` (path and sha256 of `fetch_manifest.json`), `files`, `equal`, `result` (`MD5_OK` or `BLOCKED`), and `without_reference_md5` for own files |
| `watch_config` | `amplisentinel watch --add` and `--remove` | `folders` (count), `runs`, `auto`, `config` (path and sha256 of `.amplisentinel/watch/config.yaml`) |
| `watch_files` | `amplisentinel watch`, only when the list changed | `added`, `changed`, `no_longer_listed`, `files` (counts), `changes` (path and sha256 of the list of what changed), `inventory` and `table` (path and sha256 of the whole list, in JSON and TSV) |
| `watch_action` | `amplisentinel watch` | `run`, `action` (`fetch` or `measure`), `result` (state of the run, or `not_done` with `problems`: list of `reason` and optional `file`). When it checks files or collects numbers, the events of `fetch` and `measure` are written too |
| `environment` | `amplisentinel run` | `run`, `pipeline` (`name`, `release`), `ampliseq_release` (null for other pipelines), `nextflow_version`, `container_engine`, `container_engine_version`, `docker_version`, `colima_version`, `vm_config` (`name`, `status`, `vmType`, `rosetta`), `images` (list of `image`, `digest`), `conda_env` (`available`, `path`, `sha256` or `exit_code`/`stderr`), `samplesheet` and `params` (path and sha256), `resources` (path and sha256 of `resources.config`, `max_cpus`, `max_memory_gb`, or null) |
| `run_completed` | `amplisentinel run` | `run`, `result` (`PROCESSING` or `BLOCKED`), `manifest` (path and sha256 of `run_manifest.json`), `outdir`, `images`, `artifacts` (trace/report/timeline/nextflow_log paths and sha256), or, when `BLOCKED`, `error_log`, `nextflow_log` (path and sha256 of Nextflow's own log) and `disk_free_bytes` (free space of the disk of the workspace at that moment) |
| `experiment_recorded` | `amplisentinel run --denoiser deblur` | `run`, `experiment_id`, `denoiser` (`deblur`), `status` (`COMPLETED` or `FAILED`), `qiime2_image`, `parameters`, `artifacts` (paths and sha256), `experiment` (path and sha256 of `experiment.json`), `mlflow`, or `error_log` |
| `process_started` | `amplisentinel listen` | `run`, `process`, `task_id`, `hash`, `tag`, `status`, `exit_code`, `run_name`, `utc_time` |
| `process_completed` | `amplisentinel listen` | `run`, `process`, `task_id`, `hash`, `tag`, `status`, `exit_code`, `run_name`, `utc_time` |
| `process_failed` | `amplisentinel listen` | `run`, `process`, `task_id`, `hash`, `tag`, `status`, `exit_code`, `run_name`, `utc_time` |
| `metrics_recorded` | `amplisentinel measure` | `run`, `metrics` (path and sha256 of `.amplisentinel/metrics/<RUN>.json`), `rules_source`, `result` (`MEASURED` or `BLOCKED`), `violations`, `rules_without_metric` (rules of the metric groups of this pipeline that no metric of the run has), `not_read` (what could not be read, in words), `samples_without_numbers` (samples sent to nf-core/ampliseq that are not in `DADA2_stats.tsv`) |
| `decontam_recorded` | `amplisentinel decontam` | `run`, `image`, `method`, `threshold`, `negative_controls`, `controls_not_in_table`, `table_before` and `table_after` (path and sha256), `flagged_asvs` (`asv_id`, `score`), `manifest` (path and sha256) |
| `published` | `amplisentinel publish` | `run`, `remote_root`, `files`, `results_not_sent` (number of files of `results/` that were not uploaded), `manifest` (path and sha256 of `publish_manifest.json`), `dvc` (null outside a DVC repository), `mlflow` |
| `cleaned` | `amplisentinel clean` | `run`, `deleted_count`, `deleted_files` (`path`, `bytes`, `md5`, `sha256`), `links_removed` (links whose target was kept), `manifest` (path and sha256 of `clean_manifest.json`) |
| `merge` | `amplisentinel merge` | `run` (`merge`), `runs`, `runs_left_out` (run to pipeline), `regions_by_run`, `strategy`, `qiime2_image`, `classifier` (`path`, `md5`, `sha256`), `silva_classifier` (same content, only when the configuration uses the older key names), `artifacts` (including `replay_supplement`), `manifest` (path and sha256) |
| `sample_match` | any analysis command with a table or distance matrix and `--metadata`, only when a sample was left out or a used column mixes numbers and text | `command`, `in_both` (count), `only_in_data` and `only_in_metadata` (sample IDs), `without_value` (column to sample IDs with an empty or `NA` cell), `text_among_numbers` (column to sample ID and the text, for a cell such as `7,5` in a column with numbers), `data` and `metadata` (path and sha256) |
| `between_metrics` | `amplisentinel between` | `run` (`between`), `seed`, `permutations`, `metric`, `sqrt_dist`, `sources` (`input`, `metadata`), `results` (`study`, `diagnosis` with `R2`, `pseudo_F`, `p_value`), `stratified` (`ss_type`, `terms_order`, `strata_col`, `dropped_count`, `terms`), `output` (path and sha256 of `.amplisentinel/metrics/between.json`) |
| `permdisp_metrics` | `amplisentinel permdisp` | `run` (`permdisp`), `group_col`, `strata_col`, `center`, `bias_adjust`, `metric`, `seed`, `permutations`, `F_statistic`, `p_value`, `groups`, `pairwise_count`, `sources`, `distances_table`, `output` (path and sha256 of `.amplisentinel/metrics/permdisp.json`) |
| `primers_inspected` | `amplisentinel primers` | `run`, `fastq_dir`, `files_checked`, `total_reads_checked`, `declared_primers`, `rule_evaluation`, `catalog_detected`, `adapters_detected`, `output` (path and sha256 of `.amplisentinel/metrics/primers_<RUN>.json`) |
| `qc_profile_recorded` | `amplisentinel qc-profile` | `run`, `fastq_dir`, `files_checked`, `orientations`, `amplicon_length`, `overlap_scenarios`, `cycles_table`, `output` (path and sha256 of `.amplisentinel/metrics/qc_profile_<RUN>.json`) |
| `metadata_validated` | `amplisentinel validate-metadata` | `run` (`metadata`), `source`, `rows`, `columns_count`, `mixs_package`, `issues_count`, `issue_counts_by_code`, `output` (path and sha256 of `.amplisentinel/metrics/metadata_validation.json`) |
| `confounders_analyzed` | `amplisentinel confounders` | `run` (`confounders`), `target_col`, `batch_cols`, `numeric_cols`, `source`, `crosstab_table`, `summary`, `output` (path and sha256 of `.amplisentinel/metrics/confounders.json`) |
| `taxonomy_checked` | `amplisentinel taxonomy-check` | `run`, `target_scheme`, `features_total`, `hierarchy_gaps_count`, `ambiguous_parent_nodes_count`, `harmonization_changes_total`, `organelle_and_domain_counts`, `sources`, `harmonized_table`, `output` |
| `region_compat_analyzed` | `amplisentinel region-compat` | `run` (`region_compat`), `runs_checked`, `distinct_markers`, `distinct_regions`, `global_16s_intersection`, `pair_counts_by_class`, `source`, `pairs_table`, `output` |
| `refdb_registered` | `amplisentinel refdb register` | `run` (`refdb`), `name`, `db_type`, `version`, `marker`, `tool_compat`, `path`, `bytes`, `md5`, `sha256`, `expected_md5_verified`, `registry` |
| `refdb_verified` | `amplisentinel refdb verify` | `run` (`refdb`), `checked`, `ok_count`, `failed_count`, `all_ok`, `multi_version_types`, `output` |
| `clr_transformed` | `amplisentinel clr` | `run` (`<prefix>`), `source`, `filtered_counts`, `clr_matrix`, `samples_count`, `taxa_before`, `taxa_after`, `min_prevalence`, `zero_method`, `pseudocount`, `read_mass_retained_pct_median`, `output` |
| `alpha_diversity_recorded` | `amplisentinel alpha` | `run` (`alpha`), `depth`, `rarefied`, `iterations`, `seed`, `samples_kept`, `samples_dropped`, `source`, `samples_table`, `metrics_summary`, `output` |
| `alpha_lmm_recorded` | `amplisentinel alpha-lmm` | `run` (`alpha_lmm`), `group_col`, `predictors`, `metrics`, `standardize`, `samples_common`, `models_total`, `models_testable`, `sources`, `results_table`, `output` |
| `rarefaction_curve_recorded` | `amplisentinel rarefaction-curve` | `run` (`rarefaction_curve`), `seed`, `iterations`, `samples_total`, `depths_count`, `depth_min`, `depth_max`, `source`, `curve_table`, `output` |
| `richness_extrap_recorded` | `amplisentinel richness-extrap` | `run`, `samples_count`, `features_total`, `features_observed_pooled`, `pooled_chao1`, `pooled_ichao1`, `pooled_ace`, `pooled_goods_coverage`, `rare_cutoff`, `steps`, `extrap_factor`, `permutations`, `seed`, `sources`, `artifacts`, `output` |
| `beta_diversity_recorded` | `amplisentinel beta` | `run` (`beta_<metric>`), `metric`, `depth`, `rarefied`, `relative_abundance`, `iterations`, `seed`, `samples_kept`, `samples_dropped`, `distance_summary`, `pcoa_proportion_explained`, `source`, `distance_matrix`, `pcoa_table`, `output` |
| `diff_abund_recorded` | `amplisentinel diff-abund` | `run`, `method`, `group_col`, `groups`, `reference`, `target_level`, `covariates`, `min_prevalence`, `pseudocount`, `alpha`, `seed`, `taxa_tested`, `features_below_alpha`, `multigroup_tests` (optional), `multigroup_tables` (optional), `sources`, `results_table`, `output` |
| `aldex_recorded` | `amplisentinel aldex` | `run`, `denom`, `denom_features_count`, `mc_samples`, `dirichlet_prior`, `primary_test`, `group_col`, `groups`, `reference`, `target_level`, `min_prevalence`, `min_total_reads`, `alpha`, `seed`, `taxa_tested`, `features_below_alpha`, `features_below_alpha_welch`, `features_below_alpha_wilcoxon`, `features_below_alpha_both`, `features_abs_effect_ge_1`, `kw_table` (optional), `sources`, `results_table`, `output` |
| `maaslin_recorded` | `amplisentinel maaslin` | `run`, `method`, `fixed_effects`, `random_effect`, `normalization`, `transform`, `min_prevalence`, `min_abundance`, `min_variance`, `alpha`, `samples_used`, `taxa_before_filter`, `taxa_tested`, `associations_tested`, `associations_below_alpha`, `models_lmm_reml`, `models_ols_fallback`, `sources`, `results_table`, `output` |
| `diff_prevalence_recorded` | `amplisentinel diff-prevalence` | `run`, `method` (`firth_logistic`), `fixed_effects`, `depth_covariate`, `detection`, `min_prevalence`, `alpha`, `samples_used`, `taxa_before_filter`, `taxa_tested`, `taxa_present_in_all`, `associations_tested`, `associations_below_alpha`, `models_non_converged`, `sources`, `results_table`, `output` |
| `da_consensus_recorded` | `amplisentinel da-consensus` | `run` (`da_consensus`), `methods`, `alpha`, `require_same_direction`, `rows_selected`, `features_union`, `features_intersection`, `per_method_below_alpha`, `all_methods_agree_count`, `pairwise_overlap`, `sources`, `consensus_table`, `output` |
| `indval_recorded` | `amplisentinel indval` | `run` (`indval`), `group_col`, `strata_col`, `min_prevalence`, `permutations`, `seed`, `alpha`, `taxa_tested`, `features_below_alpha`, `features_below_alpha_by_group`, `sources`, `results_table`, `output` |
| `cooccurrence_recorded` | `amplisentinel cooccurrence` | `run` (`cooccurrence`), `method`, `min_prevalence`, `pseudocount`, `min_abs_corr`, `max_fdr`, `bootstrap_reps`, `seed`, `topology`, `pairs_tested`, `pairs_undefined` (pairs with a zero-variance taxon, left out of BH), `source`, `edges_table`, `nodes_table`, `graphml`, `output` |
| `cooccurrence_compared` | `amplisentinel cooccurrence-compare` | `run` (`cooccurrence_compare`), `group_col`, `group_a`, `group_b`, `n_group_a`, `n_group_b`, `shared_taxa_count`, `permutations`, `seed`, `overlap`, `sources`, `nodes_table`, `edges_table`, `output` |
| `functional_recorded` | `amplisentinel functional` | `run`, `mode`, `features_total`/`total_hits`, `panel`, `weighted_nsti_median`, `sources`, `panel_table`/`summary_table`, `output`; with `humann` or `metatdenovo` also `unit`, `left_out` (share of the reads or genes without a name, which are not in the table: minimum, median and maximum over the samples), `reads_below_threshold` (KofamScan tables), `reads_with_more_than_one_name` (with `--each-name`) and `function_table` |
| `mags_audited` | `amplisentinel mags` | `run` (`mags`), `mags_total`, `quality_program` (`CheckM2`, `CheckM`, `Binette` or null), `rna_criteria_evaluated`, `counts_by_tier`, `completeness_median`, `contamination_median`, `sources`, `audit_table`, `output` |
| `asv_searched` | `amplisentinel asv-search` | `run` (`asv_search`), `runs_indexed`, `unique_sequences_total`, `shared_across_runs_count`, `queries_count`, `sources`, `shared_table`, `output` |
| `ml_audited` | `amplisentinel ml-audit` | `run` (`ml_audit`), `n_folds`, `sample_leakage_folds`, `study_leakage_folds`, `single_class_test_folds`, `zero_leakage`, `qza_uuid_consistent`, `train_folds_sha256_match`, `sources`, `output` |
| `meta_effect_recorded` | `amplisentinel meta-effect` | `run` (`meta_effect`), `mode`, `estimator`, `min_studies`, `features_tested`, `features_q_below_0_05`, `I2_median_pct`, `sources`, `results_table`, `loso_table`, `output` |
| `power_estimated` | `amplisentinel power` | `run` (`power`), `mode`, `group_col`, `alpha_level`, `replicates`, `seed`, `sizes`, `sources`, `curve_table`, `output` |
| `phylo_diversity_recorded` | `amplisentinel phylo` | `run` (`phylo`), `depth`, `iterations`, `seed`, `samples_kept`, `samples_dropped`, `common_features`, `features_missing_from_tree`, `faith_pd_median`, `sources`, `output` |
| `seq_qc_recorded` | `amplisentinel seq-qc` | `run`, `sequences_total`, `length_median`, `gc_median`, `sequences_with_n`, `homopolymer_threshold`, `sequences_with_homopolymer`, `exact_duplicate_sequence_groups`, `reverse_complement_duplicate_sequences`, `source`, `sequences_table`, `output` |
| `mixs_exported` | `amplisentinel mixs-export` | `run` (`mixs_export`), `submitted` (`false`), `package`, `samples_count`, `required_missing_cells_total`, `duplicate_fastq_filenames_count`, `source`, `artifacts` (`biosample_tsv`, `sra_metadata_tsv`, `checklist_tsv`), `output` |
| `metadata_reconciled` | `amplisentinel metadata-reconcile` | `run` (`metadata_reconcile`), `key_col`, `matched_accessions_count`, `only_in_metadata_count`, `only_in_ena_count`, `discrepancies_count`, `mixed_marker_studies_count`, `sources`, `discrepancies_table`, `output` |
| `bio_exported` | `amplisentinel bio-export` | `run` (prefix), `formats`, `outdir`, `source_qza_uuid`, `ledger_head_hash`, `samples_exported`, `features_exported`, `artifacts_count`, `sources`, `artifacts`, `output` |
| `bundle_created` | `amplisentinel bundle` | `run` (`bundle`), `format` (`ro-crate-1.1`), `bundle` (`path`, `sha256`, `bytes`), `ledger_verified`, `ledger_head_hash`, `files_packaged_count`, `excluded_raw_files_count`, `citations_keys`, `output` |
| `doctor_checked` | `amplisentinel doctor --record` | `run` (`doctor`), `python_packages_installed`, `python_packages_total`, `external_tools_found`, `external_tools_total`, `ledger_ok`, `rules_yaml_valid`, `runs_yaml_valid`, `output` |
| `db_rda_recorded` | `amplisentinel db-rda` | `run` (`db_rda`), `constraints`, `condition`, `strata_col`, `samples_used`, `R2`, `R2_adjusted`, `F_statistic`, `p_value`, `permutations`, `seed`, `sources`, `sites_table`, `biplot_table`, `output` |
| `varpart_recorded` | `amplisentinel varpart` | `run`, `n_blocks`, `blocks`, `strata_col`, `sqrt_dist`, `permutations`, `seed`, `samples_used`, `full_r2`, `full_r2_adj`, `full_p_value`, `unique_fractions`, `sources`, `fractions_table`, `output` |
| `procrustes_recorded` | `amplisentinel procrustes` | `run`, `symmetric`, `input_a_kind`, `input_b_kind`, `axes_used`, `samples_used`, `strata_col`, `permutations`, `seed`, `m2`, `correlation_r`, `scale`, `p_value`, `sources`, `residuals_table`, `output` |
| `mantel_recorded` | `amplisentinel mantel` | `run` (`mantel`), `test_type`, `method`, `common_samples`, `mantel_r`, `p_value_two_sided`, `procrustes_m2`, `procrustes_p_value`, `permutations`, `seed`, `sources`, `output` |
| `longitudinal_recorded` | `amplisentinel longitudinal` | `run` (`longitudinal`), `design`, `target_kind`, `subject_col`, `time_col`, `time_order`, `complete_subjects_count`, `incomplete_subjects_dropped_count`, `targets_tested`, `targets_below_alpha`, `sources`, `results_table`, `output` |
| `export` | `amplisentinel export` | `run` (`ml`), `source_qza_uuid`, `source_qza`, `tsv`, `parquet`, `rows`, `columns`, `manifest` |
| `folds` | `amplisentinel folds` | `run` (`ml`), `scheme` (`leave-one-project-out`), `n_folds`, `dropped_samples_count`, `source_qza_uuid`, `folds_file` (path and sha256), `folds` (counts by class) |
| `ml_trained` | `amplisentinel train` | `run` (`ml`), `seed`, `source_qza_uuid`, `folds_sha256`, `versions`, `metrics`, `samples_without_features_count`, `folds_not_evaluated_count`, `artifacts` (`shap_values`, `tsne_coords`), `mlflow`, `manifest` |
| `ui_command` | `amplisentinel ui` (button) | `job`, `argv` (literal command), `log` (path), `run` (or null); actor `human` |
| `ui_command_finished` | `amplisentinel ui` | `job`, `argv`, `exit_code`, `log` (path and sha256), `run` |
| `decontam_py_recorded` | `amplisentinel decontam-py` | `prefix`, `method`, `mode`, `threshold`, `batch_col`, `batch_combine`, `samples_active_nonzero`, `n_controls_nonzero`, `features_total`, `features_flagged_contaminant`, `features_retained`, `table`, `metadata`, `artifacts`, `metrics` |
| `profile_table_recorded` | `amplisentinel profile-table` | `prefix`, `rank`, `format` (`kraken_report`, `bracken_table` or `metaphlan_profile`), `unit` (`reads` or `percent`), `database` (MetaPhlAn), `suffix`, `runs`, `pipeline_db` and `samples_without_report` (with `--run`), `samples_count`, `taxa_count`, `artifacts` (counts, taxonomy and reads per sample), `metrics` (path and sha256 of the JSON, which has the sha256 of every report) |
| `plasmids_recorded` | `amplisentinel plasmids` | `prefix`, `format` (`genomad_plasmid_summary` or `minimap2_paf`), `run`, `assembler` and `samples_without_table` (with `--run`), `samples_count`, `min_coverage` and `min_mapq` (minimap2), `features` and `database_plasmids_without_features` (with `--gff`), `artifacts` (contigs, numbers per sample and, with `--gff`, features), `metrics` (path and sha256 of the JSON, which has the sha256 of every table) |
| `taxa_collapsed` | `amplisentinel collapse-taxa` | `prefix`, `rank`, `unclassified_mode`, `label_mode`, `target_scheme`, `samples_count`, `features_before`, `taxa_after`, `unclassified_reads_pct`, `read_mass_conservation_abs_error`, `table`, `taxonomy`, `artifacts`, `metrics` |
| `core_microbiome_recorded` | `amplisentinel core-microbiome` | `prefix`, `seed`, `samples_active_nonzero`, `features_total`, `primary_core_prevalence`, `primary_core_detection`, `primary_core_taxa_count`, `primary_core_read_mass_pct`, `sloan_fitted`, `sloan_m`, `sloan_r2`, `group_col`, `table`, `artifacts`, `metrics` |
| `batch_audited` | `amplisentinel batch-audit` | `prefix`, `seed`, `batch_col`, `target_col`, `adjust_mode`, `samples_analyzed`, `batches_count`, `r2_batch_before`, `r2_batch_after`, `silhouette_batch_before`, `kbet_rejection_before`, `table`, `metadata`, `artifacts`, `metrics` |
| `community_types_recorded` | `amplisentinel community-types` | `prefix`, `seed`, `method`, `metric`, `k_values`, `samples_count`, `bootstraps`, `source`, `artifacts`, `metrics` |
| `biomarker_evaluated` | `amplisentinel biomarker-eval` | `prefix`, `seed`, `n_samples`, `n_positive`, `n_negative`, `roc_auc`, `pr_auc`, `brier_score`, `ece`, `study_col`, `predictions`, `artifacts`, `metrics` |
| `pathway_enriched` | `amplisentinel pathway-enrich` | `prefix`, `mode`, `library`, `universe_features_count`, `pathways_tested`, `ora_selected_features_count`, `ora_pathways_q_le_threshold`, `rank_pathways_q_le_threshold`, `stats_table`, `artifacts`, `metrics` |
| `assembly_recorded` | `amplisentinel assembly` | `prefix`, `seed`, `null_reps`, `has_phylogeny`, `samples_active_nonzero`, `pairs_count`, `beta_nti_cutoff`, `rc_cutoff`, `interval_counts`, `table`, `tree`, `artifacts`, `metrics` |
| `sensitivity_recorded` | `amplisentinel sensitivity` | `prefix`, `seed`, `group_col`, `strata_col`, `da_method`, `compositional_cells`, `compositional_cells_ok`, `depth_cells`, `permanova_r2_range`, `da_top_k_jaccard_median`, `json_path`, `json_sha256` |
| `niche_audit_recorded` | `amplisentinel niche-audit` | `prefix`, `seed`, `samples_active_nonzero`, `taxa_nonzero`, `beta_sor_median`, `beta_sim_median`, `beta_sne_median`, `levins_BA_median`, `pianka_O_median`, `has_functional_redundancy`, `json_path`, `json_sha256` |
| `env_gradient_recorded` | `amplisentinel env-gradient` | `prefix`, `seed`, `method`, `samples_analyzed`, `env_cols_count`, `bioenv_top_r`, `bioenv_top_vars`, `correlogram_classes`, `json_path`, `json_sha256` |
| `outlier_audit_recorded` | `amplisentinel outlier-audit` | `prefix`, `samples_total`, `samples_active_nonzero`, `pcs_used`, `samples_exceeding_any_cutoff`, `samples_exceeding_mahalanobis`, `samples_exceeding_2x_leverage`, `json_path`, `json_sha256` |
| `source_track_recorded` | `amplisentinel source-track` | `prefix`, `seed`, `sources_count`, `sinks_analyzed`, `all_converged`, `mean_unknown_proportion`, `json_path`, `json_sha256` |
| `temporal_dynamics_recorded` | `amplisentinel temporal-dynamics` | `prefix`, `seed`, `metric`, `samples_analyzed`, `subjects_count`, `lag1_turnover_median`, `decay_slope`, `taylor_slope_b`, `perturbation_time`, `resilience_subjects_evaluated` (null without `--perturbation-time`), `json_path`, `json_sha256` |
| `figure_recorded` | `amplisentinel figure <pcoa\|rarefaction\|taxa-bar\|volcano\|heatmap\|network\|richness>` | `run` (figure prefix), `figure_type`, `title`, `palette`, `format`, `dpi`, `width_in`, `height_in`, `font_size_pt`, `seed`, `summary`, `sources`, `artifacts` (SVG/PNG paths, sha256, bytes), `output` |
| `submission_prepared` | `amplisentinel submission-prep` | `run` (prefix), `local_only`, `submitted`, `portal`, `package`, `layout`, `summary` (MIxS/FASTQ counts), `sources`, `artifacts`, `output` |
| `submission_verified` | `amplisentinel submission-verify` | `run` (prefix), `manifest_source`, `integrity_ok`, `artifacts_checked`, `artifact_mismatches`, `webin_manifests_checked`, `webin_manifest_mismatches`, `fastqs_checked`, `fastqs_missing`, `fastq_checksum_mismatches`, `fastq_corrupt_count`, `prep_compliance_issues_count`, `output` |
| `biom_converted` | `amplisentinel biom-convert` | `run` (prefix), `source_format`, `target_format`, `features_count`, `samples_count`, `nonzero_entries`, `sources`, `artifacts`, `output` |
| `qza_interop_recorded` | `amplisentinel qza-export` | `run` (prefix), `direction`, `semantic_type`, `qza_uuid`, `details`, `sources`, `artifacts`, `output` |
| `r_script_exported` | `amplisentinel export-r-script` | `run` (prefix), `target`, `targets_generated`, `seed`, `sources`, `artifacts`, `output` |

## Notes

- Appends take an exclusive lock on `.amplisentinel/ledger.jsonl.lock` (fcntl on macOS and Linux, msvcrt on Windows), so `run`, `listen` and `ui` can write at the same time without breaking the hash chain.

- Log files of external tools are in `.amplisentinel/logs/` as
  `<UTC timestamp>-<tool>.stdout` and `.stderr`. The ledger stores their sha256.
- `reconciliation.tsv` columns: `run`, `accession`, `ena_found`, `expected_file`,
  `ena_md5`, `ena_bytes`, `present_in_drive`, `drive_md5`, `equal`. Values are
  `yes`, `no`, or `not_checked` (the run has no `drive_path` in `runs.yaml`).
  `equal` is `yes` only when exactly one file with that name is on Drive and its
  MD5 equals the ENA MD5.

## fetch

- FASTQ files go to `<workspace>/runs/<RUN>/fastq/`. ENA downloads are written
  to `<file>.part` and renamed when the transfer ends with at least the number of
  bytes ENA lists. When the connection falls, `fetch` waits 5, 15, 45 and 90
  seconds and continues the `.part` file with an HTTP Range request; the pauses
  start again when bytes arrived. A file that arrived after that has
  `interruptions` (`count`, and `log` with the literal errors) in the manifest and
  in `file_verified`. After the last pause the transfer is recorded as
  interrupted, the `.part` file stays, and a later `fetch` continues it.
- `fetch_manifest.json` (in `runs/<RUN>/`) lists, per file: `file`, `accession`,
  `source`, `location`, `bytes_expected`, `bytes`, `md5_expected`, `md5_obtained`,
  `equal`; and the `problems` that led to `BLOCKED`.
- `source: local` means the file was already in `fastq/` and was checked as it
  is. Fetch never deletes or overwrites a file.
- A run with `samplesheet` downloads and copies nothing. Its `fetch_manifest.json`
  has `source: samplesheet`, `samplesheet` (path and sha256), `file_columns`,
  `rows` (the sheet with absolute paths) and, per file, `file`, `sample`,
  `column`, `location`, `bytes`, `md5_expected`, `md5_obtained`, `equal`. Every
  `.gz` file is decompressed to its end, so a cut file is found.

## run

- Inputs generated per run in `<workspace>/runs/<RUN>/ampliseq/`:
  - `samplesheet.tsv`: columns `sample`, `fastq_1`, `fastq_2` (omitted when all
    accessions are single-end), `run` (schema of nf-core/ampliseq 3.1.0).
  - `params.yaml`: `input`, `outdir`, `primer_fwd`, `primer_rev`, optional
    `metadata`, and `sequencing_type: illumina_se` for single-end runs. No
    truncation, trimming, or threshold parameters are added by AmpliSentinel.
- A run with another `pipeline` in `runs.yaml` uses `runs/<RUN>/pipeline/` instead
  of `runs/<RUN>/ampliseq/`: `samplesheet.csv` (or `.tsv`) with the declared
  `columns`, and `params.yaml` with `input`, `outdir` and the declared `params`.
- Own files have their MD5 computed again before Nextflow starts. When one
  differs from the last `fetch`, the run goes to `BLOCKED` and nothing is executed.
- Results go to `<workspace>/runs/<RUN>/results/` and Nextflow work files go to
  `<workspace>/runs/<RUN>/work/`. Trace, report, and timeline files go to
  `<workspace>/runs/<RUN>/ampliseq/pipeline_info/`.
- `run_manifest.json` (in `runs/<RUN>/`) records the command, generated inputs,
  image digests, produced artifacts, or `error_log` when `BLOCKED`.

## measure of other pipelines

- `output.files` and `output.bytes` come from `.amplisentinel/metrics/<RUN>_output_files.tsv`,
  the list of the files in `results/` with their sizes.
- `multiqc.<column>_min`, `_median` and `_max` come from the general statistics
  of MultiQC (`multiqc_general_stats` in `.txt`, `.tsv`, `.csv`, `.json` or `.yaml`, as the pipeline wrote it). The
  column name is in lower case with `_` in place of other characters. With more than
  one such file in `results/`, the folder is added before the column name.
- A table row can be one FASTQ file and not one sample, as MultiQC writes it.
- The numbers have the scale of the MultiQC file. MultiQC can write read counts in millions:
  4,000 reads are `0.004` in `multiqc.fastqc_total_sequences_*`. A rule uses the same scale.

## amplisentinel.yaml keys read by fetch and run

| Key | Meaning |
|---|---|
| `fetch.disk_slack` | free space needed = bytes still to download x this factor (default 1.2, must be >= 1) |
| `fetch.fetchngs_release` | nf-core/fetchngs release for `--via fetchngs`; required for that option |
| `run.ampliseq_release` | nf-core/ampliseq release passed via `-r` (default `3.1.0`) |
| `run.weblog_port` | local port that receives the Nextflow process events (default `8765`). Nextflow 25.10 or later sends them with the nf-weblog plugin (added through `NXF_PLUGINS_DEFAULT`, which keeps the plugins of the pipeline); older versions with `-with-weblog`. With `NXF_OFFLINE=true` no event is sent |
| `run.qiime2_image` | digest-pinned QIIME 2 image (`...@sha256:...`) required for `--denoiser deblur` |
| `run.decontam_image` | digest-pinned R decontam image (`...@sha256:...`) required for `amplisentinel decontam` |
| `container_engine` | `docker` (default) or `podman`, passed as `-profile` |

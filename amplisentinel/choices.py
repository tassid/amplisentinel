"""Accepted values of command options, in one light module.

The command line builds its parser from these names, so that a command such as
`status` starts without loading the analysis modules (pandas, scipy, matplotlib).
Each analysis module imports its own names from here.
"""

from __future__ import annotations

# aldex
ALDEX_DENOM_METHODS = ("all", "iqlr")
ALDEX_PRIMARY_TESTS = ("welch", "wilcoxon")

# batch_audit
BATCH_AUDIT_ADJUST_MODES = ("none", "clr_center", "clr_zscore")

# collapse_taxa
COLLAPSE_TAXA_LABEL_MODES = ("lineage", "leaf")
COLLAPSE_TAXA_UNCLASSIFIED_MODES = ("ancestor", "merge_all", "drop")

# community_types
COMMUNITY_TYPES_METHODS = ("pam", "ward", "average", "both")
COMMUNITY_TYPES_METRICS = ("jsd", "braycurtis", "jaccard", "aitchison")

# compositional
COMPOSITIONAL_ZERO_METHODS = ("pseudocount", "multi_replace")

# cooccurrence
COOCCURRENCE_CORR_METHODS = ("clr_spearman", "clr_pearson")

# decontam_py
DECONTAM_PY_BATCH_COMBINE_MODES = ("minimum", "product", "fisher")
DECONTAM_PY_METHODS = ("auto", "frequency", "prevalence", "combined", "minimum", "either", "both")
DECONTAM_PY_PREV_TEST_MODES = ("decontam_auto", "fisher", "chi2")

# diff_abund
DIFF_ABUND_DA_METHODS = ("ancombc", "clr_mw", "clr_welch")

# diversity
DIVERSITY_ALPHA_EXTRA = ("berger_parker", "inverse_simpson", "fisher_alpha")
DIVERSITY_BETA_METRICS = ("braycurtis", "jaccard", "sorensen", "aitchison")

# env_gradient
ENV_GRADIENT_BINNING_MODES = ("equal_width", "quantile")
ENV_GRADIENT_CORR_METHODS = ("spearman", "pearson")
ENV_GRADIENT_SPATIAL_METRICS = ("haversine", "euclidean")

# figures
FIGURES_CI_MODES = ("ci95", "sd")
FIGURES_FORMATS = ("svg", "png", "both")
FIGURES_HEATMAP_LINKAGES = ("average", "complete", "ward", "single")
FIGURES_HEATMAP_SCALES = ("row", "none")
FIGURES_NETWORK_LAYOUTS = ("spring", "circular")
FIGURES_PALETTES = ("okabe_ito", "tol_bright", "viridis", "cividis")
FIGURES_RAREFACTION_METRICS = ("observed", "shannon", "simpson", "coverage")
FIGURES_VOLCANO_MODES = ("auto", "volcano", "both")

# functional
FUNCTIONAL_FUNC_MODES = ("picrust2", "humann", "metatdenovo", "amr")

# interop
INTEROP_BIOM_TARGETS = ("tsv", "biom-json", "biom-hdf5")
INTEROP_QZA_DIRECTIONS = ("to-qza", "from-qza")
INTEROP_QZA_TYPES = (
    "FeatureTable[Frequency]",
    "FeatureData[Taxonomy]",
    "Phylogeny[Rooted]",
    "DistanceMatrix",
)
INTEROP_R_TARGETS = ("phyloseq", "mia", "spieceasi", "vegan", "all")

# diff_prevalence
DIFF_PREVALENCE_DEPTH_COVARIATES = ("reads", "log", "none")

# maaslin
MAASLIN_LOG_ZERO_FLOORS = ("table", "feature")
MAASLIN_NORMALIZATIONS = ("tss", "clr", "none")
MAASLIN_TRANSFORMS = ("log", "ast", "none")

# mixs_export
MIXS_EXPORT_PACKAGE_NAMES = ("mimarks-survey", "mimarks-soil", "mimarks-human")

# ordination
ORDINATION_MANTEL_METHODS = ("pearson", "spearman")

# pathway_enrich
PATHWAY_ENRICH_ENRICH_MODES = ("ora", "rank", "both")

# power
POWER_ALPHA_TESTS = ("mannwhitney", "welch")
POWER_MODES = ("alpha", "permanova")

# procrustes
PROCRUSTES_INPUT_KINDS = ("auto", "distance", "ordination")

# refdb
REFDB_DB_TYPES = (
    "silva",
    "gtdb",
    "unite",
    "greengenes2",
    "pr2",
    "kraken2",
    "card",
    "vfdb",
    "plasticdb",
    "other",
)

# sensitivity
SENSITIVITY_DA_METHODS = ("clr_mw", "clr_welch")

# submission
SUBMISSION_LAYOUTS = ("paired", "single")
SUBMISSION_PORTALS = ("both", "ena", "ncbi")
SUBMISSION_PACKAGE_NAMES = ("mimarks-survey", "mimarks-soil", "mimarks-human", "mimarks-water", "mimarks-plant")

# taxonomy
TAXONOMY_RANKS = ("domain", "phylum", "class", "order", "family", "genus", "species")
TAXONOMY_SCHEMES = ("none", "gtdb", "ncbi", "silva")

# temporal_dynamics
TEMPORAL_METRICS = ("braycurtis", "aitchison", "jaccard")

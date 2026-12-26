"""MCP server bound to one workspace (one research project).

Start one server per project, for example from OpenBot:

    amplisentinel --workspace ~/pesquisa/cervical-cancer mcp            # stdio
    amplisentinel --workspace ~/pesquisa/cervical-cancer mcp --http --port 8701

The workspace is fixed when the server starts. No tool takes a path, so a Bot
attached to this server cannot read any other project. Every tool is read only
and returns data with its source file and sha256. State changes and decisions
stay in the CLI, typed by the researcher.
"""

from __future__ import annotations

from typing import Any

from . import queries as q
from . import steps
from .watch import watch_report
from .workspace import Workspace

INSTRUCTIONS = """You are the AmpliSentinel interface for ONE research project: {name}.
Report only data returned by these tools: values, states, error messages, file
paths and hashes. Cite the source path for every number. Repeat error messages
literally. Compare values only against the rules returned in `rules_in_use`; if
there is no rule for a value, report the value alone. Never suggest parameters,
never say a result is good, bad, expected or suspicious, never recommend a next
step, and never write a decision or justification. This server only knows the
project {name}; for any other project, say it is outside this workspace."""


def build_server(ws: Workspace):
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.types import ToolAnnotations

    ro = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)

    def guarded(fn, *args):
        try:
            return fn(ws, *args)
        except q.QueryError as exc:
            raise ToolError(str(exc)) from None

    server = MCPServer(
        name=f"amplisentinel-{ws.name}",
        title=f"AmpliSentinel: {ws.meta.get('title') or ws.name}",
        instructions=INSTRUCTIONS.format(name=ws.name),
    )

    @server.tool(annotations=ro, description="Workspace name, title and configured sequencing runs.")
    def workspace() -> dict[str, Any]:
        return q.workspace_info(ws)

    @server.tool(annotations=ro, description="State of every sequencing run in this project, and counts by state.")
    def status() -> dict[str, Any]:
        return q.status(ws)

    @server.tool(annotations=ro, description="State and full ledger history of one sequencing run (for example P14).")
    def run_detail(run: str) -> dict[str, Any]:
        return guarded(q.run_detail, run)

    @server.tool(annotations=ro, description="Ordered steps of the analysis in plain words (what each one does, receives, produces, "
                 "and which choice is the researcher's). With a run, also what is declared and on record for it.")
    def analysis_steps(run: str | None = None) -> dict[str, Any]:
        return guarded(steps.steps_report, run)

    @server.tool(annotations=ro, description="Folders that `amplisentinel watch` looks at, the last look, the files listed by run, "
                 "what was checked or collected automatically, and problems repeated literally.")
    def watch_status() -> dict[str, Any]:
        return watch_report(ws)

    @server.tool(annotations=ro, description="Recorded metrics of one sequencing run, with the researcher's rules file.")
    def run_metrics(run: str) -> dict[str, Any]:
        return guarded(q.run_metrics, run)

    @server.tool(annotations=ro, description="Inventory per study (accessions, ENA layout, instruments, reads, GB). Optional study filter.")
    def inventory(study: str | None = None) -> dict[str, Any]:
        return q.inventory(ws, study)

    @server.tool(annotations=ro, description="Last n ledger entries (1 to 500).")
    def ledger_tail(n: int = 20) -> dict[str, Any]:
        return q.ledger_tail(ws, n)

    @server.tool(annotations=ro, description="Check the ledger hash chain.")
    def ledger_verify() -> dict[str, Any]:
        return q.ledger_verify(ws)

    @server.tool(annotations=ro, description="Error events from the ledger, optionally for one run, repeated literally. For one run, also the errors that Nextflow wrote in the pipeline log.")
    def errors(run: str | None = None) -> dict[str, Any]:
        return guarded(q.errors, run)

    @server.tool(annotations=ro, description="ENA x Google Drive reconciliation rows, optionally filtered by run.")
    def reconciliation(run: str | None = None) -> dict[str, Any]:
        return guarded(q.reconciliation, run)

    @server.tool(annotations=ro, description="Verified FASTQ fetch manifest of one sequencing run.")
    def fetch_manifest(run: str) -> dict[str, Any]:
        return guarded(q.fetch_manifest, run)

    @server.tool(annotations=ro, description="Nextflow weblog process events (started, completed, failed) of one run.")
    def process_events(run: str) -> dict[str, Any]:
        return guarded(q.process_events, run)

    @server.tool(annotations=ro, description="Between-project PERMANOVA metrics (R2, pseudo-F, p-value, seed).")
    def between_metrics() -> dict[str, Any]:
        return q.between_metrics(ws)

    @server.tool(annotations=ro, description="Catalog of all recorded bioinformatics JSON artifacts in this workspace with sha256 hashes.")
    def bioinfo_catalog() -> dict[str, Any]:
        return q.bioinfo_catalog(ws)

    @server.tool(annotations=ro, description="PERMDISP multivariate dispersion metrics (pseudo-F, p-value, group centroids, pairwise BH q-values, seed).")
    def permdisp_metrics() -> dict[str, Any]:
        return q.permdisp_metrics(ws)

    @server.tool(annotations=ro, description="FASTQ IUPAC primer, Illumina adapter, orientation and 3-prime read-through counts for one run.")
    def primers_report(run: str) -> dict[str, Any]:
        return guarded(q.primers_report, run)

    @server.tool(annotations=ro, description="Phred+33 per-cycle quality quartiles, expected errors and R1/R2 overlap arithmetic for one run.")
    def qc_profile_report(run: str) -> dict[str, Any]:
        return guarded(q.qc_profile_report, run)

    @server.tool(annotations=ro, description="Biological metadata validation counts and rule checks (QIIME 2 types, MIxS/MIMARKS, units, cross-checks).")
    def metadata_validation() -> dict[str, Any]:
        return q.metadata_validation(ws)

    @server.tool(annotations=ro, description="Batch effect and confounder collinearity statistics (Cramer V, Bergsma V, Theil U, NMI, Fisher, Kruskal-Wallis).")
    def confounders_report() -> dict[str, Any]:
        return q.confounders_report(ws)

    @server.tool(annotations=ro, description="Taxonomic hierarchy completeness, homonyms, organelle counts and harmonized names, optionally for one run.")
    def taxonomy_check_report(run: str | None = None) -> dict[str, Any]:
        return guarded(q.taxonomy_check_report, run)

    @server.tool(annotations=ro, description="16S/ITS/18S hypervariable region coordinates, pairwise overlap bases and Jaccard spans across studies.")
    def region_compat_report() -> dict[str, Any]:
        return q.region_compat_report(ws)

    @server.tool(annotations=ro, description="Registered reference databases (SILVA, GTDB, Greengenes2, CARD, etc.) with MD5/SHA-256 hashes and verification status.")
    def refdb_registry() -> dict[str, Any]:
        return q.refdb_registry(ws)

    @server.tool(annotations=ro, description="Compositional CLR transform summary, prevalence filter counts and output hashes. Optional artifact prefix.")
    def clr_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.clr_report, prefix)

    @server.tool(annotations=ro, description="Alpha diversity summary (Observed, Shannon, Simpson, Pielou, Chao1) from repeated hypergeometric rarefaction with seed.")
    def alpha_diversity() -> dict[str, Any]:
        return q.alpha_diversity(ws)

    @server.tool(annotations=ro, description="Mixed-effects alpha diversity Likelihood Ratio Test (ML random intercept per study, LRT chi2, p-value, BH q-value, ICC).")
    def alpha_lmm_report() -> dict[str, Any]:
        return q.alpha_lmm_report(ws)

    @server.tool(annotations=ro, description="Deterministic repeated-subsampling rarefaction curves across depths (Observed, Shannon, Simpson, Good coverage, retention).")
    def rarefaction_curve_report() -> dict[str, Any]:
        return q.rarefaction_curve_report(ws)

    @server.tool(annotations=ro, description="Asymptotic richness estimators (Chao1, bias-corrected Chao1, iChao1, ACE, coverage), Hill iNEXT interpolation/extrapolation (q=0,1,2) and species accumulation curves. Optional prefix.")
    def richness_extrap_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.richness_extrap_report, prefix)

    @server.tool(annotations=ro, description="Beta diversity distance matrix summary and PCoA explained variance (braycurtis, jaccard, sorensen, aitchison).")
    def beta_diversity(metric: str | None = None) -> dict[str, Any]:
        return guarded(q.beta_diversity, metric)

    @server.tool(annotations=ro, description="Compositional differential abundance results (ancombc, clr_mw, clr_welch) with effect sizes and q-values. Optional prefix.")
    def diff_abund_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.diff_abund_report, prefix)

    @server.tool(annotations=ro, description="ALDEx2-style Monte Carlo Dirichlet-CLR differential abundance (Welch/Wilcoxon BH q-values, within/between dispersion, effect size, overlap, optional KW). Optional prefix.")
    def aldex_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.aldex_report, prefix)

    @server.tool(annotations=ro, description="MaAsLin2-style multivariate covariate-adjusted GLM/LMM (TSS/CLR/AST/LOG, REML random intercept or OLS fallback, global and per-term BH FDR). Optional prefix.")
    def maaslin_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.maaslin_report, prefix)

    @server.tool(annotations=ro, description="Differential prevalence: presence or absence of each taxon between groups (Firth logistic regression with the reads per sample as covariate, penalized likelihood ratio p, BH inside each metadata column). Optional prefix.")
    def diff_prevalence_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.diff_prevalence_report, prefix)

    @server.tool(annotations=ro, description="Multi-method differential abundance consensus counts, sign consistency and pairwise Jaccard overlap.")
    def da_consensus_report() -> dict[str, Any]:
        return q.da_consensus_report(ws)

    @server.tool(annotations=ro, description="Stratified Indicator Species Analysis (IndVal.g) statistics, specificity, fidelity, block-permuted p and BH q-values.")
    def indval_report() -> dict[str, Any]:
        return q.indval_report(ws)

    @server.tool(annotations=ro, description="CLR co-occurrence network node/edge counts, Brandes betweenness, eigenvector centrality and bootstrap stability.")
    def cooccurrence_report() -> dict[str, Any]:
        return q.cooccurrence_report(ws)

    @server.tool(annotations=ro, description="Two-group co-occurrence network comparison on shared taxa (edge/hub Jaccard, permutation p-values for density/centrality, Fisher-z edge tests).")
    def cooccurrence_compare_report() -> dict[str, Any]:
        return q.cooccurrence_compare_report(ws)

    @server.tool(annotations=ro, description="Functional annotation (PICRUSt2, weighted NSTI, nitrogen cycle, HUMAnN3) and AMR resistome summaries. Optional prefix.")
    def functional_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.functional_report, prefix)

    @server.tool(annotations=ro, description="MAG quality audit counts under Bowers et al. (2017) MIMAG tiers from CheckM2 (or CheckM, or Binette), GTDB-Tk, QUAST and RNA tables.")
    def mags_report() -> dict[str, Any]:
        return q.mags_report(ws)

    @server.tool(annotations=ro, description="Cross-run ASV sequence index counts and exact, reverse-complement, substring or k-mer search hits.")
    def asv_search_report() -> dict[str, Any]:
        return q.asv_search_report(ws)

    @server.tool(annotations=ro, description="Biological ML audit metrics: LOPO leakage counts, class balance, artifact provenance and cross-study SHAP rank stability.")
    def ml_audit_report() -> dict[str, Any]:
        return q.ml_audit_report(ws)

    @server.tool(annotations=ro, description="Multi-study DerSimonian-Laird random-effects meta-analysis (pooled effect, 95% CI, I2, Cochran Q, tau2, BH q, LOSO bounds).")
    def meta_effect_report() -> dict[str, Any]:
        return q.meta_effect_report(ws)

    @server.tool(annotations=ro, description="Deterministic bootstrap microbiome power curve across sample sizes (empirical detection rate, Wilson 95% CI, effect median, seed).")
    def power_report() -> dict[str, Any]:
        return q.power_report(ws)

    @server.tool(annotations=ro, description="Phylogenetic diversity metrics: Faith PD, unweighted and weighted UniFrac summaries, tree tip overlap and PCoA variance.")
    def phylo_report() -> dict[str, Any]:
        return q.phylo_report(ws)

    @server.tool(annotations=ro, description="ASV sequence QC audit: length quartiles/outliers, GC%, ambiguous bases, homopolymers, exact and reverse-complement duplicates.")
    def seq_qc_report(run: str | None = None) -> dict[str, Any]:
        return guarded(q.seq_qc_report, run)

    @server.tool(annotations=ro, description="MIxS/MIMARKS local BioSample and SRA submission draft checklist (missing required cells, format counts, FASTQ matches; never submitted).")
    def mixs_export_report() -> dict[str, Any]:
        return q.mixs_export_report(ws)

    @server.tool(annotations=ro, description="Workspace metadata vs ENA inventory reconciliation discrepancies (missing accessions, layout/instrument/study mismatches, mixed markers).")
    def metadata_reconcile_report() -> dict[str, Any]:
        return q.metadata_reconcile_report(ws)

    @server.tool(annotations=ro, description="Interoperability export summary (BIOM v1, phyloseq, AnnData) with sample/feature alignment counts, QZA UUIDs and SHA-256 digests. Optional prefix.")
    def bio_export_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.bio_export_report, prefix)

    @server.tool(annotations=ro, description="Reproducible RO-Crate 1.1 ZIP bundle summary (ledger verification status, head hash, citations, packaged and excluded raw counts).")
    def bundle_report() -> dict[str, Any]:
        return q.bundle_report(ws)

    @server.tool(annotations=ro, description="Recorded preflight environment and workspace doctor audit (Python packages, external binaries, ports, configs and ledger status).")
    def doctor_report() -> dict[str, Any]:
        return q.doctor_report(ws)

    @server.tool(annotations=ro, description="Constrained ordination (partial db-RDA) inertia, R2, adjusted R2, canonical axes and global/marginal permutation pseudo-F p-values.")
    def db_rda_report() -> dict[str, Any]:
        return q.db_rda_report(ws)

    @server.tool(annotations=ro, description="Partial db-RDA variance partitioning across 2 or 3 variable blocks (Ezekiel adjusted R2 unique, shared and residual fractions with permutation pseudo-F p-values). Optional prefix.")
    def varpart_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.varpart_report, prefix)

    @server.tool(annotations=ro, description="Procrustes superimposition and PROTEST concordance between two ordinations or distance matrices (M2, correlation r, per-sample residuals, permutation p-value, seed). Optional prefix.")
    def procrustes_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.procrustes_report, prefix)

    @server.tool(annotations=ro, description="Mantel / Partial Mantel distance-matrix correlation and PCoA Procrustes protest (M2, correlation r, permutation p-value, seed).")
    def mantel_report() -> dict[str, Any]:
        return q.mantel_report(ws)

    @server.tool(annotations=ro, description="Paired and longitudinal repeated-measures analysis (Wilcoxon signed-rank, Friedman, Kendall W, per-subject deltas, beta volatility).")
    def longitudinal_report() -> dict[str, Any]:
        return q.longitudinal_report(ws)

    @server.tool(annotations=ro, description="Pure-Python decontamination audit (Davis et al. frequency/prevalence/combined p-values, blank-profile overlap and per-sample read removal). Optional prefix.")
    def decontam_py_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.decontam_py_report, prefix)

    @server.tool(annotations=ro, description="Taxonomic rank collapse audit (collapsed taxon counts, tracked unclassified read mass, homonym collisions and SHA-256 outputs). Optional prefix.")
    def collapse_taxa_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.collapse_taxa_report, prefix)

    @server.tool(annotations=ro, description="Table of all samples made from Kraken2, Bracken or MetaPhlAn reports at one rank (reads or percentage at the rank, reads without a name at it, unclassified reads per sample, SHA-256 of each report). Optional prefix.")
    def profile_table_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.profile_table_report, prefix)

    @server.tool(annotations=ro, description="Plasmid contigs of each sample (one plasmid in pieces has more than one contig), from geNomad (nf-core/mag) or from contigs aligned to a plasmid database with minimap2: how many, length, topology, resistance and conjugation genes, limits used, SHA-256 of each table. Optional prefix.")
    def plasmids_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.plasmids_report, prefix)

    @server.tool(annotations=ro, description="Core microbiome prevalence-detection grid, group-stratified shared/exclusive core and Sloan neutral model fit (m, Nm, R2, 95% PI bands). Optional prefix.")
    def core_microbiome_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.core_microbiome_report, prefix)

    @server.tool(annotations=ro, description="Batch-effect diagnostics and CLR batch adjustment audit (Aitchison PERMANOVA R2, PC/taxon eta2, silhouette, kBET local mixing and before/after delta). Optional prefix.")
    def batch_audit_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.batch_audit_report, prefix)

    @server.tool(annotations=ro, description="Community typing / enterotype clustering audit across declared k (PAM/Ward, silhouette, Calinski-Harabasz, Davies-Bouldin, prediction strength, bootstrap ARI). Optional prefix.")
    def community_types_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.community_types_report, prefix)

    @server.tool(annotations=ro, description="Out-of-fold binary biomarker evaluation and calibration audit (ROC-AUC DeLong/bootstrap 95% CI, PR-AUC, Brier, ECE, per-cutoff confusion counts and per-study metrics). Optional prefix.")
    def biomarker_eval_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.biomarker_eval_report, prefix)

    @server.tool(annotations=ro, description="Functional pathway enrichment audit (ORA hypergeometric + rank-biserial Mann-Whitney U with BH FDR and leading-edge features over KEGG/GMT/TSV sets). Optional prefix.")
    def pathway_enrich_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.pathway_enrich_report, prefix)

    @server.tool(annotations=ro, description="Ecological assembly null models (deterministic Raup-Crick Bray-Curtis RC_bray and optional phylogenetic betaNTI z-scores, quantiles and cutoff tallies). Optional prefix.")
    def assembly_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.assembly_report, prefix)

    @server.tool(annotations=ro, description="Compositional and rarefaction sensitivity audit across declared prevalence, pseudocount and depth grids (PERMANOVA R2 range, DA top-K Jaccard and effect-size Spearman stability). Optional prefix.")
    def sensitivity_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.sensitivity_report, prefix)

    @server.tool(annotations=ro, description="Niche breadth (Levins B/BA), Pianka/Schoener overlap, Baselga beta-diversity turnover/nestedness partitioning and optional taxonomic-vs-functional redundancy. Optional prefix.")
    def niche_audit_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.niche_audit_report, prefix)

    @server.tool(annotations=ro, description="Environmental gradient analysis: BIOENV best-subset variable correlations and Mantel correlogram across distance classes with Holm/BH adjusted p-values. Optional prefix.")
    def env_gradient_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.env_gradient_report, prefix)

    @server.tool(annotations=ro, description="Sample outlier and compositional leverage diagnostics (Aitchison spatial-median distance, CLR PCA hat-matrix leverage, Mahalanobis D2/p and Tukey/MAD bounds). Optional prefix.")
    def outlier_audit_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.outlier_audit_report, prefix)

    @server.tool(annotations=ro, description="Microbial source tracking mixture proportions per sink (deterministic EM over named sources plus Unknown fraction, bootstrap 95% CIs and reconstruction JSD). Optional prefix.")
    def source_track_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.source_track_report, prefix)

    @server.tool(annotations=ro, description="Temporal dynamics audit (time-lag distance decay slope/Spearman permutation p, consecutive turnover, optional perturbation resilience/recovery and Taylor power law). Optional prefix.")
    def temporal_dynamics_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.temporal_dynamics_report, prefix)

    @server.tool(annotations=ro, description="Deterministic publication figure manifests (SVG/PNG paths, SHA-256 digests, palette, dimensions, DPI, seed, and summary counts). Omit prefix to list all recorded figures.")
    def figure_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.figure_report, prefix)

    @server.tool(annotations=ro, description="Local ENA Webin / NCBI SRA & BioSample submission preparation summary (MIxS compliance counts, FASTQ MD5/SHA-256 checksums, gzip integrity and generated drafts; never submitted). Optional prefix.")
    def submission_prep_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.submission_prep_report, prefix)

    @server.tool(annotations=ro, description="Verification audit of a prepared ENA/SRA submission kit (TSV SHA-256 matches, FASTQ byte/MD5/SHA-256 matches and gzip integrity counts). Optional prefix.")
    def submission_verify_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.submission_verify_report, prefix)

    @server.tool(annotations=ro, description="BIOM JSON/HDF5 and TSV conversion provenance manifest (source/target format, dimensions, non-zero entries, metadata flags, SHA-256). Optional prefix.")
    def biom_convert_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.biom_convert_report, prefix)

    @server.tool(annotations=ro, description="QIIME 2 .qza bidirectional import/export provenance manifest (direction, semantic type, UUID, dimensions, SHA-256). Optional prefix.")
    def qza_export_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.qza_export_report, prefix)

    @server.tool(annotations=ro, description="Generated reproducible R script manifest (phyloseq, mia, SpiecEasi/NetCoMi, vegan targets, pinned input SHA-256 digests and seed). Optional prefix.")
    def r_script_report(prefix: str | None = None) -> dict[str, Any]:
        return guarded(q.r_script_report, prefix)

    @server.tool(annotations=ro, description="Deterministic leave-one-project-out ML cross-validation folds.")
    def folds() -> dict[str, Any]:
        return q.folds(ws)

    return server


def serve(ws: Workspace, http: bool = False, host: str = "127.0.0.1", port: int = 8701) -> None:
    """stdio by default; with http=True, Streamable HTTP at http://host:port/mcp.
    Binds to 127.0.0.1 unless told otherwise, so only this computer can reach it."""
    server = build_server(ws)
    if http:
        server.run("streamable-http", host=host, port=port)
    else:
        server.run("stdio")

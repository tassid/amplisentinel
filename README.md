<p align="center"><img src="docs/assets/amplisentinel-mascote.svg" alt="AmpliSentinel mascot: a capybara holding a shield with a DNA double helix" width="200"></p>

# AmpliSentinel

**Auditable experiment manager for multi-run sequencing projects.**
AmpliSentinel watches every step, records everything, and reports data. It never gives opinions.

Python package: `amplisentinel` · Command: `amplisentinel` · License: BSD-3-Clause

**Install:** [macOS](#macos-apple-silicon-or-intel) · [Linux](#linux) · [Windows](#windows) · [Commands](#commands) · [Dashboard](#browser-dashboard)

## Why

Processing ~100 GB of sequencing data on one laptop means running in parts: get one
sequencing run, process it, check it, publish the results, delete the temporary files, move to
the next. AmpliSentinel makes that loop reproducible and auditable, for public data or for the
files of your own laboratory, with nf-core/ampliseq (default) or another pipeline that you choose:

1. **Hash-chained ledger.** Every event is one JSON line carrying the hash of the line before it.
   Editing or deleting any past line is detected by `amplisentinel verify`.
2. **State machine per sequencing run.** `PENDING → FETCHING → MD5_OK → PROCESSING → MEASURED → PUBLISHED → CLEANED`,
   with `BLOCKED` reachable from the risky steps. Leaving `BLOCKED` requires a justification typed by the researcher.
3. **Official checksums.** Raw data identity is checked against the MD5 published by ENA, or
   against the MD5 your sequencing centre gave you. Your own files are read where they are:
   never copied, moved, renamed or deleted.
4. **Data, not opinions.** Values are compared only against thresholds the researcher writes in
   `config/rules.yaml`. With an empty file, AmpliSentinel reports raw numbers only.
5. **Human decisions are marked as human.** The ledger separates `actor: amplisentinel` from `actor: human`.

## Architecture

```
            researcher ── amplisentinel CLI ──┐
                                         │
  OpenBot / Claude (MCP, read only) ─────┤
                                         ▼
                              ┌──────── manager ────────┐
                              │ state machine · ledger  │
                              └──┬───────┬──────┬────┬──┘
                                 │       │      │    │
                              fetch     run  measure publish/clean
                       (rclone / ENA  (Nextflow  (metrics)  (Drive, DVC)
                        / own files)   + nf-core/ampliseq
                                       or another pipeline,
                                       in Colima)
```

## Status

| Component | State |
|---|---|
| Ledger (hash chain, verify) | working |
| Run state machine | working |
| Inventory (accession lists × ENA metadata) | working |
| Runs config (`runs.yaml`, unknown keys refused) | working |
| Drive reconciliation (ENA MD5 × rclone listing, no download) | working |
| External tool layer (`amplisentinel/ext/`, logs every call) | working |
| fetch (Drive via rclone, ENA HTTPS with resume, optional nf-core/fetchngs, MD5) | working |
| fetch of your own files (`samplesheet`: MD5 and gzip check in place) | working |
| run (Nextflow + nf-core/ampliseq 3.1.0 per run) | working |
| run of another pipeline (`pipeline` in `runs.yaml`: name, release, parameters, samplesheet columns) | working |
| measure (DADA2 stats, cutadapt, depth, MultiQC, rules) | working |
| measure of another pipeline (output files, MultiQC general statistics, rules) | working |
| publish / clean (Drive, MLflow, and DVC when the folder is a DVC repository) | working |
| merge (QIIME 2 merge of amplicon runs, taxonomy classifier by MD5, replay-supplement) | working |
| between (PERMANOVA with scikit-bio) | working |
| ML bridge (export, LOPO folds, Random Forest, SHAP, MLflow) | working |
| MCP server (read only, 78 tools, serve-all, launchd) | working |
| Bioinformatics suite (QC, metadata, taxonomy, diversity, ordination, DA, networks, function, MAGs, ML audit, publication figures, exports, RO-Crate) | working |
| report (deterministic static HTML report) | working |
| Browser dashboard (`amplisentinel ui`, 127.0.0.1, follows and runs commands) | working |
| Workspaces (one per research project) | working |
| CI and release packaging (`CITATION.cff`, `CHANGELOG.md`, workflow) | working |

## Workspaces: one per research project

Each research project (cervical cancer, rice, coral, soybean, coffee) is a separate
workspace with its own config, accession lists, ledger and state. Nothing is shared.

```
workspaces/cervical-cancer/
  amplisentinel.yaml       name, title, tool versions and image digests
  config/runs.yaml         sequencing runs
  config/rules.yaml        thresholds written by the researcher
  data/accessions/         <STUDY>_runs.txt (public data)
  data/samplesheets/       <RUN>.tsv (your own files; not committed)
  .amplisentinel/          ledger, state, inventory, metrics (not committed)
```

## Installation

AmpliSentinel runs on the computer that processes the data. The Python package is
tested by CI on macOS and Linux (Python 3.10, 3.12, 3.13). With Nextflow and the
containers, the small test data of nf-core/ampliseq 3.1.0, nf-core/demo 1.2.0 and
nf-core/mag 5.5.0 (with BUSCO, QUAST, Prokka and GTDB-Tk turned off) ran to the end on
macOS (Apple Silicon). A full-size study, Linux with containers and a real Google Drive
upload have not been validated end to end.

### macOS (Apple Silicon or Intel)

macOS 13 or later. Every step ends with a check; continue only when it prints what
is described.

**1. Homebrew** (package manager). Skip if `brew --version` already works.

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

On Apple Silicon, run the two `echo ... >> ~/.zprofile` and `eval ...` lines that the
installer prints at the end, then check: `brew --version`.

**2. Tools**

```bash
brew install git rclone nextflow colima docker
brew install --cask miniforge
conda init "$(basename "$SHELL")"
```

Close and reopen the Terminal, then check:

```bash
nextflow -version && rclone version && conda --version
```

| Tool | Used for |
|---|---|
| Nextflow (installs Java with it) | runs nf-core/ampliseq |
| Colima + Docker CLI | runs the pipeline containers in a small Linux VM |
| rclone | reads and writes Google Drive, gets MD5 without downloading |
| Miniforge (conda) | Python environment with pinned versions |

**3. Start Colima** (the container engine). CPU, memory and disk below are examples;
use what your Mac has to spare.

```bash
# Apple Silicon: Rosetta lets the VM run amd64 images (QIIME 2 and others)
colima start --cpu 4 --memory 8 --disk 100 --vm-type vz --vz-rosetta

# Intel
colima start --cpu 4 --memory 8 --disk 100
```

Check: `docker run --rm hello-world` prints "Hello from Docker!".
Colima stops when the Mac restarts. Run `colima start` again (it keeps the settings),
or start it at login with `brew services start colima`.

**4. AmpliSentinel**

Keep the clone inside your home folder: Colima shares it with the containers.

```bash
cd ~
git clone https://github.com/tassid/amplisentinel.git
cd amplisentinel
conda env create -f environment.yml
conda activate amplisentinel
pip install -e ".[mcp]"
```

Check: `amplisentinel --version` prints the version.
Every new Terminal needs `conda activate amplisentinel` before using the command.

**5. Google Drive** (only for `inventory --drive`, fetching from Drive, and `publish`)

```bash
rclone config
```

- Create a remote of type `drive` with scope `drive.readonly` (read only), for
  example named `gdrive`. Sign in when the browser opens. Then each run in
  `config/runs.yaml` can point to its folder: `drive_path: "gdrive:<folder>/P1"`.
  A `drive_path` without the name of a remote uses the one named `gdrive_ro`.
- For `publish`, create a second remote named exactly `gdrive_rw` with scope
  `drive.file` (writes only files that rclone created).

Check: `rclone lsd gdrive:` lists your top folders.

**6. First run** (only reads ENA, downloads nothing)

```bash
cd ~/amplisentinel
export AMPLISENTINEL_WORKSPACE=workspaces/cervical-cancer
amplisentinel init        # registers the runs of config/runs.yaml
amplisentinel inventory   # accession lists x ENA metadata
amplisentinel ui          # opens the dashboard at http://127.0.0.1:8800/
```

Before `fetch` and `run` work, the researcher fills in:

| Where | What | Needed by |
|---|---|---|
| `config/runs.yaml` | `accessions` (public data) or `samplesheet` (your own files) of each run | `fetch` |
| `config/runs.yaml` | `region`, `primers.forward`, `primers.reverse` of each amplicon run | `run` with nf-core/ampliseq |
| `config/runs.yaml` | `pipeline` (optional; see [Any sequencing project](#any-sequencing-project)) | `run` with another pipeline or extra parameters |
| `config/runs.yaml` | `drive_path` of each run | `inventory --drive`, `fetch` from Drive |
| `config/rules.yaml` | thresholds (optional; empty means raw numbers only) | `measure` |
| `amplisentinel.yaml` | `run.max_cpus`, `run.max_memory_gb` (optional; caps what each Nextflow process requests, for machines smaller than the pipeline defaults) | `run` |
| `amplisentinel.yaml` | `run.qiime2_image` pinned by digest (`...@sha256:...`) | `run --denoiser deblur`, `merge` |
| `amplisentinel.yaml` | `merge.classifier` and `merge.classifier_md5`: a QIIME 2 classifier `.qza` of SILVA, UNITE, Greengenes2 or another database (the older names `silva_classifier` and `silva_md5` still work) | `merge` |

Every command refuses, without changing any state, while something it needs is missing,
and prints what is missing.

**Update**

```bash
cd ~/amplisentinel && git pull && conda activate amplisentinel && pip install -e ".[mcp]"
```

**Common problems**

| Message | Cause and fix |
|---|---|
| `command not found: amplisentinel` | environment not active: `conda activate amplisentinel` |
| `Cannot connect to the Docker daemon` | Colima stopped: `colima start` |
| `command not found: brew` (Apple Silicon) | step 1 PATH lines were not run; run them and reopen the Terminal |
| `receptor weblog não iniciado` | port 8765 in use; set another in `amplisentinel.yaml` (`run.weblog_port`) |
| `a pasta do projeto tem espaço no caminho` | nf-core pipelines refuse spaces in paths; rename the project folder (`My_Thesis` instead of `My Thesis`). The project keeps its records |
| dashboard port in use | `amplisentinel ui --port 8801` |

### Linux

Same steps as macOS from step 4, with the tools installed by the distribution:
[Docker Engine](https://docs.docker.com/engine/install/) (add your user to the
`docker` group), Java 17 or later, [Nextflow](https://www.nextflow.io/docs/latest/install.html),
[rclone](https://rclone.org/install/) and [Miniforge](https://github.com/conda-forge/miniforge).
No Colima needed.

### Windows

Nextflow does not run natively on Windows. Use WSL2 with Ubuntu and Docker Desktop
(WSL integration on), then follow the Linux steps inside Ubuntu. Not tested yet.

## Any sequencing project

The ledger, the states, the checks and the blocks are the same for every run. Two optional
keys of a run in `config/runs.yaml` open it to other data and other analyses.

**Your own files.** Use `samplesheet` instead of `accessions`:

```yaml
runs:
  P1:
    samplesheet: data/samplesheets/P1.tsv
    region: V4
    primers: {forward: GTGYCAGCMGCCGCGGTAA, reverse: GGACTACNVGGGTWTCTAAT}
```

The sample sheet is a TSV or CSV file with one row per sample:

| Column | Content |
|---|---|
| `sample` | sample name (required) |
| `fastq_1`, `fastq_2` | FASTQ files; leave `fastq_2` out for single-end data |
| `file_<name>` | any other input file of the pipeline, such as `file_long_reads` |
| `md5_1`, `md5_2`, `md5_<name>` | MD5 given by the sequencing centre (optional) |
| any other name | free text that `pipeline.columns` can use |

- A relative path starts at the folder of the sample sheet.
- `fetch` downloads nothing. It reads every file to the end, records its MD5, and moves the run
  to `BLOCKED` when a file is missing, empty, cut, or different from the MD5 in the sheet.
- `run` computes the MD5 again. A file that changed after `fetch` moves the run to `BLOCKED`.
- No command copies, moves, renames or deletes your files. `clean` removes only what
  AmpliSentinel created in `runs/<RUN>/`, and refuses when `fastq/` holds a file that `fetch` did
  not download or verify.
- The containers see only the folders that Colima shares, by default your home folder. Files on an
  external disk need that disk in the `mounts` of the Colima configuration.
- `data/samplesheets/` is not committed, because sample names and paths can be private.

**Another pipeline.** Use `pipeline`. This example is for RNA-seq:

```yaml
runs:
  RNA1:
    samplesheet: data/samplesheets/RNA1.tsv
    pipeline:
      name: nf-core/rnaseq
      release: "3.28.0"
      params:
        fasta: "{workspace}/data/reference/genome.fa.gz"
        gtf: "{workspace}/data/reference/genes.gtf.gz"
      columns:
        sample: "{sample}"
        fastq_1: "{fastq_1}"
        fastq_2: "{fastq_2}"
        strandedness: "{strandedness}"
```

| Key | Content |
|---|---|
| `name` | `<organisation>/<pipeline>`, any Nextflow pipeline that takes `--input` and `--outdir` |
| `release` | version number or full commit, between quotes; branch names are refused |
| `params` | parameters of the pipeline, written as they are; `{workspace}` becomes the workspace folder |
| `columns` | columns of the samplesheet the pipeline expects; `{name}` is replaced by that column of your sheet, `{run}` by the run name |
| `format` | `csv` (default) or `tsv` |
| `publish` | which files of `results/` `publish` uploads, such as `["multiqc/*", "salmon/*.tsv"]`; `*` also crosses folders. Only `.qza`, `.qzv`, metrics and logs are sent without it, and `publish` tells how many files of `results/` were not sent |

- The values come from the documentation of the pipeline and from you. AmpliSentinel suggests none.
- With nf-core/ampliseq only `release`, `params` and `publish` apply, for example `cut_its: its1` or
  `sequencing_type: pacbio`. Primers are optional when `skip_cutadapt: true` is declared.
- `measure` records the number and size of the output files (`output.files`, `output.bytes`) and the
  minimum, median and maximum of every numeric column of the MultiQC general statistics
  (`multiqc.<column>_min`, `_median`, `_max`). `amplisentinel show metrics <RUN>` lists the names.
  Numbers keep the scale of the MultiQC file, which can count reads in millions (4,000 reads are `0.004`).
  Rules use them in `config/rules.yaml`:

  ```yaml
  multiqc:
    <column>_min: <your threshold>
  ```

  A rule whose metric does not exist in the run is reported by `measure`; it does not block.
- Primers, region, Deblur and `merge` are for amplicon data. The statistics below read any table of counts.

**Shotgun metagenomes without assembly.** nf-core/taxprofiler gives a name to each read, as module 4 of
the [Galaxy metagenomics pathway](https://training.galaxyproject.org/training-material/learning-pathways/metagenomics.html)
does with Kraken2, Bracken, MetaPhlAn and Krona. `amplisentinel steps --path profiling` shows the steps.

```yaml
runs:
  SHOT1:
    samplesheet: data/samplesheets/SHOT1.tsv
    pipeline:
      name: nf-core/taxprofiler
      release: "2.0.1"
      params:
        databases: "{workspace}/data/reference/databases.csv"
        run_kraken2: true
        run_bracken: true
        run_krona: true
      columns:
        sample: "{sample}"
        run_accession: "{run}"
        instrument_platform: ILLUMINA
        fastq_1: "{fastq_1}"
        fastq_2: "{fastq_2}"
      publish: ["kraken2/*", "bracken/*", "krona/*", "multiqc/*"]
```

`databases.csv` has the columns `tool`, `db_name`, `db_params` and `db_path`: the databases and their
parameters are yours. `profile-table` then joins the reports of Kraken2, Bracken or MetaPhlAn, one per
sample, in one table at the rank that you choose, and lists the samples of the samplesheet that have no
report. With a database named `mydb` in `databases.csv`, or with files downloaded from Galaxy:

```bash
amplisentinel profile-table --run SHOT1 --db mydb --rank genus
amplisentinel profile-table galaxy/*.tabular --rank genus --prefix galaxy
amplisentinel alpha --table .amplisentinel/metrics/profile_table/profile_table_genus_counts.tsv --depth 0 \
  --extra berger_parker inverse_simpson fisher_alpha
```

MetaPhlAn gives percentages, not reads. The table keeps them and its JSON says so.

**In R, with the OMA book.** The book [Orchestrating Microbiome Analysis with Bioconductor](https://bioconductor.org/books/release/OMA/)
analyses a finished table in R, with the package mia. `docs/etapas.md` lists its chapters next to the commands here.
The first command below writes an R script that checks the files, builds the object of the book (TreeSE) and saves it as
`tse.rds`, which R and miaDash open. The others answer here, without R, the questions of chapters 13 and 16:

```bash
amplisentinel export-r-script --target mia --table counts.tsv --metadata meta.tsv --taxonomy tax.tsv --tree tree.nwk --group-col diagnosis
amplisentinel beta --table counts.tsv --relative
amplisentinel diff-prevalence --table counts.tsv --metadata meta.tsv --fixed-effects diagnosis,study
```

**Plasmids.** nf-core/mag runs geNomad on the contigs with `run_virus_identification: true`. `plasmids` joins
its tables, one per sample, and lists the samples without a table. It also reads contigs aligned to a plasmid
database with minimap2, as in the plasmid tutorial of the same pathway; its two limits are yours to choose:

```bash
amplisentinel plasmids --run MAG1
amplisentinel plasmids S1.paf S2.paf --min-coverage <PART> --min-mapq <QUALITY> --gff database.gff
```

A row is a contig, not a whole plasmid: a plasmid left in pieces by the assembly has more than one row.

**Metatranscriptomes.** nf-core/metatdenovo covers the preprocessing of module 8, assembles the RNA of all
samples together and counts the reads of each gene. `amplisentinel steps --path metatranscriptome` shows the
steps. Its count table has one row per gene and sample; `functional` turns it into one column per sample,
by gene, by function or, with the taxonomy table and `--by genus`, by organism:

```bash
amplisentinel functional --mode metatdenovo \
  --table runs/RNA1/results/summary_tables/megahit.prodigal.counts.tsv.gz \
  --annotation runs/RNA1/results/summary_tables/megahit.prodigal.kofamscan-uniq.tsv.gz --by ko
```

The KofamScan table of the pipeline keeps genes whose score is below the limit of the KO. The command says
which share of the reads they have; `--above-threshold` leaves them out. A gene can have more than one name, as
in the eggNOG table (`*.emapper.tsv.gz`, column `KEGG_ko`): `--each-name` counts it once in each of them.

The tables of HUMAnN, one per sample, are joined by `functional --mode humann --table S1.tsv S2.tsv`.

## Commands

```bash
export AMPLISENTINEL_WORKSPACE=workspaces/cervical-cancer   # or: amplisentinel -w <path> ...
amplisentinel steps           # the steps in order, in plain words, next to the QIIME 2 command of each one
amplisentinel steps --path profiling   # the steps of one route: amplicon, metagenome, profiling, metatranscriptome or other
amplisentinel steps P1        # the same steps, with what is on record for run P1 (--step asv shows one step)
amplisentinel init            # registers runs from config/runs.yaml
amplisentinel inventory       # data/accessions/*_runs.txt × ENA → .amplisentinel/inventory/
amplisentinel inventory --drive   # also × Google Drive (rclone lsjson, nothing downloaded)
amplisentinel watch --add ~/seq --run P1   # declares a folder to watch (without --run, the run is found by accession or name)
amplisentinel watch           # lists new files, checks a run's own files and collects numbers, until Ctrl+C (--once looks once)
amplisentinel watch --show    # what the last look found, and what was not done
amplisentinel fetch P1        # public FASTQ → runs/P1/fastq/ with the ENA MD5, or check of your own files in place
amplisentinel run P1          # pipeline of the run via Nextflow (default nf-core/ampliseq 3.1.0)
amplisentinel measure P1      # DADA2/cutadapt/depth/MultiQC metrics vs config/rules.yaml
amplisentinel publish P1      # upload artifacts to Drive, DVC, MLflow and verify MD5s
amplisentinel clean P1        # remove local FASTQ and work/ only after PUBLISHED check
amplisentinel report          # deterministic static HTML report in .amplisentinel/report.html
amplisentinel doctor          # preflight audit (Python libs, external tools, ports, configs, ledger)
amplisentinel measure P1 --dry-run --rules draft.yaml   # simulate rules without mutating state/ledger
amplisentinel bio-export --table counts.tsv --formats biom,phyloseq,anndata
amplisentinel bundle          # reproducible RO-Crate 1.1 ZIP (verified ledger, BibTeX, MANIFEST.sha256, no FASTQs)
amplisentinel status
amplisentinel verify
amplisentinel show run P14    # JSON, the same data the MCP server returns
```

### Bioinformatics commands

All bioinformatics commands write atomic JSON/TSV artifacts with SHA-256 hashes under `.amplisentinel/metrics/`, append hash-chained ledger events, require explicit seeds for stochastic steps, and report data without opinions:

| Domain | Commands |
|---|---|
| Sequence & primer QC | `primers`, `qc-profile`, `seq-qc`, `asv-search`, `region-compat`, `refdb`, `decontam-py`, `outlier-audit` |
| Metadata & study design | `validate-metadata`, `confounders`, `mixs-export`, `metadata-reconcile`, `taxonomy-check`, `profile-table` (Kraken2, Bracken or MetaPhlAn reports to one table), `collapse-taxa`, `batch-audit`, `sensitivity` |
| Diversity & phylogenetics | `clr`, `alpha`, `alpha-lmm`, `rarefaction-curve`, `richness-extrap` (Chao1/iChao1/ACE, Hill iNEXT, accumulation), `beta`, `phylo`, `power`, `core-microbiome`, `assembly` (`RC_bray` / `betaNTI`), `niche-audit` (Baselga / Levins / Pianka / FRI) |
| Multivariate, gradients & time | `between` (stratified PERMANOVA), `permdisp`, `db-rda`, `varpart` (2/3-block adjusted R2 partitioning), `procrustes` (symmetric/asymmetric Procrustes + PROTEST), `mantel` (+ Procrustes), `env-gradient` (BIOENV & Mantel correlogram), `longitudinal`, `temporal-dynamics` (decay / resilience / Taylor's power law), `community-types`, `source-track` |
| Differential abundance & ecology | `diff-abund` (ANCOM-BC / CLR + multi-group global, pairwise, Dunnett, trend/umbrella), `aldex` (Monte Carlo Dirichlet-CLR Welch/Wilcoxon/KW), `maaslin` (multivariate GLM/LMM with REML/OLS), `diff-prevalence` (presence or absence of each taxon, Firth logistic regression), `da-consensus`, `indval`, `meta-effect` |
| Networks, function, MAGs & ML | `cooccurrence`, `cooccurrence-compare`, `functional` (PICRUSt2/HUMAnN3/metatdenovo/AMR), `pathway-enrich` (ORA/rank KEGG/GMT), `mags` (MIMAG), `plasmids` (geNomad or minimap2), `ml-audit`, `biomarker-eval` (DeLong ROC/PR/Brier/ECE) |
| Publication figures | `figure pcoa` (ellipses/centroids), `figure rarefaction` (CI ribbons + depth markers), `figure taxa-bar` (stacked top-N + Other), `figure volcano` (Volcano + MA), `figure heatmap` (clustered CLR + metadata strips), `figure network` (signed co-occurrence), `figure richness` (Hill iNEXT + accumulation) |
| Interoperability & operations | `bio-export` (BIOM v1, phyloseq, AnnData), `biom-convert` (TSV/BIOM JSON/HDF5), `qza-export` (bidirectional QIIME 2 `.qza`), `export-r-script` (`phyloseq`, `mia`, `SpiecEasi`/`NetCoMi`, `vegan`), `submission-prep` / `submission-verify` (ENA Webin / NCBI SRA local kit + checksums), `bundle` (RO-Crate 1.1 ZIP), `workspace-compare` (read-only cross-project digest), `doctor`, `measure --dry-run` |

New project:

```bash
amplisentinel new ~/pesquisa/rice --name rice --title "Rice microbiome"
```

## Watching folders

`amplisentinel watch` looks only at the folders in `.amplisentinel/watch/config.yaml`
(written by `watch --add`), plus the results of the project's own runs.

| It does | It does not |
|---|---|
| lists FASTQ, `.qza`, `.qzv`, tables, sequences and trees, with run, sample and mate | move, rename, change or delete a file |
| reads in each QIIME 2 file the command and parameters that made it, so `steps <RUN>` shows them | download, start a pipeline, publish or clean |
| checks a run's own FASTQ files (same as `fetch`) when all are there and stopped changing | choose a parameter, or write a decision or justification |
| collects the numbers (same as `measure`) when the pipeline ends | touch a run that is BLOCKED or not registered |

The list is in `.amplisentinel/watch/inventory.tsv`. `watch --list-only` never checks or
collects. The home folder, the project's `runs/` and `.amplisentinel/` are refused.
It works while the command or the dashboard is open and the computer is awake. To start it
with the macOS session: `amplisentinel launchd --service watch` prints the file to install.
That file has the full path of the project: after moving or renaming the project, install a new one.
On macOS, the system may ask for permission to read Desktop, Documents and Downloads.

## Browser dashboard

```bash
amplisentinel -w workspaces/cervical-cancer ui      # opens http://127.0.0.1:8800/
```

- Runs on the same computer as the pipeline (macOS, Linux or Windows). Listens on
  127.0.0.1 only and refuses any other Host header.
- Pages: runs and states, the steps in order in plain words (`/steps`, and per run with what is
  on record), one page per run (state, Nextflow process events,
  metrics with the rules in use, errors, ledger events), ledger with `verify`,
  commands started, and the HTML report.
- Buttons run the same `amplisentinel` commands as the terminal, one at a time, in a
  separate process. Refusals are identical. Each command is recorded in the
  ledger as `ui_command` (actor `human`) and `ui_command_finished` (exit code and
  sha256 of the output log under `.amplisentinel/ui/jobs/`).
- Closing the terminal window does not stop a command that a button started. Ctrl+C with a
  command running says which one and waits for it; Ctrl+C again interrupts it too.
- The `/watch` page declares and removes watched folders, and lists the files by run. While the
  dashboard is open it also watches; `ui --no-watch` turns this off.
- `move` and `decide` take the text typed by the researcher. `clean` needs a
  confirmation box.
- The Nextflow weblog receiver (same as `amplisentinel listen`) starts with the
  dashboard on `run.weblog_port`, so process events appear while `run` works.
  Use `--no-listen` when `amplisentinel listen` is already running, `--no-browser`
  to not open the browser, `--port` to change 8800.
- Every POST carries a random token created at start; a page from any other site
  cannot trigger a command.

## Conversational interface (OpenBot)

One read-only MCP server per project, one Bot per project. See [docs/openbot.md](docs/openbot.md).

```bash
amplisentinel -w workspaces/cervical-cancer mcp --http --port 8701
```

Moving a run and recording a decision:

```bash
amplisentinel move P1 FETCHING
amplisentinel move P1 BLOCKED
amplisentinel move P1 FETCHING -j "MD5 mismatch traced to an interrupted download; file fetched again"
amplisentinel decide P1 "<decision text typed by the researcher>"
```

## Data in this repository

`workspaces/cervical-cancer/data/accessions/` holds the public run accessions (SRA/ENA) of 10 cervicovaginal microbiome
studies, 1,042 runs in total. Raw FASTQ files are never committed.

## Open source stack

See [docs/etapas.md](docs/etapas.md) (the steps in order, in Portuguese, next to the QIIME 2 commands and the tools of the [Galaxy metagenomics pathway](https://training.galaxyproject.org/training-material/learning-pathways/metagenomics.html), and the chapters of the [OMA book](https://bioconductor.org/books/release/OMA/) with the command here for each one), [docs/tools.md](docs/tools.md) and [docs/release.md](docs/release.md). Runtime benchmarks on a synthetic 500 x 2000 table (Phase 3, core, and Suite v2 modules): [docs/benchmarks.md](docs/benchmarks.md).

## License

BSD-3-Clause. See [LICENSE](LICENSE).

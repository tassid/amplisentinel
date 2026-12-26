# Changelog

All notable changes to `amplisentinel` are documented in this file.

The format follows Keep a Changelog and uses Semantic Versioning.

## [Unreleased]

Results made with 0.3.0 can differ from results of this version for the commands
listed under "Fixed: calculations". The files already written are not changed;
running the command again writes the new values.

### Added
- `amplisentinel steps [RUN]`: the steps of the analysis in order and in plain words, next to the QIIME 2 command of each one, for amplicon (nf-core/ampliseq), metagenome (nf-core/mag) and any other pipeline. It says what each step receives and produces and which choice is the researcher's. For a run it shows what `config/runs.yaml` declares and which steps have a ledger event or a result file. It reads only. Also in the dashboard (`/steps`), in the MCP server (`analysis_steps`, 74 tools) and in `docs/etapas.md`.
- `amplisentinel steps --path profiling`: the steps of a metagenome without assembly, with nf-core/taxprofiler: cleaning, host removal, a name for each read (Kraken2, MetaPhlAn and others), Bracken, Krona, one table per program, and diversity. A run with this pipeline follows this route; before, it was shown as "another pipeline".
- `amplisentinel steps`: the Galaxy tools and the tutorial of each step, from the metagenomics learning pathway of the Galaxy Training Network, next to the QIIME 2 commands. Also in the dashboard and in the MCP server. `docs/etapas.md` lists the modules of the pathway and the steps here for each one.
- `amplisentinel profile-table`: joins Kraken2, Bracken or MetaPhlAn reports, one per sample, in one table at the rank that the researcher chooses, with the lineage of each taxon apart, for `alpha`, `beta`, `collapse-taxa` and the other table commands. It counts per sample the unclassified reads, the classified reads without a name at that rank, and the reads that no line of the file explains. Reports made with different databases are refused when one taxid has two lineages. With `--run RUN [--db DATABASE]` it finds the reports of an nf-core/taxprofiler run by itself and lists the samples of the samplesheet without a report. MetaPhlAn profiles stay in percentages, and profiles made with different MetaPhlAn databases are refused. Also in the dashboard, in the MCP server (`profile_table_report`, 76 tools) and in the HTML report.
- `amplisentinel steps --path metatranscriptome`: the steps of a metatranscriptome, with nf-core/metatdenovo: cleaning, ribosomal RNA, assembly, genes and counts, function and taxonomy. `docs/etapas.md` places them in module 8 of the Galaxy pathway.
- `functional --mode metatdenovo`: turns the count table of nf-core/metatdenovo, one row per gene and sample, into genes by sample or, with `--annotation` and `--by`, functions or organisms by sample. The share of the reads whose gene has no name there is reported. The KofamScan tables of that pipeline keep genes whose score is below the limit of the KO: their share is reported too, and `--above-threshold` leaves them out, by the rule of KofamScan itself. `--each-name` counts a gene with more than one name (eggNOG, InterProScan) once in each of them, and reports the share of the reads that count more than once.
- `functional --mode humann`: accepts one table per sample (`--table S1.tsv S2.tsv`), joins them as `humann_join_tables` does, refuses tables in different units, and writes the table of functions for the other commands.
- `amplisentinel plasmids`: joins the plasmid contigs of all samples, from the geNomad tables of nf-core/mag (`--run RUN`) or from contigs aligned to a plasmid database with minimap2, with the two limits of the Galaxy plasmid tutorial (`--min-coverage`, `--min-mapq`), which have no default. `--gff` lists the genes that the database has for each plasmid. Also a step of `steps --path metagenome`, in the dashboard, in the HTML report and in the MCP server (`plasmids_report`, 77 tools).
- `bundle`: `citations.bib` cites Kraken 2, Bracken, MetaPhlAn, geNomad, minimap2 and KofamKOALA when the ledger has a result that came from them.
- `alpha --extra`: Berger-Parker, inverse Simpson and Fisher's alpha, three of the indices of the Galaxy diversity tutorial. The five indices of before stay the same. Also in the dashboard.
- `mags`: reads the CheckM table and the QUAST `report.tsv` with one column per genome, as Galaxy gives them, besides those of nf-core/mag.
- `watch`: Kraken2, Bracken and MetaPhlAn reports are listed as species profiles.
- `amplisentinel diff-prevalence`: compares between groups in how many samples each taxon was found, not how much of it there is, as chapter 16 of the OMA book (Orchestrating Microbiome Analysis with Bioconductor). One Firth logistic regression per taxon, with the study and other columns (`--fixed-effects`) and the reads of each sample (`--depth-covariate reads|log|none`) in the same model. Coefficients, limits and p-values equal those of the R package logistf 1.26.1 (Tengeler2020 and peerj13075, 317 genera). It counts the samples with the taxon in each group and says when it is in all or none of them. Also in the dashboard, in the HTML report, in `config/rules.yaml` and in the MCP server (`diff_prevalence_report`, 78 tools).
- `amplisentinel steps`: the chapter of the OMA book and its R functions for each step, also in the dashboard and in the MCP server. `docs/etapas.md` lists chapters 3 to 22, the command here for each one, and what has no command here.
- `beta --relative`: Bray-Curtis of proportions without rarefaction, the form of the OMA book. Without it, `--depth 0` still reads the values of the table as they are.
- `export-r-script --target mia`: PERMANOVA of `--group-col`, Faith and UniFrac when there is a tree, and the object saved as `tse.rds` next to the script, a file that R and miaDash open.
- `bundle`: `citations.bib` cites TreeSummarizedExperiment and the OMA preprint for a mia script, and phyloseq only for a phyloseq script.
- `amplisentinel watch`: looks at the folders that the researcher declares (`watch --add <FOLDER> [--run RUN]`) and lists what is in them: FASTQ files with sample and mate, QIIME 2 `.qza` and `.qzv` files with the command and parameters that made them, tables, sequences and trees, each with its run and with what says so. It checks a run's own files when they are all there and stopped changing, and collects the numbers when the pipeline ends. It never downloads, starts a pipeline, publishes, decides, or moves, renames or deletes a file. An incomplete file is recorded and does not block the run. A watched folder inside the project is stored relative to it, so the project can be moved. The dashboard (`/watch`) turns it on; `ui --no-watch` does not. Also in the MCP server (`watch_status`, 75 tools). `launchd --service watch` prints the file that starts it with the macOS session.
- `amplisentinel steps <RUN>`: a step also has a record when a QIIME 2 file listed by `watch` for that run was made by it, or used the result of it.
- `amplisentinel --help` groups the commands by stage of the work.
- Own sequencing files: `samplesheet` in `config/runs.yaml` points to a TSV or CSV file with the files of a run. `fetch` reads them where they are, records and compares MD5, and finds cut `.gz` files. No command copies, moves or deletes them. `run` blocks when a file changed after `fetch`.
- Other pipelines: `pipeline` in `config/runs.yaml` declares name, pinned release, parameters, samplesheet columns and files to publish. States, ledger, `measure`, `publish` and `clean` work for any Nextflow pipeline with `--input` and `--outdir`.
- nf-core/ampliseq: `pipeline.params` passes the parameters declared by the researcher, such as ITS or long-read options.
- `measure` of other pipelines: `output.*` and `multiqc.*` metrics, with free rule names in `config/rules.yaml`. Rules that match no metric are listed.
- `merge`: `merge.classifier` and `merge.classifier_md5` accept a classifier of any database. `silva_classifier` and `silva_md5` still work.
- `amplisentinel run`: optional `run.max_cpus` and `run.max_memory_gb` in `amplisentinel.yaml` cap what each Nextflow process requests. The limits are written to `resources.config` and recorded in the ledger.
- `diff-abund --categorical-covariates`: covariates with numeric codes (batch 1, 2, 3) enter as categories. The other numeric covariates enter as numbers.
- `maaslin`: column `df` (degrees of freedom of each test) and `--log-zero-floor`.
- `da-consensus --rows METHOD:COLUMN=VALUE` picks the rows of one comparison when a method file has more than one. `rows_selected` records it.
- `env-gradient`: `p_value_with_search`, the p-value of the best subset that counts the search over all subsets, next to `p_value`.
- `db-rda`: `R2_of_total` and `R2_of_total_adjusted`.
- `validate-metadata`: finds impossible dates, invalid coordinates, decimal commas, values that differ only in capitals or spaces, and how QIIME 2 would read each column.
- `submission-prep`: `ena_webin_manifests.tsv` with the SHA-256 of each manifest, checked by `submission-verify`. The command lists each pending item, the files without a sample and the declared absences.
- `mixs-export`: `declared_missing_count` per field, and the files that match no sample or more than one.
- `bundle`: number and list of packaged files that contain the path of the user's home folder.
- When a pipeline stops, `run`, `steps <RUN>`, `show errors <RUN>` and the dashboard show the errors that it wrote in its own log, word for word: the step, the exit status and the message of the program. Before, they showed only the path of the terminal output, which often has none of it. The free disk space at that moment is shown and recorded.
- `sample_match` ledger event: samples that are only in the table or only in the metadata, for every analysis command.
- Dashboard: the analysis forms have the options of the command line.
- `benchmarks/calibrate_pvalues.py`: how often each test gives p <= 0.05 on data made without any difference. Results in `docs/benchmarks.md`.

### Changed
- `fetch`: when the connection to ENA falls, the download goes on by itself from where it stopped, after 5, 15, 45 and 90 seconds. Before, one dropped connection put the run in BLOCKED. A file that ENA does not have is not tried again. The interruptions are recorded in the ledger.
- Dashboard: Ctrl+C with a command running says which one, keeps the page open and closes when the command ends. A second Ctrl+C interrupts the command too. Closing the terminal window no longer stops a pipeline that was started from the dashboard.
- Ctrl+C in any command ends with one line instead of a Python traceback, and exit code 130. The external tool has 30 seconds to close itself, and the ledger gets an `error` event with `reason: interrompido (Ctrl+C)`. The run stays in the state it was in.
- `decontam`: the methods that need the DNA concentration of each sample (`frequency`, `combined`, `minimum`, `either`, `both`) are refused before they start, because this command does not read concentrations. Before, the run ended in BLOCKED. `decontam-py` reads a concentration column.
- `mags`: counts the genomes to which GTDB-Tk gave no name.
- `fetch`, `run` and `measure` refuse a run that another command is working on.
- `merge`, `region-compat` and `inventory --drive` leave out the runs they do not apply to and say which.
- `clean` counts links apart from deleted files, and refuses when `fastq/` or `work/` is itself a link.
- Commands start in about 0.2 s instead of about 3 s: each one loads only what it uses.
- `assembly --tree` computes betaNTI faster, with the same values. `doctor` runs its checks at the same time.
- `submission-prep` and `mixs-export`: `--instrument` has no default. Before, "Illumina MiSeq" was written when nothing was declared.
- `community-types` records which abundances were used. `cooccurrence-compare` reports undefined pairs apart.
- p-values smaller than the number of decimal places are written in scientific notation, not as `0.0`.

### Fixed
- Dashboard: every button was refused with "origem não permitida" in a real browser, because the page told the browser to hide its own address.
- `amplisentinel ... | head`: a command whose reader stopped reading ended with a Python traceback.
- Two commands that changed the state of different runs at the same moment could lose one of the changes.
- `amplisentinel run`: current Nextflow versions refuse `-with-weblog`, so every run stopped before it started. Process events now use the nf-weblog plugin (Nextflow 25.10 or later), and carry the run name.
- The Nextflow version in the ledger was only its name, without the number.
- `amplisentinel run`: with Nextflow versions that print log lines around the JSON of `nextflow inspect`, the ledger listed every container image on the computer as an image of the run. Only the images that the pipeline declares are recorded, and the list is empty when they cannot be read.
- `amplisentinel measure`: `quality.fastqc_total_sequences_mean` could be in millions with the unit `reads`. It now comes only from `multiqc_fastqc.txt`, which has the count in reads.
- `amplisentinel fetch`: a download from ENA whose connection closed early without an error was renamed to its final name and never resumed. It now stays as `<file>.part`, is recorded as interrupted with both sizes in the log, and a later `fetch` continues it.

### Fixed: calculations
- `export-r-script --target mia`: the PCoA used only the 500 features that vary most, the default of the R package scater. It uses all of them, and the axes equal those of `beta --relative`.
- `export-r-script` with `--tree`, for mia and phyloseq: both packages drop the features that are not in the tree, and alpha diversity, proportions and distances were computed on what was left. They are computed before the tree now, and the script prints how many features the tree has.
- Taxonomy text without prefixes and with more than 7 levels, such as the 9 levels of PR2 (18S), was read by position: `--rank genus` gave the order. `collapse-taxa`, `taxonomy-check`, `figure taxa-bar`, `bio-export` and `biom-convert` refuse it now and say which table to use. With up to 7 levels, `collapse-taxa` and `taxonomy-check` tell that the rank came from the position.
- `bio-export` and `biom-convert`: the taxonomy text made from a table with one column per level skipped the empty levels and the levels without a name here, so the names after them changed place.
- A prefix of another level, such as `sf__` (subfamily), was taken as the rank of its position. `measure` counted the levels by position even when they had prefixes.
- A taxonomy table without the column of a level (PR2 has no phylum) counted as features without a name, as gaps, and against the rules. The missing column is told instead, and `--rank` refuses it.
- `measure` of nf-core/ampliseq tells the rules that no number of the run answered, such as `primers.found_pct_min` without the Cutadapt summary. They passed in silence. Other pipelines already told it.
- `measure`: a value is compared with `config/rules.yaml` before it is shortened. It was rounded to 4 decimals first, so 29.99996 reached a minimum of 30 and 0.00004 became 0. Values keep at least 10 significant digits.
- `alpha`: Chao1 needs whole counts. For a table with decimals, such as percentages, it is left empty and the samples are listed. Before, it had a number.
- `functional` with HUMAnN: `UNMAPPED`, `UNGROUPED` and `UNINTEGRATED` counted as functions. They are left out of the table and their share is reported.
- `measure`: the rule `alpha.observed_median_min` had no value to compare with after `alpha`, because it looked for a name that `alpha` does not write.
- `functional` and `collapse-taxa`: the totals of tables with small relative abundances are not rounded to 0.
- `measure` of other pipelines: the general statistics of MultiQC are read in the format that the pipeline wrote (`.txt`, `.tsv`, `.csv`, `.json` or `.yaml`). nf-core/mag writes YAML, and its numbers were left out.
- `run`, `steps`, `watch` and the dashboard: a step that failed and that the pipeline ignored is among the messages of the run, in the original text. The run ends well in that case, and nothing said that a result was missing.
- `community-types`: the order of the samples in the file no longer changes the groups. PAM broke exact ties by position.
- `alpha-lmm`: p-values.
- `maaslin --random-effect`: p-values were too small with few subjects. The degrees of freedom now follow Satterthwaite, as in lmerTest.
- `decontam-py`: p-values of the frequency and prevalence tests, compared with the R package decontam.
- `db-rda --condition` and `varpart`: p-values with covariates were too small, because the covariates were not fitted again in each permutation.
- `diff-abund`: numeric covariates such as age entered as categories; the variance of the umbrella trend test.
- `aldex`: effect sizes now follow ALDEx2 1.46. It takes about 1.6 times longer than before.
- `community-types`: Ward linkage and the Calinski-Harabasz and Davies-Bouldin indices.
- `richness-extrap`: the Shannon curve (q = 1), compared with iNEXT 3.0.2.
- `source-track`: the fit stopped before it converged. The default of `--max-iter` went from 200 to 10000.
- `cooccurrence`: eigenvector centrality and hubs; p-values of 0 with very few samples.
- `power --mode permanova`: the simulation gave about 100% detection even without a difference between groups.
- `outlier-audit`: the geometric median.
- `permdisp`: p = 0.001 when F was undefined. It is now empty.
- `functional` with HUMAnN: rows by species were added to the totals, so each function was counted twice.
- `da-consensus` and `figure volcano`: files with several covariates had them mixed in one comparison.
- `sensitivity`: PERMANOVA of groups without any spread.
- Spearman p-values with up to 8 samples are exact.
- `pathway-enrich`: features without a q value counted in the background of the ORA test. A gene set of a GMT file without description lost its first gene.
- `taxonomy-check` and `collapse-taxa` with `--target-scheme ncbi` or `silva`: names such as `Family_XIII` and `Marine_Group_II` lost their last part. Only the GTDB suffix (`Clostridium_P`) is removed, also inside a species name.
- Taxonomy without rank prefixes and with an empty rank in the middle put the deeper names in the wrong rank. The old SILVA form (`D_0__Bacteria`) is read by its number.
- `mags --rna-table`: a genome that is not in the RNA table was read as having no RNA. It is now listed and its tier says that RNA was not evaluated.
- `mags` with the tables of nf-core/mag: CheckM2 writes `x.1`, GTDB-Tk and QUAST write `x.1.fa`, so no genome got its taxonomy or N50. The FASTA ending no longer counts. A blank classification entered as the text `nan`.

### Fixed: files and samples
- With pandas 2 (the version that Python 3.10 installs), a row without a sample name entered as a sample with an empty name. It is now read as missing, as with pandas 3.
- `publish` tells how many files of `results/` were not uploaded, and records the number. In a pipeline that writes no `.qza`, and without the `publish` option in `config/runs.yaml`, only the logs and the metrics were sent, the run became `PUBLISHED`, and nothing said so. `clean` never deletes `results/`.
- A sample named `NA`, `nan`, `None` or `null` was read as an empty cell: some commands stopped with a program error, others said that the label was empty. In the label column only an empty cell is empty now. In the other columns these words still mean no value. The Python and R scripts written by `bio-export` do the same.
- Files saved by Excel as UTF-8 start with an invisible mark. The synonym table of `taxonomy-check`, the gene sets of `pathway-enrich`, the accession lists and Newick trees were read with that mark as part of the first name: the first accession was lost without a message, and the tables were refused. The mark is skipped now.
- `drive_path: "gdrive:<folder>/P1"`, as the README shows, never worked: the commands always put `gdrive_ro:` before it. The remote named in `drive_path` is now used. Without a name it is still `gdrive_ro`.
- R scripts of `export-r-script`: without the R package digest, the SHA-256 check was left out without saying so. The phyloseq script printed sample `001` as `X001`.
- Sample IDs made of digits lost their leading zeros. They are kept as written.
- Comment lines of QIIME 2 (`#q2:types`) and BIOM tables were read as data. `.tsv.gz` files were read with commas.
- Samples left out of an analysis are listed. Before, some commands left them out without saying so.
- Text and decimal commas in numeric cells are refused, not read as 0 or dropped.
- `folds` and `train` list the samples without features and the folds that could not be evaluated.
- `mixs-export` and `metadata-reconcile`: a metadata cell with a line break or a tab, as spreadsheets allow, broke the table into wrong rows and columns. These cells, and column names, are written on one line, also by `submission-prep`.
- `submission-prep` and `mixs-export` could give sample `S1` the file of `S1_2`. The exact sample name now comes first; a file name with other text is listed.
- `submission-prep`: a sample name with `/` could write outside the output folder. It is refused.
- `submission-prep`, `mixs-export` and `validate-metadata` accept the official INSDC terms for missing values, country names with commas, and `NCBITaxon:` with 1 to 9 digits.
- `bundle` cited PICRUSt2 for HUMAnN and AMR results, and stopped with an error when a config file was a link.
- `workspace-compare`: the migration rate and the number of MAGs were always empty.
- `qza-export`: QIIME 2 refused every file it wrote, because the UUID was not of version 4. The files now also carry the MD5 of each part. The four types were validated and used in QIIME 2 2026.4. The same input gives the same file, also for tables.
- `taxonomy-check` stopped with an error when the same genus had a complete and an incomplete lineage. It also reads `.qza`, `.gz` and tables written by R.
- `figure taxa-bar`, `pcoa`, `network` and `heatmap`: with more than 8 taxa or groups two of them had the same color (the default bar plot has 10); each one has its own now.
- `figure heatmap`: the color bar covered the names of the features, and `--already-transformed` refused any table with negative values, which every CLR table has.
- `figure network`: the two nodes of a pair were drawn as two communities.
- `figure network --edges` and `figure richness --hill-curve` or `--accumulation`: the other table came from the default analysis, even when the given one was from another analysis, and the figure mixed the two. The other table is now the one of the same analysis (`x_edges.tsv` with `x_nodes.tsv`), or none.
- `figure`: the samples of the table that are not in the metadata, and the nodes above `--max-nodes`, were left out of the figure without a message. They are now shown and recorded.
- `figure rarefaction`: the mean is dotted at the depths that some samples do not reach, where the curve can go down only because samples left it; with one sample left there is no ribbon (it was drawn with width 0).
- `clean` deleted every file of `runs/<RUN>/fastq/`, also files that the researcher had put there and that no other copy was known of. It now refuses, with nothing deleted, when a file was not downloaded or verified by `fetch`, when it changed after `fetch`, or when a result is only a link into `work/` or `fastq/`. A deletion that stops halfway is recorded.
- `merge` always failed in its last step, after the taxonomy, because it called `qiime tools replay-supplement` with options that do not exist. Checked with two runs in QIIME 2 2026.4. The command also prints why it stopped.
- `run --denoiser deblur` says that only the forward reads of paired data are used, and refuses regions other than 16S, which `denoise-16S` discards. Sample names with `_`, which Deblur does not accept, are found before the start.
- `decontam`: a sample named `007` was read as `7` and left out of the controls. Controls that are not in the table are listed, and the command refuses when none of them is there.
- Two projects open at the same time: the dashboard (or `listen`) of one project recorded in its own ledger the process events of a run of the other one, because both use port 8765. The events now carry a key of the project, and a receiver ignores those of another project.
- `export-r-script --target spieceasi`: the NetCoMi part was skipped without a word when NetCoMi was installed but could not load. The script now prints the reason, and prints the edges of the network instead of the names of its parts.
- `run`: each run has its own Nextflow history, in `runs/<RUN>/.nextflow`. Nextflow keeps it in the folder of the Terminal where it was started, so a second run started from the same folder while the first was going stopped with `Unable to acquire lock on session` and went to BLOCKED, and the same run started from another folder, or from the dashboard, computed every task again. A run that was interrupted before this version starts again from the first task once.
- `ui` and `listen` with a port that another program uses, for example the dashboard of a second project, ended with a Python traceback. Now one line says which port and how to choose another.
- `pyproject.toml`: the license is written in the form that setuptools requires from 2027-02-18; with the old form a new installation would stop working then.
- A project folder with a space in its path (`My Thesis`): every nf-core pipeline refuses such a path, and the run went to BLOCKED with a regular expression as the message. `run` and `fetch --via fetchngs` now say it in one line before anything starts, and `new`, `init` and `fetch` say it earlier. A FASTQ file with a space in its name is refused in the same way.
- A project folder that was renamed or moved after `fetch` put a run with own files inside the project in BLOCKED ("arquivo não encontrado"). When the sample sheet has the same SHA-256, the files are found from it again, and their MD5 is compared as before.
- `launchd` wrote the program name without its folder, and macOS could not start the service. It now writes the full path.
- `move` accepted `PUBLISHED` and `CLEANED`, with no copy made or checked, and the run could then never be published. Only `publish` and `clean` set these states.
- `publish` worked only inside a DVC repository, which no guide mentioned, and refused the run at the end, after sending every file. Outside a DVC repository it now publishes without that step and says so. Inside one, the registered list is `published/<RUN>.json`, because DVC refuses files in `runs/`, which git ignores. Missing programs are found before the upload.
- SVG figures: on a computer without the DejaVu Sans font (most Macs) the text appeared in a serif font.
- Figures: two taxa with the same last name (`g__uncultured`) or an empty one (`g__`) show the rank above. The ellipse of `figure pcoa` is named for what it is, a data ellipse and not a confidence interval. The legend of `figure volcano` says `p` when the table has no q-value.
- `phylo`: with a table of proportions, or any table with decimals, every distance and Faith's PD came out as 0; they are computed from the same proportions now. A sample with no reads is left out and named.
- `assembly`: a table with decimals is refused, because the null model draws reads; `--midpoint-root` exists here too (the refusal of an unrooted tree already told to use it).
- `meta-effect`: a study repeated for the same feature is refused (only its first line was used, with no notice), and the study effects left out are listed with the reason.
- `phylo`, `assembly` and `bio-export`: names with `_` in a tree (`ASV_1`) were read with a space, so they matched no feature of the table.
- `bio-export`: the `Domain` column of a taxonomy table was left out.
- `primers` and `qc-profile` stopped reading a file at the first empty read. A cut `.gz` file is refused.
- `asv-search` reads `.gz` and `.qza` files, and sequences written with U.
- `metadata-reconcile` refuses a marker or study column that does not exist.
- Two commands that wrote the same file at the same moment could stop with an error.
- Same column in two roles, empty group cells, and wrong BIOM or `.qza` files give a message, not a Python error.
- Groups, visits and strata have the names written in the metadata file. When one cell of a column was empty, the codes 1 and 2 became 1.0 and 2.0, so `--reference 1` or `--time-order 0,1` were not found; `TRUE` became `True`. Spaces around a value no longer make another group.
- `longitudinal`: two samples of the same subject and visit are refused only when both are in the data.
- `biomarker-eval --positive-label`: an empty true class was counted as negative. It is now refused.
- R scripts for vegan kept samples without a group.
- `pip install` did not install every package that the commands need.
- Dashboard: the state of a command is in Portuguese, and text with spaces is shown between quotes.
- Report: taxonomic ranks are in order, from domain to species.
- Report: the volcano plots of `diff-abund` and `aldex` are drawn. The report looked for names that the analyses do not write, so these plots never appeared.
- Report: columns that were always blank now have their values, in the sections of `clr`, `confounders`, `region-compat`, `permdisp` and `qc-profile`.
- Report: a volcano plot has every feature (before, the first 500) and its real height (before, cut at 15). Its axis says whether it uses p or q. The quality plot goes above Q42 for HiFi reads.
- Report: a shortened table says how many rows it shows and how many there are.
- Report and `submission-verify`: in a project folder that was moved or copied, they read the files of that folder. Before, they read those of the original folder or reported them as missing. The report does not draw a table whose SHA-256 differs from the recorded one, and says so.
- Terminal: lists, counts per group and absent values are written in words, not in Python notation.
- `doctor`: waits up to 20 s for the version of each program (before, 5 s, which Nextflow can exceed on a busy computer) and says in words when a program did not answer.
- Report: "yes" and "no" in place of `True` and `False`.
- Dashboard: `pathway-enrich` with ranking and the FASTQ folder of `submission-prep` could not be used.

## [0.3.0] - 2026-12-22

### Summary
This release expands AmpliSentinel from an amplicon pipeline manager into a full local bioinformatics and publication-audit suite while preserving its core invariants: data only (no opinions or parameter suggestions), explicit seeds for every stochastic step, atomic SHA-256 outputs, hash-chained ledger events (86 event types documented in `docs/ledger-events.md`), 73 strictly read-only MCP tools (`docs/openbot.md`), and strict per-workspace isolation.

### Added (Bioinformatics Suite v2)
- **Advanced Statistics:**
  - `amplisentinel aldex`: ALDEx2-style compositional differential abundance via Monte Carlo Dirichlet-CLR (`--denom all|iqlr`), vectorized Welch t-test and tie-aware Wilcoxon rank-sum with per-draw BH FDR, within/between dispersion, effect size, overlap, optional multi-group `--kw` (Kruskal-Wallis + ANOVA F), and `da-consensus`-compatible TSV output (`aldex_recorded`).
  - `amplisentinel maaslin`: MaAsLin2-style multivariate covariate-adjusted GLM/LMM (`--normalization tss|clr|none`, `--transform log|ast|none`, pre-normalization prevalence/variance filtering, exact vectorized QR OLS and fast exact 1D Woodbury REML random-intercept LMM with explicit `ols_fallback` tracking and ICC, global + per-term BH FDR, `maaslin_recorded`).
  - `amplisentinel varpart`: 2- and 3-block partial db-RDA variance partitioning (Peres-Neto et al. 2006 / Ezekiel adjusted R2 fractions `[a]..[d]` and `[a]..[h]`) with stratified permutation pseudo-F tests (`varpart_recorded`).
  - `amplisentinel procrustes`: symmetric and asymmetric Procrustes superimposition plus permutation PROTEST concordance between ordinations or distance matrices, per-sample residuals and rotated coordinates (`procrustes_recorded`).
  - `amplisentinel richness-extrap`: per-sample and pooled Chao1 (+ SE), bias-corrected Chao1, iChao1, ACE, Good's coverage, Chao/iNEXT Hill numbers (`q=0,1,2`) interpolation/extrapolation curves, and Mao Tau + permutation species accumulation (`richness_extrap_recorded`).
- **Publication Figure Engine (`amplisentinel figure`):**
  - Headless deterministic Matplotlib Agg renderer (`svg.hashsalt` fixed, timestamp-free SVG/PNG metadata for bit-for-bit reproducible SHA-256 digests), atomic binary writes (`common.write_bytes_atomic`), colorblind-safe palettes (`okabe_ito`, `tol_bright`, `viridis`, `cividis`), figure manifests and ledger `figure_recorded`.
  - Seven figure subcommands: `figure pcoa` (2D ordination with confidence ellipses, centroids, % variance explained), `figure rarefaction` (CI ribbons + depth markers), `figure taxa-bar` (stacked relative abundance top-N + Other), `figure volcano` (Volcano + MA side-by-side), `figure heatmap` (hierarchically clustered CLR heatmap with metadata strips), `figure network` (signed co-occurrence graph), and `figure richness` (Hill iNEXT + species accumulation).
- **Local ENA/SRA & BioSample Submission Kit (`submission-prep`, `submission-verify`):**
  - Strict local-only MIxS/BioSample validation (ISO-8601 calendar dates, numeric/MIxS lat/lon bounds, ENVO/UBERON/PO/PATO/NCBITaxon/MIXS CURIEs, required package columns), paired/single FASTQ matching, gzip CRC/EOF and `@` header integrity checks, MD5 + SHA-256 manifests, NCBI BioSample/SRA TSVs, ENA Webin `.manifest` drafts, and tamper re-verification (`submission_prepared`, `submission_verified`).
- **QIIME 2 / BIOM / R Bridge (`biom-convert`, `qza-export`, `export-r-script`):**
  - Lossless conversion between TSV, BIOM v1 JSON, and BIOM v2.1 HDF5 preserving observation and sample metadata (`biom_converted`).
  - Bidirectional QIIME 2 `.qza` import/export for `FeatureTable[Frequency]`, `FeatureData[Taxonomy]`, `Phylogeny[Rooted]`, and `DistanceMatrix` with deterministic UUID5 provenance (`qza_interop_recorded`).
  - Deterministic standalone R script generator for `phyloseq`, `mia` (TreeSummarizedExperiment), `SpiecEasi`/`NetCoMi`, and `vegan` with pinned input SHA-256 verification guards and `set.seed(seed)` (`r_script_exported`).
- **Unified v2 integration, fuzzing, stress testing & benchmarks:**
  - Wired all v2 modules into HTML `report` (including verified SVG/PNG figure gallery), `/bioinfo` `ui` dashboard forms, RO-Crate 1.1 `bundle` (+7 BibTeX citations), `--bioinfo-dry-run` `rules.yaml` groups (+6 groups), `queries.py`, and 11 new read-only MCP tools (73 total).
  - Added multi-study v1+v2 end-to-end stress test (`tests/test_v2_multistudy_e2e.py`), seeded malformed-input fuzz suite (`tests/test_v2_fuzz.py`), and 500 x 2000 benchmark suite (`benchmarks/bench_v2.py`, `docs/benchmarks.md`).
  - Optimized v2 hotspots on 500 samples x 2000 features: `maaslin` REML LMM reduced from 110.9 s to 1.2 s via exact 1D Woodbury profile log-likelihood; `aldex` (128 MC draws) reduced from 17.3 s to 3.3 s via in-place Dirichlet-CLR2, GIL-free C `argsort`/BLAS Wilcoxon, and deterministic per-draw `SeedSequence` threading (bit-for-bit identical across worker counts).

### Added (Bioinformatics Suite v1)
- **Bioinformatics CLI suite:** 40+ analysis and audit commands covering sequence/primer QC, metadata/MIxS/ENA checks, pure-Python decontamination (`decontam-py`), taxonomic harmonization and rank collapse, compositional CLR/alpha/beta/phylogenetic diversity, constrained ordination (`db-rda`, `mantel`, `env-gradient`), multi-group differential abundance (`diff-abund`, `da-consensus`, `indval`, `meta-effect`), co-occurrence networks, ecological assembly (`RC_bray`/`betaNTI`), niche/Baselga partitioning, enterotype clustering, batch diagnostics, sensitivity grids, source tracking, longitudinal/temporal dynamics, functional/AMR/pathway enrichment, MAG MIMAG auditing, biomarker calibration, and cross-workspace read-only comparison (`workspace-compare`).
- **Interoperability, reporting, UI, and MCP:** BIOM v1 / phyloseq / AnnData exports (`bio-export`), RO-Crate 1.1 reproducible bundles (`bundle`), preflight `doctor`, zero-mutation `measure --dry-run` / `--bioinfo-dry-run` with 16 opt-in `rules.yaml` groups, deterministic static HTML reports with inline SVG charts, local browser dashboard `/bioinfo` forms (`amplisentinel ui`), and 73 strictly read-only MCP tools documented in `docs/openbot.md`.
- **Hardening & performance:** centralized `--prefix` path-traversal validation (`common.safe_prefix`), universal finite-float enforcement, strict distance-matrix and feature-table validation, unified UTF-8/empty/malformed TSV refusals (`common.read_tsv`) across every reader in the package, and vectorized fast paths for `env-gradient`, `source-track`, and `temporal-dynamics` (`docs/benchmarks.md`).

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
- One strict distance matrix loader (`common.load_distance_matrix`) for `permdisp`, `between`, `community-types --dist`, `db-rda`, `mantel` and `env-gradient`. `permdisp` and `between` previously crashed on NaN or text cells and on repeated labels, and accepted infinity, negative values, a non-zero diagonal, asymmetry, non-square shapes and row/column label sets that differ; `community-types` crashed on infinity. All are now refused with the offending value or labels in the message. Columns in a different order from the rows are reordered by label.
- Empty column headers are refused (`tabela contém rótulos de coluna vazios nas colunas: N`) in every feature table reader; pandas renamed them to `Unnamed: N` without notice. Empty row labels are refused too (`common.check_header_labels`, `common.raw_header_labels`).
- `beta` (`braycurtis`, `jaccard`, `sorensen`), `power --mode permanova` with `--table`, and `between`/`permdisp` with `--table` (`braycurtis`, `jaccard`, `dice`) refuse samples with 0 total reads and list them. These distances are 0/0 between two zero-read samples and were written as 0.0. Aitchison and Euclidean still accept such samples; rarefied `beta` keeps dropping samples below the depth.
- Input files that are not UTF-8 (for example Latin-1 spreadsheet exports), empty files and malformed TSV rows are refused (`arquivo não está em UTF-8 (byte 0x.. na posição N)`, `arquivo vazio`, `arquivo TSV malformado`) instead of raising `UnicodeDecodeError`/`EmptyDataError` tracebacks. `common.read_tsv` is used by the feature table and distance matrix loaders, the shared Session 5 metadata loader and the metadata readers of `indval`, `diff-abund`, `between`, `permdisp`, `db-rda`, `longitudinal`, `biomarker-eval`, `alpha-lmm`, `power`, `cooccurrence-compare`, `meta-effect` (effects table, data table and metadata), `metadata-reconcile` (metadata and ENA table), `mixs-export`, `confounders`, `da-consensus` (method tables) and `validate-metadata` (feature table IDs); `cli.main` turns the same errors into `recusado:` with exit code 2 for every other reader. UTF-8 with BOM and CRLF line endings are accepted.
- `power --matrix` reads the precomputed matrix with the strict distance loader (TSV or CSV), so asymmetric, negative, NaN or mislabeled matrices are refused instead of used as read.
- Repeated sample IDs in metadata are refused by `indval`, `diff-abund`, `between`, `permdisp`, `db-rda` and `longitudinal` (`IDs de amostra duplicados nos metadados`); they previously crashed with a shape error or a scikit-bio `PairwiseMatrixError`.
- `between`/`permdisp --table` now read the table through the same loader as the other modules, so non-numeric, NaN, infinite and negative counts and repeated or empty labels are refused instead of crashing.
- `cooccurrence`: pairs with a zero-variance CLR taxon (correlation 0/0) are left out of the BH family and of the network instead of entering as r=0, p=1. New output fields `zero_variance_taxa`, `zero_variance_taxa_count`, `pairs_total`, `pairs_tested`, `pairs_undefined`; the ledger event adds `pairs_tested` and `pairs_undefined`. Outputs are unchanged for tables without zero-variance taxa.
- Remaining 25 raw `pd.read_csv` input sites (`measure`, `ml_audit`, `mags`, `ml`, `decontam`, `functional`, `bio_export`, `pathway_enrich`) and direct text/TSV readers (`measure` FASTA, `taxonomy` synonyms, `phylo` Newick/`.qza`, `pathway_enrich` GMT/gene-sets, `functional` gene lists and `.gz` files, `ml_audit` JSON manifests, `ml` config/`.qza`) now raise each module's own `*Refused` exception on non-UTF-8, empty, malformed, corrupt-gzip, or duplicate-ID inputs instead of raw exceptions.
- `measure --bioinfo-dry-run` (`evaluate_bioinfo_rules`): aligned with real `mags.json` (`counts_by_tier.high`/`low`), `functional_picrust2.json` (`weighted_nsti.samples_above_max_nsti_count` or list length instead of calling `float()` on a list), and `ml_audit.json` (`folds[*].test_balance.min_class`), while keeping backwards compatibility with earlier keys.
- `mags`: refuses non-numeric, NaN, or infinite `Completeness`/`Contamination` values and non-numeric QUAST or non-integer RNA table cells instead of classifying NaN silently as `low` or raising raw `ValueError`.
- `functional` and `pathway-enrich`: refuse non-finite `max_nsti`, `q_threshold`, and `min_abs_score` via `common.require_finite`.
- `config/rules.yaml` and `config/runs.yaml`: refuse `.nan`/`.inf` thresholds in `rules.yaml` (which previously evaluated every metric as `within`) and raise `ConfigError` on non-UTF-8 YAML files instead of raw `UnicodeDecodeError`.
- Docs: `docs/openbot.md` now lists all 62 read-only MCP tools; `README.md` updates the MCP tool count from 48 to 62 and notes core-module benchmarks.

### Changed
- Performance, same outputs for the same inputs and seed (checked byte for byte against the previous code and pinned in tests): the Mantel permutation loop used by `env-gradient` ranks once and reduces each permutation to one dot product; `source-track` fits the main EM and all bootstrap replicates in batched blocks; the `temporal-dynamics` decay permutation test is vectorized. With 500 samples x 2000 features (`benchmarks/bench_phase3.py`, 99 permutations): `env-gradient` 47.9 s to 3.7 s, `source-track` 60.7 s to 12.0 s, `temporal-dynamics` without subjects 12.0 s to 2.7 s. See `docs/benchmarks.md`.
- `cli.build_parser()` returns the full parser; `cli.main` uses it.
- `benchmarks/bench_core.py` times `alpha`, `beta`, `cooccurrence`, `indval`, `community-types`, `batch-audit`, `core-microbiome` and `workspace-compare` on the same synthetic inputs as `bench_phase3.py`; results in `docs/benchmarks.md`.
- `tests/test_session8_fuzz.py`: seeded malformed-input tests for 16 table readers and 6 distance matrix readers; each malformed input must raise the module's own refusal, never a raw exception or a silent success.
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

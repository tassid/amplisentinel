"""Reproducible RO-Crate ZIP packager (`amplisentinel bundle`).

Creates a self-contained RO-Crate 1.1 archive containing:
- Verified `.amplisentinel/ledger.jsonl` and `.amplisentinel/state.json`
- Workspace configs (`amplisentinel.yaml`, `config/*`, `inventory/*`)
- Metrics artifacts (`.amplisentinel/metrics/*`, `.amplisentinel/refdb.json`, `ml/folds.json`)
- Deterministic HTML report (`reports/index.html`) when present or requested
- Method-derived `citations.bib` (only cites methods/tools present in the workspace)
- `ro-crate-metadata.json` (RO-Crate 1.1 JSON-LD with per-file SHA-256 and size)
- `MANIFEST.sha256` covering all packaged files

Strictly refuses to package an unverified ledger and never includes raw sequencing
reads (FASTQ/FQ/BAM/CRAM/SRA/PART) or Nextflow work directories. Data only.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from . import __version__, report
from .common import sha256_file, utc_iso, write_json_atomic
from .runs import AMPLISEQ
from .workspace import Workspace

RAW_SEQUENCE_SUFFIXES = (
    ".fastq",
    ".fastq.gz",
    ".fq",
    ".fq.gz",
    ".bam",
    ".cram",
    ".sra",
    ".part",
)

FIXED_ZIP_TIME = (2026, 1, 1, 0, 0, 0)

_BIBTEX_CATALOG: dict[str, str] = {
    "amplisentinel": (
        "@software{amplisentinel,\n"
        "  title = {AmpliSentinel: Hash-chained audit and bioinformatics ledger for amplicon studies},\n"
        "  version = {" + __version__ + "},\n"
        "  note = {Local reproducible workspace package}\n"
        "}\n"
    ),
    "anderson2001permanova": (
        "@article{anderson2001permanova,\n"
        "  author = {Anderson, Marti J.},\n"
        "  title = {A new method for non-parametric multivariate analysis of variance},\n"
        "  journal = {Austral Ecology},\n"
        "  year = {2001},\n"
        "  volume = {26},\n"
        "  pages = {32--46},\n"
        "  doi = {10.1111/j.1442-9993.2001.01070.pp.x}\n"
        "}\n"
    ),
    "anderson2006permdisp": (
        "@article{anderson2006permdisp,\n"
        "  author = {Anderson, Marti J.},\n"
        "  title = {Distance-based tests for homogeneity of multivariate dispersions},\n"
        "  journal = {Biometrics},\n"
        "  year = {2006},\n"
        "  volume = {62},\n"
        "  pages = {245--253},\n"
        "  doi = {10.1111/j.1541-0420.2005.00440.x}\n"
        "}\n"
    ),
    "aitchison1986compositional": (
        "@book{aitchison1986compositional,\n"
        "  author = {Aitchison, John},\n"
        "  title = {The Statistical Analysis of Compositional Data},\n"
        "  publisher = {Chapman and Hall},\n"
        "  year = {1986}\n"
        "}\n"
    ),
    "lin2020ancombc": (
        "@article{lin2020ancombc,\n"
        "  author = {Lin, Huang and Peddada, Shyamal Das},\n"
        "  title = {Analysis of compositions of microbiomes with bias correction},\n"
        "  journal = {Nature Communications},\n"
        "  year = {2020},\n"
        "  volume = {11},\n"
        "  pages = {3514},\n"
        "  doi = {10.1038/s41467-020-17041-7}\n"
        "}\n"
    ),
    "lin2024ancombc2": (
        "@article{lin2024ancombc2,\n"
        "  author = {Lin, Huang and Peddada, Shyamal Das},\n"
        "  title = {Multigroup analysis of compositions of microbiomes with covariate adjustments and repeated measures},\n"
        "  journal = {Nature Methods},\n"
        "  year = {2024},\n"
        "  volume = {21},\n"
        "  pages = {83--91},\n"
        "  doi = {10.1038/s41592-023-02092-7}\n"
        "}\n"
    ),
    "decaceres2009indval": (
        "@article{decaceres2009indval,\n"
        "  author = {De Caceres, Miquel and Legendre, Pierre},\n"
        "  title = {Associations between species and groups of sites: indices and statistical inference},\n"
        "  journal = {Ecology},\n"
        "  year = {2009},\n"
        "  volume = {90},\n"
        "  pages = {3566--3574},\n"
        "  doi = {10.1890/08-1823.1}\n"
        "}\n"
    ),
    "dersimonian1986meta": (
        "@article{dersimonian1986meta,\n"
        "  author = {DerSimonian, Rebecca and Laird, Nan},\n"
        "  title = {Meta-analysis in clinical trials},\n"
        "  journal = {Controlled Clinical Trials},\n"
        "  year = {1986},\n"
        "  volume = {7},\n"
        "  pages = {177--188},\n"
        "  doi = {10.1016/0197-2456(86)90046-2}\n"
        "}\n"
    ),
    "faith1992pd": (
        "@article{faith1992pd,\n"
        "  author = {Faith, Daniel P.},\n"
        "  title = {Conservation evaluation and phylogenetic diversity},\n"
        "  journal = {Biological Conservation},\n"
        "  year = {1992},\n"
        "  volume = {61},\n"
        "  pages = {1--10},\n"
        "  doi = {10.1016/0006-3207(92)91201-3}\n"
        "}\n"
    ),
    "lozupone2005unifrac": (
        "@article{lozupone2005unifrac,\n"
        "  author = {Lozupone, Catherine and Knight, Rob},\n"
        "  title = {UniFrac: a new phylogenetic method for comparing microbial communities},\n"
        "  journal = {Applied and Environmental Microbiology},\n"
        "  year = {2005},\n"
        "  volume = {71},\n"
        "  pages = {8228--8235},\n"
        "  doi = {10.1128/AEM.71.12.8228-8235.2005}\n"
        "}\n"
    ),
    "bowers2017mimag": (
        "@article{bowers2017mimag,\n"
        "  author = {Bowers, Robert M. and others},\n"
        "  title = {Minimum information about a single amplified genome (MISAG) and a metagenome-assembled genome (MIMAG) of bacteria and archaea},\n"
        "  journal = {Nature Biotechnology},\n"
        "  year = {2017},\n"
        "  volume = {35},\n"
        "  pages = {725--731},\n"
        "  doi = {10.1038/nbt.3893}\n"
        "}\n"
    ),
    "douglas2020picrust2": (
        "@article{douglas2020picrust2,\n"
        "  author = {Douglas, Gavin M. and others},\n"
        "  title = {PICRUSt2 for prediction of metagenome functions},\n"
        "  journal = {Nature Biotechnology},\n"
        "  year = {2020},\n"
        "  volume = {38},\n"
        "  pages = {685--688},\n"
        "  doi = {10.1038/s41587-020-0548-6}\n"
        "}\n"
    ),
    "beghini2021humann3": (
        "@article{beghini2021humann3,\n"
        "  author = {Beghini, Francesco and others},\n"
        "  title = {Integrating taxonomic, functional, and strain-level profiling of diverse microbial communities with bioBakery 3},\n"
        "  journal = {eLife},\n"
        "  year = {2021},\n"
        "  volume = {10},\n"
        "  pages = {e65088},\n"
        "  doi = {10.7554/eLife.65088}\n"
        "}\n"
    ),
    "wood2019kraken2": (
        "@article{wood2019kraken2,\n"
        "  author = {Wood, Derrick E. and Lu, Jennifer and Langmead, Ben},\n"
        "  title = {Improved metagenomic analysis with Kraken 2},\n"
        "  journal = {Genome Biology},\n"
        "  year = {2019},\n"
        "  volume = {20},\n"
        "  pages = {257},\n"
        "  doi = {10.1186/s13059-019-1891-0}\n"
        "}\n"
    ),
    "lu2017bracken": (
        "@article{lu2017bracken,\n"
        "  author = {Lu, Jennifer and Breitwieser, Florian P. and Thielen, Peter and Salzberg, Steven L.},\n"
        "  title = {Bracken: estimating species abundance in metagenomics data},\n"
        "  journal = {PeerJ Computer Science},\n"
        "  year = {2017},\n"
        "  volume = {3},\n"
        "  pages = {e104},\n"
        "  doi = {10.7717/peerj-cs.104}\n"
        "}\n"
    ),
    "blancomiguez2023metaphlan4": (
        "@article{blancomiguez2023metaphlan4,\n"
        "  author = {Blanco-M{\\'i}guez, Aitor and others},\n"
        "  title = {Extending and improving metagenomic taxonomic profiling with uncharacterized species using MetaPhlAn 4},\n"
        "  journal = {Nature Biotechnology},\n"
        "  year = {2023},\n"
        "  volume = {41},\n"
        "  pages = {1633--1644},\n"
        "  doi = {10.1038/s41587-023-01688-w}\n"
        "}\n"
    ),
    "camargo2024genomad": (
        "@article{camargo2024genomad,\n"
        "  author = {Camargo, Antonio Pedro and others},\n"
        "  title = {Identification of mobile genetic elements with geNomad},\n"
        "  journal = {Nature Biotechnology},\n"
        "  year = {2024},\n"
        "  volume = {42},\n"
        "  pages = {1303--1312},\n"
        "  doi = {10.1038/s41587-023-01953-y}\n"
        "}\n"
    ),
    "li2018minimap2": (
        "@article{li2018minimap2,\n"
        "  author = {Li, Heng},\n"
        "  title = {Minimap2: pairwise alignment for nucleotide sequences},\n"
        "  journal = {Bioinformatics},\n"
        "  year = {2018},\n"
        "  volume = {34},\n"
        "  pages = {3094--3100},\n"
        "  doi = {10.1093/bioinformatics/bty191}\n"
        "}\n"
    ),
    "aramaki2020kofamkoala": (
        "@article{aramaki2020kofamkoala,\n"
        "  author = {Aramaki, Takuya and others},\n"
        "  title = {KofamKOALA: KEGG Ortholog assignment based on profile HMM and adaptive score threshold},\n"
        "  journal = {Bioinformatics},\n"
        "  year = {2020},\n"
        "  volume = {36},\n"
        "  pages = {2251--2252},\n"
        "  doi = {10.1093/bioinformatics/btz859}\n"
        "}\n"
    ),
    "yilmaz2011mixs": (
        "@article{yilmaz2011mixs,\n"
        "  author = {Yilmaz, Pelin and others},\n"
        "  title = {Minimum information about a marker gene sequence (MIMARKS) and minimum information about any (x) sequence (MIxS) specifications},\n"
        "  journal = {Nature Biotechnology},\n"
        "  year = {2011},\n"
        "  volume = {29},\n"
        "  pages = {415--420},\n"
        "  doi = {10.1038/nbt.1823}\n"
        "}\n"
    ),
    "mcdonald2012biom": (
        "@article{mcdonald2012biom,\n"
        "  author = {McDonald, Daniel and others},\n"
        "  title = {The Biological Observation Matrix (BIOM) format or: how I learned to stop worrying and love the ome-ome},\n"
        "  journal = {GigaScience},\n"
        "  year = {2012},\n"
        "  volume = {1},\n"
        "  pages = {7},\n"
        "  doi = {10.1186/2047-217X-1-7}\n"
        "}\n"
    ),
    "bolyen2019qiime2": (
        "@article{bolyen2019qiime2,\n"
        "  author = {Bolyen, Evan and others},\n"
        "  title = {Reproducible, interactive, scalable and extensible microbiome data science using QIIME 2},\n"
        "  journal = {Nature Biotechnology},\n"
        "  year = {2019},\n"
        "  volume = {37},\n"
        "  pages = {852--857},\n"
        "  doi = {10.1038/s41587-019-0209-9}\n"
        "}\n"
    ),
    "straub2020ampliseq": (
        "@article{straub2020ampliseq,\n"
        "  author = {Straub, Daniel and others},\n"
        "  title = {Interpretations of environmental microbial community studies are biased by the selected 16S rRNA (gene) amplicon sequencing pipeline},\n"
        "  journal = {Frontiers in Microbiology},\n"
        "  year = {2020},\n"
        "  volume = {11},\n"
        "  pages = {550420},\n"
        "  doi = {10.3389/fmicb.2020.550420}\n"
        "}\n"
    ),
    "legendre1999dbrda": (
        "@article{legendre1999dbrda,\n"
        "  author = {Legendre, Pierre and Anderson, Marti J.},\n"
        "  title = {Distance-based redundancy analysis: testing multispecies responses in multifactorial ecological experiments},\n"
        "  journal = {Ecological Monographs},\n"
        "  year = {1999},\n"
        "  volume = {69},\n"
        "  pages = {1--24},\n"
        "  doi = {10.1890/0012-9615(1999)069[0001:DBRATM]2.0.CO;2}\n"
        "}\n"
    ),
    "mantel1967": (
        "@article{mantel1967,\n"
        "  author = {Mantel, Nathan},\n"
        "  title = {The detection of disease clustering and a generalized regression approach},\n"
        "  journal = {Cancer Research},\n"
        "  year = {1967},\n"
        "  volume = {27},\n"
        "  pages = {209--220}\n"
        "}\n"
    ),
    "davis2018decontam": (
        "@article{davis2018decontam,\n"
        "  author = {Davis, Nicole M. and Proctor, Diana M. and Holmes, Susan P. and Relman, David A. and Callahan, Benjamin J.},\n"
        "  title = {Simple statistical identification and removal of contaminant sequences in marker-gene and metagenomics data},\n"
        "  journal = {Microbiome},\n"
        "  year = {2018},\n"
        "  volume = {6},\n"
        "  pages = {226},\n"
        "  doi = {10.1186/s40168-018-0605-2}\n"
        "}\n"
    ),
    "sloan2006neutral": (
        "@article{sloan2006neutral,\n"
        "  author = {Sloan, William T. and Lunn, Mary and Woodcock, Stephen and Head, Ian M. and Nee, Sean and Curtis, Thomas P.},\n"
        "  title = {Quantifying the roles of immigration and chance in shaping prokaryote community structure},\n"
        "  journal = {Environmental Microbiology},\n"
        "  year = {2006},\n"
        "  volume = {8},\n"
        "  pages = {732--740},\n"
        "  doi = {10.1111/j.1462-2920.2005.00956.x}\n"
        "}\n"
    ),
    "buttner2019kbet": (
        "@article{buttner2019kbet,\n"
        "  author = {Buttner, Maren and Miao, Zhichao and Wolf, F. Alexander and Teichmann, Sarah A. and Theis, Fabian J.},\n"
        "  title = {A test metric for assessing single-cell RNA-seq batch correction},\n"
        "  journal = {Nature Methods},\n"
        "  year = {2019},\n"
        "  volume = {16},\n"
        "  pages = {43--49},\n"
        "  doi = {10.1038/s41592-018-0254-1}\n"
        "}\n"
    ),
    "koren2013enterotypes": (
        "@article{koren2013enterotypes,\n"
        "  author = {Koren, Omry and Knights, Dan and Gonzalez, Antonio and Waldron, Levi and Segata, Nicola and Knight, Rob and Huttenhower, Curtis and Ley, Ruth E.},\n"
        "  title = {A guide to enterotypes across the human body: meta-analysis of microbial community structures in human microbiome datasets},\n"
        "  journal = {PLOS Computational Biology},\n"
        "  year = {2013},\n"
        "  volume = {9},\n"
        "  pages = {e1002863},\n"
        "  doi = {10.1371/journal.pcbi.1002863}\n"
        "}\n"
    ),
    "delong1988roc": (
        "@article{delong1988roc,\n"
        "  author = {DeLong, Elizabeth R. and DeLong, David M. and Clarke-Pearson, Daniel L.},\n"
        "  title = {Comparing the areas under two or more correlated receiver operating characteristic curves: a nonparametric approach},\n"
        "  journal = {Biometrics},\n"
        "  year = {1988},\n"
        "  volume = {44},\n"
        "  pages = {837--845},\n"
        "  doi = {10.2307/2531595}\n"
        "}\n"
    ),
    "subramanian2005gsea": (
        "@article{subramanian2005gsea,\n"
        "  author = {Subramanian, Aravind and others},\n"
        "  title = {Gene set enrichment analysis: a knowledge-based approach for interpreting genome-wide expression profiles},\n"
        "  journal = {Proceedings of the National Academy of Sciences},\n"
        "  year = {2005},\n"
        "  volume = {102},\n"
        "  pages = {15545--15550},\n"
        "  doi = {10.1073/pnas.0506580102}\n"
        "}\n"
    ),
    "stegen2013assembly": (
        "@article{stegen2013assembly,\n"
        "  author = {Stegen, James C. and Lin, Xueju and Fredrickson, Jim K. and Chen, Xingyuan and Kennedy, David W. and Murray, Christopher J. and Rockhold, Mark L. and Konopka, Allan},\n"
        "  title = {Quantifying community assembly processes and identifying features that impose them},\n"
        "  journal = {The ISME Journal},\n"
        "  year = {2013},\n"
        "  volume = {7},\n"
        "  pages = {2069--2079},\n"
        "  doi = {10.1038/ismej.2013.93}\n"
        "}\n"
    ),
    "baselga2010partitioning": (
        "@article{baselga2010partitioning,\n"
        "  author = {Baselga, Andres},\n"
        "  title = {Partitioning the turnover and nestedness components of beta diversity},\n"
        "  journal = {Global Ecology and Biogeography},\n"
        "  year = {2010},\n"
        "  volume = {19},\n"
        "  pages = {134--143},\n"
        "  doi = {10.1111/j.1466-8238.2009.00490.x}\n"
        "}\n"
    ),
    "baselga2013bray": (
        "@article{baselga2013bray,\n"
        "  author = {Baselga, Andres},\n"
        "  title = {Separating the two components of abundance-based dissimilarity: balanced changes in abundance vs. abundance gradients},\n"
        "  journal = {Methods in Ecology and Evolution},\n"
        "  year = {2013},\n"
        "  volume = {4},\n"
        "  pages = {552--557},\n"
        "  doi = {10.1111/2041-210X.12029}\n"
        "}\n"
    ),
    "levins1968niche": (
        "@book{levins1968niche,\n"
        "  author = {Levins, Richard},\n"
        "  title = {Evolution in Changing Environments: Some Theoretical Explorations},\n"
        "  publisher = {Princeton University Press},\n"
        "  year = {1968}\n"
        "}\n"
    ),
    "pianka1973overlap": (
        "@article{pianka1973overlap,\n"
        "  author = {Pianka, Eric R.},\n"
        "  title = {The structure of lizard communities},\n"
        "  journal = {Annual Review of Ecology and Systematics},\n"
        "  year = {1973},\n"
        "  volume = {4},\n"
        "  pages = {53--74},\n"
        "  doi = {10.1146/annurev.es.04.110173.000413}\n"
        "}\n"
    ),
    "clarke1993bioenv": (
        "@article{clarke1993bioenv,\n"
        "  author = {Clarke, K. Robert and Ainsworth, M.},\n"
        "  title = {A method of linking multivariate community structure to environmental variables},\n"
        "  journal = {Marine Ecology Progress Series},\n"
        "  year = {1993},\n"
        "  volume = {92},\n"
        "  pages = {205--219},\n"
        "  doi = {10.3354/meps092205}\n"
        "}\n"
    ),
    "oden1986correlogram": (
        "@article{oden1986correlogram,\n"
        "  author = {Oden, Neal L. and Sokal, Robert R.},\n"
        "  title = {Directional autocorrelation: an extension of spatial correlograms to two dimensions},\n"
        "  journal = {Systematic Zoology},\n"
        "  year = {1986},\n"
        "  volume = {35},\n"
        "  pages = {608--617},\n"
        "  doi = {10.2307/2413120}\n"
        "}\n"
    ),
    "knights2011sourcetracker": (
        "@article{knights2011sourcetracker,\n"
        "  author = {Knights, Dan and Kuczynski, Justin and Charlson, Emily S. and Zaneveld, Jesse and Mozer, Michael C. and Collman, Ronald G. and Bushman, Frederic D. and Knight, Rob and Kelley, Scott T.},\n"
        "  title = {Bayesian community-wide culture-independent microbial source tracking},\n"
        "  journal = {Nature Methods},\n"
        "  year = {2011},\n"
        "  volume = {8},\n"
        "  pages = {761--763},\n"
        "  doi = {10.1038/nmeth.1650}\n"
        "}\n"
    ),
    "shenhav2019feast": (
        "@article{shenhav2019feast,\n"
        "  author = {Shenhav, Liat and Thompson, Mike and Joseph, Tyler A. and Briscoe, Leah and Furman, Omer and Bogumil, David and Mizrahi, Itzhak and Pe'er, Itsik and Halperin, Eran},\n"
        "  title = {FEAST: fast expectation-maximization for microbial source tracking},\n"
        "  journal = {Nature Methods},\n"
        "  year = {2019},\n"
        "  volume = {16},\n"
        "  pages = {627--632},\n"
        "  doi = {10.1038/s41592-019-0431-x}\n"
        "}\n"
    ),
    "taylor1961aggregation": (
        "@article{taylor1961aggregation,\n"
        "  author = {Taylor, L. R.},\n"
        "  title = {Aggregation, variance and the mean},\n"
        "  journal = {Nature},\n"
        "  year = {1961},\n"
        "  volume = {189},\n"
        "  pages = {732--735},\n"
        "  doi = {10.1038/189732a0}\n"
        "}\n"
    ),
    "fernandes2014aldex2": (
        "@article{fernandes2014aldex2,\n"
        "  author = {Fernandes, Andrew D. and Reid, Jennifer N. and Macklaim, Jean M. and McMurrough, Thomas A. and Edgell, David R. and Gloor, Gregory B.},\n"
        "  title = {Unifying the analysis of high-throughput sequencing datasets: characterizing RNA-seq, 16S rRNA gene sequencing and selective growth experiments by compositional data analysis},\n"
        "  journal = {Microbiome},\n"
        "  year = {2014},\n"
        "  volume = {2},\n"
        "  pages = {15},\n"
        "  doi = {10.1186/2049-2618-2-15}\n"
        "}\n"
    ),
    "mallick2021maaslin2": (
        "@article{mallick2021maaslin2,\n"
        "  author = {Mallick, Himel and Rahnavard, Ali and McIver, Lauren J. and Ma, Siyuan and Zhang, Yancong and Nguyen, Long H. and Tickle, Timothy L. and Weingart, George and Ren, Boyu and Schwager, Emma H. and Chatterjee, Suvo and Thompson, Kelsey N. and Wilkinson, Jeremy E. and Subramanian, Ayshwarya and Lu, Yiren and Waldron, Levi and Paulson, Joseph N. and Franzosa, Eric A. and Bravo, Hector Corrada and Huttenhower, Curtis},\n"
        "  title = {Multivariable association discovery in population-scale meta-omics studies},\n"
        "  journal = {PLoS Computational Biology},\n"
        "  year = {2021},\n"
        "  volume = {17},\n"
        "  number = {11},\n"
        "  pages = {e1009442},\n"
        "  doi = {10.1371/journal.pcbi.1009442}\n"
        "}\n"
    ),
    "peresneto2006varpart": (
        "@article{peresneto2006varpart,\n"
        "  author = {Peres-Neto, Pedro R. and Legendre, Pierre and Dray, Stephane and Borcard, Daniel},\n"
        "  title = {Variation partitioning of species data matrices: estimation and comparison of fractions},\n"
        "  journal = {Ecology},\n"
        "  year = {2006},\n"
        "  volume = {87},\n"
        "  number = {10},\n"
        "  pages = {2614--2625},\n"
        "  doi = {10.1890/0012-9658(2006)87[2614:VPOSDM]2.0.CO;2}\n"
        "}\n"
    ),
    "peresneto2001procrustes": (
        "@article{peresneto2001procrustes,\n"
        "  author = {Peres-Neto, Pedro R. and Jackson, Donald A.},\n"
        "  title = {How well do multivariate data sets match? The advantages of a Procrustean superimposition approach over the Mantel test},\n"
        "  journal = {Oecologia},\n"
        "  year = {2001},\n"
        "  volume = {129},\n"
        "  pages = {169--178},\n"
        "  doi = {10.1007/s004420100720}\n"
        "}\n"
    ),
    "chao1984chao1": (
        "@article{chao1984chao1,\n"
        "  author = {Chao, Anne},\n"
        "  title = {Nonparametric estimation of the number of classes in a population},\n"
        "  journal = {Scandinavian Journal of Statistics},\n"
        "  year = {1984},\n"
        "  volume = {11},\n"
        "  number = {4},\n"
        "  pages = {265--270}\n"
        "}\n"
    ),
    "hsieh2016inext": (
        "@article{hsieh2016inext,\n"
        "  author = {Hsieh, T. C. and Ma, K. H. and Chao, Anne},\n"
        "  title = {iNEXT: an R package for rarefaction and extrapolation of species diversity (Hill numbers)},\n"
        "  journal = {Methods in Ecology and Evolution},\n"
        "  year = {2016},\n"
        "  volume = {7},\n"
        "  number = {12},\n"
        "  pages = {1451--1456},\n"
        "  doi = {10.1111/2041-210X.12613}\n"
        "}\n"
    ),
    "mcmurdie2013phyloseq": (
        "@article{mcmurdie2013phyloseq,\n"
        "  author = {McMurdie, Paul J. and Holmes, Susan},\n"
        "  title = {phyloseq: an R package for reproducible interactive analysis and graphics of microbiome census data},\n"
        "  journal = {PLoS ONE},\n"
        "  year = {2013},\n"
        "  volume = {8},\n"
        "  number = {4},\n"
        "  pages = {e61217},\n"
        "  doi = {10.1371/journal.pone.0061217}\n"
        "}\n"
    ),
    "huang2021treese": (
        "@article{huang2021treese,\n"
        "  author = {Huang, Ruizhu and Soneson, Charlotte and Ernst, Felix G. M. and Rue-Albrecht, Kevin C. and Yu, Guangchuang and Hicks, Stephanie C. and Robinson, Mark D.},\n"
        "  title = {TreeSummarizedExperiment: a S4 class for data with hierarchical structure},\n"
        "  journal = {F1000Research},\n"
        "  year = {2021},\n"
        "  volume = {9},\n"
        "  pages = {1246},\n"
        "  doi = {10.12688/f1000research.26669.2}\n"
        "}\n"
    ),
    "borman2025oma": (
        "@article{borman2025oma,\n"
        "  author = {Borman, Tuomas and Benedetti, Giulio and Muluh, Geraldson and others and Lahti, Leo},\n"
        "  title = {Orchestrating Microbiome Analysis with Bioconductor},\n"
        "  journal = {bioRxiv},\n"
        "  year = {2025},\n"
        "  note = {preprint},\n"
        "  doi = {10.1101/2025.10.29.685036}\n"
        "}\n"
    ),
    "firth1993bias": (
        "@article{firth1993bias,\n"
        "  author = {Firth, David},\n"
        "  title = {Bias reduction of maximum likelihood estimates},\n"
        "  journal = {Biometrika},\n"
        "  year = {1993},\n"
        "  volume = {80},\n"
        "  number = {1},\n"
        "  pages = {27--38},\n"
        "  doi = {10.2307/2336755}\n"
        "}\n"
    ),
    "heinze2002separation": (
        "@article{heinze2002separation,\n"
        "  author = {Heinze, Georg and Schemper, Michael},\n"
        "  title = {A solution to the problem of separation in logistic regression},\n"
        "  journal = {Statistics in Medicine},\n"
        "  year = {2002},\n"
        "  volume = {21},\n"
        "  number = {16},\n"
        "  pages = {2409--2419},\n"
        "  doi = {10.1002/sim.1047}\n"
        "}\n"
    ),
}


class BundleRefused(Exception):
    """RO-Crate bundle creation was refused."""


def _is_raw_sequencing_file(path: Path) -> bool:
    low = path.name.lower()
    return any(low.endswith(suf) for suf in RAW_SEQUENCE_SUFFIXES)


def _encoding_format(relpath: str) -> str:
    low = relpath.lower()
    if low.endswith((".json", ".jsonl")):
        return "application/json"
    if low.endswith(".tsv"):
        return "text/tab-separated-values"
    if low.endswith(".csv"):
        return "text/csv"
    if low.endswith((".yaml", ".yml")):
        return "application/yaml"
    if low.endswith(".html"):
        return "text/html"
    if low.endswith(".bib"):
        return "application/x-bibtex"
    if low.endswith(".graphml"):
        return "application/xml"
    if low.endswith(".svg"):
        return "image/svg+xml"
    if low.endswith(".png"):
        return "image/png"
    if low.endswith(".r"):
        return "text/x-r"
    if low.endswith(".qza"):
        return "application/zip"
    if low.endswith(".biom"):
        return "application/octet-stream"
    if low.endswith(".nwk"):
        return "text/plain"
    return "text/plain"


def _detect_citations(entries: list[dict[str, Any]]) -> list[str]:
    """Select BibTeX citation keys strictly from methods recorded in the ledger."""
    keys: set[str] = {"amplisentinel"}
    event_types = {str(e.get("event", "")) for e in entries}

    if {"between_metrics", "between_recorded", "power_estimated"} & event_types:
        keys.add("anderson2001permanova")
    if {"permdisp_metrics", "permdisp_recorded"} & event_types:
        keys.add("anderson2006permdisp")
    if {"clr_transformed", "cooccurrence_recorded", "cooccurrence_compared"} & event_types:
        keys.add("aitchison1986compositional")
    if "diff_abund_recorded" in event_types:
        for e in entries:
            if e.get("event") == "diff_abund_recorded":
                data = e.get("data") or {}
                if data.get("method") == "ancombc":
                    keys.add("lin2020ancombc")
                    if data.get("multigroup_tests"):
                        keys.add("lin2024ancombc2")
                else:
                    keys.add("aitchison1986compositional")
    if "indval_recorded" in event_types:
        keys.add("decaceres2009indval")
    if "meta_effect_recorded" in event_types:
        keys.add("dersimonian1986meta")
    if "phylo_diversity_recorded" in event_types:
        keys.add("faith1992pd")
        keys.add("lozupone2005unifrac")
    if "mags_audited" in event_types:
        keys.add("bowers2017mimag")
    functional_modes = {
        (e.get("data") or {}).get("mode", "picrust2") for e in entries if e.get("event") == "functional_recorded"
    }
    if "picrust2" in functional_modes:
        keys.add("douglas2020picrust2")
    if "humann" in functional_modes:
        keys.add("beghini2021humann3")
    for e in entries:
        data = e.get("data") or {}
        if e.get("event") == "functional_recorded" and data.get("reads_below_threshold"):
            keys.add("aramaki2020kofamkoala")
        elif e.get("event") == "plasmids_recorded":
            keys.add("camargo2024genomad" if data.get("format") == "genomad_plasmid_summary" else "li2018minimap2")
        elif e.get("event") == "profile_table_recorded" and data.get("format") == "metaphlan_profile":
            # the databases of MetaPhlAn 3 are mpa_v30 and mpa_v31
            old = str(data.get("database") or "").startswith("mpa_v3")
            keys.add("beghini2021humann3" if old else "blancomiguez2023metaphlan4")
        elif e.get("event") == "profile_table_recorded":
            keys.add("wood2019kraken2")
            if data.get("format") == "bracken_table" or str(data.get("pipeline_db") or "").startswith("bracken/"):
                keys.add("lu2017bracken")
    if {"metadata_validated", "mixs_exported"} & event_types:
        keys.add("yilmaz2011mixs")
    if "bio_exported" in event_types:
        keys.add("mcdonald2012biom")
    if {"export", "merge", "experiment_recorded"} & event_types:
        keys.add("bolyen2019qiime2")
    if {"environment", "run_completed", "process_started", "process_completed"} & event_types:
        # Entries without `pipeline` are from before other pipelines were accepted.
        used = {
            ((e.get("data") or {}).get("pipeline") or {}).get("name", AMPLISEQ)
            for e in entries
            if e.get("event") == "environment"
        }
        if not used or AMPLISEQ in used:
            keys.add("straub2020ampliseq")
    if "db_rda_recorded" in event_types:
        keys.add("legendre1999dbrda")
    if "mantel_recorded" in event_types:
        keys.add("mantel1967")
    if {"decontam_recorded", "decontam_py_recorded"} & event_types:
        keys.add("davis2018decontam")
    if "core_microbiome_recorded" in event_types:
        keys.add("sloan2006neutral")
    if "batch_audited" in event_types:
        keys.add("buttner2019kbet")
        keys.add("aitchison1986compositional")
    if "community_types_recorded" in event_types:
        keys.add("koren2013enterotypes")
    if "biomarker_evaluated" in event_types:
        keys.add("delong1988roc")
    if "pathway_enriched" in event_types:
        keys.add("subramanian2005gsea")
    if "assembly_recorded" in event_types:
        keys.add("stegen2013assembly")
    if "sensitivity_recorded" in event_types:
        keys.add("aitchison1986compositional")
        keys.add("anderson2001permanova")
    if "niche_audit_recorded" in event_types:
        keys.add("baselga2010partitioning")
        keys.add("baselga2013bray")
        keys.add("levins1968niche")
        keys.add("pianka1973overlap")
    if "env_gradient_recorded" in event_types:
        keys.add("clarke1993bioenv")
        keys.add("oden1986correlogram")
    if "outlier_audit_recorded" in event_types:
        keys.add("aitchison1986compositional")
    if "source_track_recorded" in event_types:
        keys.add("knights2011sourcetracker")
        keys.add("shenhav2019feast")
    if "temporal_dynamics_recorded" in event_types:
        keys.add("taylor1961aggregation")
    if "aldex_recorded" in event_types:
        keys.add("fernandes2014aldex2")
        keys.add("aitchison1986compositional")
    if "maaslin_recorded" in event_types:
        keys.add("mallick2021maaslin2")
    if "varpart_recorded" in event_types:
        keys.add("peresneto2006varpart")
        keys.add("legendre1999dbrda")
    if "procrustes_recorded" in event_types:
        keys.add("peresneto2001procrustes")
    if "richness_extrap_recorded" in event_types:
        keys.add("chao1984chao1")
        keys.add("hsieh2016inext")
    if {"submission_prepared", "submission_verified"} & event_types:
        keys.add("yilmaz2011mixs")
    if "biom_converted" in event_types:
        keys.add("mcdonald2012biom")
    if "qza_interop_recorded" in event_types:
        keys.add("bolyen2019qiime2")
    if "diff_prevalence_recorded" in event_types:
        keys |= {"firth1993bias", "heinze2002separation"}
    for e in entries:
        if e.get("event") == "r_script_exported":
            targets = (e.get("data") or {}).get("targets_generated") or ["phyloseq"]
            keys |= {"mcmurdie2013phyloseq"} if "phyloseq" in targets else set()
            keys |= {"huang2021treese", "borman2025oma"} if "mia" in targets else set()

    return sorted(keys)


def _collect_workspace_files(
    ws: Workspace, *, include_report: bool
) -> tuple[list[tuple[str, Path]], int, list[str]]:
    """Gather provenance, config, inventory, and metrics files; never raw FASTQ reads."""
    collected: dict[str, Path] = {}

    def _add(p: Path) -> None:
        if not p.is_file() or _is_raw_sequencing_file(p):
            return
        # The name inside the workspace, also for a link to a file kept elsewhere
        rel = p.relative_to(ws.root).as_posix()
        collected[rel] = p

    for fixed in (
        ws.root / "amplisentinel.yaml",
        ws.ledger.path,
        ws.state.path,
        ws.home / "refdb.json",
        ws.home / "ml" / "folds.json",
    ):
        if fixed.is_file():
            _add(fixed)

    for folder in (ws.root / "config", ws.inventory_dir, ws.metrics_dir):
        if folder.is_dir():
            for p in sorted(folder.rglob("*")):
                if p.is_file() and p.name != "bundle.json" and not p.name.endswith(".lock"):
                    _add(p)

    report_path = ws.home / "report.html"
    if include_report:
        if not report_path.is_file():
            report.generate_report(ws)
        if report_path.is_file():
            _add(report_path)
    elif report_path.is_file():
        _add(report_path)

    # Audit workspace for raw sequencing files to confirm exclusion
    excluded_raw = 0
    excluded_exts: set[str] = set()
    for p in ws.root.rglob("*"):
        if p.is_file() and _is_raw_sequencing_file(p):
            excluded_raw += 1
            for suf in RAW_SEQUENCE_SUFFIXES:
                if p.name.lower().endswith(suf):
                    excluded_exts.add(suf)
                    break

    items = sorted(collected.items(), key=lambda kv: kv[0])
    return items, excluded_raw, sorted(excluded_exts)


def create_bundle(
    ws: Workspace,
    *,
    out_path: Path | None = None,
    include_report: bool = True,
    title: str | None = None,
    description: str | None = None,
) -> dict[str, Any]:
    """Package verified workspace artifacts into a reproducible RO-Crate 1.1 ZIP."""
    v_res = ws.ledger.verify()
    if not v_res.ok:
        raise BundleRefused(
            f"ledger quebrado na linha {v_res.broken_at}: {v_res.reason}"
        )

    entries = ws.ledger.entries()
    ledger_head_hash = entries[-1]["hash"] if entries else None

    files_to_pack, excluded_raw_count, excluded_raw_exts = _collect_workspace_files(
        ws, include_report=include_report
    )
    if not files_to_pack:
        raise BundleRefused("nenhum artefato encontrado no workspace para empacotar")

    citation_keys = _detect_citations(entries)
    bibtex_text = "\n".join(_BIBTEX_CATALOG[k] for k in citation_keys if k in _BIBTEX_CATALOG)
    bibtex_bytes = bibtex_text.encode("utf-8")

    # Compute exact SHA-256 and size for every packaged file
    file_records: list[dict[str, Any]] = []
    file_payloads: dict[str, bytes] = {}
    for rel, path in files_to_pack:
        raw = path.read_bytes()
        file_payloads[rel] = raw
        file_records.append(
            {
                "path": rel,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(raw),
                "encodingFormat": _encoding_format(rel),
            }
        )

    file_payloads["citations.bib"] = bibtex_bytes
    file_records.append(
        {
            "path": "citations.bib",
            "sha256": hashlib.sha256(bibtex_bytes).hexdigest(),
            "bytes": len(bibtex_bytes),
            "encodingFormat": "application/x-bibtex",
        }
    )
    file_records.sort(key=lambda r: r["path"])

    home = str(Path.home()).encode()
    with_home_path = sorted(rel for rel, raw in file_payloads.items() if len(home) > 1 and home in raw)

    generated_at = utc_iso()
    crate_title = title or ws.meta.get("title") or ws.name
    crate_desc = description or ws.meta.get("description") or f"AmpliSentinel workspace {ws.name}"

    graph: list[dict[str, Any]] = [
        {
            "@type": "CreativeWork",
            "@id": "ro-crate-metadata.json",
            "conformsTo": {"@id": "https://w3id.org/ro/crate/1.1"},
            "about": {"@id": "./"},
        },
        {
            "@id": "./",
            "@type": "Dataset",
            "name": crate_title,
            "description": crate_desc,
            "datePublished": generated_at,
            "identifier": ws.name,
            "hasPart": [{"@id": rec["path"]} for rec in file_records]
            + [{"@id": "MANIFEST.sha256"}],
        },
        {
            "@id": "#amplisentinel-bundle-action",
            "@type": "CreateAction",
            "name": "AmpliSentinel RO-Crate bundle generation",
            "endTime": generated_at,
            "instrument": {
                "@type": "SoftwareApplication",
                "name": "AmpliSentinel",
                "version": __version__,
            },
            "additionalProperty": [
                {"@type": "PropertyValue", "name": "ledger_verified", "value": True},
                {"@type": "PropertyValue", "name": "ledger_entries", "value": len(entries)},
                {
                    "@type": "PropertyValue",
                    "name": "ledger_head_hash",
                    "value": ledger_head_hash or "",
                },
                {
                    "@type": "PropertyValue",
                    "name": "excluded_raw_files_count",
                    "value": excluded_raw_count,
                },
            ],
        },
    ]
    for rec in file_records:
        graph.append(
            {
                "@id": rec["path"],
                "@type": "File",
                "encodingFormat": rec["encodingFormat"],
                "contentSize": rec["bytes"],
                "sha256": rec["sha256"],
            }
        )

    ro_crate_doc = {
        "@context": "https://w3id.org/ro/crate/1.1/context",
        "@graph": graph,
    }
    ro_crate_bytes = (json.dumps(ro_crate_doc, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    file_payloads["ro-crate-metadata.json"] = ro_crate_bytes
    file_records.append(
        {
            "path": "ro-crate-metadata.json",
            "sha256": hashlib.sha256(ro_crate_bytes).hexdigest(),
            "bytes": len(ro_crate_bytes),
            "encodingFormat": "application/ld+json",
        }
    )
    file_records.sort(key=lambda r: r["path"])

    manifest_lines = [f"{rec['sha256']}  {rec['path']}" for rec in file_records]
    manifest_bytes = ("\n".join(manifest_lines) + "\n").encode("utf-8")
    file_payloads["MANIFEST.sha256"] = manifest_bytes

    zip_dest = out_path if out_path is not None else (ws.root / "exports" / f"{ws.name}-rocrate.zip")
    zip_dest.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-bundle-", suffix=".zip", dir=str(zip_dest.parent))
    os.close(fd)
    try:
        with zipfile.ZipFile(tmp_name, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for arcname in sorted(file_payloads.keys()):
                zi = zipfile.ZipInfo(filename=arcname, date_time=FIXED_ZIP_TIME)
                zi.compress_type = zipfile.ZIP_DEFLATED
                zf.writestr(zi, file_payloads[arcname])
        os.replace(tmp_name, zip_dest)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    zip_sha = sha256_file(zip_dest)
    zip_bytes = zip_dest.stat().st_size

    metrics_path = ws.metrics_dir / "bundle.json"
    payload = {
        "workspace": ws.name,
        "generated_at": generated_at,
        "format": "ro-crate-1.1",
        "bundle": {"path": str(zip_dest), "sha256": zip_sha, "bytes": zip_bytes},
        "ledger_verified": True,
        "ledger_entries_at_bundle": len(entries),
        "ledger_head_hash": ledger_head_hash,
        "files_packaged_count": len(file_payloads),
        "excluded_raw_files_count": excluded_raw_count,
        "excluded_raw_extensions": excluded_raw_exts,
        "files_with_home_folder_path_count": len(with_home_path),
        "files_with_home_folder_path": with_home_path,
        "citations_keys": citation_keys,
        "packaged_files": [
            {"path": rec["path"], "sha256": rec["sha256"], "bytes": rec["bytes"]}
            for rec in file_records
        ],
    }
    metrics_sha = write_json_atomic(metrics_path, payload)

    ws.ledger.append(
        "bundle_created",
        {
            "run": "bundle",
            "format": "ro-crate-1.1",
            "bundle": payload["bundle"],
            "ledger_verified": True,
            "ledger_head_hash": ledger_head_hash,
            "files_packaged_count": len(file_payloads),
            "excluded_raw_files_count": excluded_raw_count,
            "citations_keys": citation_keys,
            "output": {"path": str(metrics_path), "sha256": metrics_sha},
        },
    )
    return {"output": {"path": str(metrics_path), "sha256": metrics_sha}, **payload}

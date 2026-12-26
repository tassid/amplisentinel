"""Chapters of the book Orchestrating Microbiome Analysis with Bioconductor (OMA), next to the commands here.

The book teaches the analysis of a microbiome table in R, with the package mia. Titles, numbers and links are
those of the release of 25 November 2026 (OMA 1.2.0, Bioconductor 3.24, CC BY 4.0); the functions are the ones
that the chapters run. Only names and links are used here. Chapters 1, 2 and 23 to 26 hold no analysis.
"""

from __future__ import annotations

from dataclasses import dataclass

BOOK = "https://bioconductor.org/books/release/OMA/"
BOOK_TITLE = "Orchestrating Microbiome Analysis with Bioconductor"


@dataclass(frozen=True)
class Chapter:
    """`missing` says, in Portuguese, what the chapter has and no command here does."""

    number: int
    title: str
    functions: tuple[str, ...]
    commands: tuple[str, ...] = ()
    missing: str = ""


# {page of the book: chapter}
CHAPTERS: dict[str, Chapter] = {
    "containers": Chapter(3, "Data elements", ("assay", "colData", "rowData", "rowTree"), ("export-r-script --target mia",)),
    "import": Chapter(4, "Importing and exporting data", ("importBIOM", "convertFromPhyloseq", "exportQIIME2", "convertToBIOM"),
                      ("export-r-script --target mia", "bio-export", "biom-convert", "qza-export")),
    "taxonomy": Chapter(5, "Taxonomic data", ("checkTaxonomy", "mapTaxonomy", "addHierarchyTree"), ("taxonomy-check",),
                        "árvore feita a partir dos nomes"),
    "wrangling": Chapter(6, "Data wrangling", ("mergeSEs", "splitOn", "meltSE"), ("merge",),
                         "separar uma tabela em partes"),
    "quality_control": Chapter(7, "Exploration & quality control",
                               ("addQC", "getPrevalent", "addContaminantQC", "isNotContaminant"),
                               ("outlier-audit", "decontam", "decontam-py", "batch-audit", "core-microbiome")),
    "subsetting": Chapter(8, "Subsetting", ("subsetBy", "addPrevalence", "getTop"), ("clr --min-prevalence",),
                          "filtro por organismo fora do pipeline"),
    "agglomeration": Chapter(9, "Agglomeration", ("agglomerateByRank", "agglomerateByVariable"), ("collapse-taxa",),
                             "somar amostras de um mesmo grupo"),
    "transformation": Chapter(10, "Transformation", ("transformAssay", "rarefyAssay"),
                              ("clr", "beta --relative", "rarefaction-curve")),
    "composition": Chapter(11, "Community composition", ("plotAbundance", "plotHeatmap"),
                           ("figure taxa-bar", "figure heatmap")),
    "alpha_diversity": Chapter(12, "Alpha diversity", ("addAlpha",), ("alpha", "alpha-lmm", "phylo", "richness-extrap")),
    "community_similarity": Chapter(
        13, "Community similarity", ("addDissimilarity", "addDivergence", "getPERMANOVA", "addMDS", "addNMDS", "addRPCA", "addRDA"),
        ("beta", "phylo", "between", "permdisp", "db-rda", "figure pcoa"), "divergência, NMDS e RPCA"),
    "clustering": Chapter(14, "Community typing", ("addCluster", "getNMF"), ("community-types",),
                          "misturas de Dirichlet (DMM) e NMF"),
    "differential_abundance": Chapter(15, "Differential abundance", ("LimROTS", "Maaslin2", "maaslin3"),
                                      ("diff-abund", "aldex", "maaslin", "da-consensus"), "LimROTS e maaslin3"),
    "differential_prevalence": Chapter(16, "Differential prevalence", ("maaslin3", "dipper"), ("diff-prevalence",),
                                       "DiPPER"),
    "correlation": Chapter(17, "Correlation", ("getCrossAssociation",), ("cooccurrence",),
                           "correlação de organismo com variável da planilha (maaslin testa isso com regressão)"),
    "mediation": Chapter(18, "Mediation", ("getMediation", "addMediation"), (), "mediação"),
    "global_association": Chapter(19, "Global association", ("mantel", "protest", "MiRKAT"), ("mantel", "procrustes"),
                                  "MiRKAT"),
    "cross_correlation": Chapter(20, "Cross-association", ("getCrossAssociation",), (),
                                 "organismo contra outra tabela (metabólitos, solo)"),
    "unsupervised_multiomics": Chapter(21, "Multi-omics ordination", ("addJointRPCA", "run_mofa"), (),
                                       "Joint-RPCA e MOFA"),
    "supervised_multiomics": Chapter(22, "Supervised integration", ("IntegratedLearner",), (),
                                     "modelo com mais de uma tabela"),
}


def chapter(page: str) -> dict[str, object]:
    c = CHAPTERS[page]
    return {"chapter": c.number, "title": c.title, "functions": list(c.functions), "url": f"{BOOK}pages/{page}.html"}


def markdown(steps_of: dict[str, list[str]]) -> list[str]:
    """Lines of docs/etapas.md. `steps_of` is {page: ["path: `step`", ...]}."""
    out = [
        "", "## Livro OMA (mia, no R)", "",
        (f"Onde cada capítulo do livro [{BOOK_TITLE}]({BOOK}) (versão 1.2.0, Bioconductor 3.24, CC BY 4.0) aparece aqui. "
         "O livro começa com a tabela pronta e analisa no R, com o pacote mia. `export-r-script --target mia` leva a tabela "
         "daqui para lá, já no formato do livro (TreeSE)."),
        "", "| Capítulo | Funções no R | Comandos aqui | Etapas aqui | O que não tem comando aqui |", "|---|---|---|---|---|",
    ]
    for page, c in CHAPTERS.items():
        out.append(f"| [{c.number}. {c.title}]({BOOK}pages/{page}.html) | " + ", ".join(f"`{f}`" for f in c.functions) + " | "
                   + "<br>".join(f"`{x}`" for x in c.commands) + f" | {'<br>'.join(steps_of.get(page, []))} | {c.missing} |")
    return out

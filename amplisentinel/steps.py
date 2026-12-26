"""Ordered steps of one analysis, in plain words, with what is on record for a run.

`amplisentinel steps` shows the path that the QIIME 2 tutorials teach one command at
a time, next to the AmpliSentinel command that covers each step. For a run it
also shows which steps have a record: a ledger event, a file in results/ or a
QIIME 2 file that `amplisentinel watch` listed for that run.

Texts say what a step does, receives and produces, and which choice belongs to
the researcher. They never give a value for a choice, never judge a result and
never say what to do next (CLAUDE.md: data, not opinions).

Output file names come from the documentation of nf-core/ampliseq 3.1.0,
nf-core/mag 5.0.0, nf-core/taxprofiler 2.0.1 and nf-core/metatdenovo 2.1.0,
checked against the output lists in the tests of nf-core/mag 5.0.0 and 5.5.0, of
nf-core/taxprofiler 2.0.1 and of nf-core/metatdenovo 2.1.0.
Another release can use other names; then the step shows "sem registro" although
the pipeline did it.

The Galaxy tools of a step are the ones that the tutorial of that step runs, in
the learning pathway "Metagenomics data processing and analysis for microbiome"
of the Galaxy Training Network (CC BY 4.0). Only names and links are used here.
`oma` are pages of the OMA book, which does the same step in R (oma.py).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from . import oma as oma_book
from .nextflow_log import pipeline_errors, pipeline_warnings
from .queries import QueryError, _check_run, _source
from .runs import AMPLISEQ, RunConfig
from .watch_files import inventory_path, load_inventory
from .workspace import Workspace

MAG = "nf-core/mag"
TAXPROFILER = "nf-core/taxprofiler"
METATDENOVO = "nf-core/metatdenovo"

RECORDED = "com registro"
NOT_RECORDED = "sem registro"
SKIPPED = "desligada"
NOT_APPLICABLE = "não se aplica"
BLOCKED = "BLOCKED"
RECORDED_MEANING = ("com registro = existe evento no ledger, arquivo em results/ ou arquivo do QIIME 2 listado pelo vigia. "
                    "Não diz se o resultado serve.")

WARNINGS_TITLE = "avisos que o pipeline escreveu, no texto original"
ERRORS_TITLE = "erros que o pipeline escreveu na última execução, no texto original"

STATE_MEANING = {
    "PENDING": "corrida registrada; nenhum arquivo conferido ainda",
    "FETCHING": "arquivos sendo baixados ou conferidos",
    "MD5_OK": "arquivos conferidos; o pipeline ainda não começou",
    "PROCESSING": "o pipeline começou; as métricas ainda não foram extraídas",
    "MEASURED": "métricas extraídas e comparadas com config/rules.yaml",
    "PUBLISHED": "arquivos copiados para fora deste computador e conferidos",
    "CLEANED": "FASTQ e arquivos temporários locais apagados depois da cópia conferida",
    "BLOCKED": "parada; só sai com uma justificativa escrita pela pesquisadora",
}

GALAXY = "https://training.galaxyproject.org/training-material/"
GALAXY_PATHWAY = f"{GALAXY}learning-pathways/metagenomics.html"
# {name of the tutorial: (title, topic)}
GALAXY_TUTORIALS: dict[str, tuple[str, str]] = {
    "galaxy-intro-short": ("A short introduction to Galaxy", "introduction"),
    "galaxy-intro-101": ("Galaxy Basics for genomics", "introduction"),
    "quality-control": ("Quality Control", "sequence-analysis"),
    "taxonomic-profiling": ("Taxonomic Profiling and Visualization of Metagenomic Data", "microbiome"),
    "beer-data-analysis": ("Identification of the micro-organisms in a beer using Nanopore sequencing", "microbiome"),
    "diversity": ("Calculating α and β diversity from microbiome taxonomic data", "microbiome"),
    "metagenomics-assembly": ("Assembly of metagenomic sequencing data", "microbiome"),
    "metagenomics-binning": ("Binning of metagenomic sequencing data", "microbiome"),
    "metatranscriptomics": ("Metatranscriptomics analysis using microbiome RNA-seq data", "microbiome"),
    "metaplasmidome_query": (
        ("Query an annotated mobile genetic element database to identify and annotate genetic elements (e.g. plasmids) "
         "in metagenomics data"), "microbiome"),
    "pathogen-detection-from-nanopore-foodborne-data": (
        "Pathogen detection from (direct Nanopore) sequencing data using Galaxy - Foodborne Edition", "microbiome"),
}
# (module of the pathway, its tutorials, text for a module without a step here)
GALAXY_MODULES: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("1. Introdução à metagenômica", (), "só leitura, sem etapa"),
    ("2. Introdução ao Galaxy", ("galaxy-intro-short", "galaxy-intro-101"), "uso do site do Galaxy, sem etapa aqui"),
    ("3. Controle de qualidade", ("quality-control",), ""),
    ("4. Quem está na comunidade", ("taxonomic-profiling", "beer-data-analysis"), ""),
    ("5. Diversidade", ("diversity",), ""),
    ("6. Montagem", ("metagenomics-assembly",), ""),
    ("7. Separação em genomas", ("metagenomics-binning",), ""),
    ("8. Metatranscriptoma (RNA)", ("metatranscriptomics",), ""),
    ("Continuação: plasmídeos", ("metaplasmidome_query",), ""),
    ("Continuação: patógenos em alimentos", ("pathogen-detection-from-nanopore-foodborne-data",), ""),
)


@dataclass(frozen=True)
class Phase:
    id: str
    title: str
    text: str
    command: str = ""


@dataclass(frozen=True)
class Step:
    """`params` are pipeline parameters and `fields` are keys of runs.yaml.

    `galaxy` are the tools of the Galaxy tutorial `tutorial`, a key of GALAXY_TUTORIALS.
    `oma` are chapters of the OMA book, keys of oma.CHAPTERS.
    """

    id: str
    phase: str
    title: str
    does: str
    receives: str
    produces: str
    qiime: tuple[str, ...] = ()
    galaxy: tuple[str, ...] = ()
    tutorial: str = ""
    oma: tuple[str, ...] = ()
    commands: tuple[str, ...] = ()
    choice: str = ""
    fields: tuple[str, ...] = ()
    params: tuple[str, ...] = ()
    skip: tuple[str, ...] = ()
    note: str = ""
    events: tuple[str, ...] = ()
    files: tuple[str, ...] = ()
    project: bool = False


BEFORE = Phase(
    "antes", "Antes de rodar",
    "Você prepara. As escolhas marcadas com * nas fases seguintes são escritas em "
    "config/runs.yaml antes de rodar, porque o pipeline não para no meio para perguntar.",
)
DURING = Phase(
    "pipeline", "O pipeline faz sozinho",
    "Um comando só. Nos tutoriais do QIIME 2, cada etapa desta fase é um comando à parte.",
    "amplisentinel run <CORRIDA>",
)
AFTER = Phase("depois", "Depois de rodar", "Cada linha é um comando seu.")

SHEET = Step(
    "planilha", "antes", "Planilha das amostras",
    "Lista as amostras e o que se sabe de cada uma (grupo, paciente, local, data).",
    "as anotações do laboratório ou do artigo",
    "uma tabela TSV: uma linha por amostra, primeira coluna com o nome da amostra",
    qiime=("qiime metadata tabulate",),
    commands=("amplisentinel validate-metadata --metadata <ARQUIVO>",),
    choice="quais colunas descrevem o estudo",
    fields=("metadata",),
    note="O nome da amostra precisa ser idêntico na planilha e nos arquivos, e não pode repetir. "
    "Editores de planilha podem trocar datas e números ao salvar.",
)
FILES = Step(
    "arquivos", "antes", "Arquivos FASTQ",
    "Reúne as leituras do sequenciador e confere se cada arquivo está inteiro.",
    "os códigos de acesso públicos (accessions) ou os seus arquivos (samplesheet)",
    "FASTQ conferidos, um ou dois por amostra",
    qiime=("qiime tools import", "qiime demux emp-single"),
    commands=("amplisentinel fetch <CORRIDA>",),
    choice="de onde vêm os arquivos",
    fields=("accessions", "samplesheet"),
    note="Um arquivo por amostra é single-end; dois (R1 e R2) é paired-end. Se um arquivo só mistura "
    "todas as amostras (multiplexado), a separação (demux) vem antes desta etapa e fica fora do AmpliSentinel.",
    events=("fetch_completed",),
)
MEASURE = Step(
    "conferir", "depois", "Números da corrida",
    "Lê quantas leituras sobraram em cada etapa e compara com as regras que você escreveu.",
    "os resultados do pipeline e config/rules.yaml",
    "métricas da corrida em .amplisentinel/metrics/",
    qiime=("qiime feature-table summarize", "qiime metadata tabulate"),
    commands=("amplisentinel measure <CORRIDA>",),
    choice="os limites de cada regra",
    note="As regras ficam em config/rules.yaml. Sem regra para um valor, o programa mostra só o valor.",
    events=("metrics_recorded",),
)
MEASURE_OTHER = replace(
    MEASURE,
    does="Lê os números dos relatórios do pipeline (arquivos entregues e MultiQC) e compara com as regras que você escreveu.",
    qiime=(),
)
STORE = Step(
    "guardar", "depois", "Guardar",
    "Copia os resultados para fora deste computador e confere a cópia. Depois, clean libera espaço.",
    "resultados com métricas extraídas",
    "cópia conferida no destino configurado",
    commands=("amplisentinel publish <CORRIDA>", "amplisentinel clean <CORRIDA>"),
    choice="quando apagar os FASTQ locais",
    note="publish envia os .qza, os .qzv, as métricas, os logs e os arquivos de results/ escolhidos na opção publish "
    "de config/runs.yaml; os outros continuam neste computador. clean só funciona depois de publish. Seus arquivos originais (samplesheet) nunca são apagados.",
    events=("published", "cleaned"),
)

QUALITY_TOOLS = ("FASTQE", "FastQC", "Cutadapt", "NanoPlot", "PycoQC", "MultiQC")
HOST_TOOLS = ("Map with minimap2", "Kraken2", "Krakentools: Extract Kraken Reads By ID")

AMPLICON_PHASES = (
    BEFORE, DURING, AFTER,
    Phase("estudo", "Perguntas do estudo", "Trabalha com o projeto inteiro, não com uma corrida só."),
)
AMPLICON: tuple[Step, ...] = (
    SHEET,
    FILES,
    Step(
        "qualidade", "pipeline", "Qualidade das leituras",
        "Mostra a nota de confiança de cada posição das leituras.",
        "FASTQ",
        "gráficos de qualidade",
        qiime=("qiime demux summarize",),
        galaxy=("FASTQE", "FastQC", "MultiQC"),
        tutorial="quality-control",
        commands=("amplisentinel qc-profile <CORRIDA>",),
        skip=("skip_fastqc",),
        note="Nos tutoriais, você olha este gráfico e só então escolhe onde cortar as leituras. "
        "Aqui o corte é declarado antes de run; qc-profile lê os FASTQ logo depois de fetch.",
        events=("qc_profile_recorded",),
        files=("fastqc/*_fastqc.html", "dada2/QC/*_qual_stats.pdf"),
    ),
    Step(
        "primers", "pipeline", "Retirada dos primers",
        "Corta do começo das leituras o primer usado no laboratório.",
        "FASTQ e a sequência dos primers",
        "leituras sem primer",
        qiime=("qiime cutadapt trim-paired",),
        commands=("amplisentinel primers <CORRIDA>",),
        choice="região e primers, que vêm do protocolo do laboratório ou do artigo",
        fields=("region", "primers.forward", "primers.reverse"),
        params=("retain_untrimmed",),
        skip=("skip_cutadapt",),
        note="Alguns tutoriais fazem isto com cutadapt, outros dentro do DADA2 (--p-trim-left). É a mesma etapa.",
        files=("cutadapt/cutadapt_summary.tsv",),
    ),
    Step(
        "asv", "pipeline", "Das leituras às ASVs",
        "Corrige erros do sequenciador, junta R1 com R2 e retira quimeras. Cada sequência única que sobra é uma ASV.",
        "leituras sem primer",
        "tabela de contagem (ASVs x amostras), sequências das ASVs e leituras que sobraram por amostra",
        qiime=("qiime dada2 denoise-paired", "qiime dada2 denoise-single", "qiime deblur denoise-16S"),
        commands=("amplisentinel run <CORRIDA> --denoiser deblur",),
        choice="onde cortar as leituras R1 e R2",
        params=("trunclenf", "trunclenr", "trunc_qmin", "trunc_rmin", "max_ee", "max_ee_r"),
        note="Sem trunclenf e trunclenr, o nf-core/ampliseq calcula os dois cortes a partir de trunc_qmin e trunc_rmin. "
        "Os valores usados ficam em truncLen, no arquivo filterAndTrim.args.txt. "
        "Uma corrida de sequenciamento por vez: corridas diferentes só se juntam depois, em juntar.",
        events=("experiment_recorded",),
        files=("dada2/ASV_table.tsv", "dada2/DADA2_stats.tsv", "dada2/args/filterAndTrim.args.txt"),
    ),
    Step(
        "taxonomia", "pipeline", "Nome dos organismos",
        "Compara cada ASV com um banco de referência e dá um nome a ela.",
        "sequências das ASVs e o banco",
        "tabela ASV para linhagem",
        qiime=("qiime feature-classifier classify-sklearn",),
        oma=("taxonomy",),
        commands=("amplisentinel taxonomy-check --taxonomy <ARQUIVO>",),
        choice="qual banco de referência e qual versão",
        params=("dada_ref_taxonomy", "qiime_ref_taxonomy", "qiime_classifier", "sintax_ref_taxonomy", "kraken2_ref_taxonomy"),
        skip=("skip_taxonomy",),
        note="Os tutoriais discordam na ordem: uns dão nome antes da árvore e da diversidade, outros no fim. "
        "As duas ordens usam as mesmas ASVs; só o filtro por organismo precisa do nome antes.",
        files=("dada2/ASV_tax*.tsv", "qiime2/taxonomy/taxonomy.tsv", "sintax/ASV_tax_sintax.*.tsv",
               "kraken2/ASV_tax.*.tsv", "vsearch_lca/ASV_tax_vsearch_lca.*.tsv"),
    ),
    Step(
        "filtros", "pipeline", "Filtros",
        "Tira da tabela os organismos fora do estudo e as ASVs abaixo do mínimo declarado.",
        "tabela de contagem e nomes",
        "tabela filtrada",
        qiime=("qiime taxa filter-table", "qiime feature-table filter-features", "qiime feature-table filter-samples"),
        oma=("quality_control", "subsetting"),
        commands=("amplisentinel decontam <CORRIDA>",),
        choice="o que sai e quais são os mínimos",
        fields=("negative_controls",),
        params=("exclude_taxa", "min_frequency", "min_samples"),
        skip=("skip_qiime", "skip_qiime_downstream"),
        note="Daqui em diante há duas tabelas, com e sem filtro. Em alguns tutoriais, um comando seguinte volta a usar a "
        "tabela sem filtro. Sem exclude_taxa, o nf-core/ampliseq retira mitocôndria e cloroplasto.",
        events=("decontam_recorded",),
        files=("qiime2/abundance_tables/count_table_filter_stats.tsv", "qiime2/abundance_tables/filtered-table.qza"),
    ),
    Step(
        "composicao", "pipeline", "Quem está em cada amostra",
        "Desenha a proporção de cada organismo por amostra.",
        "tabela filtrada, nomes e planilha",
        "gráfico de barras e tabelas por nível (filo, família, gênero)",
        qiime=("qiime taxa barplot", "qiime taxa collapse"),
        oma=("agglomeration", "composition"),
        commands=("amplisentinel collapse-taxa", "amplisentinel figure taxa-bar"),
        choice="qual coluna agrupa as barras",
        params=("metadata_category_barplot",),
        skip=("skip_barplot", "skip_qiime", "skip_qiime_downstream"),
        files=("qiime2/barplot/index.html",),
    ),
    Step(
        "arvore", "pipeline", "Árvore de parentesco",
        "Estima o parentesco entre as ASVs.",
        "sequências das ASVs",
        "uma árvore",
        qiime=("qiime phylogeny align-to-tree-mafft-fasttree",),
        skip=("skip_qiime", "skip_qiime_downstream"),
        note="Só Faith PD e UniFrac usam a árvore. Shannon e Bray-Curtis não usam.",
        files=("qiime2/phylogenetic_tree/tree.nwk",),
    ),
    Step(
        "profundidade", "pipeline", "Mesma profundidade para todas",
        "Sorteia o mesmo número de leituras em cada amostra, para comparar amostras de tamanhos diferentes.",
        "tabela filtrada",
        "curvas de rarefação e a profundidade usada",
        qiime=("qiime diversity alpha-rarefaction",),
        oma=("transformation",),
        commands=("amplisentinel rarefaction-curve --table <ARQUIVO>",),
        choice="quantas leituras por amostra",
        params=("diversity_rarefaction_depth",),
        skip=("skip_alpha_rarefaction", "skip_qiime", "skip_qiime_downstream"),
        note="No nf-core/ampliseq, a profundidade é a da menor amostra acima de "
        "diversity_rarefaction_depth; amostras abaixo dele ficam fora da diversidade. "
        "O valor que o pipeline usou está no nome do arquivo que contém 'sampling depth of ...'.",
        files=("qiime2/diversity/*sampling depth of*", "qiime2/alpha-rarefaction/index.html"),
    ),
    Step(
        "diversidade", "pipeline", "Diversidade",
        "Alfa: variedade dentro de uma amostra. Beta: diferença entre duas amostras. Testa os grupos da planilha.",
        "tabela na mesma profundidade, árvore e planilha",
        "índices por amostra, distâncias entre amostras, gráfico PCoA e testes por grupo",
        qiime=("qiime diversity core-metrics-phylogenetic", "qiime diversity alpha-group-significance",
               "qiime diversity beta-group-significance"),
        oma=("alpha_diversity", "community_similarity"),
        commands=("amplisentinel alpha", "amplisentinel beta", "amplisentinel phylo", "amplisentinel permdisp"),
        choice="quais colunas da planilha são comparadas",
        params=("metadata_category", "qiime_adonis_formula"),
        skip=("skip_diversity_indices", "skip_qiime", "skip_qiime_downstream"),
        note="Os testes por grupo tratam as amostras como independentes. Amostras repetidas da mesma pessoa têm "
        "comandos próprios: qiime longitudinal no QIIME 2 e longitudinal aqui.",
        files=("qiime2/diversity/alpha_diversity/*/index.html", "qiime2/diversity/beta_diversity/*/index.html"),
    ),
    Step(
        "diferencas", "pipeline", "Quem muda entre os grupos",
        "Testa organismo por organismo se a abundância difere entre os grupos.",
        "tabela filtrada (sem o sorteio de profundidade), nomes e planilha",
        "tabela com um resultado por organismo",
        qiime=("qiime composition add-pseudocount", "qiime composition ancom"),
        oma=("differential_abundance", "differential_prevalence"),
        commands=("amplisentinel diff-abund", "amplisentinel aldex", "amplisentinel maaslin",
                  "amplisentinel diff-prevalence", "amplisentinel da-consensus"),
        choice="método, grupos e nível (gênero, espécie, ASV)",
        params=("ancom", "ancombc", "ancombc_formula", "ancombc2", "ancombc2_formula"),
        skip=("skip_qiime", "skip_qiime_downstream"),
        note="No nf-core/ampliseq esta etapa só roda quando um dos parâmetros ancom* está declarado. São duas perguntas: "
        "diff-abund, aldex e maaslin comparam quanto há do organismo; diff-prevalence compara em quantas amostras ele aparece.",
        files=("qiime2/ancom/*/index.html", "qiime2/ancombc*/differentials/*/index.html", "qiime2/ancombc2*/*/*.tsv"),
    ),
    MEASURE,
    STORE,
    Step(
        "juntar", "estudo", "Juntar as corridas",
        "Une as tabelas de todas as corridas e dá nome às ASVs com um banco só.",
        "corridas de amplicon em PUBLISHED ou CLEANED",
        "uma tabela, uma lista de sequências e uma taxonomia do projeto",
        qiime=("qiime feature-table merge", "qiime feature-table merge-seqs"),
        oma=("wrangling",),
        commands=("amplisentinel region-compat", "amplisentinel merge"),
        choice="juntar ou não corridas de regiões diferentes; o classificador",
        note="Só existe com mais de uma corrida de amplicon.",
        events=("merge",),
        project=True,
    ),
    Step(
        "analises", "estudo", "Análises do projeto",
        "Repete diversidade e diferenças com o projeto inteiro e separa o efeito do estudo do efeito do grupo.",
        "tabela do projeto e planilha",
        "tabelas em .amplisentinel/metrics/ e figuras",
        qiime=("qiime diversity adonis", "qiime longitudinal linear-mixed-effects", "qiime tools export"),
        oma=("community_similarity", "clustering", "correlation", "global_association"),
        commands=("amplisentinel between", "amplisentinel alpha", "amplisentinel beta", "amplisentinel diff-abund",
                  "amplisentinel figure", "amplisentinel report"),
        choice="a pergunta, os grupos e o método",
        events=("between_metrics", "alpha_diversity_recorded", "alpha_lmm_recorded", "beta_diversity_recorded",
                "phylo_diversity_recorded", "diff_abund_recorded", "aldex_recorded", "maaslin_recorded",
                "diff_prevalence_recorded", "longitudinal_recorded", "figure_recorded"),
        project=True,
    ),
)

METAGENOME_PHASES = (
    BEFORE, DURING, AFTER,
    Phase("estudo", "Perguntas do estudo", "Trabalha com as tabelas que o pipeline entregou."),
)
METAGENOME: tuple[Step, ...] = (
    SHEET,
    FILES,
    Step(
        "limpeza", "pipeline", "Qualidade e limpeza",
        "Mostra a qualidade e corta adaptadores e pontas de baixa confiança.",
        "FASTQ",
        "leituras limpas",
        qiime=("mosh demux summarize", "mosh cutadapt trim-paired"),
        galaxy=QUALITY_TOOLS,
        tutorial="quality-control",
        choice="ferramenta e limites do corte",
        params=("clip_tool", "reads_minlength"),
        skip=("skip_shortread_qc",),
        note="mosh é o nome do comando qiime no tutorial MOSHPIT. Aqui não há primer: o DNA inteiro foi sequenciado, não uma região só.",
        files=("QC_shortreads/fastqc/*", "QC_shortreads/fastp/*/*", "QC_shortreads/adapterremoval/*/*",
               "QC_shortreads/trimmomatic/*/*", "QC_longreads/NanoPlot/*/*", "QC_longreads/Filtlong/*",
               "QC_longreads/Nanoq/*"),
    ),
    Step(
        "hospedeiro", "pipeline", "Retirada do hospedeiro",
        "Tira as leituras que pertencem à pessoa, planta ou animal de onde veio a amostra.",
        "leituras limpas e o genoma do hospedeiro",
        "leituras sem hospedeiro",
        qiime=("mosh quality-control filter-reads", "mosh annotate filter-reads-pangenome"),
        galaxy=HOST_TOOLS,
        tutorial="pathogen-detection-from-nanopore-foodborne-data",
        choice="qual genoma de hospedeiro",
        params=("host_genome", "host_fasta"),
        note="No nf-core/mag esta etapa só roda quando host_genome ou host_fasta está declarado.",
        files=("QC_shortreads/remove_host/*",),
    ),
    Step(
        "montagem", "pipeline", "Montagem",
        "Emenda leituras curtas em trechos longos, chamados contigs, e mede os contigs.",
        "leituras sem hospedeiro",
        "contigs e relatório QUAST",
        qiime=("mosh assembly assemble-megahit", "mosh assembly evaluate-quast"),
        galaxy=("MEGAHIT", "metaSPAdes", "QUAST", "Bowtie2", "CoverM contig", "Bandage"),
        tutorial="metagenomics-assembly",
        choice="montador; cada amostra sozinha ou grupos juntos",
        params=("coassemble_group", "skip_megahit", "skip_spades"),
        files=("Assembly/*/*.gz", "Assembly/*/QC/*/QUAST/*"),
    ),
    Step(
        "plasmideos", "pipeline", "Plasmídeos e vírus",
        "Procura nos contigs os plasmídeos (pedaços de DNA fora do cromossomo, que as bactérias podem passar umas às outras) e os vírus.",
        "contigs e o banco do geNomad",
        "por amostra, uma tabela de plasmídeos e uma de vírus, com score e genes de resistência",
        galaxy=("Map with minimap2", "Filter data on any column", "Join two Datasets"),
        tutorial="metaplasmidome_query",
        commands=("amplisentinel plasmids --run <CORRIDA>",
                  "amplisentinel plasmids <ARQUIVOS .paf> --min-coverage <PARTE> --min-mapq <QUALIDADE>"),
        choice="se a etapa roda, o score mínimo do geNomad, ou os dois limites do alinhamento",
        params=("run_virus_identification", "genomad_db", "genomad_min_score"),
        note="No nf-core/mag esta etapa só roda com run_virus_identification: true. O geNomad reconhece plasmídeos pelos genes e "
        "por uma rede neural. O tutorial do Galaxy faz diferente: alinha os contigs a um banco de plasmídeos já conhecidos e usa "
        "dois limites. plasmids lê os dois casos; com --gff, lista os genes que o banco registra em cada plasmídeo. Cada linha "
        "é um contig, não um plasmídeo inteiro: o que a montagem deixou em pedaços aparece em mais de uma linha.",
        files=("VirusIdentification/geNomad/*/*_summary/*_summary.tsv",),
    ),
    Step(
        "genomas", "pipeline", "Separação em genomas",
        "Agrupa contigs que parecem vir do mesmo organismo. Cada grupo é um MAG.",
        "contigs e as leituras alinhadas a eles",
        "um FASTA por genoma",
        qiime=("mosh assembly index-contigs", "mosh assembly map-reads", "mosh annotate bin-contigs-metabat"),
        galaxy=("Bowtie2", "MetaBAT2", "MaxBin2", "SemiBin", "CONCOCT", "COMEBin", "Binette", "DAS Tool"),
        tutorial="metagenomics-binning",
        choice="ferramentas e tamanho mínimo do contig",
        params=("binning_map_mode", "min_contig_size"),
        skip=("skip_binning",),
        files=("GenomeBinning/MetaBAT2/**/*.gz", "GenomeBinning/MaxBin2/**/*.gz", "GenomeBinning/CONCOCT/**/*.gz",
               "GenomeBinning/SemiBin2/**/*.gz", "GenomeBinning/COMEBin/**/*.gz", "GenomeBinning/MetaBinner/**/*.gz",
               "GenomeBinning/DASTool/**/*.gz"),
    ),
    Step(
        "mags", "pipeline", "Medida de cada genoma",
        "Mede quanto do genoma foi recuperado e quanto veio de outro organismo.",
        "genomas",
        "completude e contaminação por genoma",
        qiime=("mosh annotate evaluate-busco", "mosh annotate filter-mags"),
        galaxy=("CheckM", "dRep"),
        tutorial="metagenomics-binning",
        commands=("amplisentinel mags",),
        choice="ferramenta, e os limites para manter um genoma",
        params=("binqc_tool",),
        skip=("skip_binqc",),
        note="Os tutoriais MOSHPIT (mosh annotate dereplicate-mags) e do Galaxy (dRep) também juntam genomas repetidos, e o "
        "MOSHPIT estima a abundância de cada um. A documentação do nf-core/mag 5.0.0 não lista a etapa de juntar repetidos.",
        files=("GenomeBinning/bin_summary.tsv", "GenomeBinning/QC/*"),
    ),
    Step(
        "taxonomia", "pipeline", "Nome dos organismos",
        "Compara genomas com um banco de referência.",
        "genomas e o banco",
        "tabela genoma para linhagem",
        qiime=("mosh annotate classify-kraken2", "mosh annotate estimate-bracken", "mosh annotate classify-kaiju"),
        choice="qual banco e qual versão",
        params=("gtdb_db", "cat_db"),
        note="No tutorial MOSHPIT o nome pode ser dado às leituras, sem montagem, ou aos genomas. "
        "São dois caminhos, não duas etapas seguidas. O das leituras, que também é o do módulo 4 da trilha do Galaxy, está em "
        "amplisentinel steps --path profiling.",
        files=("Taxonomy/GTDB-Tk/gtdbtk_summary.tsv", "Taxonomy/CAT/*"),
    ),
    Step(
        "funcao", "pipeline", "Genes e funções",
        "Procura genes nos genomas e diz a função conhecida de cada um.",
        "genomas ou contigs e o banco de funções",
        "lista de genes e funções",
        qiime=("mosh annotate search-orthologs-diamond", "mosh annotate map-eggnog", "mosh annotate extract-annotations"),
        galaxy=("ABRicate",),
        tutorial="pathogen-detection-from-nanopore-foodborne-data",
        commands=("amplisentinel functional", "amplisentinel pathway-enrich"),
        choice="qual banco de funções",
        params=("metaeuk_db", "metaeuk_mmseqs_db"),
        skip=("skip_prokka",),
        files=("Annotation/Prokka/**/*", "Annotation/Prodigal/**/*", "Annotation/MetaEuk/**/*"),
    ),
    MEASURE_OTHER,
    STORE,
    Step(
        "analises", "estudo", "Análises do projeto",
        "Compara amostras e grupos a partir da tabela de organismos ou de funções.",
        "tabela de contagem e planilha",
        "tabelas em .amplisentinel/metrics/ e figuras",
        qiime=("mosh taxa barplot", "mosh diversity beta", "mosh tools export"),
        oma=("composition", "community_similarity", "differential_abundance"),
        commands=("amplisentinel alpha", "amplisentinel beta", "amplisentinel diff-abund", "amplisentinel figure",
                  "amplisentinel report"),
        choice="a pergunta, os grupos e o método",
        events=("mags_audited", "plasmids_recorded", "functional_recorded", "alpha_diversity_recorded", "beta_diversity_recorded",
                "diff_abund_recorded", "figure_recorded"),
        project=True,
    ),
)

# Programs of nf-core/taxprofiler that give a name to each read. Each one has a `run_<name>` parameter and a folder.
PROFILERS = ("kraken2", "metaphlan", "kaiju", "centrifuge", "krakenuniq", "motus", "ganon", "kmcp", "sylph", "melon",
             "metacache", "diamond", "malt")

PROFILING_PHASES = (
    BEFORE, DURING, AFTER,
    Phase("estudo", "Perguntas do estudo", "Trabalha com os relatórios de todas as amostras."),
)
PROFILING: tuple[Step, ...] = (
    SHEET,
    FILES,
    Step(
        "limpeza", "pipeline", "Qualidade e limpeza",
        "Mostra a qualidade e corta adaptadores e pontas de baixa confiança. Também pode tirar leituras repetitivas, como AAAAAAAA.",
        "FASTQ",
        "gráficos de qualidade e leituras limpas",
        qiime=("mosh demux summarize", "mosh cutadapt trim-paired"),
        galaxy=QUALITY_TOOLS,
        tutorial="quality-control",
        choice="se corta ou não, com qual ferramenta e com quais limites",
        params=("perform_shortread_qc", "shortread_qc_tool", "shortread_qc_minlength",
                "perform_shortread_complexityfilter", "perform_longread_qc"),
        skip=("skip_preprocessing_qc",),
        note="No nf-core/taxprofiler o corte só roda quando perform_shortread_qc ou perform_longread_qc está declarado. "
        "Sem eles saem só os gráficos de qualidade.",
        files=("fastqc/*/*", "falco/*/*", "fastp/*", "adapterremoval/*", "bbduk/*", "prinseqplusplus/*",
               "porechop/*", "porechop_abi/*", "filtlong/*", "nanoq/*"),
    ),
    Step(
        "hospedeiro", "pipeline", "Retirada do hospedeiro",
        "Tira as leituras que pertencem à pessoa, planta ou animal de onde veio a amostra.",
        "leituras limpas e o genoma do hospedeiro",
        "leituras sem hospedeiro",
        qiime=("mosh quality-control filter-reads", "mosh annotate filter-reads-pangenome"),
        galaxy=HOST_TOOLS,
        tutorial="pathogen-detection-from-nanopore-foodborne-data",
        choice="qual genoma de hospedeiro",
        params=("perform_shortread_hostremoval", "perform_longread_hostremoval", "hostremoval_reference"),
        note="No nf-core/taxprofiler esta etapa só roda quando perform_shortread_hostremoval ou "
        "perform_longread_hostremoval está declarado.",
        files=("bowtie2/align/*", "minimap2/align/*", "samtools/stats/*"),
    ),
    Step(
        "taxonomia", "pipeline", "Nome de cada leitura",
        "Compara cada leitura com um banco de referência e diz de qual organismo ela parece vir, sem montar genomas.",
        "leituras limpas e a lista de bancos",
        "um relatório por amostra, com quanto ficou em cada organismo",
        qiime=("mosh annotate classify-kraken2", "mosh annotate classify-kaiju"),
        galaxy=("Kraken2", "MetaPhlAn"),
        tutorial="taxonomic-profiling",
        choice="quais programas, qual banco e qual versão",
        params=("databases", *(f"run_{name}" for name in PROFILERS)),
        note="O Kraken2 compara pedaços da leitura com genomas inteiros e conta leituras. O MetaPhlAn procura só genes "
        "marcadores e entrega proporções. Os dois números não são a mesma medida. A lista de bancos é um CSV com as "
        "colunas tool, db_name, db_params e db_path, e o parâmetro databases diz onde ele está.",
        files=tuple(f"{name}/**/*" for name in PROFILERS),
    ),
    Step(
        "abundancia", "pipeline", "Estimativa por espécie",
        "O Kraken2 deixa no gênero, ou mais acima, a leitura que serve a várias espécies. O Bracken estima de qual "
        "espécie cada uma delas veio.",
        "relatórios do Kraken2",
        "tabela do Bracken e relatório corrigido, por amostra",
        qiime=("mosh annotate estimate-bracken",),
        galaxy=("Bracken",),
        tutorial="taxonomic-profiling",
        choice="o nível da estimativa e o tamanho da leitura, na coluna db_params da lista de bancos",
        params=("run_bracken", "bracken_save_intermediatekraken2"),
        note="No nf-core/taxprofiler o Bracken precisa de run_kraken2 também, e não roda em amostras de Nanopore "
        "(OXFORD_NANOPORE). Na coluna db_params, o que vem depois do ponto e vírgula é do Bracken. Com poucas leituras "
        "classificadas o Bracken para; o pipeline ignora esse erro e segue, e a amostra falta na tabela. O aviso aparece nesta "
        "página, e profile-table --run diz quais amostras ficaram sem relatório.",
        files=("bracken/**/*",),
    ),
    Step(
        "composicao", "pipeline", "Quem está em cada amostra",
        "Desenha a proporção de cada organismo em círculos, do domínio até a espécie.",
        "relatórios dos programas",
        "uma página HTML por programa e banco, para abrir no navegador",
        galaxy=("Krakentools: Convert kraken report file", "Krona pie chart", "Pavian", "Phinch Visualisation"),
        tutorial="taxonomic-profiling",
        params=("run_krona",),
        note="No nf-core/taxprofiler esta etapa só roda quando run_krona está declarado.",
        files=("krona/*.html",),
    ),
    Step(
        "padrao", "pipeline", "Tabela única por programa",
        "Junta os relatórios das amostras da corrida em uma tabela por programa e banco, com o número do organismo (taxid) na primeira coluna.",
        "relatórios dos programas",
        "uma tabela por programa e banco",
        galaxy=("Kraken-biom",),
        tutorial="taxonomic-profiling",
        params=("run_profile_standardisation", "standardisation_taxpasta_format", "taxpasta_taxonomy_dir",
                "taxpasta_add_name", "taxpasta_add_rank", "taxpasta_add_lineage"),
        note="No Kraken2 a linha 0 desta tabela são as leituras não classificadas: em alpha e beta ela conta como se fosse "
        "um organismo. A tabela também mistura níveis: a leitura que parou no gênero conta como gênero, ao lado das espécies "
        "dele. A tabela de um nível só vem de profile-table. Com taxpasta_add_name, taxpasta_add_rank ou "
        "taxpasta_add_lineage ela ganha colunas de texto, que alpha e beta recusam. No MetaPhlAn o número é a proporção "
        "multiplicada por um valor fixo, não uma contagem de leituras.",
        files=("taxpasta/*",),
    ),
    MEASURE_OTHER,
    STORE,
    Step(
        "tabela", "estudo", "Tabela do projeto em um nível",
        "Junta os relatórios de todas as amostras em uma tabela de um nível só e guarda a linhagem à parte.",
        "relatórios do Kraken2, do Bracken ou do MetaPhlAn, um por amostra, do pipeline ou baixados do Galaxy",
        "contagem (organismos x amostras), taxonomia e leituras por amostra em .amplisentinel/metrics/profile_table/",
        tutorial="diversity",
        oma=("agglomeration",),
        commands=("amplisentinel profile-table --run <CORRIDA> --db <BANCO> --rank <NÍVEL>",
                  "amplisentinel profile-table <RELATÓRIOS> --rank <NÍVEL>"),
        choice="qual nível (espécie, gênero, família...)",
        note="A leitura que parou acima do nível escolhido fica fora da tabela e é contada por amostra. Relatórios feitos "
        "com bancos diferentes são recusados quando o mesmo organismo aparece com duas linhagens. No MetaPhlAn a tabela é de "
        "porcentagens, então Chao1 e Fisher ficam vazios em alpha.",
        events=("profile_table_recorded",),
        project=True,
    ),
    Step(
        "diversidade", "estudo", "Diversidade",
        "Alfa: variedade dentro de uma amostra. Beta: diferença entre duas amostras.",
        "tabela do projeto em um nível",
        "índices por amostra, distâncias entre amostras e coordenadas da PCoA",
        qiime=("mosh diversity beta",),
        galaxy=("Krakentools: Calculate alpha diversity",
                "Krakentools: Calculate beta diversity (Bray-Curtis dissimilarity)"),
        tutorial="diversity",
        oma=("alpha_diversity", "community_similarity"),
        commands=("amplisentinel rarefaction-curve", "amplisentinel alpha --extra berger_parker inverse_simpson fisher_alpha",
                  "amplisentinel beta", "amplisentinel permdisp"),
        choice="quantas leituras por amostra e quais grupos são comparados",
        note="Com --depth 0, que não sorteia leituras, Shannon, Berger-Parker, Fisher e Bray-Curtis são as mesmas contas do "
        "Krakentools. O Simpson é outra: aqui 1 - soma de p², no Krakentools 1 - soma de n(n-1)/N(N-1). beta precisa de pelo menos 3 amostras; o "
        "tutorial do Galaxy usa 2.",
        events=("rarefaction_curve_recorded", "alpha_diversity_recorded", "beta_diversity_recorded", "permdisp_metrics"),
        project=True,
    ),
    Step(
        "analises", "estudo", "Análises do projeto",
        "Compara grupos organismo por organismo e desenha as figuras.",
        "tabela do projeto, taxonomia e planilha",
        "tabelas em .amplisentinel/metrics/ e figuras",
        qiime=("mosh taxa barplot", "mosh tools export"),
        oma=("composition", "differential_abundance", "differential_prevalence"),
        commands=("amplisentinel collapse-taxa", "amplisentinel between", "amplisentinel diff-abund",
                  "amplisentinel diff-prevalence", "amplisentinel figure", "amplisentinel report"),
        choice="a pergunta, os grupos e o método",
        events=("taxa_collapsed", "between_metrics", "diff_abund_recorded", "diff_prevalence_recorded", "figure_recorded"),
        project=True,
    ),
)

METATRANSCRIPTOME_PHASES = (
    BEFORE, DURING, AFTER,
    Phase("estudo", "Perguntas do estudo", "Trabalha com as tabelas de genes ou de funções de todas as amostras."),
)
METATRANSCRIPTOME: tuple[Step, ...] = (
    SHEET,
    FILES,
    Step(
        "limpeza", "pipeline", "Qualidade e limpeza",
        "Mostra a qualidade e corta adaptadores e pontas de baixa confiança.",
        "FASTQ",
        "gráficos de qualidade e leituras limpas",
        galaxy=("FastQC", "Cutadapt", "MultiQC"),
        tutorial="metatranscriptomics",
        choice="se corta ou não",
        params=("skip_trimming", "trim_nextseq"),
        skip=("skip_fastqc",),
        files=("trimgalore/**/*",),
    ),
    Step(
        "ribossomo", "pipeline", "Retirada do RNA ribossômico",
        "Tira as leituras de RNA ribossômico (rRNA). Ele é a maior parte do RNA de uma célula e não mostra quais genes estavam em uso.",
        "leituras limpas e um FASTA com as sequências a retirar",
        "leituras sem as sequências desse FASTA",
        galaxy=("Filter with SortMeRNA",),
        tutorial="metatranscriptomics",
        choice="qual FASTA de sequências a retirar",
        params=("sequence_filter",),
        note="No nf-core/metatdenovo esta etapa só roda quando sequence_filter está declarado, com o programa BBDuk.",
        files=("bbmap/bbduk/*",),
    ),
    Step(
        "montagem", "pipeline", "Montagem",
        "Emenda leituras curtas de todas as amostras juntas em trechos longos, chamados contigs, e mede os contigs.",
        "leituras sem rRNA",
        "contigs e relatório QUAST",
        choice="montador",
        params=("assembler", "min_contig_length", "bbnorm", "user_assembly"),
        note="É a maior diferença para o tutorial do Galaxy, que não monta: lá o MetaPhlAn e o HUMAnN leem as leituras "
        "direto e comparam com bancos de genes conhecidos. Aqui os genes saem das próprias amostras.",
        files=("megahit/*", "spades/*", "quast/*.tsv"),
    ),
    Step(
        "genes", "pipeline", "Genes e contagem",
        "Procura genes nos contigs e conta quantas leituras de cada amostra caem em cada gene.",
        "contigs e leituras sem rRNA",
        "tabela de contagem: uma linha por gene e amostra",
        choice="programa que procura os genes",
        params=("orf_caller", "bbmap_minid", "skip_protein_consolidation"),
        files=("summary_tables/*.counts.tsv.gz", "featurecounts/*"),
    ),
    Step(
        "funcao", "pipeline", "Funções",
        "Compara cada gene com bancos de funções e diz a função conhecida de cada um.",
        "genes e os bancos",
        "tabelas gene para função",
        galaxy=("HUMAnN", "Regroup HUMAnN table features", "Rename features of a HUMAnN generated table"),
        tutorial="metatranscriptomics",
        choice="quais bancos",
        params=("skip_eggnog", "skip_kofamscan", "skip_dbcan", "skip_interproscan"),
        note="No nf-core/metatdenovo os quatro bancos já vêm ligados e são baixados na primeira vez.",
        files=("summary_tables/*.emapper.tsv.gz", "summary_tables/*.kofamscan*.tsv.gz", "summary_tables/*.dbcan.tsv.gz",
               "summary_tables/*.interproscan.tsv.gz", "summary_tables/*.prokka-annotations.tsv.gz"),
    ),
    Step(
        "taxonomia", "pipeline", "De quem são os genes",
        "Compara cada gene com um banco de referência e diz de qual organismo ele parece vir.",
        "genes e o banco",
        "tabela gene para linhagem",
        galaxy=("MetaPhlAn", "Krona pie chart", "GraPhlAn"),
        tutorial="metatranscriptomics",
        choice="qual banco e qual versão",
        params=("diamond_dbs", "eukulele_db", "skip_eukulele"),
        files=("summary_tables/*.taxonomy.tsv.gz", "summary_tables/*.taxonomy-taxdump.tsv.gz"),
    ),
    MEASURE_OTHER,
    STORE,
    Step(
        "tabela", "estudo", "Tabela de funções do projeto",
        "Soma as leituras dos genes que têm a mesma função, em uma tabela com todas as amostras, e procura nela os genes de interesse.",
        "contagem e função de cada gene (nf-core/metatdenovo), ou tabelas do HUMAnN rodado no Galaxy",
        "funções x amostras em .amplisentinel/metrics/",
        galaxy=("Split a HUMAnN table", "Renormalize a HUMAnN generated table"),
        tutorial="metatranscriptomics",
        commands=("amplisentinel functional --mode metatdenovo --table <CONTAGEM> --annotation <FUNÇÕES> --by <COLUNA>",
                  "amplisentinel functional --mode humann --table <TABELAS>", "amplisentinel pathway-enrich"),
        choice="qual banco de funções dá o nome, se entram genes abaixo do limite do KO, como contar um gene com várias funções, e a lista de genes de interesse",
        note="No nf-core/metatdenovo a contagem está em summary_tables/*.counts.tsv.gz e a função em outra tabela, como "
        "*.kofamscan-uniq.tsv.gz (coluna ko). Com a tabela de taxonomia e a coluna genus, o mesmo comando soma por "
        "organismo. No HUMAnN, UNMAPPED, UNGROUPED e UNINTEGRATED não são funções. Nos dois casos, "
        "o que não tem função conhecida fica fora da tabela e a parte dele é mostrada. A tabela do KofamScan guarda também "
        "genes com score abaixo do limite do próprio KO (thrshld). O comando mostra a parte deles; --above-threshold os deixa fora. "
        "Um gene pode ter mais de uma função, como no eggNOG e no InterProScan: com --each-name ele conta em cada uma, e a soma da "
        "tabela passa do número de leituras.",
        events=("functional_recorded",),
        project=True,
    ),
    Step(
        "analises", "estudo", "Análises do projeto",
        "Compara amostras e grupos, função por função ou organismo por organismo.",
        "tabela de funções e planilha",
        "tabelas em .amplisentinel/metrics/ e figuras",
        oma=("community_similarity", "differential_abundance"),
        commands=("amplisentinel beta", "amplisentinel between", "amplisentinel diff-abund", "amplisentinel figure",
                  "amplisentinel report"),
        choice="a pergunta, os grupos e o método",
        note="Muito RNA de um gene pode vir de um gene mais usado ou de um organismo mais numeroso. O RNA sozinho não separa "
        "os dois; o DNA das mesmas amostras separa.",
        events=("beta_diversity_recorded", "between_metrics", "diff_abund_recorded", "figure_recorded"),
        project=True,
    ),
)

OTHER_PHASES = (
    BEFORE,
    Phase("pipeline", DURING.title, "Um comando só, com todas as etapas internas do pipeline.", DURING.command),
    AFTER,
)
OTHER: tuple[Step, ...] = (
    SHEET,
    FILES,
    Step(
        "rodar", "pipeline", "Pipeline declarado",
        "Roda o pipeline escolhido em config/runs.yaml. As etapas internas estão na documentação dele.",
        "FASTQ conferidos e os parâmetros declarados",
        "resultados em runs/<CORRIDA>/results/",
        choice="pipeline, versão e parâmetros",
        events=("run_completed",),
    ),
    MEASURE_OTHER,
    STORE,
)


@dataclass(frozen=True)
class Route:
    id: str
    title: str
    phases: tuple[Phase, ...]
    steps: tuple[Step, ...]


PATHS: dict[str, Route] = {
    "amplicon": Route("amplicon", "Amplicon (16S, ITS, 18S), com nf-core/ampliseq", AMPLICON_PHASES, AMPLICON),
    "metagenome": Route("metagenome", "Metagenoma (DNA inteiro), com nf-core/mag", METAGENOME_PHASES, METAGENOME),
    "profiling": Route("profiling", "Metagenoma sem montagem (nome direto nas leituras), com nf-core/taxprofiler",
                       PROFILING_PHASES, PROFILING),
    "metatranscriptome": Route("metatranscriptome", "Metatranscriptoma (RNA da comunidade), com nf-core/metatdenovo",
                               METATRANSCRIPTOME_PHASES, METATRANSCRIPTOME),
    "other": Route("other", "Outro pipeline declarado em config/runs.yaml", OTHER_PHASES, OTHER),
}


def path_of(rc: RunConfig | None) -> str:
    if rc is None or rc.pipeline.name == AMPLISEQ:
        return "amplicon"
    return {MAG: "metagenome", TAXPROFILER: "profiling", METATDENOVO: "metatranscriptome"}.get(rc.pipeline.name, "other")


def _declared(rc: RunConfig, step: Step) -> dict[str, Any]:
    """Value of every researcher choice of this step in runs.yaml. None means not declared."""
    values: dict[str, Any] = {}
    for name in step.fields:
        if name.startswith("primers."):
            values[name] = getattr(rc.primers, name.split(".")[1])
        else:
            value = getattr(rc, name)
            values[name] = list(value) or None if isinstance(value, tuple) else value
    for name in (*step.params, *step.skip):
        values[f"pipeline.params.{name}"] = rc.pipeline.params.get(name)
    return values


def _event_record(entry: dict) -> dict:
    data = entry.get("data") or {}
    rec = {"kind": "ledger", "event": entry.get("event"), "ts": entry.get("ts"), "hash": entry.get("hash")}
    if isinstance(data.get("result"), str):
        rec["result"] = data["result"]
    return rec


def _file_records(results: Path, patterns: tuple[str, ...], root: Path) -> list[dict]:
    records = []
    for pattern in patterns:
        found = sorted(p for p in results.glob(pattern) if p.is_file())
        if found:
            records.append({"kind": "file", "path": found[0].relative_to(root).as_posix(), "count": len(found)})
    return records


# Commands that show any table, so their record does not tell which step it was.
ANY_STEP = {"metadata tabulate"}
# QIIME 2 commands that belong to a step and are not in the text of the step.
MORE_QIIME = {
    "arquivos": ("demux emp-paired", "demux subsample-single", "demux subsample-paired",
                 "cutadapt demux-single", "cutadapt demux-paired"),
    "primers": ("cutadapt trim-single",),
    "asv": ("dada2 denoise-pyro", "dada2 denoise-ccs", "deblur denoise-other"),
    "taxonomia": ("feature-classifier classify-consensus-blast", "feature-classifier classify-consensus-vsearch",
                  "feature-classifier classify-hybrid-vsearch-sklearn"),
    "filtros": ("feature-table filter-seqs", "taxa filter-seqs"),
    "arvore": ("phylogeny align-to-tree-mafft-iqtree", "phylogeny align-to-tree-mafft-raxml", "phylogeny fasttree",
               "phylogeny iqtree", "phylogeny raxml", "phylogeny midpoint-root"),
    "profundidade": ("feature-table rarefy",),
    "diversidade": ("diversity core-metrics", "diversity alpha", "diversity beta", "diversity alpha-phylogenetic",
                    "diversity beta-phylogenetic"),
    "diferencas": ("composition ancombc", "composition ancombc2"),
}


def _qiime_steps(path: str) -> dict[str, str]:
    """{QIIME 2 command: step id}. A command written in two steps belongs to none."""
    found: dict[str, set[str]] = {}
    for step in PATHS[path].steps:
        if step.id == MEASURE.id:  # these numbers come from `measure`, not from QIIME 2
            continue
        for command in [c.split(" ", 1)[1] for c in step.qiime] + list(MORE_QIIME.get(step.id, ())):
            found.setdefault(command, set()).add(step.id)
    return {command: next(iter(ids)) for command, ids in found.items() if len(ids) == 1 and command not in ANY_STEP}


def step_of_command(path: str, command: str) -> str | None:
    """Step of one command recorded in a QIIME 2 file, such as `dada2 denoise-paired`."""
    if command.startswith("tools import"):
        sequences = "SampleData[" in command or " EMP" in command or "MultiplexedSingle" in command \
            or "MultiplexedPaired" in command
        command = "tools import" if sequences else command
    return _qiime_steps(path).get(command)


def _qiime_records(files: list[dict], path: str) -> dict[str, list[dict]]:
    """{step id: records} from the QIIME 2 files that `watch` listed for one run."""
    out: dict[str, dict[str, dict]] = {}
    own = [(f["qiime2"]["made_by"], f, True) for f in files if f["qiime2"]["made_by"]]
    used = [(c, f, False) for f in files for c in f["qiime2"]["history"]]
    for command, f, is_own in own + used:
        step = step_of_command(path, command)
        if step is None:
            continue
        rec = out.setdefault(step, {}).get(command)
        if rec is None:
            out[step][command] = {"kind": "qiime2", "command": command, "path": f["path"], "count": 1,
                                  "uuid": f["qiime2"]["uuid"] if is_own else None, "in_history": not is_own}
        elif rec["in_history"] is not is_own:
            continue
        else:
            rec["count"] += 1
    return {step: [recs[c] for c in sorted(recs)] for step, recs in out.items()}


def _run_status(ws: Workspace, run: str, rc: RunConfig, step: Step, last: dict[str, dict], state: str,
                amplicon_runs: int, seen: list[dict]) -> tuple[str, list[dict]]:
    records = [_event_record(last[name]) for name in step.events if name in last] + seen
    if step.id == "juntar" and amplicon_runs < 2 and not records:
        return NOT_APPLICABLE, []
    if step.id == "planilha" and rc.metadata:
        path = ws.root / rc.metadata
        if path.is_file():
            records.append({"kind": "file", "path": rc.metadata, "count": 1})
    records += _file_records(ws.root / "runs" / run / "results", step.files, ws.root)
    if state == BLOCKED and any(r.get("result") == BLOCKED for r in records):
        return BLOCKED, records
    if records:
        return RECORDED, records
    if any(rc.pipeline.params.get(name) is True for name in step.skip):
        return SKIPPED, []
    return NOT_RECORDED, []


def _last_events(entries: list[dict], run: str) -> tuple[dict[str, dict], dict[str, dict]]:
    """Last event of each name: the ones of this run, and the ones of the whole project."""
    own: dict[str, dict] = {}
    project: dict[str, dict] = {}
    for e in entries:
        name = str(e.get("event"))
        project[name] = e
        if (e.get("data") or {}).get("run") == run:
            own[name] = e
    return own, project


def galaxy_tutorial(name: str) -> dict[str, str]:
    title, topic = GALAXY_TUTORIALS[name]
    return {"title": title, "url": f"{GALAXY}topics/{topic}/tutorials/{name}/tutorial.html"}


def _step_dict(number: int, step: Step) -> dict[str, Any]:
    return {
        "number": number,
        "id": step.id,
        "phase": step.phase,
        "title": step.title,
        "does": step.does,
        "receives": step.receives,
        "produces": step.produces,
        "researcher_choice": step.choice or None,
        "note": step.note or None,
        "qiime2_commands": list(step.qiime),
        "galaxy_tools": list(step.galaxy),
        "galaxy_tutorial": galaxy_tutorial(step.tutorial) if step.tutorial else None,
        "oma_chapters": [oma_book.chapter(page) for page in step.oma],
        "amplisentinel_commands": list(step.commands),
        "scope": "project" if step.project else "run",
    }


def steps_map(path: str = "amplicon") -> dict[str, Any]:
    """The ordered steps of one path, without the data of any run."""
    if path not in PATHS:
        raise QueryError(f"caminho desconhecido: {path} (aceitos: {', '.join(PATHS)})")
    p = PATHS[path]
    return {
        "path": p.id,
        "title": p.title,
        "phases": [{"id": f.id, "title": f.title, "text": f.text, "command": f.command or None} for f in p.phases],
        "steps": [_step_dict(n, s) for n, s in enumerate(p.steps, start=1)],
    }


def steps_report(ws: Workspace, run: str | None = None, path: str | None = None) -> dict[str, Any]:
    """The map, and for a run what is declared in runs.yaml and what is on record."""
    if run is None:
        paths = [path] if path else sorted({path_of(rc) for rc in ws.runs().values()}) or ["amplicon"]
        return {
            "workspace": ws.name,
            "run": None,
            "maps": [steps_map(p) for p in paths],
            "source": _source(ws.runs_file),
        }
    _check_run(ws, run)
    configured = ws.runs()
    if run not in configured:
        raise QueryError(f"corrida {run} não está em config/runs.yaml")
    rc = configured[run]
    own_path = path_of(rc)
    if path and path != own_path:
        raise QueryError(f"corrida {run} segue o caminho {own_path} (pipeline {rc.pipeline.name})")
    state = ws.state.get(run)
    entries = ws.ledger.entries()
    own, project = _last_events(entries, run)
    amplicon_runs = sum(1 for r in configured.values() if r.pipeline.is_ampliseq)
    data = steps_map(own_path)
    watched = [f for f in load_inventory(ws) if f["run"] == run and f.get("qiime2")]
    seen = _qiime_records(watched, own_path)
    for item, step in zip(data["steps"], PATHS[own_path].steps, strict=True):
        status, records = _run_status(ws, run, rc, step, project if step.project else own, state, amplicon_runs,
                                      seen.get(step.id, []))
        item["status"] = status
        item["records"] = records
        item["declared"] = _declared(rc, step)
    notices = pipeline_warnings(ws.root / "runs" / run)
    failures = pipeline_errors(ws.root / "runs" / run)
    data.update({
        "workspace": ws.name,
        "run": run,
        "state": state,
        "state_meaning": STATE_MEANING.get(state),
        "pipeline": rc.pipeline.name,
        "pipeline_run": _event_record(own["run_completed"]) if "run_completed" in own else None,
        "processes_completed": sorted({
            str((e.get("data") or {}).get("process")) for e in entries
            if e.get("event") == "process_completed" and (e.get("data") or {}).get("run") == run
        }),
        "pipeline_warnings": notices["messages"],
        "pipeline_errors": failures["messages"],
        "sources": [_source(ws.runs_file), _source(ws.ledger.path)]
        + ([_source(Path(notices["source"]["path"]))] if notices["messages"] or failures["messages"] else [])
        + ([_source(inventory_path(ws))] if watched else []),
    })
    return data


def find_step(data: dict[str, Any], key: str) -> dict[str, Any]:
    for item in data["steps"]:
        if key in (str(item["number"]), item["id"]):
            return item
    accepted = ", ".join(f"{s['number']}={s['id']}" for s in data["steps"])
    raise QueryError(f"etapa desconhecida: {key} (aceitas: {accepted})")


def _with_run(text: str, run: str | None) -> str:
    return text.replace("<CORRIDA>", run) if run else text


def value_text(value: Any) -> str:
    if value is None:
        return "não declarado"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return ", ".join(str(v) for v in value)
    return str(value)


def record_text(rec: dict) -> str:
    if rec["kind"] == "ledger":
        result = f", resultado {rec['result']}" if rec.get("result") else ""
        return f"ledger {rec['event']} em {rec['ts']}{result} (hash {str(rec['hash'])[:12]})"
    more = f" (e mais {rec['count'] - 1})" if rec["count"] > 1 else ""
    if rec["kind"] == "qiime2":
        where = "histórico de" if rec["in_history"] else "arquivo"
        return f"QIIME 2 {rec['command']}: {where} {rec['path']}{more}"
    return f"arquivo {rec['path']}{more}"


def warning_lines(messages: list[dict[str, str]], indent: str = "") -> list[str]:
    out = []
    for message in messages:
        first, *rest = message["text"].splitlines()
        out += [f"{indent}{message['at']}  {first}"] + [f"{indent}          {line}".rstrip() for line in rest]
    return out


def render_map(data: dict[str, Any]) -> str:
    """One line per step, grouped by phase. `*` marks a choice of the researcher."""
    run = data.get("run")
    out = [f"caminho: {data['title']}"]
    if run:
        out.append(f"corrida: {run}   estado: {data['state']} ({data['state_meaning']})")
    width = max(len(s["title"]) for s in data["steps"])
    for phase in data["phases"]:
        out += ["", phase["title"].upper()]
        if phase["command"]:
            out.append(f"  comando: {_with_run(phase['command'], run)}")
            if data.get("pipeline_run"):
                out.append(f"  última execução: {record_text(data['pipeline_run'])}")
        out.append(f"  {phase['text']}")
        for s in (x for x in data["steps"] if x["phase"] == phase["id"]):
            mark = "*" if s["researcher_choice"] else " "
            tail = f"[{s['status']}]" if run else (s["researcher_choice"] or "")
            out.append(f"  {s['number']:>2} {mark} {s['title'].ljust(width)}  {tail}".rstrip())
        if phase["id"] == "pipeline":
            for title, key in ((ERRORS_TITLE, "pipeline_errors"), (WARNINGS_TITLE, "pipeline_warnings")):
                if data.get(key):
                    out.append(f"  {title}:")
                    out += warning_lines(data[key], "    ")
    out += ["", f"* = tem uma escolha sua. Detalhe de uma etapa: amplisentinel steps {run or '--path ' + data['path']} --step <número ou nome>"]
    if run:
        out.append(RECORDED_MEANING)
        out += [f"fonte: {s['path']}" + (f" (sha256 {s['sha256'][:12]})" if s.get("sha256") else "")
                for s in data["sources"]]
    return "\n".join(out)


def render_step(data: dict[str, Any], item: dict[str, Any]) -> str:
    run = data.get("run")
    out = [
        f"etapa {item['number']} de {len(data['steps'])}: {item['title']} ({item['id']})",
        f"o que faz: {item['does']}",
        f"recebe: {item['receives']}",
        f"entrega: {_with_run(item['produces'], run)}",
    ]
    if item["researcher_choice"]:
        out.append(f"escolha sua: {item['researcher_choice']}")
    if item["note"]:
        out.append(f"onde confunde: {item['note']}")
    if item["phase"] == "pipeline":
        out.append(f"quem faz: o pipeline, dentro de {_with_run(DURING.command, run)}")
    if item["amplisentinel_commands"]:
        label = "comandos avulsos" if item["phase"] == "pipeline" else "comandos"
        out += [f"{label}:"] + [f"  {_with_run(c, run)}" for c in item["amplisentinel_commands"]]
    if item["qiime2_commands"]:
        out += ["no QIIME 2:"] + [f"  {c}" for c in item["qiime2_commands"]]
    if item["galaxy_tools"]:
        out += ["no Galaxy:"] + [f"  {c}" for c in item["galaxy_tools"]]
    if item["galaxy_tutorial"]:
        out += [f"tutorial do Galaxy: {item['galaxy_tutorial']['title']}", f"  {item['galaxy_tutorial']['url']}"]
    if item["oma_chapters"]:
        out += ["no R, no livro OMA:"]
        for c in item["oma_chapters"]:
            out += [f"  cap. {c['chapter']}, {c['title']}: {', '.join(c['functions'])}", f"    {c['url']}"]
    if run:
        if item["declared"]:
            out += ["em config/runs.yaml:"] + [f"  {k}: {value_text(v)}" for k, v in item["declared"].items()]
        out.append(f"registro: {item['status']}")
        out += [f"  {record_text(r)}" for r in item["records"]]
    return "\n".join(out)


def _galaxy_cell(item: dict[str, Any]) -> str:
    tutorial = item["galaxy_tutorial"]
    link = [f"[tutorial]({tutorial['url']})"] if tutorial else []
    return "<br>".join(item["galaxy_tools"] + link)


def _pathway_markdown() -> list[str]:
    """The modules of the Galaxy pathway, and the steps here that use the tutorials of each one."""
    out = [
        "", "## Trilha de metagenômica do Galaxy", "",
        (f"Onde cada módulo da trilha [Metagenomics data processing and analysis for microbiome]({GALAXY_PATHWAY}), da "
         "Galaxy Training Network (CC BY 4.0), aparece nas etapas acima. No Galaxy as ferramentas rodam pelo navegador; "
         "aqui um pipeline roda todas, neste computador, e a execução fica registrada no ledger."),
        "", "| Módulo | Tutoriais | Etapas aqui |", "|---|---|---|",
    ]
    for module, names, without in GALAXY_MODULES:
        links = [galaxy_tutorial(n) for n in names]
        here = []
        for key, route in PATHS.items():
            ids = [f"`{s.id}`" for s in route.steps if s.tutorial in names]
            if ids:
                here.append(f"{key}: {', '.join(ids)}")
        out.append(f"| {module} | " + "<br>".join(f"[{x['title']}]({x['url']})" for x in links)
                   + f" | {'<br>'.join(here) or without} |")
    return out


def render_markdown() -> str:
    """docs/etapas.md. tests/test_steps.py fails when the file differs from this text."""
    out = [
        "# As etapas, em ordem",
        "",
        "Este arquivo é gerado por `amplisentinel steps --format md`. Os textos ficam em `amplisentinel/steps.py`.",
        "",
        ("Para ver em que ponto uma corrida está: `amplisentinel steps <CORRIDA>`. "
         "Para o detalhe de uma etapa: `amplisentinel steps <CORRIDA> --step asv`."),
        "",
        "No QIIME 2, `.qza` guarda dados e `.qzv` guarda um gráfico ou relatório para abrir em <https://view.qiime2.org>.",
    ]
    for key in PATHS:
        data = steps_map(key)
        out += ["", f"## {data['title']}"]
        for phase in data["phases"]:
            text = phase["text"].replace("As escolhas marcadas com *", "As escolhas da pesquisadora")
            out += ["", f"### {phase['title']}", "", text]
            if phase["command"]:
                out += ["", f"Comando: `{phase['command']}`"]
            steps = [x for x in data["steps"] if x["phase"] == phase["id"]]
            galaxy = any(s["galaxy_tutorial"] for s in steps)  # no empty column where the pathway has no step
            out += ["", "| Nº | Etapa | O que faz | Entrega | Escolha da pesquisadora | No QIIME 2 |" + " No Galaxy |" * galaxy,
                    "|---|---|---|---|---|---|" + "---|" * galaxy]
            for s in steps:
                qiime = "<br>".join(f"`{c}`" for c in s["qiime2_commands"])
                out.append(f"| {s['number']} | {s['title']} (`{s['id']}`) | {s['does']} | {s['produces']} | "
                           f"{s['researcher_choice'] or ''} | {qiime} |" + f" {_galaxy_cell(s)} |" * galaxy)
        notes = [s for s in data["steps"] if s["note"]]
        if notes and key != "other":
            out += ["", "Onde confunde:", ""]
            out += [f"- **{s['title']}:** {s['note']}" for s in notes]
    out += _pathway_markdown()
    out += oma_book.markdown({
        page: [f"{key}: {', '.join(ids)}" for key, route in PATHS.items()
               if (ids := [f"`{s.id}`" for s in route.steps if page in s.oma])]
        for page in oma_book.CHAPTERS})
    return "\n".join(out) + "\n"


"""Help text for CLI options that were declared without ``help=``.

``fill_missing_help`` walks every subcommand of the ``amplisentinel`` parser
and fills an empty ``help`` from the tables below, then appends the accepted
values and the default value. Texts only describe what an option is. They
never suggest a value (CLAUDE.md: data, not opinions).

Lookup order: ``(command, option)`` in ``COMMAND_OPTION_HELP``, then
``option`` in ``OPTION_HELP``. An option found in neither keeps an empty help,
and ``tests/test_cli_help_docs.py`` fails, so new options must be described.
"""

from __future__ import annotations

import argparse
import shutil
import textwrap

# Order and grouping of `amplisentinel --help`. Groups follow the order of the work.
# tests/test_steps.py fails when a command is missing here or listed twice.
COMMAND_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Onde estou", ("steps", "status", "watch", "ui", "report", "show", "verify", "doctor")),
    ("1. Antes de rodar: projeto, planilha e arquivos",
     ("new", "init", "inventory", "validate-metadata", "metadata-reconcile", "confounders", "power", "fetch",
      "qc-profile", "primers", "region-compat", "refdb")),
    ("2. Rodar o pipeline", ("run", "listen")),
    ("3. Depois de rodar: medir, decidir e guardar",
     ("measure", "decontam", "decide", "move", "publish", "clean", "merge")),
    ("4. Conferir tabela, sequências e nomes",
     ("seq-qc", "asv-search", "taxonomy-check", "profile-table", "collapse-taxa", "decontam-py", "outlier-audit", "batch-audit")),
    ("5. Diversidade",
     ("rarefaction-curve", "richness-extrap", "alpha", "alpha-lmm", "beta", "phylo", "between", "permdisp",
      "core-microbiome", "community-types", "niche-audit", "assembly")),
    ("6. Diferenças entre grupos",
     ("clr", "diff-abund", "aldex", "maaslin", "diff-prevalence", "da-consensus", "indval", "meta-effect", "sensitivity")),
    ("7. Ambiente, tempo e redes",
     ("db-rda", "varpart", "procrustes", "mantel", "env-gradient", "longitudinal", "temporal-dynamics",
      "source-track", "cooccurrence", "cooccurrence-compare")),
    ("8. Função, genomas e aprendizado de máquina",
     ("functional", "pathway-enrich", "mags", "plasmids", "folds", "train", "ml-audit", "biomarker-eval")),
    ("9. Figuras, exportação e submissão",
     ("figure", "export", "bio-export", "biom-convert", "qza-export", "export-r-script", "mixs-export",
      "submission-prep", "submission-verify", "bundle")),
    ("Servidores e outros projetos", ("mcp", "serve-all", "launchd", "workspace-compare")),
)


class GroupedParser(argparse.ArgumentParser):
    """Main parser whose help lists the commands by stage of the work, not in one flat list."""

    def format_help(self) -> str:
        sub = next((a for a in self._actions if isinstance(a, argparse._SubParsersAction)), None)
        if sub is None:
            return super().format_help()
        texts = {a.dest: (a.help or "") % {"prog": self.prog} for a in sub._choices_actions}
        width = max(60, min(shutil.get_terminal_size((100, 24)).columns, 120))
        pad = 2 + max(len(n) for n in texts) + 2
        out = [f"uso: {self.prog} [-w PASTA] <comando> [opções]", ""]
        for action in self._actions:
            if action.option_strings:
                names = ", ".join(action.option_strings)
                out.append(textwrap.fill(action.help or "", width, initial_indent=f"  {names}".ljust(pad + 6),
                                         subsequent_indent=" " * (pad + 6)))
        out += ["", "As etapas em ordem, com o que já foi feito: amplisentinel steps [CORRIDA]",
                "Opções de um comando: amplisentinel <comando> --help"]
        for title, names in COMMAND_GROUPS:
            out += ["", title]
            out += [textwrap.fill(texts[n], width, initial_indent=f"  {n}".ljust(pad), subsequent_indent=" " * pad)
                    for n in names if n in texts]
        listed = {n for _, names in COMMAND_GROUPS for n in names}
        out += [f"  {n}" for n in texts if n not in listed]
        return "\n".join(out) + "\n"


OPTION_HELP: dict[str, str] = {
    # Inputs shared by many commands
    "--table": "tabela de contagens (TSV/CSV, BIOM ou .qza FeatureTable)",
    "--metadata": "arquivo de metadados das amostras (TSV, primeira coluna = id da amostra)",
    "--matrix": "matriz de distâncias quadrada em TSV (rótulos na primeira linha e na primeira coluna)",
    "--taxonomy": "tabela de taxonomia (TSV com id da feature e linhagem)",
    "--samples-as-rows": "lê a tabela com amostras nas linhas e features nas colunas",
    "--allow-proportions": "aceita valores não inteiros (proporções) na tabela",
    "--prefix": "prefixo dos arquivos gravados em .amplisentinel/metrics (letras, dígitos, '.', '_' e '-')",
    "--seed": "semente do gerador aleatório; fica gravada nas saídas e no ledger",
    "--permutations": "número de permutações do teste",
    "--iterations": "número de repetições da rarefação",
    "--bootstraps": "número de réplicas bootstrap",
    "--bootstrap-reps": "número de réplicas bootstrap",
    "--replicates": "número de réplicas simuladas por ponto da curva",
    "--rarefaction-iterations": "número de repetições de rarefação por profundidade",
    # Metadata columns
    "--group-col": "coluna dos metadados com o grupo de cada amostra",
    "--study-col": "coluna dos metadados com o estudo de cada amostra",
    "--sample-col": "coluna dos metadados com o id da amostra (padrão: primeira coluna)",
    "--strata-col": "coluna dos metadados usada como estrato das permutações",
    "--target-col": "coluna dos metadados com a variável alvo",
    "--diagnosis-col": "coluna dos metadados com o diagnóstico",
    "--key-col": "coluna dos metadados usada para cruzar com a tabela do ENA",
    "--marker-col": "coluna dos metadados com o marcador (ex.: 16S, ITS)",
    "--y-true-col": "coluna com o rótulo observado (0/1)",
    "--y-prob-col": "coluna com a probabilidade prevista",
    "--feature-col": "coluna com o id da feature",
    "--score-col": "coluna com o escore por feature",
    "--q-col": "coluna com o valor q por feature",
    "--group-a": "primeiro nível de grupo comparado",
    "--group-b": "segundo nível de grupo comparado",
    "--reference": "nível de referência do grupo",
    "--target-level": "nível do grupo comparado com a referência",
    "--source-value": "valor da coluna de papel que marca amostras fonte",
    "--sink-value": "valor da coluna de papel que marca amostras destino",
    # Numeric parameters
    "--pseudocount": "valor somado às contagens antes do log",
    "--dirichlet-prior": "parâmetro prévio somado às contagens no sorteio de Dirichlet",
    "--mc-samples": "número de instâncias Monte Carlo de Dirichlet-CLR",
    "--denom": "conjunto de features usado como denominador log-razão (all ou iqlr)",
    "--primary-test": "teste gravado nas colunas principais p_value/q_value",
    "--kw": "calcula também Kruskal-Wallis e ANOVA F multigrupo (requer >= 3 grupos)",
    "--fixed-effects": "colunas de efeitos fixos separadas por vírgula",
    "--random-effect": "coluna de efeito aleatório (intercepto por estudo/grupo via REML)",
    "--normalization": "normalização aplicada após o filtro de prevalência",
    "--transform": "transformação aplicada após a normalização",
    "--min-abundance": "piso de abundância usado na contagem de prevalência",
    "--min-variance": "variância mínima após transformação para incluir a feature no modelo",
    "--no-standardize": "mantém covariáveis numéricas sem padronização z-score",
    "--references": "nível de referência explícito no formato coluna=nível (pode repetir)",
    "--numeric-effects": "colunas de efeitos fixos tratadas explicitamente como numéricas (separadas por vírgula)",
    "--zero-method": "tratamento de zeros antes da transformação CLR",
    "--min-prevalence": "fração mínima de amostras em que a feature aparece para entrar na análise",
    "--min-total-reads": "soma mínima de leituras por amostra para entrar na análise",
    "--alpha": "nível alfa usado para contar valores p/q abaixo dele",
    "--da-alpha": "nível alfa usado para contar features de abundância diferencial",
    "--da-method": "método de abundância diferencial usado em cada célula da matriz",
    "--max-fdr": "valor q máximo de uma aresta para entrar na rede",
    "--min-abs-corr": "correlação absoluta mínima de uma aresta para entrar na rede",
    "--hub-quantile": "quantil de centralidade a partir do qual um nó é contado como hub",
    "--top-k": "número de itens listados no topo do ranking",
    "--da-top-k": "número de features do topo usadas no índice de Jaccard",
    "--top-pairs": "número de pares listados no topo do ranking de sobreposição",
    "--max-overlap-taxa": "número máximo de táxons usados nas matrizes de sobreposição de nicho",
    "--multisite-draws": "número de sorteios para a partição de Baselga entre vários locais",
    "--min-depth": "menor profundidade da curva de rarefação",
    "--max-depth": "maior profundidade da curva de rarefação",
    "--rare-cutoff": "limite de abundância que define táxons raros no estimador ACE",
    "--steps": "número de passos da grade de interpolação e extrapolação",
    "--extrap-factor": "fator multiplicador do tamanho amostral observado na extrapolação Hill",
    "--core-prevalence": "lista de prevalências da grade do core microbiome",
    "--core-detection": "lista de limites de detecção (abundância relativa) da grade do core microbiome",
    "--threshold-freq": "limite do escore do teste de frequência",
    "--threshold-prev": "limite do escore do teste de prevalência",
    "--beta-nti-cutoff": "limite absoluto de betaNTI usado na contagem por intervalo",
    "--rc-cutoff": "limite absoluto de RC_bray usado na contagem por intervalo",
    "--n-bins": "número de faixas de probabilidade na calibração",
    "--min-studies": "número mínimo de estudos por feature",
    "--min-set-size": "tamanho mínimo de um conjunto (via) para entrar no teste",
    "--q-threshold": "valor q máximo de uma feature para entrar na lista ORA",
    "--min-abs-score": "escore absoluto mínimo de uma feature para entrar na lista ORA",
    "--max-subset-size": "tamanho máximo dos subconjuntos de variáveis no bioenv",
    "--procrustes-axes": "número de eixos usados na análise de Procrustes",
    "--input-a": "primeira matriz de entrada (ordenação TSV ou matriz de distância TSV)",
    "--input-b": "segunda matriz de entrada (ordenação TSV ou matriz de distância TSV)",
    "--input-kind": "tipo das entradas (auto detecta matriz de distância vs ordenação)",
    "--axes": "número máximo de eixos usados na sobreposição de Procrustes",
    "--asymmetric": "usa rotação assimétrica preservando a escala original da entrada A",
    "--source-smoothing": "valor somado aos perfis das fontes antes de normalizar",
    "--max-iter": "número máximo de iterações do EM",
    "--tol": "limite da mudança L1 das proporções que encerra o EM",
    "--iqr-k": "multiplicador do IQR nos limites de Tukey",
    "--mad-z": "limite do escore z robusto (MAD)",
    "--mahalanobis-alpha": "nível alfa do quantil qui-quadrado da distância de Mahalanobis",
    "--kmer-size": "tamanho do k-mer da busca por similaridade",
    "--min-jaccard": "Jaccard mínimo de k-mers para listar um resultado",
    "--min-length": "comprimento mínimo da ASV contado na tabela",
    "--max-length": "comprimento máximo da ASV contado na tabela",
    "--homopolymer-min": "tamanho mínimo de um homopolímero contado",
    "--max-reads": "número máximo de leituras lidas por arquivo FASTQ",
    "--max-error-rate": "taxa máxima de erro aceita no casamento do primer",
    "--start-window": "número de bases do início da leitura onde o primer é procurado",
    "--trunc-f": "posição de truncamento da leitura R1 usada no cálculo",
    "--trunc-r": "posição de truncamento da leitura R2 usada no cálculo",
    "--trim-left-f": "bases removidas do início da R1 no cálculo",
    "--trim-left-r": "bases removidas do início da R2 no cálculo",
    "--max-ee-f": "erros esperados máximos da R1 usados na contagem",
    "--max-ee-r": "erros esperados máximos da R2 usados na contagem",
    # Choices
    "--method": "método de cálculo",
    "--mode": "modo de execução",
    "--metric": "métrica de distância",
    "--beta-metric": "métrica de distância beta",
    "--spatial-metric": "métrica da distância espacial",
    "--center": "centro de cada grupo usado no cálculo da dispersão",
    "--p-adjust": "correção para múltiplos testes",
    "--adjust": "ajuste composicional aplicado antes da comparação antes/depois",
    "--binning": "forma de dividir as distâncias em classes do correlograma",
    "--batch-combine": "forma de combinar os escores de lotes diferentes",
    "--prev-test": "teste estatístico do método de prevalência",
    "--unclassified-mode": "tratamento das features sem classificação no nível pedido",
    "--label-mode": "formato do rótulo de cada táxon agregado",
    "--harmonize": "esquema taxonômico usado para harmonizar os nomes",
    "--target-scheme": "esquema taxonômico de destino da harmonização",
    "--alpha-test": "teste usado na curva de poder da diversidade alfa",
    "--alpha-table": "tabela de diversidade alfa (TSV) usada no modo alpha",
    "--alpha-metric": "coluna da métrica alfa usada no modo alpha",
    "--mixs-package": "pacote MIxS usado na validação",
    "--package": "pacote MIxS do arquivo exportado",
    # Other tools' files
    "--checkm2": "tabela de qualidade: quality_report.tsv do CheckM2, tabela do CheckM ou final_bins_quality_reports.tsv do Binette",
    "--gtdbtk": "saída summary.tsv do GTDB-Tk",
    "--quast": "saída report.tsv do QUAST",
    "--qza": "arquivo .qza do QIIME 2",
    "--ena-table": "tabela de corridas do ENA (TSV)",
    "--config": "arquivo de configuração YAML",
    "--fastq-dir": "pasta com os arquivos FASTQ",
    "--out-dir": "pasta onde os arquivos são gravados",
    "--out": "arquivo de saída",
    # Submission metadata
    "--organism": "organismo declarado na submissão",
    "--platform": "plataforma de sequenciamento declarada",
    "--instrument": "modelo do sequenciador declarado",
    "--layout": "layout da biblioteca declarado (single ou paired)",
    "--library-strategy": "library_strategy declarada",
    "--library-source": "library_source declarada",
    "--library-selection": "library_selection declarada",
    "--portal": "portal de destino dos arquivos locais de rascunho (ena, ncbi ou both)",
    "--study-accession": "acesso de estudo (ex.: PRJEB.../PRJNA...) preenchido nos manifestos Webin",
    "--manifest": "manifesto JSON gerado por submission-prep (padrão: .amplisentinel/metrics/submission.json)",
    "--no-check-gzip": "pula a descompressão completa para checagem de integridade CRC/EOF do gzip",
    # BIOM / QZA / R bridge
    "--input": "arquivo de entrada (TSV, BIOM ou .qza)",
    "--to-format": "formato de destino da conversão BIOM",
    "--direction": "direção da ponte .qza (to-qza empacota; from-qza extrai)",
    "--semantic-type": "tipo semântico QIIME 2 ao empacotar com --direction to-qza",
    "--uuid": "UUID explícito para o arquivo .qza (padrão: feito a partir do conteúdo; o QIIME 2 só aceita a versão 4)",
    "--target": "ecossistema R de destino para o script gerado",
    # Reference database registry
    "--name": "nome",
    "--path": "caminho do arquivo",
    "--db-type": "tipo da base de referência",
    "--version": "versão da base de referência",
    "--marker": "marcador da base de referência",
    "--expected-md5": "MD5 publicado da base de referência",
    "--tool-compat": "ferramenta compatível declarada",
    "--notes": "notas livres gravadas no registro",
    # Service and misc
    "--port": "porta TCP local",
    "--host": "endereço local de escuta",
    "--amplisentinel-bin": "caminho do executável amplisentinel usado no plist",
    "--title": "título",
    "--description": "descrição",
    # Publication figures
    "--pcoa": "tabela de coordenadas PCoA (TSV)",
    "--beta-json": "JSON opcional do beta para ler a proporção de variância explicada",
    "--shape-col": "coluna categórica opcional dos metadados mapeada para forma dos pontos",
    "--ellipse-level": "nível de confiança da elipse qui-quadrado 2D (entre 0 e 1)",
    "--no-ellipse": "omite as elipses de confiança por grupo",
    "--metric-label": "rótulo textual da métrica de distância exibido no título",
    "--rarefaction": "tabela TSV de curvas de rarefação (padrão: .amplisentinel/metrics/rarefaction_curve.tsv)",
    "--ci-mode": "tipo de banda de incerteza nas curvas de rarefação",
    "--depth-markers": "profundidades de corte separadas por vírgula marcadas no gráfico",
    "--group-mean": "agrega cada grupo em uma barra média de abundância relativa",
    "--top-n": "número de features/táxons principais exibidos",
    "--results": "tabela TSV de resultados de abundância diferencial",
    "--term": "termo ou coluna de metadados filtrado na tabela multivariada",
    "--effect-col": "nome explícito da coluna de tamanho de efeito",
    "--abundance-col": "nome explícito da coluna de abundância média para o painel MA",
    "--effect-cutoff": "linha vertical de corte absoluto de efeito exibida no gráfico",
    "--label-top": "número máximo de features rotuladas no gráfico",
    "--annot-cols": "até 4 colunas de metadados separadas por vírgula para faixas de cor",
    "--features": "lista explícita de IDs de features separados por vírgula",
    "--already-transformed": "usa os valores da tabela diretamente sem aplicar CLR",
    "--scale": "escalonamento aplicado às linhas do heatmap",
    "--linkage": "critério de ligação do agrupamento hierárquico",
    "--no-cluster-rows": "mantém a ordem das features sem dendrograma de linhas",
    "--no-cluster-cols": "mantém a ordem das amostras sem dendrograma de colunas",
    "--edges": "tabela TSV de arestas da rede (padrão: .amplisentinel/metrics/cooccurrence_edges.tsv)",
    "--nodes": "tabela TSV de nós da rede (padrão: a que está ao lado da tabela de arestas, <prefixo>_nodes.tsv)",
    "--max-nodes": "número máximo de nós exibidos na rede (selecionados por maior grau)",
    "--hill-curve": "tabela TSV da curva de Hill (padrão: a da mesma análise que --accumulation, ou .amplisentinel/metrics/richness_extrap_hill_curve.tsv)",
    "--accumulation": "tabela TSV da acumulação de espécies (padrão: a da mesma análise que --hill-curve, ou .amplisentinel/metrics/richness_extrap_accumulation.tsv)",
    "--samples-table": "tabela TSV de estimadores por amostra (saída do richness-extrap)",
    "--palette": "paleta de cores segura para daltonismo",
    "--format": "formato de arquivo gerado (svg, png ou both)",
    "--width": "largura da figura em polegadas",
    "--height": "altura da figura em polegadas",
    "--dpi": "resolução da saída PNG em DPI",
    "--font-size": "tamanho base da fonte em pontos",
    # Positionals
    "run": "id da corrida em runs.yaml",
    "to": "estado de destino",
    "text": "texto da decisão, gravado como foi digitado",
    "path": "pasta do novo workspace",
    "what": "tipo de dado mostrado",
    "arg": "argumento do tipo pedido (ex.: id da corrida)",
}

COMMAND_OPTION_HELP: dict[tuple[str, str], str] = {
    ("new", "--name"): "nome curto do workspace",
    ("new", "--title"): "título do projeto",
    ("bundle", "--title"): "título do pacote RO-Crate",
    ("bundle", "--description"): "descrição do pacote RO-Crate",
    ("refdb register", "--name"): "nome da base no registro",
    ("refdb verify", "--name"): "nome da base no registro",
    ("refdb register", "--path"): "caminho do arquivo da base",
    ("report", "--out"): "arquivo HTML de saída",
    ("launchd", "--out"): "arquivo .plist de saída",
    ("export", "--table"): "arquivo de saída (TSV ou Parquet)",
    ("functional", "--table"): "tabela da ferramenta funcional (PICRUSt2, HUMAnN3 ou AMR)",
    ("power", "--table"): "tabela de contagens usada no modo beta",
    ("power", "--matrix"): "matriz de distâncias usada no modo beta",
    ("mcp", "--port"): "porta TCP local do servidor MCP",
    ("ui", "--port"): "porta TCP local do painel",
    ("figure pcoa", "--dist"): "matriz de distâncias pareadas (TSV quadrado simétrico)",
    ("figure pcoa", "--axes"): "par de eixos PCoA separados por vírgula (ex.: 1,2)",
    ("figure rarefaction", "--metric"): "métrica de diversidade plotada na curva de rarefação",
    ("figure taxa-bar", "--rank"): "nível taxonômico usado ao agregar com --taxonomy",
    ("figure network", "--layout"): "algoritmo de posicionamento dos nós na rede",
    ("export-r-script", "--dist"): "matriz de distância opcional (TSV) para scripts vegan",
    ("export-r-script", "--tree"): "árvore filogenética Newick opcional incluída no script R",
    ("--version", "--version"): "mostra a versão",
}


def _describe(action: argparse.Action, base: str) -> str:
    parts = [base]
    if action.choices and not isinstance(action, argparse._SubParsersAction):
        parts.append("aceitos: " + ", ".join(str(c) for c in action.choices))
    default = action.default
    if (
        action.option_strings
        and default not in (None, False, argparse.SUPPRESS)
        and not isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction))
    ):
        parts.append("padrão: %(default)s")
    text = "; ".join(parts)
    return text


def _fill(parser: argparse.ArgumentParser, command: str) -> list[str]:
    missing: list[str] = []
    for action in parser._actions:
        if isinstance(action, argparse._HelpAction):
            continue
        if isinstance(action, argparse._SubParsersAction):
            for name, child in action.choices.items():
                missing.extend(_fill(child, f"{command} {name}".strip()))
            continue
        if action.help:
            continue
        key = action.option_strings[0] if action.option_strings else action.dest
        if isinstance(action, argparse._VersionAction):
            action.help = "mostra a versão"
            continue
        base = COMMAND_OPTION_HELP.get((command, key)) or OPTION_HELP.get(key)
        if base is None:
            missing.append(f"{command} {key}".strip())
            continue
        action.help = _describe(action, base.replace("%", "%%"))
    return missing


def fill_missing_help(parser: argparse.ArgumentParser) -> list[str]:
    """Fill empty option help in place. Returns ``"command option"`` items still empty."""
    return _fill(parser, "")

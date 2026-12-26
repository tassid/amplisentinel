# As etapas, em ordem

Este arquivo é gerado por `amplisentinel steps --format md`. Os textos ficam em `amplisentinel/steps.py`.

Para ver em que ponto uma corrida está: `amplisentinel steps <CORRIDA>`. Para o detalhe de uma etapa: `amplisentinel steps <CORRIDA> --step asv`.

No QIIME 2, `.qza` guarda dados e `.qzv` guarda um gráfico ou relatório para abrir em <https://view.qiime2.org>.

## Amplicon (16S, ITS, 18S), com nf-core/ampliseq

### Antes de rodar

Você prepara. As escolhas da pesquisadora nas fases seguintes são escritas em config/runs.yaml antes de rodar, porque o pipeline não para no meio para perguntar.

| Nº | Etapa | O que faz | Entrega | Escolha da pesquisadora | No QIIME 2 |
|---|---|---|---|---|---|
| 1 | Planilha das amostras (`planilha`) | Lista as amostras e o que se sabe de cada uma (grupo, paciente, local, data). | uma tabela TSV: uma linha por amostra, primeira coluna com o nome da amostra | quais colunas descrevem o estudo | `qiime metadata tabulate` |
| 2 | Arquivos FASTQ (`arquivos`) | Reúne as leituras do sequenciador e confere se cada arquivo está inteiro. | FASTQ conferidos, um ou dois por amostra | de onde vêm os arquivos | `qiime tools import`<br>`qiime demux emp-single` |

### O pipeline faz sozinho

Um comando só. Nos tutoriais do QIIME 2, cada etapa desta fase é um comando à parte.

Comando: `amplisentinel run <CORRIDA>`

| Nº | Etapa | O que faz | Entrega | Escolha da pesquisadora | No QIIME 2 | No Galaxy |
|---|---|---|---|---|---|---|
| 3 | Qualidade das leituras (`qualidade`) | Mostra a nota de confiança de cada posição das leituras. | gráficos de qualidade |  | `qiime demux summarize` | FASTQE<br>FastQC<br>MultiQC<br>[tutorial](https://training.galaxyproject.org/training-material/topics/sequence-analysis/tutorials/quality-control/tutorial.html) |
| 4 | Retirada dos primers (`primers`) | Corta do começo das leituras o primer usado no laboratório. | leituras sem primer | região e primers, que vêm do protocolo do laboratório ou do artigo | `qiime cutadapt trim-paired` |  |
| 5 | Das leituras às ASVs (`asv`) | Corrige erros do sequenciador, junta R1 com R2 e retira quimeras. Cada sequência única que sobra é uma ASV. | tabela de contagem (ASVs x amostras), sequências das ASVs e leituras que sobraram por amostra | onde cortar as leituras R1 e R2 | `qiime dada2 denoise-paired`<br>`qiime dada2 denoise-single`<br>`qiime deblur denoise-16S` |  |
| 6 | Nome dos organismos (`taxonomia`) | Compara cada ASV com um banco de referência e dá um nome a ela. | tabela ASV para linhagem | qual banco de referência e qual versão | `qiime feature-classifier classify-sklearn` |  |
| 7 | Filtros (`filtros`) | Tira da tabela os organismos fora do estudo e as ASVs abaixo do mínimo declarado. | tabela filtrada | o que sai e quais são os mínimos | `qiime taxa filter-table`<br>`qiime feature-table filter-features`<br>`qiime feature-table filter-samples` |  |
| 8 | Quem está em cada amostra (`composicao`) | Desenha a proporção de cada organismo por amostra. | gráfico de barras e tabelas por nível (filo, família, gênero) | qual coluna agrupa as barras | `qiime taxa barplot`<br>`qiime taxa collapse` |  |
| 9 | Árvore de parentesco (`arvore`) | Estima o parentesco entre as ASVs. | uma árvore |  | `qiime phylogeny align-to-tree-mafft-fasttree` |  |
| 10 | Mesma profundidade para todas (`profundidade`) | Sorteia o mesmo número de leituras em cada amostra, para comparar amostras de tamanhos diferentes. | curvas de rarefação e a profundidade usada | quantas leituras por amostra | `qiime diversity alpha-rarefaction` |  |
| 11 | Diversidade (`diversidade`) | Alfa: variedade dentro de uma amostra. Beta: diferença entre duas amostras. Testa os grupos da planilha. | índices por amostra, distâncias entre amostras, gráfico PCoA e testes por grupo | quais colunas da planilha são comparadas | `qiime diversity core-metrics-phylogenetic`<br>`qiime diversity alpha-group-significance`<br>`qiime diversity beta-group-significance` |  |
| 12 | Quem muda entre os grupos (`diferencas`) | Testa organismo por organismo se a abundância difere entre os grupos. | tabela com um resultado por organismo | método, grupos e nível (gênero, espécie, ASV) | `qiime composition add-pseudocount`<br>`qiime composition ancom` |  |

### Depois de rodar

Cada linha é um comando seu.

| Nº | Etapa | O que faz | Entrega | Escolha da pesquisadora | No QIIME 2 |
|---|---|---|---|---|---|
| 13 | Números da corrida (`conferir`) | Lê quantas leituras sobraram em cada etapa e compara com as regras que você escreveu. | métricas da corrida em .amplisentinel/metrics/ | os limites de cada regra | `qiime feature-table summarize`<br>`qiime metadata tabulate` |
| 14 | Guardar (`guardar`) | Copia os resultados para fora deste computador e confere a cópia. Depois, clean libera espaço. | cópia conferida no destino configurado | quando apagar os FASTQ locais |  |

### Perguntas do estudo

Trabalha com o projeto inteiro, não com uma corrida só.

| Nº | Etapa | O que faz | Entrega | Escolha da pesquisadora | No QIIME 2 |
|---|---|---|---|---|---|
| 15 | Juntar as corridas (`juntar`) | Une as tabelas de todas as corridas e dá nome às ASVs com um banco só. | uma tabela, uma lista de sequências e uma taxonomia do projeto | juntar ou não corridas de regiões diferentes; o classificador | `qiime feature-table merge`<br>`qiime feature-table merge-seqs` |
| 16 | Análises do projeto (`analises`) | Repete diversidade e diferenças com o projeto inteiro e separa o efeito do estudo do efeito do grupo. | tabelas em .amplisentinel/metrics/ e figuras | a pergunta, os grupos e o método | `qiime diversity adonis`<br>`qiime longitudinal linear-mixed-effects`<br>`qiime tools export` |

Onde confunde:

- **Planilha das amostras:** O nome da amostra precisa ser idêntico na planilha e nos arquivos, e não pode repetir. Editores de planilha podem trocar datas e números ao salvar.
- **Arquivos FASTQ:** Um arquivo por amostra é single-end; dois (R1 e R2) é paired-end. Se um arquivo só mistura todas as amostras (multiplexado), a separação (demux) vem antes desta etapa e fica fora do AmpliSentinel.
- **Qualidade das leituras:** Nos tutoriais, você olha este gráfico e só então escolhe onde cortar as leituras. Aqui o corte é declarado antes de run; qc-profile lê os FASTQ logo depois de fetch.
- **Retirada dos primers:** Alguns tutoriais fazem isto com cutadapt, outros dentro do DADA2 (--p-trim-left). É a mesma etapa.
- **Das leituras às ASVs:** Sem trunclenf e trunclenr, o nf-core/ampliseq calcula os dois cortes a partir de trunc_qmin e trunc_rmin. Os valores usados ficam em truncLen, no arquivo filterAndTrim.args.txt. Uma corrida de sequenciamento por vez: corridas diferentes só se juntam depois, em juntar.
- **Nome dos organismos:** Os tutoriais discordam na ordem: uns dão nome antes da árvore e da diversidade, outros no fim. As duas ordens usam as mesmas ASVs; só o filtro por organismo precisa do nome antes.
- **Filtros:** Daqui em diante há duas tabelas, com e sem filtro. Em alguns tutoriais, um comando seguinte volta a usar a tabela sem filtro. Sem exclude_taxa, o nf-core/ampliseq retira mitocôndria e cloroplasto.
- **Árvore de parentesco:** Só Faith PD e UniFrac usam a árvore. Shannon e Bray-Curtis não usam.
- **Mesma profundidade para todas:** No nf-core/ampliseq, a profundidade é a da menor amostra acima de diversity_rarefaction_depth; amostras abaixo dele ficam fora da diversidade. O valor que o pipeline usou está no nome do arquivo que contém 'sampling depth of ...'.
- **Diversidade:** Os testes por grupo tratam as amostras como independentes. Amostras repetidas da mesma pessoa têm comandos próprios: qiime longitudinal no QIIME 2 e longitudinal aqui.
- **Quem muda entre os grupos:** No nf-core/ampliseq esta etapa só roda quando um dos parâmetros ancom* está declarado. São duas perguntas: diff-abund, aldex e maaslin comparam quanto há do organismo; diff-prevalence compara em quantas amostras ele aparece.
- **Números da corrida:** As regras ficam em config/rules.yaml. Sem regra para um valor, o programa mostra só o valor.
- **Guardar:** publish envia os .qza, os .qzv, as métricas, os logs e os arquivos de results/ escolhidos na opção publish de config/runs.yaml; os outros continuam neste computador. clean só funciona depois de publish. Seus arquivos originais (samplesheet) nunca são apagados.
- **Juntar as corridas:** Só existe com mais de uma corrida de amplicon.

## Metagenoma (DNA inteiro), com nf-core/mag

### Antes de rodar

Você prepara. As escolhas da pesquisadora nas fases seguintes são escritas em config/runs.yaml antes de rodar, porque o pipeline não para no meio para perguntar.

| Nº | Etapa | O que faz | Entrega | Escolha da pesquisadora | No QIIME 2 |
|---|---|---|---|---|---|
| 1 | Planilha das amostras (`planilha`) | Lista as amostras e o que se sabe de cada uma (grupo, paciente, local, data). | uma tabela TSV: uma linha por amostra, primeira coluna com o nome da amostra | quais colunas descrevem o estudo | `qiime metadata tabulate` |
| 2 | Arquivos FASTQ (`arquivos`) | Reúne as leituras do sequenciador e confere se cada arquivo está inteiro. | FASTQ conferidos, um ou dois por amostra | de onde vêm os arquivos | `qiime tools import`<br>`qiime demux emp-single` |

### O pipeline faz sozinho

Um comando só. Nos tutoriais do QIIME 2, cada etapa desta fase é um comando à parte.

Comando: `amplisentinel run <CORRIDA>`

| Nº | Etapa | O que faz | Entrega | Escolha da pesquisadora | No QIIME 2 | No Galaxy |
|---|---|---|---|---|---|---|
| 3 | Qualidade e limpeza (`limpeza`) | Mostra a qualidade e corta adaptadores e pontas de baixa confiança. | leituras limpas | ferramenta e limites do corte | `mosh demux summarize`<br>`mosh cutadapt trim-paired` | FASTQE<br>FastQC<br>Cutadapt<br>NanoPlot<br>PycoQC<br>MultiQC<br>[tutorial](https://training.galaxyproject.org/training-material/topics/sequence-analysis/tutorials/quality-control/tutorial.html) |
| 4 | Retirada do hospedeiro (`hospedeiro`) | Tira as leituras que pertencem à pessoa, planta ou animal de onde veio a amostra. | leituras sem hospedeiro | qual genoma de hospedeiro | `mosh quality-control filter-reads`<br>`mosh annotate filter-reads-pangenome` | Map with minimap2<br>Kraken2<br>Krakentools: Extract Kraken Reads By ID<br>[tutorial](https://training.galaxyproject.org/training-material/topics/microbiome/tutorials/pathogen-detection-from-nanopore-foodborne-data/tutorial.html) |
| 5 | Montagem (`montagem`) | Emenda leituras curtas em trechos longos, chamados contigs, e mede os contigs. | contigs e relatório QUAST | montador; cada amostra sozinha ou grupos juntos | `mosh assembly assemble-megahit`<br>`mosh assembly evaluate-quast` | MEGAHIT<br>metaSPAdes<br>QUAST<br>Bowtie2<br>CoverM contig<br>Bandage<br>[tutorial](https://training.galaxyproject.org/training-material/topics/microbiome/tutorials/metagenomics-assembly/tutorial.html) |
| 6 | Plasmídeos e vírus (`plasmideos`) | Procura nos contigs os plasmídeos (pedaços de DNA fora do cromossomo, que as bactérias podem passar umas às outras) e os vírus. | por amostra, uma tabela de plasmídeos e uma de vírus, com score e genes de resistência | se a etapa roda, o score mínimo do geNomad, ou os dois limites do alinhamento |  | Map with minimap2<br>Filter data on any column<br>Join two Datasets<br>[tutorial](https://training.galaxyproject.org/training-material/topics/microbiome/tutorials/metaplasmidome_query/tutorial.html) |
| 7 | Separação em genomas (`genomas`) | Agrupa contigs que parecem vir do mesmo organismo. Cada grupo é um MAG. | um FASTA por genoma | ferramentas e tamanho mínimo do contig | `mosh assembly index-contigs`<br>`mosh assembly map-reads`<br>`mosh annotate bin-contigs-metabat` | Bowtie2<br>MetaBAT2<br>MaxBin2<br>SemiBin<br>CONCOCT<br>COMEBin<br>Binette<br>DAS Tool<br>[tutorial](https://training.galaxyproject.org/training-material/topics/microbiome/tutorials/metagenomics-binning/tutorial.html) |
| 8 | Medida de cada genoma (`mags`) | Mede quanto do genoma foi recuperado e quanto veio de outro organismo. | completude e contaminação por genoma | ferramenta, e os limites para manter um genoma | `mosh annotate evaluate-busco`<br>`mosh annotate filter-mags` | CheckM<br>dRep<br>[tutorial](https://training.galaxyproject.org/training-material/topics/microbiome/tutorials/metagenomics-binning/tutorial.html) |
| 9 | Nome dos organismos (`taxonomia`) | Compara genomas com um banco de referência. | tabela genoma para linhagem | qual banco e qual versão | `mosh annotate classify-kraken2`<br>`mosh annotate estimate-bracken`<br>`mosh annotate classify-kaiju` |  |
| 10 | Genes e funções (`funcao`) | Procura genes nos genomas e diz a função conhecida de cada um. | lista de genes e funções | qual banco de funções | `mosh annotate search-orthologs-diamond`<br>`mosh annotate map-eggnog`<br>`mosh annotate extract-annotations` | ABRicate<br>[tutorial](https://training.galaxyproject.org/training-material/topics/microbiome/tutorials/pathogen-detection-from-nanopore-foodborne-data/tutorial.html) |

### Depois de rodar

Cada linha é um comando seu.

| Nº | Etapa | O que faz | Entrega | Escolha da pesquisadora | No QIIME 2 |
|---|---|---|---|---|---|
| 11 | Números da corrida (`conferir`) | Lê os números dos relatórios do pipeline (arquivos entregues e MultiQC) e compara com as regras que você escreveu. | métricas da corrida em .amplisentinel/metrics/ | os limites de cada regra |  |
| 12 | Guardar (`guardar`) | Copia os resultados para fora deste computador e confere a cópia. Depois, clean libera espaço. | cópia conferida no destino configurado | quando apagar os FASTQ locais |  |

### Perguntas do estudo

Trabalha com as tabelas que o pipeline entregou.

| Nº | Etapa | O que faz | Entrega | Escolha da pesquisadora | No QIIME 2 |
|---|---|---|---|---|---|
| 13 | Análises do projeto (`analises`) | Compara amostras e grupos a partir da tabela de organismos ou de funções. | tabelas em .amplisentinel/metrics/ e figuras | a pergunta, os grupos e o método | `mosh taxa barplot`<br>`mosh diversity beta`<br>`mosh tools export` |

Onde confunde:

- **Planilha das amostras:** O nome da amostra precisa ser idêntico na planilha e nos arquivos, e não pode repetir. Editores de planilha podem trocar datas e números ao salvar.
- **Arquivos FASTQ:** Um arquivo por amostra é single-end; dois (R1 e R2) é paired-end. Se um arquivo só mistura todas as amostras (multiplexado), a separação (demux) vem antes desta etapa e fica fora do AmpliSentinel.
- **Qualidade e limpeza:** mosh é o nome do comando qiime no tutorial MOSHPIT. Aqui não há primer: o DNA inteiro foi sequenciado, não uma região só.
- **Retirada do hospedeiro:** No nf-core/mag esta etapa só roda quando host_genome ou host_fasta está declarado.
- **Plasmídeos e vírus:** No nf-core/mag esta etapa só roda com run_virus_identification: true. O geNomad reconhece plasmídeos pelos genes e por uma rede neural. O tutorial do Galaxy faz diferente: alinha os contigs a um banco de plasmídeos já conhecidos e usa dois limites. plasmids lê os dois casos; com --gff, lista os genes que o banco registra em cada plasmídeo. Cada linha é um contig, não um plasmídeo inteiro: o que a montagem deixou em pedaços aparece em mais de uma linha.
- **Medida de cada genoma:** Os tutoriais MOSHPIT (mosh annotate dereplicate-mags) e do Galaxy (dRep) também juntam genomas repetidos, e o MOSHPIT estima a abundância de cada um. A documentação do nf-core/mag 5.0.0 não lista a etapa de juntar repetidos.
- **Nome dos organismos:** No tutorial MOSHPIT o nome pode ser dado às leituras, sem montagem, ou aos genomas. São dois caminhos, não duas etapas seguidas. O das leituras, que também é o do módulo 4 da trilha do Galaxy, está em amplisentinel steps --path profiling.
- **Números da corrida:** As regras ficam em config/rules.yaml. Sem regra para um valor, o programa mostra só o valor.
- **Guardar:** publish envia os .qza, os .qzv, as métricas, os logs e os arquivos de results/ escolhidos na opção publish de config/runs.yaml; os outros continuam neste computador. clean só funciona depois de publish. Seus arquivos originais (samplesheet) nunca são apagados.

## Metagenoma sem montagem (nome direto nas leituras), com nf-core/taxprofiler

### Antes de rodar

Você prepara. As escolhas da pesquisadora nas fases seguintes são escritas em config/runs.yaml antes de rodar, porque o pipeline não para no meio para perguntar.

| Nº | Etapa | O que faz | Entrega | Escolha da pesquisadora | No QIIME 2 |
|---|---|---|---|---|---|
| 1 | Planilha das amostras (`planilha`) | Lista as amostras e o que se sabe de cada uma (grupo, paciente, local, data). | uma tabela TSV: uma linha por amostra, primeira coluna com o nome da amostra | quais colunas descrevem o estudo | `qiime metadata tabulate` |
| 2 | Arquivos FASTQ (`arquivos`) | Reúne as leituras do sequenciador e confere se cada arquivo está inteiro. | FASTQ conferidos, um ou dois por amostra | de onde vêm os arquivos | `qiime tools import`<br>`qiime demux emp-single` |

### O pipeline faz sozinho

Um comando só. Nos tutoriais do QIIME 2, cada etapa desta fase é um comando à parte.

Comando: `amplisentinel run <CORRIDA>`

| Nº | Etapa | O que faz | Entrega | Escolha da pesquisadora | No QIIME 2 | No Galaxy |
|---|---|---|---|---|---|---|
| 3 | Qualidade e limpeza (`limpeza`) | Mostra a qualidade e corta adaptadores e pontas de baixa confiança. Também pode tirar leituras repetitivas, como AAAAAAAA. | gráficos de qualidade e leituras limpas | se corta ou não, com qual ferramenta e com quais limites | `mosh demux summarize`<br>`mosh cutadapt trim-paired` | FASTQE<br>FastQC<br>Cutadapt<br>NanoPlot<br>PycoQC<br>MultiQC<br>[tutorial](https://training.galaxyproject.org/training-material/topics/sequence-analysis/tutorials/quality-control/tutorial.html) |
| 4 | Retirada do hospedeiro (`hospedeiro`) | Tira as leituras que pertencem à pessoa, planta ou animal de onde veio a amostra. | leituras sem hospedeiro | qual genoma de hospedeiro | `mosh quality-control filter-reads`<br>`mosh annotate filter-reads-pangenome` | Map with minimap2<br>Kraken2<br>Krakentools: Extract Kraken Reads By ID<br>[tutorial](https://training.galaxyproject.org/training-material/topics/microbiome/tutorials/pathogen-detection-from-nanopore-foodborne-data/tutorial.html) |
| 5 | Nome de cada leitura (`taxonomia`) | Compara cada leitura com um banco de referência e diz de qual organismo ela parece vir, sem montar genomas. | um relatório por amostra, com quanto ficou em cada organismo | quais programas, qual banco e qual versão | `mosh annotate classify-kraken2`<br>`mosh annotate classify-kaiju` | Kraken2<br>MetaPhlAn<br>[tutorial](https://training.galaxyproject.org/training-material/topics/microbiome/tutorials/taxonomic-profiling/tutorial.html) |
| 6 | Estimativa por espécie (`abundancia`) | O Kraken2 deixa no gênero, ou mais acima, a leitura que serve a várias espécies. O Bracken estima de qual espécie cada uma delas veio. | tabela do Bracken e relatório corrigido, por amostra | o nível da estimativa e o tamanho da leitura, na coluna db_params da lista de bancos | `mosh annotate estimate-bracken` | Bracken<br>[tutorial](https://training.galaxyproject.org/training-material/topics/microbiome/tutorials/taxonomic-profiling/tutorial.html) |
| 7 | Quem está em cada amostra (`composicao`) | Desenha a proporção de cada organismo em círculos, do domínio até a espécie. | uma página HTML por programa e banco, para abrir no navegador |  |  | Krakentools: Convert kraken report file<br>Krona pie chart<br>Pavian<br>Phinch Visualisation<br>[tutorial](https://training.galaxyproject.org/training-material/topics/microbiome/tutorials/taxonomic-profiling/tutorial.html) |
| 8 | Tabela única por programa (`padrao`) | Junta os relatórios das amostras da corrida em uma tabela por programa e banco, com o número do organismo (taxid) na primeira coluna. | uma tabela por programa e banco |  |  | Kraken-biom<br>[tutorial](https://training.galaxyproject.org/training-material/topics/microbiome/tutorials/taxonomic-profiling/tutorial.html) |

### Depois de rodar

Cada linha é um comando seu.

| Nº | Etapa | O que faz | Entrega | Escolha da pesquisadora | No QIIME 2 |
|---|---|---|---|---|---|
| 9 | Números da corrida (`conferir`) | Lê os números dos relatórios do pipeline (arquivos entregues e MultiQC) e compara com as regras que você escreveu. | métricas da corrida em .amplisentinel/metrics/ | os limites de cada regra |  |
| 10 | Guardar (`guardar`) | Copia os resultados para fora deste computador e confere a cópia. Depois, clean libera espaço. | cópia conferida no destino configurado | quando apagar os FASTQ locais |  |

### Perguntas do estudo

Trabalha com os relatórios de todas as amostras.

| Nº | Etapa | O que faz | Entrega | Escolha da pesquisadora | No QIIME 2 | No Galaxy |
|---|---|---|---|---|---|---|
| 11 | Tabela do projeto em um nível (`tabela`) | Junta os relatórios de todas as amostras em uma tabela de um nível só e guarda a linhagem à parte. | contagem (organismos x amostras), taxonomia e leituras por amostra em .amplisentinel/metrics/profile_table/ | qual nível (espécie, gênero, família...) |  | [tutorial](https://training.galaxyproject.org/training-material/topics/microbiome/tutorials/diversity/tutorial.html) |
| 12 | Diversidade (`diversidade`) | Alfa: variedade dentro de uma amostra. Beta: diferença entre duas amostras. | índices por amostra, distâncias entre amostras e coordenadas da PCoA | quantas leituras por amostra e quais grupos são comparados | `mosh diversity beta` | Krakentools: Calculate alpha diversity<br>Krakentools: Calculate beta diversity (Bray-Curtis dissimilarity)<br>[tutorial](https://training.galaxyproject.org/training-material/topics/microbiome/tutorials/diversity/tutorial.html) |
| 13 | Análises do projeto (`analises`) | Compara grupos organismo por organismo e desenha as figuras. | tabelas em .amplisentinel/metrics/ e figuras | a pergunta, os grupos e o método | `mosh taxa barplot`<br>`mosh tools export` |  |

Onde confunde:

- **Planilha das amostras:** O nome da amostra precisa ser idêntico na planilha e nos arquivos, e não pode repetir. Editores de planilha podem trocar datas e números ao salvar.
- **Arquivos FASTQ:** Um arquivo por amostra é single-end; dois (R1 e R2) é paired-end. Se um arquivo só mistura todas as amostras (multiplexado), a separação (demux) vem antes desta etapa e fica fora do AmpliSentinel.
- **Qualidade e limpeza:** No nf-core/taxprofiler o corte só roda quando perform_shortread_qc ou perform_longread_qc está declarado. Sem eles saem só os gráficos de qualidade.
- **Retirada do hospedeiro:** No nf-core/taxprofiler esta etapa só roda quando perform_shortread_hostremoval ou perform_longread_hostremoval está declarado.
- **Nome de cada leitura:** O Kraken2 compara pedaços da leitura com genomas inteiros e conta leituras. O MetaPhlAn procura só genes marcadores e entrega proporções. Os dois números não são a mesma medida. A lista de bancos é um CSV com as colunas tool, db_name, db_params e db_path, e o parâmetro databases diz onde ele está.
- **Estimativa por espécie:** No nf-core/taxprofiler o Bracken precisa de run_kraken2 também, e não roda em amostras de Nanopore (OXFORD_NANOPORE). Na coluna db_params, o que vem depois do ponto e vírgula é do Bracken. Com poucas leituras classificadas o Bracken para; o pipeline ignora esse erro e segue, e a amostra falta na tabela. O aviso aparece nesta página, e profile-table --run diz quais amostras ficaram sem relatório.
- **Quem está em cada amostra:** No nf-core/taxprofiler esta etapa só roda quando run_krona está declarado.
- **Tabela única por programa:** No Kraken2 a linha 0 desta tabela são as leituras não classificadas: em alpha e beta ela conta como se fosse um organismo. A tabela também mistura níveis: a leitura que parou no gênero conta como gênero, ao lado das espécies dele. A tabela de um nível só vem de profile-table. Com taxpasta_add_name, taxpasta_add_rank ou taxpasta_add_lineage ela ganha colunas de texto, que alpha e beta recusam. No MetaPhlAn o número é a proporção multiplicada por um valor fixo, não uma contagem de leituras.
- **Números da corrida:** As regras ficam em config/rules.yaml. Sem regra para um valor, o programa mostra só o valor.
- **Guardar:** publish envia os .qza, os .qzv, as métricas, os logs e os arquivos de results/ escolhidos na opção publish de config/runs.yaml; os outros continuam neste computador. clean só funciona depois de publish. Seus arquivos originais (samplesheet) nunca são apagados.
- **Tabela do projeto em um nível:** A leitura que parou acima do nível escolhido fica fora da tabela e é contada por amostra. Relatórios feitos com bancos diferentes são recusados quando o mesmo organismo aparece com duas linhagens. No MetaPhlAn a tabela é de porcentagens, então Chao1 e Fisher ficam vazios em alpha.
- **Diversidade:** Com --depth 0, que não sorteia leituras, Shannon, Berger-Parker, Fisher e Bray-Curtis são as mesmas contas do Krakentools. O Simpson é outra: aqui 1 - soma de p², no Krakentools 1 - soma de n(n-1)/N(N-1). beta precisa de pelo menos 3 amostras; o tutorial do Galaxy usa 2.

## Metatranscriptoma (RNA da comunidade), com nf-core/metatdenovo

### Antes de rodar

Você prepara. As escolhas da pesquisadora nas fases seguintes são escritas em config/runs.yaml antes de rodar, porque o pipeline não para no meio para perguntar.

| Nº | Etapa | O que faz | Entrega | Escolha da pesquisadora | No QIIME 2 |
|---|---|---|---|---|---|
| 1 | Planilha das amostras (`planilha`) | Lista as amostras e o que se sabe de cada uma (grupo, paciente, local, data). | uma tabela TSV: uma linha por amostra, primeira coluna com o nome da amostra | quais colunas descrevem o estudo | `qiime metadata tabulate` |
| 2 | Arquivos FASTQ (`arquivos`) | Reúne as leituras do sequenciador e confere se cada arquivo está inteiro. | FASTQ conferidos, um ou dois por amostra | de onde vêm os arquivos | `qiime tools import`<br>`qiime demux emp-single` |

### O pipeline faz sozinho

Um comando só. Nos tutoriais do QIIME 2, cada etapa desta fase é um comando à parte.

Comando: `amplisentinel run <CORRIDA>`

| Nº | Etapa | O que faz | Entrega | Escolha da pesquisadora | No QIIME 2 | No Galaxy |
|---|---|---|---|---|---|---|
| 3 | Qualidade e limpeza (`limpeza`) | Mostra a qualidade e corta adaptadores e pontas de baixa confiança. | gráficos de qualidade e leituras limpas | se corta ou não |  | FastQC<br>Cutadapt<br>MultiQC<br>[tutorial](https://training.galaxyproject.org/training-material/topics/microbiome/tutorials/metatranscriptomics/tutorial.html) |
| 4 | Retirada do RNA ribossômico (`ribossomo`) | Tira as leituras de RNA ribossômico (rRNA). Ele é a maior parte do RNA de uma célula e não mostra quais genes estavam em uso. | leituras sem as sequências desse FASTA | qual FASTA de sequências a retirar |  | Filter with SortMeRNA<br>[tutorial](https://training.galaxyproject.org/training-material/topics/microbiome/tutorials/metatranscriptomics/tutorial.html) |
| 5 | Montagem (`montagem`) | Emenda leituras curtas de todas as amostras juntas em trechos longos, chamados contigs, e mede os contigs. | contigs e relatório QUAST | montador |  |  |
| 6 | Genes e contagem (`genes`) | Procura genes nos contigs e conta quantas leituras de cada amostra caem em cada gene. | tabela de contagem: uma linha por gene e amostra | programa que procura os genes |  |  |
| 7 | Funções (`funcao`) | Compara cada gene com bancos de funções e diz a função conhecida de cada um. | tabelas gene para função | quais bancos |  | HUMAnN<br>Regroup HUMAnN table features<br>Rename features of a HUMAnN generated table<br>[tutorial](https://training.galaxyproject.org/training-material/topics/microbiome/tutorials/metatranscriptomics/tutorial.html) |
| 8 | De quem são os genes (`taxonomia`) | Compara cada gene com um banco de referência e diz de qual organismo ele parece vir. | tabela gene para linhagem | qual banco e qual versão |  | MetaPhlAn<br>Krona pie chart<br>GraPhlAn<br>[tutorial](https://training.galaxyproject.org/training-material/topics/microbiome/tutorials/metatranscriptomics/tutorial.html) |

### Depois de rodar

Cada linha é um comando seu.

| Nº | Etapa | O que faz | Entrega | Escolha da pesquisadora | No QIIME 2 |
|---|---|---|---|---|---|
| 9 | Números da corrida (`conferir`) | Lê os números dos relatórios do pipeline (arquivos entregues e MultiQC) e compara com as regras que você escreveu. | métricas da corrida em .amplisentinel/metrics/ | os limites de cada regra |  |
| 10 | Guardar (`guardar`) | Copia os resultados para fora deste computador e confere a cópia. Depois, clean libera espaço. | cópia conferida no destino configurado | quando apagar os FASTQ locais |  |

### Perguntas do estudo

Trabalha com as tabelas de genes ou de funções de todas as amostras.

| Nº | Etapa | O que faz | Entrega | Escolha da pesquisadora | No QIIME 2 | No Galaxy |
|---|---|---|---|---|---|---|
| 11 | Tabela de funções do projeto (`tabela`) | Soma as leituras dos genes que têm a mesma função, em uma tabela com todas as amostras, e procura nela os genes de interesse. | funções x amostras em .amplisentinel/metrics/ | qual banco de funções dá o nome, se entram genes abaixo do limite do KO, como contar um gene com várias funções, e a lista de genes de interesse |  | Split a HUMAnN table<br>Renormalize a HUMAnN generated table<br>[tutorial](https://training.galaxyproject.org/training-material/topics/microbiome/tutorials/metatranscriptomics/tutorial.html) |
| 12 | Análises do projeto (`analises`) | Compara amostras e grupos, função por função ou organismo por organismo. | tabelas em .amplisentinel/metrics/ e figuras | a pergunta, os grupos e o método |  |  |

Onde confunde:

- **Planilha das amostras:** O nome da amostra precisa ser idêntico na planilha e nos arquivos, e não pode repetir. Editores de planilha podem trocar datas e números ao salvar.
- **Arquivos FASTQ:** Um arquivo por amostra é single-end; dois (R1 e R2) é paired-end. Se um arquivo só mistura todas as amostras (multiplexado), a separação (demux) vem antes desta etapa e fica fora do AmpliSentinel.
- **Retirada do RNA ribossômico:** No nf-core/metatdenovo esta etapa só roda quando sequence_filter está declarado, com o programa BBDuk.
- **Montagem:** É a maior diferença para o tutorial do Galaxy, que não monta: lá o MetaPhlAn e o HUMAnN leem as leituras direto e comparam com bancos de genes conhecidos. Aqui os genes saem das próprias amostras.
- **Funções:** No nf-core/metatdenovo os quatro bancos já vêm ligados e são baixados na primeira vez.
- **Números da corrida:** As regras ficam em config/rules.yaml. Sem regra para um valor, o programa mostra só o valor.
- **Guardar:** publish envia os .qza, os .qzv, as métricas, os logs e os arquivos de results/ escolhidos na opção publish de config/runs.yaml; os outros continuam neste computador. clean só funciona depois de publish. Seus arquivos originais (samplesheet) nunca são apagados.
- **Tabela de funções do projeto:** No nf-core/metatdenovo a contagem está em summary_tables/*.counts.tsv.gz e a função em outra tabela, como *.kofamscan-uniq.tsv.gz (coluna ko). Com a tabela de taxonomia e a coluna genus, o mesmo comando soma por organismo. No HUMAnN, UNMAPPED, UNGROUPED e UNINTEGRATED não são funções. Nos dois casos, o que não tem função conhecida fica fora da tabela e a parte dele é mostrada. A tabela do KofamScan guarda também genes com score abaixo do limite do próprio KO (thrshld). O comando mostra a parte deles; --above-threshold os deixa fora. Um gene pode ter mais de uma função, como no eggNOG e no InterProScan: com --each-name ele conta em cada uma, e a soma da tabela passa do número de leituras.
- **Análises do projeto:** Muito RNA de um gene pode vir de um gene mais usado ou de um organismo mais numeroso. O RNA sozinho não separa os dois; o DNA das mesmas amostras separa.

## Outro pipeline declarado em config/runs.yaml

### Antes de rodar

Você prepara. As escolhas da pesquisadora nas fases seguintes são escritas em config/runs.yaml antes de rodar, porque o pipeline não para no meio para perguntar.

| Nº | Etapa | O que faz | Entrega | Escolha da pesquisadora | No QIIME 2 |
|---|---|---|---|---|---|
| 1 | Planilha das amostras (`planilha`) | Lista as amostras e o que se sabe de cada uma (grupo, paciente, local, data). | uma tabela TSV: uma linha por amostra, primeira coluna com o nome da amostra | quais colunas descrevem o estudo | `qiime metadata tabulate` |
| 2 | Arquivos FASTQ (`arquivos`) | Reúne as leituras do sequenciador e confere se cada arquivo está inteiro. | FASTQ conferidos, um ou dois por amostra | de onde vêm os arquivos | `qiime tools import`<br>`qiime demux emp-single` |

### O pipeline faz sozinho

Um comando só, com todas as etapas internas do pipeline.

Comando: `amplisentinel run <CORRIDA>`

| Nº | Etapa | O que faz | Entrega | Escolha da pesquisadora | No QIIME 2 |
|---|---|---|---|---|---|
| 3 | Pipeline declarado (`rodar`) | Roda o pipeline escolhido em config/runs.yaml. As etapas internas estão na documentação dele. | resultados em runs/<CORRIDA>/results/ | pipeline, versão e parâmetros |  |

### Depois de rodar

Cada linha é um comando seu.

| Nº | Etapa | O que faz | Entrega | Escolha da pesquisadora | No QIIME 2 |
|---|---|---|---|---|---|
| 4 | Números da corrida (`conferir`) | Lê os números dos relatórios do pipeline (arquivos entregues e MultiQC) e compara com as regras que você escreveu. | métricas da corrida em .amplisentinel/metrics/ | os limites de cada regra |  |
| 5 | Guardar (`guardar`) | Copia os resultados para fora deste computador e confere a cópia. Depois, clean libera espaço. | cópia conferida no destino configurado | quando apagar os FASTQ locais |  |

## Trilha de metagenômica do Galaxy

Onde cada módulo da trilha [Metagenomics data processing and analysis for microbiome](https://training.galaxyproject.org/training-material/learning-pathways/metagenomics.html), da Galaxy Training Network (CC BY 4.0), aparece nas etapas acima. No Galaxy as ferramentas rodam pelo navegador; aqui um pipeline roda todas, neste computador, e a execução fica registrada no ledger.

| Módulo | Tutoriais | Etapas aqui |
|---|---|---|
| 1. Introdução à metagenômica |  | só leitura, sem etapa |
| 2. Introdução ao Galaxy | [A short introduction to Galaxy](https://training.galaxyproject.org/training-material/topics/introduction/tutorials/galaxy-intro-short/tutorial.html)<br>[Galaxy Basics for genomics](https://training.galaxyproject.org/training-material/topics/introduction/tutorials/galaxy-intro-101/tutorial.html) | uso do site do Galaxy, sem etapa aqui |
| 3. Controle de qualidade | [Quality Control](https://training.galaxyproject.org/training-material/topics/sequence-analysis/tutorials/quality-control/tutorial.html) | amplicon: `qualidade`<br>metagenome: `limpeza`<br>profiling: `limpeza` |
| 4. Quem está na comunidade | [Taxonomic Profiling and Visualization of Metagenomic Data](https://training.galaxyproject.org/training-material/topics/microbiome/tutorials/taxonomic-profiling/tutorial.html)<br>[Identification of the micro-organisms in a beer using Nanopore sequencing](https://training.galaxyproject.org/training-material/topics/microbiome/tutorials/beer-data-analysis/tutorial.html) | profiling: `taxonomia`, `abundancia`, `composicao`, `padrao` |
| 5. Diversidade | [Calculating α and β diversity from microbiome taxonomic data](https://training.galaxyproject.org/training-material/topics/microbiome/tutorials/diversity/tutorial.html) | profiling: `tabela`, `diversidade` |
| 6. Montagem | [Assembly of metagenomic sequencing data](https://training.galaxyproject.org/training-material/topics/microbiome/tutorials/metagenomics-assembly/tutorial.html) | metagenome: `montagem` |
| 7. Separação em genomas | [Binning of metagenomic sequencing data](https://training.galaxyproject.org/training-material/topics/microbiome/tutorials/metagenomics-binning/tutorial.html) | metagenome: `genomas`, `mags` |
| 8. Metatranscriptoma (RNA) | [Metatranscriptomics analysis using microbiome RNA-seq data](https://training.galaxyproject.org/training-material/topics/microbiome/tutorials/metatranscriptomics/tutorial.html) | metatranscriptome: `limpeza`, `ribossomo`, `funcao`, `taxonomia`, `tabela` |
| Continuação: plasmídeos | [Query an annotated mobile genetic element database to identify and annotate genetic elements (e.g. plasmids) in metagenomics data](https://training.galaxyproject.org/training-material/topics/microbiome/tutorials/metaplasmidome_query/tutorial.html) | metagenome: `plasmideos` |
| Continuação: patógenos em alimentos | [Pathogen detection from (direct Nanopore) sequencing data using Galaxy - Foodborne Edition](https://training.galaxyproject.org/training-material/topics/microbiome/tutorials/pathogen-detection-from-nanopore-foodborne-data/tutorial.html) | metagenome: `hospedeiro`, `funcao`<br>profiling: `hospedeiro` |

## Livro OMA (mia, no R)

Onde cada capítulo do livro [Orchestrating Microbiome Analysis with Bioconductor](https://bioconductor.org/books/release/OMA/) (versão 1.2.0, Bioconductor 3.24, CC BY 4.0) aparece aqui. O livro começa com a tabela pronta e analisa no R, com o pacote mia. `export-r-script --target mia` leva a tabela daqui para lá, já no formato do livro (TreeSE).

| Capítulo | Funções no R | Comandos aqui | Etapas aqui | O que não tem comando aqui |
|---|---|---|---|---|
| [3. Data elements](https://bioconductor.org/books/release/OMA/pages/containers.html) | `assay`, `colData`, `rowData`, `rowTree` | `export-r-script --target mia` |  |  |
| [4. Importing and exporting data](https://bioconductor.org/books/release/OMA/pages/import.html) | `importBIOM`, `convertFromPhyloseq`, `exportQIIME2`, `convertToBIOM` | `export-r-script --target mia`<br>`bio-export`<br>`biom-convert`<br>`qza-export` |  |  |
| [5. Taxonomic data](https://bioconductor.org/books/release/OMA/pages/taxonomy.html) | `checkTaxonomy`, `mapTaxonomy`, `addHierarchyTree` | `taxonomy-check` | amplicon: `taxonomia` | árvore feita a partir dos nomes |
| [6. Data wrangling](https://bioconductor.org/books/release/OMA/pages/wrangling.html) | `mergeSEs`, `splitOn`, `meltSE` | `merge` | amplicon: `juntar` | separar uma tabela em partes |
| [7. Exploration & quality control](https://bioconductor.org/books/release/OMA/pages/quality_control.html) | `addQC`, `getPrevalent`, `addContaminantQC`, `isNotContaminant` | `outlier-audit`<br>`decontam`<br>`decontam-py`<br>`batch-audit`<br>`core-microbiome` | amplicon: `filtros` |  |
| [8. Subsetting](https://bioconductor.org/books/release/OMA/pages/subsetting.html) | `subsetBy`, `addPrevalence`, `getTop` | `clr --min-prevalence` | amplicon: `filtros` | filtro por organismo fora do pipeline |
| [9. Agglomeration](https://bioconductor.org/books/release/OMA/pages/agglomeration.html) | `agglomerateByRank`, `agglomerateByVariable` | `collapse-taxa` | amplicon: `composicao`<br>profiling: `tabela` | somar amostras de um mesmo grupo |
| [10. Transformation](https://bioconductor.org/books/release/OMA/pages/transformation.html) | `transformAssay`, `rarefyAssay` | `clr`<br>`beta --relative`<br>`rarefaction-curve` | amplicon: `profundidade` |  |
| [11. Community composition](https://bioconductor.org/books/release/OMA/pages/composition.html) | `plotAbundance`, `plotHeatmap` | `figure taxa-bar`<br>`figure heatmap` | amplicon: `composicao`<br>metagenome: `analises`<br>profiling: `analises` |  |
| [12. Alpha diversity](https://bioconductor.org/books/release/OMA/pages/alpha_diversity.html) | `addAlpha` | `alpha`<br>`alpha-lmm`<br>`phylo`<br>`richness-extrap` | amplicon: `diversidade`<br>profiling: `diversidade` |  |
| [13. Community similarity](https://bioconductor.org/books/release/OMA/pages/community_similarity.html) | `addDissimilarity`, `addDivergence`, `getPERMANOVA`, `addMDS`, `addNMDS`, `addRPCA`, `addRDA` | `beta`<br>`phylo`<br>`between`<br>`permdisp`<br>`db-rda`<br>`figure pcoa` | amplicon: `diversidade`, `analises`<br>metagenome: `analises`<br>profiling: `diversidade`<br>metatranscriptome: `analises` | divergência, NMDS e RPCA |
| [14. Community typing](https://bioconductor.org/books/release/OMA/pages/clustering.html) | `addCluster`, `getNMF` | `community-types` | amplicon: `analises` | misturas de Dirichlet (DMM) e NMF |
| [15. Differential abundance](https://bioconductor.org/books/release/OMA/pages/differential_abundance.html) | `LimROTS`, `Maaslin2`, `maaslin3` | `diff-abund`<br>`aldex`<br>`maaslin`<br>`da-consensus` | amplicon: `diferencas`<br>metagenome: `analises`<br>profiling: `analises`<br>metatranscriptome: `analises` | LimROTS e maaslin3 |
| [16. Differential prevalence](https://bioconductor.org/books/release/OMA/pages/differential_prevalence.html) | `maaslin3`, `dipper` | `diff-prevalence` | amplicon: `diferencas`<br>profiling: `analises` | DiPPER |
| [17. Correlation](https://bioconductor.org/books/release/OMA/pages/correlation.html) | `getCrossAssociation` | `cooccurrence` | amplicon: `analises` | correlação de organismo com variável da planilha (maaslin testa isso com regressão) |
| [18. Mediation](https://bioconductor.org/books/release/OMA/pages/mediation.html) | `getMediation`, `addMediation` |  |  | mediação |
| [19. Global association](https://bioconductor.org/books/release/OMA/pages/global_association.html) | `mantel`, `protest`, `MiRKAT` | `mantel`<br>`procrustes` | amplicon: `analises` | MiRKAT |
| [20. Cross-association](https://bioconductor.org/books/release/OMA/pages/cross_correlation.html) | `getCrossAssociation` |  |  | organismo contra outra tabela (metabólitos, solo) |
| [21. Multi-omics ordination](https://bioconductor.org/books/release/OMA/pages/unsupervised_multiomics.html) | `addJointRPCA`, `run_mofa` |  |  | Joint-RPCA e MOFA |
| [22. Supervised integration](https://bioconductor.org/books/release/OMA/pages/supervised_multiomics.html) | `IntegratedLearner` |  |  | modelo com mais de uma tabela |

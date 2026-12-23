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

| Nº | Etapa | O que faz | Entrega | Escolha da pesquisadora | No QIIME 2 |
|---|---|---|---|---|---|
| 3 | Qualidade das leituras (`qualidade`) | Mostra a nota de confiança de cada posição das leituras. | gráficos de qualidade |  | `qiime demux summarize` |
| 4 | Retirada dos primers (`primers`) | Corta do começo das leituras o primer usado no laboratório. | leituras sem primer | região e primers, que vêm do protocolo do laboratório ou do artigo | `qiime cutadapt trim-paired` |
| 5 | Das leituras às ASVs (`asv`) | Corrige erros do sequenciador, junta R1 com R2 e retira quimeras. Cada sequência única que sobra é uma ASV. | tabela de contagem (ASVs x amostras), sequências das ASVs e leituras que sobraram por amostra | onde cortar as leituras R1 e R2 | `qiime dada2 denoise-paired`<br>`qiime dada2 denoise-single`<br>`qiime deblur denoise-16S` |
| 6 | Nome dos organismos (`taxonomia`) | Compara cada ASV com um banco de referência e dá um nome a ela. | tabela ASV para linhagem | qual banco de referência e qual versão | `qiime feature-classifier classify-sklearn` |
| 7 | Filtros (`filtros`) | Tira da tabela os organismos fora do estudo e as ASVs abaixo do mínimo declarado. | tabela filtrada | o que sai e quais são os mínimos | `qiime taxa filter-table`<br>`qiime feature-table filter-features`<br>`qiime feature-table filter-samples` |
| 8 | Quem está em cada amostra (`composicao`) | Desenha a proporção de cada organismo por amostra. | gráfico de barras e tabelas por nível (filo, família, gênero) | qual coluna agrupa as barras | `qiime taxa barplot`<br>`qiime taxa collapse` |
| 9 | Árvore de parentesco (`arvore`) | Estima o parentesco entre as ASVs. | uma árvore |  | `qiime phylogeny align-to-tree-mafft-fasttree` |
| 10 | Mesma profundidade para todas (`profundidade`) | Sorteia o mesmo número de leituras em cada amostra, para comparar amostras de tamanhos diferentes. | curvas de rarefação e a profundidade usada | quantas leituras por amostra | `qiime diversity alpha-rarefaction` |
| 11 | Diversidade (`diversidade`) | Alfa: variedade dentro de uma amostra. Beta: diferença entre duas amostras. Testa os grupos da planilha. | índices por amostra, distâncias entre amostras, gráfico PCoA e testes por grupo | quais colunas da planilha são comparadas | `qiime diversity core-metrics-phylogenetic`<br>`qiime diversity alpha-group-significance`<br>`qiime diversity beta-group-significance` |
| 12 | Quem muda entre os grupos (`diferencas`) | Testa organismo por organismo se a abundância difere entre os grupos. | tabela com um resultado por organismo | método, grupos e nível (gênero, espécie, ASV) | `qiime composition add-pseudocount`<br>`qiime composition ancom` |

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
- **Quem muda entre os grupos:** No nf-core/ampliseq esta etapa só roda quando um dos parâmetros ancom* está declarado.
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

| Nº | Etapa | O que faz | Entrega | Escolha da pesquisadora | No QIIME 2 |
|---|---|---|---|---|---|
| 3 | Qualidade e limpeza (`limpeza`) | Mostra a qualidade e corta adaptadores e pontas de baixa confiança. | leituras limpas | ferramenta e limites do corte | `mosh demux summarize`<br>`mosh cutadapt trim-paired` |
| 4 | Retirada do hospedeiro (`hospedeiro`) | Tira as leituras que pertencem à pessoa, planta ou animal de onde veio a amostra. | leituras sem hospedeiro | qual genoma de hospedeiro | `mosh quality-control filter-reads`<br>`mosh annotate filter-reads-pangenome` |
| 5 | Montagem (`montagem`) | Emenda leituras curtas em trechos longos, chamados contigs, e mede os contigs. | contigs e relatório QUAST | montador; cada amostra sozinha ou grupos juntos | `mosh assembly assemble-megahit`<br>`mosh assembly evaluate-quast` |
| 6 | Separação em genomas (`genomas`) | Agrupa contigs que parecem vir do mesmo organismo. Cada grupo é um MAG. | um FASTA por genoma | ferramentas e tamanho mínimo do contig | `mosh assembly index-contigs`<br>`mosh assembly map-reads`<br>`mosh annotate bin-contigs-metabat` |
| 7 | Medida de cada genoma (`mags`) | Mede quanto do genoma foi recuperado e quanto veio de outro organismo. | completude e contaminação por genoma | ferramenta, e os limites para manter um genoma | `mosh annotate evaluate-busco`<br>`mosh annotate filter-mags` |
| 8 | Nome dos organismos (`taxonomia`) | Compara genomas com um banco de referência. | tabela genoma para linhagem | qual banco e qual versão | `mosh annotate classify-kraken2`<br>`mosh annotate estimate-bracken`<br>`mosh annotate classify-kaiju` |
| 9 | Genes e funções (`funcao`) | Procura genes nos genomas e diz a função conhecida de cada um. | lista de genes e funções | qual banco de funções | `mosh annotate search-orthologs-diamond`<br>`mosh annotate map-eggnog`<br>`mosh annotate extract-annotations` |

### Depois de rodar

Cada linha é um comando seu.

| Nº | Etapa | O que faz | Entrega | Escolha da pesquisadora | No QIIME 2 |
|---|---|---|---|---|---|
| 10 | Números da corrida (`conferir`) | Lê os números dos relatórios do pipeline (arquivos entregues e MultiQC) e compara com as regras que você escreveu. | métricas da corrida em .amplisentinel/metrics/ | os limites de cada regra |  |
| 11 | Guardar (`guardar`) | Copia os resultados para fora deste computador e confere a cópia. Depois, clean libera espaço. | cópia conferida no destino configurado | quando apagar os FASTQ locais |  |

### Perguntas do estudo

Trabalha com as tabelas que o pipeline entregou.

| Nº | Etapa | O que faz | Entrega | Escolha da pesquisadora | No QIIME 2 |
|---|---|---|---|---|---|
| 12 | Análises do projeto (`analises`) | Compara amostras e grupos a partir da tabela de organismos ou de funções. | tabelas em .amplisentinel/metrics/ e figuras | a pergunta, os grupos e o método | `mosh taxa barplot`<br>`mosh diversity beta`<br>`mosh tools export` |

Onde confunde:

- **Planilha das amostras:** O nome da amostra precisa ser idêntico na planilha e nos arquivos, e não pode repetir. Editores de planilha podem trocar datas e números ao salvar.
- **Arquivos FASTQ:** Um arquivo por amostra é single-end; dois (R1 e R2) é paired-end. Se um arquivo só mistura todas as amostras (multiplexado), a separação (demux) vem antes desta etapa e fica fora do AmpliSentinel.
- **Qualidade e limpeza:** mosh é o nome do comando qiime no tutorial MOSHPIT. Aqui não há primer: o DNA inteiro foi sequenciado, não uma região só.
- **Retirada do hospedeiro:** No nf-core/mag esta etapa só roda quando host_genome ou host_fasta está declarado.
- **Medida de cada genoma:** O tutorial MOSHPIT também junta genomas repetidos (mosh annotate dereplicate-mags) e estima a abundância de cada um. A documentação do nf-core/mag 5.0.0 não lista a etapa de juntar repetidos.
- **Nome dos organismos:** No tutorial MOSHPIT o nome pode ser dado às leituras, sem montagem, ou aos genomas. São dois caminhos, não duas etapas seguidas.
- **Números da corrida:** As regras ficam em config/rules.yaml. Sem regra para um valor, o programa mostra só o valor.
- **Guardar:** publish envia os .qza, os .qzv, as métricas, os logs e os arquivos de results/ escolhidos na opção publish de config/runs.yaml; os outros continuam neste computador. clean só funciona depois de publish. Seus arquivos originais (samplesheet) nunca são apagados.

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

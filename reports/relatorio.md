# Clusterização do Iris com K-Means

Relatório gerado por `kmeans-iris relatorio`. Nenhum número aqui foi digitado à mão:
tudo vem de `src/kmeans_iris/`. A semente padrão é 42 e a dos experimentos está no
comando que gerou cada tabela.

## Resumo

| Item | Valor |
| --- | --- |
| Amostras | 150 |
| Atributos | 4 |
| Classes reais | 3 (setosa, versicolor, virginica) |
| Hopkins | 0,771 — tendência forte de agrupamento |
| k pelo cotovelo | 5 |
| k pela maior silhueta (curva) | 2 |
| k escolhido pelo Optuna (livre) | 2 |
| k entregue | 3 (definido pelo domínio) |
| Silhueta do modelo entregue | 0,5528 |
| ARI | 0,7302 |
| NMI | 0,7582 |
| Pureza | 0,8933 |
| Acurácia após mapeamento | 0,8933 |
| Estabilidade (ARI bootstrap, média) | 0,9797 |

A escolha de k merece uma frase própria: o Optuna, otimizando **silhueta**, escolhe
**k=2**; o modelo entregue usa **k=3** porque o enunciado define três espécies.
São decisões diferentes, e o relatório mostra as duas em vez de esconder a divergência.

## 1. Dados

O dataset é importado do scikit-learn (`load_iris`), como pede o desafio. O snapshot
`data/raw/iris.csv` é apenas uma cópia versionada para inspeção; um teste garante que
ele reproduz exatamente a fonte original.

| Verificação | Resultado |
| --- | --- |
| Amostras | 150 |
| Atributos | 4 |
| Valores ausentes | 0 |
| Amostras por classe | 50 |
| Impressão digital (SHA-256) | `aa06b8008ceba42e…` |

| classe | amostras |
| --- | ---: |
| setosa | 50 |
| versicolor | 50 |
| virginica | 50 |

O target existe, é balanceado e tem três valores — mas ele não participa de nenhuma
decisão de modelagem. Ele aparece na seção 5, onde é usado só para avaliar.

## 2. Análise exploratória

A EDA olha só os atributos: nenhuma figura desta seção usa os rótulos. As quatro
variáveis estão em centímetros, então a comparação de magnitudes entre elas já
antecipa o problema de escala que o K-Means vai enfrentar.

| atributo | n | media | desvio_padrao | minimo | q1 | mediana | q3 | maximo | amplitude | assimetria | curtose |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| comprimento_sepala | 150 | 5,843 | 0,828 | 4,300 | 5,100 | 5,800 | 6,400 | 7,900 | 3,600 | 0,315 | -0,552 |
| largura_sepala | 150 | 3,057 | 0,436 | 2,000 | 2,800 | 3,000 | 3,300 | 4,400 | 2,400 | 0,319 | 0,228 |
| comprimento_petala | 150 | 3,758 | 1,765 | 1,000 | 1,600 | 4,350 | 5,100 | 6,900 | 5,900 | -0,275 | -1,402 |
| largura_petala | 150 | 1,199 | 0,762 | 0,100 | 0,300 | 1,300 | 1,800 | 2,500 | 2,400 | -0,103 | -1,341 |

![Distribuição dos atributos](figuras/distribuicoes.png)

![Boxplots por atributo](figuras/boxplots.png)


Pares com |r| ≥ 0,8: `comprimento_sepala × comprimento_petala` (0,87), `comprimento_sepala × largura_petala` (0,82), `comprimento_petala × largura_petala` (0,96). A matriz completa:

| atributo | comprimento_sepala | largura_sepala | comprimento_petala | largura_petala |
| --- | ---: | ---: | ---: | ---: |
| comprimento_sepala | 1,000 | -0,118 | 0,872 | 0,818 |
| largura_sepala | -0,118 | 1,000 | -0,428 | -0,366 |
| comprimento_petala | 0,872 | -0,428 | 1,000 | 0,963 |
| largura_petala | 0,818 | -0,366 | 0,963 | 1,000 |

![Mapa de calor das correlações](figuras/heatmap_correlacao.png)

![Dispersão entre pares de atributos](figuras/dispersao_atributos.png)


Pela regra de 1,5 × IQR há **4 outlier(s)** no total:

| atributo | limite_inferior | limite_superior | n_outliers | percentual |
| --- | ---: | ---: | ---: | ---: |
| comprimento_sepala | 3,150 | 8,350 | 0 | 0,000 |
| largura_sepala | 2,050 | 4,050 | 4 | 2,667 |
| comprimento_petala | -3,650 | 10,350 | 0 | 0,000 |
| largura_petala | -1,950 | 4,050 | 0 | 0,000 |

Esses valores ficam no dataset: são flores reais, não erros de digitação. O K-Means
é sensível a eles; por isso a escala padronizada e a robusta são comparadas adiante.

### Existe estrutura para agrupar?

A estatística de Hopkins deu **0,771**
(tendência forte de agrupamento), com 15 pontos
uniformes e semente 42. Isso justifica tentar clustering —
não garante que o número certo de clusters seja 3.

## 3. Quantos clusters?

A curva abaixo varia k de 2 a 10 mantendo o restante da configuração fixo. A inércia
sempre cai com k; o cotovelo é onde ela para de cair rápido. A silhueta mede coesão
interna e separação externa, sem rótulos.

| k | inercia | silhueta | calinski_harabasz | davies_bouldin |
| --- | ---: | ---: | ---: | ---: |
| 2 | 222,3617 | 0,5818 | 251,3493 | 0,5933 |
| 3 | 139,8205 | 0,4599 | 241,9044 | 0,8336 |
| 4 | 114,0925 | 0,3869 | 207,2659 | 0,8698 |
| 5 | 90,9275 | 0,3459 | 202,9515 | 0,9483 |
| 6 | 81,5444 | 0,3171 | 183,1091 | 1,0537 |
| 7 | 72,6311 | 0,3202 | 173,0519 | 0,9905 |
| 8 | 62,5406 | 0,3387 | 174,3307 | 0,9150 |
| 9 | 55,1195 | 0,3424 | 174,2309 | 0,9032 |
| 10 | 47,3910 | 0,3518 | 181,3875 | 0,8748 |

- Cotovelo: **k=5**
- Maior silhueta: **k=2**
- Silhueta em k=3: **0,4599**
- Silhueta em k=2 (escolha do Optuna): **0,5818**
- Diferença entre k=2 e k=3: **0,1218**

![Inércia e silhueta por k](figuras/cotovelo_silhueta.png)


A divergência não é um erro de implementação: é o resultado esperado no Iris. A
silhueta premia grupos compactos e bem separados, e a espécie *setosa* forma um grupo
isolado. Com k=2, o algoritmo separa setosa de todo o resto e ganha silhueta alta;
com k=3, precisa dividir o bloco versicolor/virginica, que se sobrepõe, e a métrica
cai. Ou seja: **silhueta responde "quão bem separado", não "quantas espécies existem"**.

Por isso o modelo final fixa k=3 — o número vem do enunciado e do conhecimento do
dataset, não da métrica — e usa o Optuna para os demais hiperparâmetros.

## 4. Otimização com Optuna

O estudo otimiza a silhueta — uma métrica que **não vê os rótulos** — com busca TPE e
semente fixa. O espaço inclui `n_clusters`, `init`, `n_init`, `max_iter`, `tol` e a
escala dos atributos.

### 4.1 k livre

| Item | Valor |
| --- | --- |
| Trials | 60 |
| Melhor silhueta | 0,6810 |
| k escolhido | 2 |
| Escala | bruta |
| init | k-means++ |
| n_init | 1 |
| max_iter | 200 |
| tol | 0,000005 |

| hiperparâmetro | importancia |
| --- | ---: |
| n_clusters | 0,796 |
| n_init | 0,108 |
| max_iter | 0,036 |
| random_state | 0,035 |
| tol | 0,011 |
| init | 0,008 |
| escala | 0,008 |

![Importância dos hiperparâmetros](figuras/importancia_hiperparametros.png)


A importância ajuda a ler o estudo: quando `n_clusters` domina, o resto dos
hiperparâmetros é ajuste fino perto de uma decisão que a métrica já tomou.

### 4.2 k fixo em 3

Com k definido pelo domínio, o Optuna otimiza só o que sobra:

| Item | Valor |
| --- | --- |
| Trials | 60 |
| Melhor silhueta | 0,5528 |
| Escala | bruta |
| init | k-means++ |
| n_init | 6 |
| max_iter | 200 |
| tol | 0,001617 |

## 5. Avaliação contra as classes reais

Aqui os rótulos entram, e só aqui. ARI e NMI são invariantes à permutação: não
importa se o cluster 0 virou "virginica". A acurácia mapeada usa o algoritmo húngaro
para escolher o melhor emparelhamento.

| Métrica | Valor | O que mede |
| --- | --- | --- |
| ARI | 0,7302 | concordância com as classes, corrigida pelo acaso |
| NMI | 0,7582 | informação compartilhada, normalizada |
| AMI | 0,7551 | NMI ajustada pelo acaso |
| Homogeneidade | 0,7515 | cada cluster contém uma só espécie? |
| Completude | 0,7650 | cada espécie ficou num só cluster? |
| V-measure | 0,7582 | média harmônica das duas |
| Pureza | 0,8933 | fração na classe majoritária do cluster |
| Acurácia mapeada | 0,8933 | acertos após o emparelhamento |

| classe real | 0 | 1 | 2 |
| --- | ---: | ---: | ---: |
| setosa | 0 | 50 | 0 |
| versicolor | 48 | 0 | 2 |
| virginica | 14 | 0 | 36 |

| cluster | n | especie_dominante | pureza |
| --- | ---: | ---: | ---: |
| 0 | 62 | versicolor | 0,774 |
| 1 | 50 | setosa | 1,000 |
| 2 | 38 | virginica | 0,947 |

![Clusters encontrados](figuras/clusters_pca.png)

![Classes reais](figuras/classes_pca.png)

![Matriz de confusão cluster × espécie](figuras/matriz_confusao.png)

![Distribuição por espécie](figuras/boxplots_por_especie.png)

![Centroides em unidades originais](figuras/centroides.png)


Os boxplots por espécie — calculados depois do treino, só como diagnóstico — mostram
a mesma separação que o K-Means encontrou: as pétalas isolam a setosa, e versicolor e
virginica se sobrepõem na sépala.

Leitura: a setosa tende a sair inteira; o erro se concentra entre versicolor e
virginica, que ocupam a mesma região do espaço de atributos. Nenhum algoritmo de
partição euclidiana resolve isso sem inventar informação que os quatro atributos não
têm.

## 6. Estabilidade

O modelo é reajustado em 100 subamostras de 80%, com semente
fixa, e comparado ao agrupamento de referência pelo ARI.

| Estatística | ARI |
| --- | --- |
| Média | 0,9797 |
| Desvio padrão | 0,0534 |
| Mediana | 1,0000 |
| p05 | 0,9290 |
| p95 | 1,0000 |
| Mínimo | 0,5900 |
| Máximo | 1,0000 |

| cluster | n | classe_majoritaria | pureza | coesao_consenso |
| --- | ---: | ---: | ---: | ---: |
| 0 | 62 | versicolor | 0,774 | 0,968 |
| 1 | 50 | setosa | 1,000 | 1,000 |
| 2 | 38 | virginica | 0,947 | 1,000 |

![Distribuição do ARI em subamostras](figuras/estabilidade_bootstrap.png)

![Matriz de consenso entre amostras](figuras/consenso.png)


Todos os clusters são geometricamente estáveis, inclusive o que mistura duas espécies.
Isso é o ponto: **estabilidade mede reprodutibilidade, não acerto**. Um agrupamento
pode ser sempre o mesmo e ainda estar sempre errado em relação à espécie. Por isso a
estabilidade não substitui a matriz de confusão — ela responde outra pergunta.

## 7. O custo de otimizar com os rótulos (e por que não fazer)

Para medir o tamanho da tentação, o mesmo Optuna foi rodado com **ARI** como objetivo,
usando `y`. O resultado:

| Item | Valor |
| --- | --- |
| Melhor ARI encontrado | 0,7302 |
| k escolhido | 3 |
| Escala | bruta |
| ARI honesto (sem y) | 0,7302 |

Aqui o número não é maior: a busca honesta já havia encontrado a mesma configuração. Isso não valida o procedimento — significa apenas que, neste dataset pequeno, o ótimo com `y` coincide com o ótimo sem `y`. Em uma busca com mais liberdade, ou em dados com mais ruído, a inflação aparece. Escolher k e hiperparâmetros olhando para a resposta é vazamento:
no mundo real, `y` não existe no momento da clusterização. O modelo entregue continua
sendo o da seção 4.2, escolhido sem ver as classes.

## 8. Pétalas bastam?

A resolução oficial compara quatro atributos com apenas comprimento e largura da
pétala e conclui que a versão reduzida é melhor. A comparação é reproduzida abaixo
com o mesmo modelo final (k=3, configuração vencedora da seção 4.2):

| conjunto | n_atributos | silhueta | ari | nmi | pureza | acuracia_mapeada |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 atributos | 4 | 0,5528 | 0,7302 | 0,7582 | 0,8933 | 0,8933 |
| 2 pétalas | 2 | 0,6605 | 0,8857 | 0,8642 | 0,9600 | 0,9600 |
| 2 sépalas | 2 | 0,4451 | 0,6007 | 0,6467 | 0,8200 | 0,8200 |

A correlação de cada atributo com o código da espécie, calculada só agora, confirma o
que a EDA mostrava sem `y`:

| atributo | correlacao_com_especie |
| --- | ---: |
| comprimento_sepala | 0,783 |
| largura_sepala | -0,427 |
| comprimento_petala | 0,949 |
| largura_petala | 0,957 |

As pétalas são as únicas acima de 0,9; a largura da sépala tem correlação negativa.
Isso explica por que as pétalas separam melhor — mas escolher atributos por essa
correlação seria vazamento. A decisão vem da estrutura observada sem os rótulos; a
correlação é conferência.

![Clusters e espécies no espaço da pétala](figuras/petalas.png)


Com k=3, as pétalas alcançam ARI **0,8857** contra **0,7302**
dos quatro atributos. Neste recorte a conclusão da referência se confirma: as pétalas rendem um ARI maior. A explicação provável é que a largura da sépala adiciona uma direção de variação que não separa espécie alguma e ainda desloca os centroides.

A ressalva de método: escolher o conjunto de atributos olhando o ARI também é
vazamento. A decisão de usar pétalas precisa vir da EDA — que mostra
`comprimento_petala × largura_petala` com correlação alta e a sépala com
sobreposição —, e só depois o ARI mede o resultado.

### Efeito da escala

| escala | silhueta | ari | pureza | acuracia_mapeada |
| --- | ---: | ---: | ---: | ---: |
| padronizada | 0,4599 | 0,6201 | 0,8333 | 0,8333 |
| bruta | 0,5528 | 0,7302 | 0,8933 | 0,8933 |
| robusta | 0,4436 | 0,5803 | 0,8133 | 0,8133 |

Com os quatro atributos e k=3, a escala bruta dá ARI **0,7302** e a
padronizada **0,6201**. O número bruto é maior. Isso sustenta o resultado da referência, mas não o argumento dela: correlação com o target não é critério para escala de distância. O que acontece é que, sem padronizar, a pétala (maior variância) domina a distância euclidiana — o que, neste dataset, ajuda.

## 9. Comparação com a resolução oficial

A resolução publicada é um notebook que: monta um `DataFrame`, faz EDA colorida por
espécie, roda K-Means com `random_state=51`, otimiza **apenas `n_clusters`** numa
grade de 3 a 10 usando **ARI como objetivo**, e compara quatro atributos com duas
pétalas. Ela é reproduzida aqui com as mesmas escolhas:

| Item | Resolução oficial | Este projeto |
| --- | --- | --- |
| Objetivo do Optuna | ARI — vê `y` | silhueta — não vê `y` |
| Busca | só `n_clusters` (3–10) | 6 hiperparâmetros |
| Escala | bruta | bruta; as três foram comparadas |
| k encontrado | 3 | 3 (definido pelo domínio) |
| ARI com 4 atributos | 0,7302 | 0,7302 |
| Acurácia com 4 atributos | 0,8933 | 0,8933 |
| ARI só com pétalas | 0,8857 | 0,8857 |
| Acurácia (pétalas) | 0,9600 | 0,9600 |
| Estabilidade por subamostra | não testada | 100 repetições |
| Testes automatizados | nenhum | suíte `pytest` na CI |
| Execução | notebook manual | pacote, CLI, relatório e notebook na CI |

Dois pontos merecem atenção, e nenhum é detalhe de estilo:

1. **A grade começa em 3.** Com três classes e ARI como objetivo, o estudo não tem
   como escolher k=2; ele pode apenas confirmar o mínimo que já foi permitido. Não é
   uma descoberta de k, é uma restrição de busca.
2. **O objetivo usa `y`.** ARI é avaliação, não critério de escolha. Usá-lo produz um
   número que não é estimativa honesta — a seção 7 mostra o caso, inclusive quando o
   valor coincide com o da busca sem `y`.

Neste dataset, a silhueta escolheu a mesma escala bruta da referência. A conclusão
prática coincide; o critério não. A diferença importa porque um critério que usa `y`
não pode ser aplicado quando `y` não existe — que é o caso normal em clusterização.

O notebook da referência também afirma que não normalizar é melhor "porque existe
grande correlação entre os valores originais e o target". Correlação com o alvo não
decide escala; a seção anterior mede as duas opções. O resultado pode até favorecer a
escala bruta neste dataset, mas pelo motivo errado: variância, não correlação com a
resposta.

## 10. Comparação de modelos

| modelo | k | escala | silhueta | ari | nmi | pureza | acuracia_mapeada |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| K-Means padrão (k=3) | 3 | padronizada | 0,4599 | 0,6201 | 0,6595 | 0,8333 | 0,8333 |
| Optuna livre | 2 | bruta | 0,6810 | 0,5399 | 0,6565 | 0,6667 | 0,6667 |
| Optuna com k=3 | 3 | bruta | 0,5528 | 0,7302 | 0,7582 | 0,8933 | 0,8933 |

| escala | inercia | silhueta | calinski_harabasz | davies_bouldin |
| --- | ---: | ---: | ---: | ---: |
| padronizada | 139,8205 | 0,4599 | 241,9044 | 0,8336 |
| bruta | 78,8514 | 0,5528 | 561,6278 | 0,6620 |
| robusta | 73,1840 | 0,4436 | 177,6416 | 0,8306 |

![ARI e acurácia por cenário](figuras/comparacao_modelos.png)


A linha de base é o K-Means de livro-texto (k=3, k-means++, n_init=10, padronizado).
As três linhas usam a mesma avaliação; a diferença entre "Optuna livre" e as outras
é justamente o k. Silhuetas de escalas diferentes não são estritamente comparáveis —
cada uma foi medida no espaço em que o modelo trabalhou —, mas mostram o quanto a
decisão de escala muda o desenho dos grupos.

## 11. Limitações

- O Iris é didático: 150 amostras, três classes balanceadas e atributos bem
  comportados. Os números não generalizam para dados reais.
- K-Means pressupõe clusters convexos, isotrópicos e separáveis por distância
  euclidiana. A silhueta pressupõe o mesmo, então as duas concordarem não é uma
  validação independente.
- ARI e NMI medem concordância com rótulos conhecidos; não medem utilidade. Um
  agrupamento útil pode ter ARI baixo se as classes não forem o que se quer separar.
- Estabilidade por subamostragem mostra que o resultado não depende de poucas
  amostras; não prova que os clusters sejam "verdadeiros".
- k=3 é uma decisão de domínio. Sem o enunciado, a silhueta escolheria k=2.
- Padronizar muda o resultado. A escolha está documentada e comparada, mas continua
  sendo uma escolha.
- A comparação de conjuntos de atributos usa k=3 fixo. Ela não prova que pétalas são
  sempre melhores; prova que, neste dataset e neste modelo, são.
- Amostras novas são atribuídas ao centroide mais próximo; não há probabilidade nem
  incerteza calibrada nessa atribuição.

## 12. Reprodutibilidade

```bash
pip install -e ".[dev]"
kmeans-iris resumo
kmeans-iris relatorio
pytest
```

- Semente da curva de k: 42
- Semente da amostragem do Optuna: 42
- Sementes internas do K-Means: amostradas pelo Optuna (`random_state`)
- Subamostras de estabilidade: 80%, semente 42
- Resolução oficial reproduzida com `random_state=51`, grade 3–10 e escala bruta
- Versões usadas: scikit-learn 1.10.0, numpy 2.5.5,
  pandas 3.1.2, optuna 5.1.0

## Apêndice: tarefas do desafio

| Tarefa | Onde |
| --- | --- |
| Importar o Iris | `dados.carregar` |
| EDA e distribuição dos atributos | `perfil.descritivas`, `distribuicoes.png`, `boxplots.png` |
| Implementar K-Means | `clustering.ajustar`, `clustering.curva_k` |
| Otimizar hiperparâmetros com Optuna | `otimizacao.otimizar` |
| Avaliar com as classes reais | `avaliacao.avaliar`, `matriz_confusao.png` |
| Comparar atributos | `experimentos.comparar_conjuntos`, `petalas.png` |
| Comparar com a resolução oficial | `experimentos.reproduzir_resolucao_oficial` |
| Estabilidade | `estabilidade.aris_subamostragem`, `consenso.png` |

# Clusterização do Iris com K-Means

[![CI](https://github.com/diegobelarmino/kmeans-iris/actions/workflows/ci.yml/badge.svg)](https://github.com/diegobelarmino/kmeans-iris/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Pipeline completo de aprendizado não supervisionado no dataset Iris: EDA,
K-Means, otimização de hiperparâmetros com **Optuna**, avaliação com ARI/NMI,
estabilidade por subamostragem e comparação com a resolução oficial da Rocketseat.

Desafio da formação de Machine Learning da [Rocketseat](https://app.rocketseat.com.br/projects/desenvolvimento-de-ia-k-means).

## O achado principal

O Optuna, otimizando **silhueta**, escolhe **k=2**. O enunciado define **três
espécies**. O modelo entregue usa **k=3**.

| Leitura | k | Silhueta |
| --- | ---: | ---: |
| Maior silhueta | 2 | 0,5818 |
| Cotovelo da inércia | 5 | — |
| k definido pelo domínio | 3 | 0,4599 |

E isso não é bug: a silhueta mede separação geométrica, não correspondência com as
espécies. A *setosa* forma um grupo isolado; com k=2, o algoritmo separa setosa do
resto e ganha silhueta alta. Com k=3, precisa dividir versicolor/virginica, que se
sobrepõem, e a métrica cai.

**Silhueta responde "quão bem separado", não "quantas espécies existem".** O projeto
mostra a divergência em vez de escolher o número que deixa o gráfico mais bonito.

## Resultado do modelo entregue

k=3 fixo por domínio; os demais hiperparâmetros otimizados por silhueta, sem ver `y`.

| Métrica | Valor |
| --- | ---: |
| ARI | 0,7302 |
| NMI | 0,7582 |
| Pureza | 0,8933 |
| Acurácia após mapeamento húngaro | 0,8933 |
| Silhueta | 0,5528 |
| Estabilidade (ARI em 100 subamostras) | 0,9797 |
| p05 da estabilidade | 0,9290 |

A busca honesta escolheu a **escala bruta** — a mesma da resolução oficial. A
conclusão prática coincide; o critério não: aqui a decisão veio da silhueta, sem os
rótulos.

## Estabilidade alta não significa acerto

O cluster que mistura versicolor e virginica é **perfeitamente reprodutível**
(coesão 0,968 no consenso) e ainda assim só 77,4% puro. Estabilidade mede se o
resultado se repete; não mede se ele está certo. Por isso a matriz de confusão
continua necessária.

## Pétalas bastam?

A resolução oficial conclui que usar só as duas pétalas melhora o resultado. A
comparação se confirma com o mesmo modelo (k=3):

| Conjunto | Atributos | ARI | Acurácia |
| --- | ---: | ---: | ---: |
| Quatro atributos | 4 | 0,7302 | 0,8933 |
| Só pétalas | 2 | **0,8857** | **0,9600** |
| Só sépalas | 2 | 0,6007 | 0,8200 |

A ressalva de método: escolher o conjunto de atributos olhando o ARI também é
vazamento. A decisão de usar pétalas vem da EDA — correlação de 0,96 entre comprimento
e largura da pétala —, e só depois o ARI mede o resultado. A correlação com a espécie
(0,949 e 0,957) é calculada apenas como diagnóstico, nunca como critério de seleção.

## Comparação com a resolução oficial

Resolução publicada em
[`rocketseat-education/Desenvolvimento-de-IA`](https://github.com/rocketseat-education/Desenvolvimento-de-IA/blob/main/ia-para-produtos-desafio-kmeans/desafio-kmeans.ipynb).
Os números publicados no notebook são reproduzidos exatamente:

| Item | Resolução oficial | Este projeto |
| --- | --- | --- |
| Objetivo do Optuna | ARI — usa `y` | silhueta — não usa `y` |
| Espaço de busca | só `n_clusters`, grade 3–10 | 6 hiperparâmetros |
| Escala | bruta, justificada pela correlação com `y` | bruta, escolhida pela silhueta entre 3 opções |
| k encontrado | 3 (mínimo da grade) | 3 (definido pelo domínio) |
| ARI com 4 atributos | 0,7302 | 0,7302 |
| Acurácia com 4 atributos | 0,8933 | 0,8933 |
| ARI só com pétalas | 0,8857 | 0,8857 |
| Acurácia só com pétalas | 0,9600 | 0,9600 |
| Estabilidade | não testada | 100 subamostras, ARI 0,9797 |
| Testes automatizados | nenhum | 134 testes, `ruff` e notebook na CI |
| Execução | notebook manual | pacote + CLI + relatório + notebook na CI |

Dois problemas de método, nenhum de estilo:

1. **A grade começa em 3.** Com três classes e ARI como objetivo, o estudo não pode
   escolher k=2; só confirma o mínimo permitido. Não é descoberta de k, é restrição
   de busca.
2. **O objetivo usa `y`.** ARI é avaliação. Usá-lo para escolher o modelo produz um
   número que não é estimativa honesta. A referência faz isso abertamente.

O notebook também afirma que não normalizar é melhor "porque existe grande correlação
entre os valores originais e o target". Correlação com o alvo não decide escala de
distância. O número bruto de fato é maior neste dataset (0,7302 contra 0,6201 da
padronizada), mas por variância — a pétala domina a distância euclidiana —, não por
causa da correlação com a resposta.

## O custo de otimizar com os rótulos

O mesmo Optuna rodado com ARI como objetivo encontra **0,7302**, o mesmo valor da
busca honesta. Neste dataset pequeno, o ótimo com `y` coincide com o ótimo sem `y` —
o que **não valida o procedimento**. Significa só que o vazamento não inflou nada
aqui; em dados com mais ruído, ou numa busca com mais liberdade, ele infla. Um número
que só pode ser calculado porque a resposta é conhecida não é uma estimativa.

## Tarefas do desafio

| Tarefa | Onde |
| --- | --- |
| Importar o Iris | `dados.carregar` |
| EDA e distribuição dos atributos | `perfil.descritivas`, `distribuicoes.png`, `boxplots.png` |
| Implementar K-Means | `clustering.ajustar`, `clustering.curva_k` |
| Otimizar hiperparâmetros com Optuna | `otimizacao.otimizar` |
| Avaliar a qualidade com as classes | `avaliacao.avaliar`, `matriz_confusao.png` |
| Comparar atributos | `experimentos.comparar_conjuntos`, `petalas.png` |
| Comparar com a resolução oficial | `experimentos.reproduzir_resolucao_oficial` |
| Estabilidade | `estabilidade.aris_subamostragem`, `consenso.png` |

## Como rodar

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -e ".[dev]"

kmeans-iris resumo       # números principais no terminal
kmeans-iris relatorio    # reports/relatorio.md + 15 figuras
kmeans-iris tunar        # Optuna com k livre
kmeans-iris treinar      # salva o modelo em models/
kmeans-iris prever --comprimento-sepala 6.7 --largura-sepala 3.0 \
  --comprimento-petala 5.2 --largura-petala 2.3
```

Sem o console script: `python -m kmeans_iris relatorio`.

## Notebook

`notebooks/desafio.ipynb` — 41 células, execução passo a passo com as saídas salvas.
A CI executa o notebook inteiro a cada push: se uma célula quebrar, o build fica
vermelho.

## Estrutura

```text
src/kmeans_iris/
  dados.py          carga, validação e snapshot do Iris
  perfil.py         descritivas, correlação, outliers
  tendencia.py      estatística de Hopkins
  clustering.py     configuração, pipeline, curva de k, centroides
  otimizacao.py     Optuna + demonstração de vazamento
  avaliacao.py      ARI, NMI, pureza, acurácia mapeada, confusão
  estabilidade.py   subamostragem e matriz de consenso
  experimentos.py   pétalas × sépalas e reprodução da resolução oficial
  analise.py        execução completa reaproveitada por CLI, relatório e notebook
  persistencia.py   salvar e carregar modelo (joblib)
  graficos.py       15 figuras
  relatorio.py      reports/relatorio.md
  cli.py            resumo | relatorio | tunar | treinar | prever | exportar
tests/              134 testes
reports/            relatorio.md + figuras
notebooks/          desafio.ipynb executado
```

## Decisões de método

- **Os rótulos só aparecem na avaliação.** EDA, curva de k, escolha de escala e
  otimização rodam sem `y`. A exceção é a seção de vazamento, explicitamente marcada
  como diagnóstico.
- **k livre e k fixo são estudos separados.** O primeiro mostra o que a silhueta
  escolheria; o segundo respeita o domínio e otimiza o resto.
- **Escala é hiperparâmetro.** Padronizada, bruta e robusta são comparadas; a
  vencedora é escolhida pela silhueta, não pelo ARI.
- **Estabilidade por subamostragem**, com semente e fração documentadas.
- **Reprodução fiel da resolução oficial** (`random_state=51`, grade 3–10, escala
  bruta), para comparar números, não para escolher modelo.
- **Nada de número digitado à mão** no relatório: tudo vem de `src/kmeans_iris/`.
- **Mudança de comportamento exige teste.**

## Limitações

- O Iris é didático: 150 amostras, três classes balanceadas, atributos bem
  comportados. Os números não generalizam.
- K-Means e silhueta compartilham as mesmas suposições (clusters convexos,
  isotrópicos, distância euclidiana). Concordarem não é validação independente.
- ARI e NMI medem concordância com rótulos conhecidos, não utilidade.
- Estabilidade prova reprodutibilidade, não verdade.
- k=3 é decisão de domínio. Sem o enunciado, a silhueta escolheria k=2.
- A comparação de atributos usa k=3 fixo; não prova que pétalas são sempre melhores.
- Amostras novas são atribuídas ao centroide mais próximo, sem probabilidade
  calibrada.

## Licença

MIT

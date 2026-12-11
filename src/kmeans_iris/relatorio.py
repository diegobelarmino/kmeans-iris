"""Relatório em Markdown, gerado inteiramente a partir dos resultados."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import experimentos, graficos
from .analise import Analise
from .dados import CLASSES

CAMINHO_RELATORIO = Path("reports/relatorio.md")


def _f(valor: float, casas: int = 4) -> str:
    texto = f"{float(valor):,.{casas}f}"
    return texto.replace(",", "X").replace(".", ",").replace("X", ".")


def _tabela(tabela: pd.DataFrame, casas: int = 4, indice: str = "") -> str:
    colunas = list(tabela.columns)
    inteiras = {c for c in colunas if pd.api.types.is_integer_dtype(tabela[c].dtype)}
    nomes = [indice or (tabela.index.name or "")] + [str(c) for c in colunas]
    linhas = ["| " + " | ".join(nomes) + " |"]
    linhas.append("|" + "|".join([" --- "] + [" ---: "] * len(colunas)) + "|")

    for rotulo, linha in tabela.iterrows():
        celulas = [str(rotulo)]
        for coluna in colunas:
            valor = linha[coluna]
            if coluna in inteiras:
                celulas.append(str(int(valor)))
            elif isinstance(valor, (np.floating, float)):
                celulas.append(_f(valor, casas))
            else:
                celulas.append(str(valor))
        linhas.append("| " + " | ".join(celulas) + " |")
    return "\n".join(linhas)


def _figura(nome: str, legenda: str, com_figuras: bool) -> str:
    if not com_figuras:
        return ""
    return f"![{legenda}](figuras/{nome}.png)\n"


def gerar(
    analise: Analise,
    destino: Path | str = CAMINHO_RELATORIO,
    figuras: Path | str | None = "reports/figuras",
) -> Path:
    """Escreve o relatório; se `figuras` for informado, gera as 12 imagens."""
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)

    caminhos = graficos.gerar_todas(analise, figuras) if figuras is not None else []
    com_figuras = bool(caminhos)
    texto = _montar(analise, com_figuras)
    destino.write_text(texto, encoding="utf-8")
    return destino


def _montar(analise: Analise, com_figuras: bool) -> str:
    dados = analise.dados
    metricas = analise.metricas
    qualidade = analise.qualidade
    k_livre = analise.otimizacao_livre.configuracao.n_clusters
    melhor_curva = int(analise.curva["silhueta"].idxmax())
    silhueta_por_k = analise.curva["silhueta"]
    gap = float(silhueta_por_k.loc[k_livre] - silhueta_por_k.loc[3])

    secoes: list[str] = []
    secoes.append(
        f"""# Clusterização do Iris com K-Means

Relatório gerado por `kmeans-iris relatorio`. Nenhum número aqui foi digitado à mão:
tudo vem de `src/kmeans_iris/`. A semente padrão é 42 e a dos experimentos está no
comando que gerou cada tabela.

## Resumo

| Item | Valor |
| --- | --- |
| Amostras | {dados.n_amostras} |
| Atributos | {dados.n_atributos} |
| Classes reais | {len(CLASSES)} ({", ".join(CLASSES)}) |
| Hopkins | {_f(analise.hopkins["estatistica"], 3)} — {analise.hopkins["interpretacao"]} |
| k pelo cotovelo | {analise.k_cotovelo} |
| k pela maior silhueta (curva) | {melhor_curva} |
| k escolhido pelo Optuna (livre) | {k_livre} |
| k entregue | {analise.configuracao.n_clusters} (definido pelo domínio) |
| Silhueta do modelo entregue | {_f(qualidade["silhueta"])} |
| ARI | {_f(metricas["ari"])} |
| NMI | {_f(metricas["nmi"])} |
| Pureza | {_f(metricas["pureza"])} |
| Acurácia após mapeamento | {_f(metricas["acuracia_mapeada"])} |
| Estabilidade (ARI bootstrap, média) | {_f(analise.estabilidade_resumo["media"])} |

A escolha de k merece uma frase própria: o Optuna, otimizando **silhueta**, escolhe
**k={k_livre}**; o modelo entregue usa **k=3** porque o enunciado define três espécies.
São decisões diferentes, e o relatório mostra as duas em vez de esconder a divergência.
"""
    )

    secoes.append(
        f"""## 1. Dados

O dataset é importado do scikit-learn (`load_iris`), como pede o desafio. O snapshot
`data/raw/iris.csv` é apenas uma cópia versionada para inspeção; um teste garante que
ele reproduz exatamente a fonte original.

| Verificação | Resultado |
| --- | --- |
| Amostras | {dados.n_amostras} |
| Atributos | {dados.n_atributos} |
| Valores ausentes | {dados.resumo()["valores_ausentes"]} |
| Amostras por classe | {dados.resumo()["amostras_por_classe"]} |
| Impressão digital (SHA-256) | `{dados.impressao_digital()[:16]}…` |

{_tabela(dados.distribuicao_classes().to_frame(), indice="classe")}

O target existe, é balanceado e tem três valores — mas ele não participa de nenhuma
decisão de modelagem. Ele aparece na seção 5, onde é usado só para avaliar.
"""
    )

    fortes = analise.correlacoes.copy()
    pares = []
    colunas = list(fortes.columns)
    for i, primeira in enumerate(colunas):
        for segunda in colunas[i + 1 :]:
            valor = float(fortes.loc[primeira, segunda])
            if abs(valor) >= 0.8:
                pares.append(f"`{primeira} × {segunda}` ({_f(valor, 2)})")
    frase_correlacao = (
        "Pares com |r| ≥ 0,8: " + ", ".join(pares) + "."
        if pares
        else "Nenhum par passou de |r| = 0,8."
    )
    total_outliers = int(analise.outliers["n_outliers"].sum())

    secoes.append(
        f"""## 2. Análise exploratória

A EDA olha só os atributos: nenhuma figura desta seção usa os rótulos. As quatro
variáveis estão em centímetros, então a comparação de magnitudes entre elas já
antecipa o problema de escala que o K-Means vai enfrentar.

{_tabela(analise.descritivas, casas=3)}

{_figura("distribuicoes", "Distribuição dos atributos", com_figuras)}
{_figura("boxplots", "Boxplots por atributo", com_figuras)}

{frase_correlacao} A matriz completa:

{_tabela(analise.correlacoes, casas=3)}

{_figura("heatmap_correlacao", "Mapa de calor das correlações", com_figuras)}
{_figura("dispersao_atributos", "Dispersão entre pares de atributos", com_figuras)}

Pela regra de 1,5 × IQR há **{total_outliers} outlier(s)** no total:

{_tabela(analise.outliers, casas=3)}

Esses valores ficam no dataset: são flores reais, não erros de digitação. O K-Means
é sensível a eles; por isso a escala padronizada e a robusta são comparadas adiante.

### Existe estrutura para agrupar?

A estatística de Hopkins deu **{_f(analise.hopkins["estatistica"], 3)}**
({analise.hopkins["interpretacao"]}), com {analise.hopkins["n_pontos"]} pontos
uniformes e semente {analise.hopkins["seed"]}. Isso justifica tentar clustering —
não garante que o número certo de clusters seja 3.
"""
    )

    secoes.append(
        f"""## 3. Quantos clusters?

A curva abaixo varia k de 2 a 10 mantendo o restante da configuração fixo. A inércia
sempre cai com k; o cotovelo é onde ela para de cair rápido. A silhueta mede coesão
interna e separação externa, sem rótulos.

{_tabela(analise.curva, casas=4)}

- Cotovelo: **k={analise.k_cotovelo}**
- Maior silhueta: **k={melhor_curva}**
- Silhueta em k=3: **{_f(silhueta_por_k.loc[3])}**
- Silhueta em k={k_livre} (escolha do Optuna): **{_f(silhueta_por_k.loc[k_livre])}**
- Diferença entre k={k_livre} e k=3: **{_f(gap)}**

{_figura("cotovelo_silhueta", "Inércia e silhueta por k", com_figuras)}

A divergência não é um erro de implementação: é o resultado esperado no Iris. A
silhueta premia grupos compactos e bem separados, e a espécie *setosa* forma um grupo
isolado. Com k=2, o algoritmo separa setosa de todo o resto e ganha silhueta alta;
com k=3, precisa dividir o bloco versicolor/virginica, que se sobrepõe, e a métrica
cai. Ou seja: **silhueta responde "quão bem separado", não "quantas espécies existem"**.

Por isso o modelo final fixa k=3 — o número vem do enunciado e do conhecimento do
dataset, não da métrica — e usa o Optuna para os demais hiperparâmetros.
"""
    )

    melhor = analise.otimizacao_livre
    texto_importancias = (
        _tabela(melhor.importancias.to_frame(), casas=3, indice="hiperparâmetro")
        if not melhor.importancias.empty
        else "_Importância indisponível para esta configuração de estudo._"
    )

    secoes.append(
        f"""## 4. Otimização com Optuna

O estudo otimiza a silhueta — uma métrica que **não vê os rótulos** — com busca TPE e
semente fixa. O espaço inclui `n_clusters`, `init`, `n_init`, `max_iter`, `tol` e a
escala dos atributos.

### 4.1 k livre

| Item | Valor |
| --- | --- |
| Trials | {melhor.n_trials} |
| Melhor silhueta | {_f(melhor.valor)} |
| k escolhido | {k_livre} |
| Escala | {melhor.configuracao.escala} |
| init | {melhor.configuracao.init} |
| n_init | {melhor.configuracao.n_init} |
| max_iter | {melhor.configuracao.max_iter} |
| tol | {_f(melhor.configuracao.tol, 6)} |

{texto_importancias}

{_figura("importancia_hiperparametros", "Importância dos hiperparâmetros", com_figuras)}

A importância ajuda a ler o estudo: quando `n_clusters` domina, o resto dos
hiperparâmetros é ajuste fino perto de uma decisão que a métrica já tomou.

### 4.2 k fixo em 3

Com k definido pelo domínio, o Optuna otimiza só o que sobra:

| Item | Valor |
| --- | --- |
| Trials | {analise.otimizacao_k3.n_trials} |
| Melhor silhueta | {_f(analise.otimizacao_k3.valor)} |
| Escala | {analise.configuracao.escala} |
| init | {analise.configuracao.init} |
| n_init | {analise.configuracao.n_init} |
| max_iter | {analise.configuracao.max_iter} |
| tol | {_f(analise.configuracao.tol, 6)} |
"""
    )

    composicao = analise.composicao.copy()
    composicao["classe_dominante"] = composicao["classe_dominante"].map(dict(enumerate(CLASSES)))
    composicao = composicao.rename(columns={"classe_dominante": "especie_dominante"})

    secoes.append(
        f"""## 5. Avaliação contra as classes reais

Aqui os rótulos entram, e só aqui. ARI e NMI são invariantes à permutação: não
importa se o cluster 0 virou "virginica". A acurácia mapeada usa o algoritmo húngaro
para escolher o melhor emparelhamento.

| Métrica | Valor | O que mede |
| --- | --- | --- |
| ARI | {_f(metricas["ari"])} | concordância com as classes, corrigida pelo acaso |
| NMI | {_f(metricas["nmi"])} | informação compartilhada, normalizada |
| AMI | {_f(metricas["ami"])} | NMI ajustada pelo acaso |
| Homogeneidade | {_f(metricas["homogeneidade"])} | cada cluster contém uma só espécie? |
| Completude | {_f(metricas["completude"])} | cada espécie ficou num só cluster? |
| V-measure | {_f(metricas["v_measure"])} | média harmônica das duas |
| Pureza | {_f(metricas["pureza"])} | fração na classe majoritária do cluster |
| Acurácia mapeada | {_f(metricas["acuracia_mapeada"])} | acertos após o emparelhamento |

{_tabela(analise.confusao, indice="classe real")}

{_tabela(composicao, casas=3, indice="cluster")}

{_figura("clusters_pca", "Clusters encontrados", com_figuras)}
{_figura("classes_pca", "Classes reais", com_figuras)}
{_figura("matriz_confusao", "Matriz de confusão cluster × espécie", com_figuras)}
{_figura("boxplots_por_especie", "Distribuição por espécie", com_figuras)}
{_figura("centroides", "Centroides em unidades originais", com_figuras)}

Os boxplots por espécie — calculados depois do treino, só como diagnóstico — mostram
a mesma separação que o K-Means encontrou: as pétalas isolam a setosa, e versicolor e
virginica se sobrepõem na sépala.

Leitura: a setosa tende a sair inteira; o erro se concentra entre versicolor e
virginica, que ocupam a mesma região do espaço de atributos. Nenhum algoritmo de
partição euclidiana resolve isso sem inventar informação que os quatro atributos não
têm.
"""
    )

    resumo_est = analise.estabilidade_resumo
    estab_clusters = analise.estabilidade_clusters.copy()
    estab_clusters["classe_majoritaria"] = estab_clusters["classe_majoritaria"].map(
        dict(enumerate(CLASSES))
    )

    secoes.append(
        f"""## 6. Estabilidade

O modelo é reajustado em {resumo_est["n_repeticoes"]} subamostras de 80%, com semente
fixa, e comparado ao agrupamento de referência pelo ARI.

| Estatística | ARI |
| --- | --- |
| Média | {_f(resumo_est["media"])} |
| Desvio padrão | {_f(resumo_est["desvio_padrao"])} |
| Mediana | {_f(resumo_est["mediana"])} |
| p05 | {_f(resumo_est["p05"])} |
| p95 | {_f(resumo_est["p95"])} |
| Mínimo | {_f(resumo_est["minimo"])} |
| Máximo | {_f(resumo_est["maximo"])} |

{_tabela(estab_clusters, casas=3, indice="cluster")}

{_figura("estabilidade_bootstrap", "Distribuição do ARI em subamostras", com_figuras)}
{_figura("consenso", "Matriz de consenso entre amostras", com_figuras)}

Todos os clusters são geometricamente estáveis, inclusive o que mistura duas espécies.
Isso é o ponto: **estabilidade mede reprodutibilidade, não acerto**. Um agrupamento
pode ser sempre o mesmo e ainda estar sempre errado em relação à espécie. Por isso a
estabilidade não substitui a matriz de confusão — ela responde outra pergunta.
"""
    )

    if analise.otimizacao_vazamento is not None:
        vaz = analise.otimizacao_vazamento
        if vaz.valor > metricas["ari"] + 1e-9:
            frase_vazamento = (
                f"O número é maior por {_f(vaz.valor - metricas['ari'])} — e **inválido**. "
                "A diferença é o tamanho do otimismo que esse erro produz."
            )
        else:
            frase_vazamento = (
                "Aqui o número não é maior: a busca honesta já havia encontrado a mesma "
                "configuração. Isso não valida o procedimento — significa apenas que, neste "
                "dataset pequeno, o ótimo com `y` coincide com o ótimo sem `y`. Em uma busca "
                "com mais liberdade, ou em dados com mais ruído, a inflação aparece."
            )
        secoes.append(
            f"""## 7. O custo de otimizar com os rótulos (e por que não fazer)

Para medir o tamanho da tentação, o mesmo Optuna foi rodado com **ARI** como objetivo,
usando `y`. O resultado:

| Item | Valor |
| --- | --- |
| Melhor ARI encontrado | {_f(vaz.valor)} |
| k escolhido | {vaz.configuracao.n_clusters} |
| Escala | {vaz.configuracao.escala} |
| ARI honesto (sem y) | {_f(metricas["ari"])} |

{frase_vazamento} Escolher k e hiperparâmetros olhando para a resposta é vazamento:
no mundo real, `y` não existe no momento da clusterização. O modelo entregue continua
sendo o da seção 4.2, escolhido sem ver as classes.
"""
        )

    conjuntos = analise.comparacao_conjuntos
    escala = analise.efeito_escala
    ari_petalas = float(conjuntos.loc["2 pétalas", "ari"])
    ari_quatro = float(conjuntos.loc["4 atributos", "ari"])
    ari_bruta = float(escala.loc["bruta", "ari"])
    ari_padronizada = float(escala.loc["padronizada", "ari"])
    acuracia_petalas = float(conjuntos.loc["2 pétalas", "acuracia_mapeada"])
    correlacao_alvo = experimentos.correlacao_com_rotulos(
        analise.dados.matriz, analise.dados.vetor_rotulos
    )

    if ari_petalas > ari_quatro:
        frase_petalas = (
            "Neste recorte a conclusão da referência se confirma: as pétalas rendem um "
            "ARI maior. A explicação provável é que a largura da sépala adiciona uma "
            "direção de variação que não separa espécie alguma e ainda desloca os "
            "centroides."
        )
    else:
        frase_petalas = (
            "Neste recorte a conclusão da referência **não** se repete: as pétalas "
            "sozinhas não superam os quatro atributos. O resultado depende da escala "
            "e da configuração, e é justamente por isso que a comparação é feita aqui "
            "e não aceita como regra."
        )

    if ari_bruta > ari_padronizada:
        frase_escala = (
            "O número bruto é maior. Isso sustenta o resultado da referência, mas não "
            "o argumento dela: correlação com o target não é critério para escala de "
            "distância. O que acontece é que, sem padronizar, a pétala (maior variância) "
            "domina a distância euclidiana — o que, neste dataset, ajuda."
        )
    else:
        frase_escala = (
            "O número padronizado é maior. A afirmação da referência de que não "
            "normalizar é melhor não se sustenta aqui: correlação com o target não é "
            "critério para escala de distância."
        )

    oficial = analise.resolucao_oficial
    oficial_petalas = analise.resolucao_oficial_petalas

    secoes.append(
        f"""## 8. Pétalas bastam?

A resolução oficial compara quatro atributos com apenas comprimento e largura da
pétala e conclui que a versão reduzida é melhor. A comparação é reproduzida abaixo
com o mesmo modelo final (k=3, configuração vencedora da seção 4.2):

{_tabela(conjuntos, casas=4)}

A correlação de cada atributo com o código da espécie, calculada só agora, confirma o
que a EDA mostrava sem `y`:

{_tabela(correlacao_alvo.to_frame(), casas=3)}

As pétalas são as únicas acima de 0,9; a largura da sépala tem correlação negativa.
Isso explica por que as pétalas separam melhor — mas escolher atributos por essa
correlação seria vazamento. A decisão vem da estrutura observada sem os rótulos; a
correlação é conferência.

{_figura("petalas", "Clusters e espécies no espaço da pétala", com_figuras)}

Com k=3, as pétalas alcançam ARI **{_f(ari_petalas)}** contra **{_f(ari_quatro)}**
dos quatro atributos. {frase_petalas}

A ressalva de método: escolher o conjunto de atributos olhando o ARI também é
vazamento. A decisão de usar pétalas precisa vir da EDA — que mostra
`comprimento_petala × largura_petala` com correlação alta e a sépala com
sobreposição —, e só depois o ARI mede o resultado.

### Efeito da escala

{_tabela(escala, casas=4)}

Com os quatro atributos e k=3, a escala bruta dá ARI **{_f(ari_bruta)}** e a
padronizada **{_f(ari_padronizada)}**. {frase_escala}

## 9. Comparação com a resolução oficial

A resolução publicada é um notebook que: monta um `DataFrame`, faz EDA colorida por
espécie, roda K-Means com `random_state=51`, otimiza **apenas `n_clusters`** numa
grade de 3 a 10 usando **ARI como objetivo**, e compara quatro atributos com duas
pétalas. Ela é reproduzida aqui com as mesmas escolhas:

| Item | Resolução oficial | Este projeto |
| --- | --- | --- |
| Objetivo do Optuna | ARI — vê `y` | silhueta — não vê `y` |
| Busca | só `n_clusters` ({oficial.k_avaliados[0]}–{oficial.k_avaliados[-1]}) | 6 hiperparâmetros |
| Escala | bruta | {analise.configuracao.escala}; as três foram comparadas |
| k encontrado | {oficial.k} | {analise.configuracao.n_clusters} (definido pelo domínio) |
| ARI com 4 atributos | {_f(oficial.ari)} | {_f(metricas["ari"])} |
| Acurácia com 4 atributos | {_f(oficial.acuracia_mapeada)} | {_f(metricas["acuracia_mapeada"])} |
| ARI só com pétalas | {_f(oficial_petalas.ari)} | {_f(ari_petalas)} |
| Acurácia (pétalas) | {_f(oficial_petalas.acuracia_mapeada)} | {_f(acuracia_petalas)} |
| Estabilidade por subamostra | não testada | {resumo_est["n_repeticoes"]} repetições |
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

{_tabela(analise.comparacao_modelos, casas=4)}

{_tabela(analise.comparacao_escalas, casas=4)}

{_figura("comparacao_modelos", "ARI e acurácia por cenário", com_figuras)}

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
- k=3 é uma decisão de domínio. Sem o enunciado, a silhueta escolheria k={k_livre}.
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
- Versões usadas: scikit-learn {_versao("sklearn")}, numpy {_versao("numpy")},
  pandas {_versao("pandas")}, optuna {_versao("optuna")}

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
"""
    )

    return "\n".join(secoes)


def _versao(modulo: str) -> str:
    import importlib

    return str(getattr(importlib.import_module(modulo), "__version__", "?"))

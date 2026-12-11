"""Figuras do relatório. Todas são geradas por código, sem captura manual."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analise import Analise
from .dados import ATRIBUTOS, CLASSES

CORES_CLUSTER = ("#7F7F7F", "#9467BD", "#17BECF", "#BCBD22", "#8C564B", "#E377C2")
CORES_CLASSE = {"setosa": "#4C72B0", "versicolor": "#DD8452", "virginica": "#55A868"}
NOME_CURTO = {
    "comprimento_sepala": "comp. sépala",
    "largura_sepala": "larg. sépala",
    "comprimento_petala": "comp. pétala",
    "largura_petala": "larg. pétala",
}


def _num(valor: float, casas: int = 2) -> str:
    return f"{valor:.{casas}f}".replace(".", ",")


def _salvar(fig: plt.Figure, caminho: Path) -> Path:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(caminho, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return caminho


def distribuicoes(analise: Analise, caminho: Path) -> Path:
    fig, eixos = plt.subplots(2, 2, figsize=(11, 7))
    for eixo, atributo in zip(eixos.ravel(), ATRIBUTOS, strict=True):
        valores = analise.dados.atributos[atributo]
        eixo.hist(valores, bins=15, color="#4C72B0", edgecolor="white", alpha=0.85)
        eixo.axvline(valores.mean(), color="#C44E52", linestyle="--", label="média")
        eixo.axvline(valores.median(), color="#55A868", linestyle=":", label="mediana")
        eixo.set_title(NOME_CURTO[atributo])
        eixo.set_xlabel("cm")
        eixo.set_ylabel("amostras")
    eixos[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Distribuição dos atributos (150 amostras)")
    fig.tight_layout()
    return _salvar(fig, caminho)


def boxplots(analise: Analise, caminho: Path) -> Path:
    fig, eixos = plt.subplots(1, 4, figsize=(13, 4.5))
    for eixo, atributo in zip(eixos, ATRIBUTOS, strict=True):
        eixo.boxplot(
            analise.dados.atributos[atributo],
            patch_artist=True,
            boxprops={"facecolor": "#A6CEE3", "edgecolor": "#1F4E79"},
            medianprops={"color": "#C44E52", "linewidth": 2},
            flierprops={"marker": "o", "markersize": 4, "markerfacecolor": "#C44E52"},
        )
        eixo.set_title(NOME_CURTO[atributo], fontsize=10)
        eixo.set_ylabel("cm")
        eixo.set_xticks([])
    fig.suptitle("Boxplots por atributo — outliers pela regra de 1,5 × IQR")
    fig.tight_layout()
    return _salvar(fig, caminho)


def dispersao_atributos(analise: Analise, caminho: Path) -> Path:
    pares = (
        ("comprimento_sepala", "largura_sepala"),
        ("comprimento_petala", "largura_petala"),
        ("comprimento_sepala", "comprimento_petala"),
        ("largura_sepala", "largura_petala"),
    )
    fig, eixos = plt.subplots(2, 2, figsize=(10, 8))
    for eixo, (x, y) in zip(eixos.ravel(), pares, strict=True):
        eixo.scatter(
            analise.dados.atributos[x],
            analise.dados.atributos[y],
            s=18,
            alpha=0.7,
            color="#4C72B0",
            edgecolor="none",
        )
        eixo.set_xlabel(NOME_CURTO[x])
        eixo.set_ylabel(NOME_CURTO[y])
    fig.suptitle("Dispersão entre pares de atributos (sem os rótulos)")
    fig.tight_layout()
    return _salvar(fig, caminho)


def heatmap_correlacao(analise: Analise, caminho: Path) -> Path:
    matriz = analise.correlacoes.to_numpy()
    fig, eixo = plt.subplots(figsize=(7.5, 6))
    imagem = eixo.imshow(matriz, cmap="coolwarm", vmin=-1, vmax=1)
    eixo.set_xticks(
        range(len(ATRIBUTOS)), [NOME_CURTO[a] for a in ATRIBUTOS], rotation=30, ha="right"
    )
    eixo.set_yticks(range(len(ATRIBUTOS)), [NOME_CURTO[a] for a in ATRIBUTOS])
    for i in range(len(ATRIBUTOS)):
        for j in range(len(ATRIBUTOS)):
            cor = "white" if abs(matriz[i, j]) > 0.6 else "black"
            eixo.text(j, i, _num(matriz[i, j]), ha="center", va="center", color=cor)
    fig.colorbar(imagem, ax=eixo, shrink=0.8, label="Pearson")
    eixo.set_title("Correlação entre atributos")
    fig.tight_layout()
    return _salvar(fig, caminho)


def cotovelo_silhueta(analise: Analise, caminho: Path) -> Path:
    curva = analise.curva
    fig, (eixo_inercia, eixo_silhueta) = plt.subplots(1, 2, figsize=(12, 4.8))

    eixo_inercia.plot(curva.index, curva["inercia"], marker="o", color="#4C72B0")
    eixo_inercia.axvline(
        analise.k_cotovelo,
        color="#C44E52",
        linestyle="--",
        label=f"cotovelo: k={analise.k_cotovelo}",
    )
    eixo_inercia.set_title("Inércia por k")
    eixo_inercia.set_xlabel("k")
    eixo_inercia.set_ylabel("inércia")
    eixo_inercia.legend(frameon=False)

    eixo_silhueta.plot(curva.index, curva["silhueta"], marker="o", color="#55A868")
    melhor = int(curva["silhueta"].idxmax())
    eixo_silhueta.axvline(
        melhor,
        color="#4C72B0",
        linestyle="--",
        label=f"melhor silhueta: k={melhor}",
    )
    eixo_silhueta.axvline(3, color="#8172B2", linestyle=":", label="k=3 (domínio)")
    eixo_silhueta.set_title("Silhueta por k")
    eixo_silhueta.set_xlabel("k")
    eixo_silhueta.set_ylabel("silhueta")
    eixo_silhueta.legend(frameon=False, fontsize=8)

    fig.suptitle("Duas leituras para o número de clusters")
    fig.tight_layout()
    return _salvar(fig, caminho)


def clusters_pca(analise: Analise, caminho: Path) -> Path:
    fig, eixo = plt.subplots(figsize=(8, 6))
    for cluster in np.unique(analise.clusters):
        mascara = analise.clusters == cluster
        eixo.scatter(
            analise.projecao[mascara, 0],
            analise.projecao[mascara, 1],
            s=26,
            alpha=0.8,
            color=CORES_CLUSTER[int(cluster) % len(CORES_CLUSTER)],
            label=f"cluster {int(cluster)} (n={int(mascara.sum())})",
        )
    centroides = analise.modelo.named_steps["kmeans"].cluster_centers_
    projetados = analise.pca.transform(centroides)
    eixo.scatter(
        projetados[:, 0],
        projetados[:, 1],
        marker="X",
        s=180,
        color="black",
        edgecolor="white",
        linewidth=1.2,
        label="centroides",
        zorder=5,
    )
    eixo.set_xlabel(f"PC1 ({analise.variancia_pca[0]:.1%})")
    eixo.set_ylabel(f"PC2 ({analise.variancia_pca[1]:.1%})")
    eixo.set_title("Clusters encontrados (projeção PCA)")
    eixo.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return _salvar(fig, caminho)


def classes_pca(analise: Analise, caminho: Path) -> Path:
    nomes = analise.dados.nomes_rotulos()
    fig, eixo = plt.subplots(figsize=(8, 6))
    for classe in CLASSES:
        mascara = nomes == classe
        eixo.scatter(
            analise.projecao[mascara, 0],
            analise.projecao[mascara, 1],
            s=26,
            alpha=0.8,
            color=CORES_CLASSE[classe],
            label=classe,
        )
    eixo.set_xlabel(f"PC1 ({analise.variancia_pca[0]:.1%})")
    eixo.set_ylabel(f"PC2 ({analise.variancia_pca[1]:.1%})")
    eixo.set_title("Classes reais, para comparação (nunca usadas no treino)")
    eixo.legend(frameon=False)
    fig.tight_layout()
    return _salvar(fig, caminho)


def matriz_confusao(analise: Analise, caminho: Path) -> Path:
    tabela = analise.confusao
    fig, eixo = plt.subplots(figsize=(7, 5.5))
    imagem = eixo.imshow(tabela.to_numpy(), cmap="Blues")
    eixo.set_xticks(range(len(tabela.columns)), [f"cluster {c}" for c in tabela.columns])
    eixo.set_yticks(range(len(tabela.index)), list(tabela.index))
    eixo.set_xlabel("cluster")
    eixo.set_ylabel("classe real")
    limite = tabela.to_numpy().max()
    for i in range(tabela.shape[0]):
        for j in range(tabela.shape[1]):
            valor = int(tabela.iloc[i, j])
            cor = "white" if valor > limite / 2 else "black"
            eixo.text(j, i, valor, ha="center", va="center", color=cor, fontsize=11)
    fig.colorbar(imagem, ax=eixo, shrink=0.8, label="amostras")
    eixo.set_title("Clusters × espécies reais")
    fig.tight_layout()
    return _salvar(fig, caminho)


def centroides(analise: Analise, caminho: Path) -> Path:
    centros = analise.modelo.named_steps["kmeans"].cluster_centers_
    escala = analise.modelo.named_steps["escala"]
    if hasattr(escala, "inverse_transform"):
        centros = escala.inverse_transform(centros)
    tabela = pd.DataFrame(centros, columns=ATRIBUTOS)

    normalizada = (tabela - tabela.mean()) / tabela.std(ddof=0).replace(0, 1)
    fig, eixo = plt.subplots(figsize=(9, 4.8))
    imagem = eixo.imshow(normalizada.to_numpy(), cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    eixo.set_xticks(
        range(len(ATRIBUTOS)), [NOME_CURTO[a] for a in ATRIBUTOS], rotation=20, ha="right"
    )
    eixo.set_yticks(range(len(tabela)), [f"cluster {i}" for i in tabela.index])
    for i in range(tabela.shape[0]):
        for j in range(tabela.shape[1]):
            eixo.text(j, i, _num(tabela.iloc[i, j]), ha="center", va="center", fontsize=10)
    fig.colorbar(imagem, ax=eixo, shrink=0.85, label="z-score por atributo")
    eixo.set_title("Centroides em cm (cor = posição relativa entre clusters)")
    fig.tight_layout()
    return _salvar(fig, caminho)


def boxplots_por_especie(analise: Analise, caminho: Path) -> Path:
    """Boxplots por espécie — diagnóstico posterior, nunca usado no treino."""
    nomes = analise.dados.nomes_rotulos()
    matriz = analise.dados.matriz
    fig, eixos = plt.subplots(1, 4, figsize=(14, 4.6))

    for indice, (eixo, atributo) in enumerate(zip(eixos, ATRIBUTOS, strict=True)):
        grupos = [matriz[nomes == classe, indice] for classe in CLASSES]
        caixas = eixo.boxplot(
            grupos,
            patch_artist=True,
            tick_labels=list(CLASSES),
            medianprops={"color": "#333333", "linewidth": 1.5},
            flierprops={"marker": "o", "markersize": 4},
        )
        for caixa, classe in zip(caixas["boxes"], CLASSES, strict=True):
            caixa.set_facecolor(CORES_CLASSE[classe])
            caixa.set_alpha(0.75)
        eixo.set_title(NOME_CURTO[atributo], fontsize=10)
        eixo.set_ylabel("cm")
        eixo.tick_params(axis="x", rotation=25, labelsize=8)

    fig.suptitle("Distribuição por espécie — diagnóstico posterior, não usado no treino")
    fig.tight_layout()
    return _salvar(fig, caminho)


def petalas(analise: Analise, caminho: Path) -> Path:
    """A leitura que a resolução oficial usa: pétala × pétala."""
    matriz = analise.dados.matriz
    nomes = analise.dados.nomes_rotulos()
    centros = analise.modelo.named_steps["kmeans"].cluster_centers_
    escala = analise.modelo.named_steps["escala"]
    if hasattr(escala, "inverse_transform"):
        centros = escala.inverse_transform(centros)

    fig, (eixo_cluster, eixo_classe) = plt.subplots(1, 2, figsize=(13, 5.2))
    for cluster in np.unique(analise.clusters):
        mascara = analise.clusters == cluster
        eixo_cluster.scatter(
            matriz[mascara, 2],
            matriz[mascara, 3],
            s=26,
            alpha=0.8,
            color=CORES_CLUSTER[int(cluster) % len(CORES_CLUSTER)],
            label=f"cluster {int(cluster)}",
        )
    eixo_cluster.scatter(
        centros[:, 2],
        centros[:, 3],
        marker="X",
        s=160,
        color="black",
        edgecolor="white",
        label="centroides",
        zorder=5,
    )
    eixo_cluster.set_title("Clusters no espaço da pétala")
    eixo_cluster.legend(frameon=False, fontsize=8)

    for classe in CLASSES:
        mascara = nomes == classe
        eixo_classe.scatter(
            matriz[mascara, 2],
            matriz[mascara, 3],
            s=26,
            alpha=0.8,
            color=CORES_CLASSE[classe],
            label=classe,
        )
    eixo_classe.set_title("Espécies reais no espaço da pétala")
    eixo_classe.legend(frameon=False)

    for eixo in (eixo_cluster, eixo_classe):
        eixo.set_xlabel("comprimento da pétala (cm)")
        eixo.set_ylabel("largura da pétala (cm)")
    fig.tight_layout()
    return _salvar(fig, caminho)


def comparacao_modelos(analise: Analise, caminho: Path) -> Path:
    """ARI e acurácia dos cenários, com a resolução oficial em destaque."""
    oficial = analise.resolucao_oficial
    conjuntos = analise.comparacao_conjuntos
    modelos = analise.comparacao_modelos

    cenarios = [
        ("Resolução oficial*", oficial.ari, oficial.acuracia_mapeada),
        (
            "K-Means padrão (k=3)",
            modelos.loc["K-Means padrão (k=3)", "ari"],
            modelos.loc["K-Means padrão (k=3)", "acuracia_mapeada"],
        ),
        (
            "Optuna livre",
            modelos.loc["Optuna livre", "ari"],
            modelos.loc["Optuna livre", "acuracia_mapeada"],
        ),
        (
            "Optuna com k=3",
            modelos.loc["Optuna com k=3", "ari"],
            modelos.loc["Optuna com k=3", "acuracia_mapeada"],
        ),
        (
            "Só pétalas (k=3)",
            conjuntos.loc["2 pétalas", "ari"],
            conjuntos.loc["2 pétalas", "acuracia_mapeada"],
        ),
    ]

    nomes = [nome for nome, _, _ in cenarios]
    aris = [ari for _, ari, _ in cenarios]
    acuracias = [acuracia for _, _, acuracia in cenarios]
    posicoes = np.arange(len(nomes))

    fig, eixo = plt.subplots(figsize=(10, 5.4))
    eixo.barh(posicoes - 0.2, aris, height=0.38, color="#4C72B0", label="ARI")
    eixo.barh(posicoes + 0.2, acuracias, height=0.38, color="#55A868", label="acurácia mapeada")
    eixo.set_yticks(posicoes, nomes)
    eixo.invert_yaxis()
    eixo.set_xlim(0, 1.05)
    eixo.set_xlabel("valor")
    eixo.set_title("Comparação de cenários (* oficial otimizou ARI, usando y)")
    eixo.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=2,
    )
    for posicao, (ari, acuracia) in enumerate(zip(aris, acuracias, strict=True)):
        eixo.text(ari + 0.01, posicao - 0.2, _num(ari, 3), va="center", fontsize=8)
        eixo.text(acuracia + 0.01, posicao + 0.2, _num(acuracia, 3), va="center", fontsize=8)
    fig.tight_layout()
    return _salvar(fig, caminho)


def estabilidade_bootstrap(analise: Analise, caminho: Path) -> Path:
    valores = analise.estabilidade_aris
    fig, eixo = plt.subplots(figsize=(8, 4.8))
    eixo.hist(valores, bins=18, color="#55A868", edgecolor="white", alpha=0.9)
    eixo.axvline(
        valores.mean(), color="#C44E52", linestyle="--", label=f"média {_num(valores.mean(), 3)}"
    )
    eixo.axvline(
        float(np.quantile(valores, 0.05)),
        color="#8172B2",
        linestyle=":",
        label=f"p05 {_num(float(np.quantile(valores, 0.05)), 3)}",
    )
    eixo.set_xlabel("ARI entre o agrupamento de referência e a subamostra")
    eixo.set_ylabel("repetições")
    eixo.set_title("Estabilidade em subamostras de 80%")
    eixo.legend(frameon=False)
    fig.tight_layout()
    return _salvar(fig, caminho)


def consenso(analise: Analise, caminho: Path) -> Path:
    consenso = analise.consenso
    ordem = np.argsort(analise.clusters, kind="stable")
    ordenado = consenso[np.ix_(ordem, ordem)]

    fig, eixo = plt.subplots(figsize=(7.5, 6.5))
    imagem = eixo.imshow(ordenado, cmap="magma", vmin=0, vmax=1)
    limites = np.flatnonzero(np.diff(analise.clusters[ordem])) + 1
    for limite in limites:
        eixo.axhline(limite - 0.5, color="cyan", linewidth=0.8)
        eixo.axvline(limite - 0.5, color="cyan", linewidth=0.8)
    eixo.set_xticks([])
    eixo.set_yticks([])
    eixo.set_title("Consenso: probabilidade de dois pontos ficarem juntos")
    fig.colorbar(imagem, ax=eixo, shrink=0.8, label="probabilidade")
    fig.tight_layout()
    return _salvar(fig, caminho)


def importancia_hiperparametros(analise: Analise, caminho: Path) -> Path:
    serie = analise.otimizacao_livre.importancias
    fig, eixo = plt.subplots(figsize=(8, 4.8))
    if serie.empty:
        eixo.text(0.5, 0.5, "importância indisponível", ha="center", va="center")
        eixo.set_axis_off()
    else:
        ordem = serie.sort_values()
        eixo.barh(ordem.index, ordem.to_numpy(), color="#4C72B0")
        eixo.set_xlabel("importância relativa")
        eixo.set_title("O que o Optuna descobriu que mais muda a silhueta")
    fig.tight_layout()
    return _salvar(fig, caminho)


def gerar_todas(analise: Analise, destino: Path | str = "reports/figuras") -> list[Path]:
    destino = Path(destino)
    producao = (
        ("distribuicoes", distribuicoes),
        ("boxplots", boxplots),
        ("dispersao_atributos", dispersao_atributos),
        ("heatmap_correlacao", heatmap_correlacao),
        ("cotovelo_silhueta", cotovelo_silhueta),
        ("clusters_pca", clusters_pca),
        ("classes_pca", classes_pca),
        ("matriz_confusao", matriz_confusao),
        ("boxplots_por_especie", boxplots_por_especie),
        ("petalas", petalas),
        ("centroides", centroides),
        ("comparacao_modelos", comparacao_modelos),
        ("estabilidade_bootstrap", estabilidade_bootstrap),
        ("consenso", consenso),
        ("importancia_hiperparametros", importancia_hiperparametros),
    )
    return [funcao(analise, destino / f"{nome}.png") for nome, funcao in producao]

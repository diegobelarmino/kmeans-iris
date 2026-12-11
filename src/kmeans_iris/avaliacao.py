"""Avaliação dos agrupamentos contra as classes reais.

Os rótulos entram aqui e somente aqui. ARI e NMI são invariantes à permutação dos
clusters; a acurácia mapeada usa o algoritmo húngaro para escolher o melhor
emparelhamento cluster → espécie.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    completeness_score,
    davies_bouldin_score,
    homogeneity_score,
    normalized_mutual_info_score,
    silhouette_score,
    v_measure_score,
)
from sklearn.metrics.cluster import contingency_matrix

from .dados import CLASSES


def mapear_clusters(clusters: np.ndarray, rotulos: np.ndarray) -> dict[int, int]:
    """Melhor emparelhamento cluster → classe real (algoritmo húngaro)."""
    contagem = contingency_matrix(rotulos, clusters)
    linhas, colunas = linear_sum_assignment(-contagem)
    return {int(cluster): int(classe) for classe, cluster in zip(linhas, colunas, strict=True)}


def matriz_confusao(
    clusters: np.ndarray,
    rotulos: np.ndarray,
    classes: tuple[str, ...] = CLASSES,
) -> pd.DataFrame:
    """Contagem de amostras por (classe real, cluster)."""
    contagem = contingency_matrix(rotulos, clusters)
    colunas = list(range(contagem.shape[1]))
    tabela = pd.DataFrame(contagem, index=list(classes), columns=colunas)
    tabela.index.name = "classe real"
    tabela.columns.name = "cluster"
    return tabela


def pureza(tabela: pd.DataFrame) -> float:
    """Fração das amostras que caem no cluster cuja classe majoritária é a sua."""
    if tabela.to_numpy().sum() == 0:
        return 0.0
    return float(tabela.max(axis=0).sum() / tabela.to_numpy().sum())


def acuracia_mapeada(tabela: pd.DataFrame, mapeamento: dict[int, int]) -> float:
    """Acurácia após traduzir cada cluster para a classe majoritária dele."""
    total = int(tabela.to_numpy().sum())
    acertos = 0
    for cluster, classe in mapeamento.items():
        acertos += int(tabela.iloc[classe, cluster])
    return float(acertos / total) if total else 0.0


def metricas(clusters: np.ndarray, rotulos: np.ndarray) -> dict[str, float]:
    """Métricas externas, todas invariantes à permutação dos rótulos do cluster."""
    tabela = matriz_confusao(clusters, rotulos)
    mapeamento = mapear_clusters(clusters, rotulos)
    return {
        "ari": float(adjusted_rand_score(rotulos, clusters)),
        "nmi": float(normalized_mutual_info_score(rotulos, clusters)),
        "ami": float(adjusted_mutual_info_score(rotulos, clusters)),
        "homogeneidade": float(homogeneity_score(rotulos, clusters)),
        "completude": float(completeness_score(rotulos, clusters)),
        "v_measure": float(v_measure_score(rotulos, clusters)),
        "pureza": pureza(tabela),
        "acuracia_mapeada": acuracia_mapeada(tabela, mapeamento),
        "n_clusters": int(len(np.unique(clusters))),
    }


def qualidade_interna(matriz_modelada: np.ndarray, clusters: np.ndarray) -> dict[str, float]:
    """Métricas que não usam rótulo nenhum — as mesmas que a otimização pode ver."""
    return {
        "silhueta": float(silhouette_score(matriz_modelada, clusters)),
        "calinski_harabasz": float(calinski_harabasz_score(matriz_modelada, clusters)),
        "davies_bouldin": float(davies_bouldin_score(matriz_modelada, clusters)),
    }


def composicao_clusters(
    clusters: np.ndarray,
    rotulos: np.ndarray,
    classes: tuple[str, ...] = CLASSES,
) -> pd.DataFrame:
    """Para cada cluster: tamanho, classe dominante e pureza interna."""
    tabela = matriz_confusao(clusters, rotulos, classes)
    total = tabela.sum(axis=0)
    dominante = tabela.idxmax(axis=0)
    codigos = {nome: indice for indice, nome in enumerate(classes)}
    linhas = []
    for cluster in tabela.columns:
        n = int(total[cluster])
        maior = int(tabela[cluster].max())
        linhas.append(
            {
                "cluster": int(cluster),
                "n": n,
                "classe_dominante": codigos[dominante[cluster]],
                "pureza": float(maior / n) if n else 0.0,
            }
        )
    return pd.DataFrame(linhas).set_index("cluster")


def avaliar(
    matriz_modelada: np.ndarray,
    clusters: np.ndarray,
    rotulos: np.ndarray,
) -> dict[str, object]:
    """Pacote completo de avaliação para o relatório."""
    tab = matriz_confusao(clusters, rotulos)
    mapeamento = mapear_clusters(clusters, rotulos)
    return {
        "metricas": metricas(clusters, rotulos),
        "qualidade": qualidade_interna(matriz_modelada, clusters),
        "confusao": tab,
        "mapeamento": mapeamento,
        "composicao": composicao_clusters(clusters, rotulos),
    }

"""Experimentos que dialogam com a resolução oficial da Rocketseat.

A resolução publicada otimiza **ARI** (que usa `y`) e conclui que usar apenas as
duas pétalas melhora o resultado. Aqui os dois pontos são reproduzidos e medidos:
o primeiro como demonstração de vazamento, o segundo como comparação de conjuntos
de atributos com o mesmo modelo.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

from . import avaliacao, clustering
from .clustering import Configuracao
from .dados import ATRIBUTOS

CONJUNTOS: dict[str, tuple[int, ...]] = {
    "4 atributos": (0, 1, 2, 3),
    "2 pétalas": (2, 3),
    "2 sépalas": (0, 1),
}
K_MIN_OFICIAL = 3
K_MAX_OFICIAL = 10
RANDOM_STATE_OFICIAL = 51


@dataclass(frozen=True)
class ResultadoOficial:
    """O que a resolução oficial encontra, reproduzido com as mesmas escolhas."""

    k: int
    ari: float
    acuracia_mapeada: float
    silhueta: float
    k_avaliados: tuple[int, ...]
    random_state: int = RANDOM_STATE_OFICIAL

    def resumo(self) -> dict[str, object]:
        return {
            "k": self.k,
            "ari": self.ari,
            "acuracia_mapeada": self.acuracia_mapeada,
            "silhueta": self.silhueta,
        }


def reproduzir_resolucao_oficial(
    matriz: np.ndarray,
    rotulos: np.ndarray,
) -> ResultadoOficial:
    """Grade de k de 3 a 10 com ARI como objetivo, exatamente como a referência.

    Repare em dois detalhes: o espaço de busca começa em 3 (o estudo jamais
    poderia escolher k=2) e o objetivo enxerga `y`. O resultado é útil como
    comparação, não como método.
    """
    melhor: tuple[int, float, np.ndarray] | None = None
    for k in range(K_MIN_OFICIAL, K_MAX_OFICIAL + 1):
        modelo = KMeans(n_clusters=k, random_state=RANDOM_STATE_OFICIAL)
        clusters = modelo.fit_predict(matriz)
        ari = float(adjusted_rand_score(rotulos, clusters))
        if melhor is None or ari > melhor[1]:
            melhor = (k, ari, clusters)

    assert melhor is not None
    k, ari, clusters = melhor
    externas = avaliacao.metricas(clusters, rotulos)
    return ResultadoOficial(
        k=k,
        ari=ari,
        acuracia_mapeada=externas["acuracia_mapeada"],
        silhueta=float(silhouette_score(matriz, clusters)),
        k_avaliados=tuple(range(K_MIN_OFICIAL, K_MAX_OFICIAL + 1)),
    )


def comparar_conjuntos(
    matriz: np.ndarray,
    rotulos: np.ndarray,
    configuracao: Configuracao,
) -> pd.DataFrame:
    """Mesmo modelo e k=3 em três conjuntos de atributos.

    O objetivo é testar a conclusão da referência — "só pétalas rende mais" — sem
    escolher o conjunto olhando para o ARI. A decisão de usar pétalas vem da EDA;
    o ARI só mede o resultado depois.
    """
    linhas = []
    for nome, indices in CONJUNTOS.items():
        submatriz = matriz[:, list(indices)]
        config = replace(configuracao, n_clusters=3)
        modelo = clustering.ajustar(submatriz, config)
        clusters = clustering.rotular(modelo, submatriz)
        modelada = clustering.matriz_modelada(modelo, submatriz)
        internas = avaliacao.qualidade_interna(modelada, clusters)
        externas = avaliacao.metricas(clusters, rotulos)
        linhas.append(
            {
                "conjunto": nome,
                "n_atributos": len(indices),
                "silhueta": internas["silhueta"],
                "ari": externas["ari"],
                "nmi": externas["nmi"],
                "pureza": externas["pureza"],
                "acuracia_mapeada": externas["acuracia_mapeada"],
            }
        )
    return pd.DataFrame(linhas).set_index("conjunto")


def correlacao_com_rotulos(
    matriz: np.ndarray,
    rotulos: np.ndarray,
) -> pd.Series:
    """Correlação de Pearson de cada atributo com o código da espécie.

    É diagnóstico, não critério de seleção: escolher atributos por essa
    correlação usaria `y` e seria vazamento. Serve para confirmar, depois da
    avaliação, o que a EDA já mostrava sem os rótulos.
    """
    atributos = pd.DataFrame(matriz, columns=ATRIBUTOS)
    serie = atributos.corrwith(pd.Series(rotulos, name="especie"))
    serie.index.name = "atributo"
    serie.name = "correlacao_com_especie"
    return serie


def efeito_escala(
    matriz: np.ndarray,
    rotulos: np.ndarray,
    k: int = 3,
) -> pd.DataFrame:
    """ARI, pureza e acurácia para cada tratamento de escala, com k fixo.

    A referência decide não normalizar com base na correlação com o target.
    Correlação com o alvo não é argumento sobre distância euclidiana; o teste
    honesto é medir o resultado de cada escolha.
    """
    linhas = []
    for escala in clustering.ESCALAS:
        config = Configuracao(n_clusters=k, escala=escala)
        modelo = clustering.ajustar(matriz, config)
        clusters = clustering.rotular(modelo, matriz)
        modelada = clustering.matriz_modelada(modelo, matriz)
        externas = avaliacao.metricas(clusters, rotulos)
        internas = avaliacao.qualidade_interna(modelada, clusters)
        linhas.append(
            {
                "escala": escala,
                "silhueta": internas["silhueta"],
                "ari": externas["ari"],
                "pureza": externas["pureza"],
                "acuracia_mapeada": externas["acuracia_mapeada"],
            }
        )
    return pd.DataFrame(linhas).set_index("escala")

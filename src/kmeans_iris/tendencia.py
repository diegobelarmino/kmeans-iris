"""Tendência de agrupamento: estatística de Hopkins.

Antes de rodar K-Means é justo perguntar se os dados têm estrutura agrupável.
Hopkins compara a distância de pontos reais aos seus vizinhos com a distância de
pontos uniformemente aleatórios aos vizinhos reais:

    H = Σ u / (Σ u + Σ w)

H ≈ 0,5 indica ausência de estrutura; H próximo de 1 indica agrupamento forte.
"""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors

from .dados import DadosIris

LIMIAR_MODERADA = 0.55
LIMIAR_FORTE = 0.75


def hopkins(dados: DadosIris, fracao: float = 0.1, seed: int = 42) -> dict[str, object]:
    """Calcula a estatística de Hopkins com semente fixa.

    Os atributos são padronizados antes do cálculo para que a unidade de medida
    (cm) não domine a distância.
    """
    if not 0 < fracao <= 1:
        raise ValueError("a fração deve estar em (0, 1]")

    matriz = dados.matriz
    desvio = matriz.std(axis=0)
    desvio[desvio == 0] = 1.0
    padronizada = (matriz - matriz.mean(axis=0)) / desvio

    gerador = np.random.default_rng(seed)
    n, dimensoes = padronizada.shape
    n_pontos = max(1, int(fracao * n))

    indices = gerador.choice(n, size=n_pontos, replace=False)
    uniformes = gerador.uniform(
        low=padronizada.min(axis=0),
        high=padronizada.max(axis=0),
        size=(n_pontos, dimensoes),
    )

    vizinhos_reais = NearestNeighbors(n_neighbors=2).fit(padronizada)
    distancia_uniforme = (
        NearestNeighbors(n_neighbors=1).fit(padronizada).kneighbors(uniformes)[0][:, 0]
    )
    distancia_real = vizinhos_reais.kneighbors(padronizada[indices])[0][:, 1]

    soma_u = float(distancia_uniforme.sum())
    soma_w = float(distancia_real.sum())
    if soma_u + soma_w == 0:
        raise ValueError("dados degenerados: todas as distâncias são zero")

    estatistica = soma_u / (soma_u + soma_w)
    return {
        "estatistica": estatistica,
        "n_pontos": n_pontos,
        "interpretacao": interpretar(estatistica),
        "seed": seed,
    }


def interpretar(estatistica: float) -> str:
    if estatistica >= LIMIAR_FORTE:
        return "tendência forte de agrupamento"
    if estatistica >= LIMIAR_MODERADA:
        return "tendência moderada de agrupamento"
    return "sem tendência clara de agrupamento"

"""Estabilidade dos agrupamentos por subamostragem.

Um cluster que desaparece quando 20% das amostras mudam não é uma descoberta, é
um artefato da semente. Aqui o mesmo K-Means é reajustado em várias subamostras e
o ARI contra o agrupamento de referência mede o quanto o resultado se sustenta.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from .clustering import Configuracao, ajustar, rotular


def _subamostras(
    n: int,
    n_repeticoes: int,
    fracao: float,
    seed: int,
) -> list[np.ndarray]:
    if not 0 < fracao <= 1:
        raise ValueError("a fração deve estar em (0, 1]")
    if n_repeticoes < 1:
        raise ValueError("n_repeticoes deve ser pelo menos 1")

    gerador = np.random.default_rng(seed)
    tamanho = max(2, int(round(fracao * n)))
    return [gerador.choice(n, size=tamanho, replace=False) for _ in range(n_repeticoes)]


def aris_subamostragem(
    matriz: np.ndarray,
    configuracao: Configuracao,
    n_repeticoes: int = 100,
    fracao: float = 0.8,
    seed: int = 42,
) -> np.ndarray:
    """ARI entre o agrupamento de referência e o de cada subamostra."""
    referencia = rotular(ajustar(matriz, configuracao), matriz)
    valores = []
    for indices in _subamostras(len(matriz), n_repeticoes, fracao, seed):
        modelo = ajustar(matriz[indices], configuracao)
        clusters = rotular(modelo, matriz[indices])
        valores.append(adjusted_rand_score(referencia[indices], clusters))
    return np.asarray(valores, dtype=float)


def resumo(aris: np.ndarray) -> dict[str, float]:
    if len(aris) == 0:
        raise ValueError("sem repetições para resumir")
    return {
        "media": float(np.mean(aris)),
        "desvio_padrao": float(np.std(aris, ddof=1)) if len(aris) > 1 else 0.0,
        "minimo": float(np.min(aris)),
        "p05": float(np.quantile(aris, 0.05)),
        "mediana": float(np.median(aris)),
        "p95": float(np.quantile(aris, 0.95)),
        "maximo": float(np.max(aris)),
        "n_repeticoes": int(len(aris)),
    }


def matriz_consenso(
    matriz: np.ndarray,
    configuracao: Configuracao,
    n_repeticoes: int = 100,
    fracao: float = 0.8,
    seed: int = 42,
) -> np.ndarray:
    """Probabilidade empírica de dois pontos ficarem no mesmo cluster.

    Para cada par de amostras, divide o número de subamostras em que ficaram
    juntas pelo número de subamostras que continham as duas.
    """
    n = len(matriz)
    juntos = np.zeros((n, n), dtype=float)
    contagem = np.zeros((n, n), dtype=float)

    for indices in _subamostras(n, n_repeticoes, fracao, seed):
        clusters = rotular(ajustar(matriz[indices], configuracao), matriz[indices])
        iguais = (clusters[:, None] == clusters[None, :]).astype(float)
        bloco = np.ix_(indices, indices)
        juntos[bloco] += iguais
        contagem[bloco] += 1.0

    with np.errstate(invalid="ignore", divide="ignore"):
        consenso = np.where(contagem > 0, juntos / contagem, 0.0)
    np.fill_diagonal(consenso, 1.0)
    return consenso


def estabilidade_por_cluster(
    consenso: np.ndarray,
    clusters: np.ndarray,
    rotulos: np.ndarray,
) -> pd.DataFrame:
    """Coesão média de cada cluster no consenso, com a classe majoritária."""
    linhas = []
    for cluster in np.unique(clusters):
        indices = np.flatnonzero(clusters == cluster)
        bloco = consenso[np.ix_(indices, indices)]
        mascara = ~np.eye(len(indices), dtype=bool)
        coesao = float(bloco[mascara].mean()) if mascara.any() else 1.0
        classes, contagens = np.unique(rotulos[indices], return_counts=True)
        dominante = int(classes[np.argmax(contagens)])
        linhas.append(
            {
                "cluster": int(cluster),
                "n": int(len(indices)),
                "classe_majoritaria": dominante,
                "pureza": float(contagens.max() / contagens.sum()),
                "coesao_consenso": coesao,
            }
        )
    return pd.DataFrame(linhas).set_index("cluster")

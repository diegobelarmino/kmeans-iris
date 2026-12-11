"""K-Means: configuração, pipeline de escala, curva de k e centroides."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from .dados import ATRIBUTOS

ESCALAS: tuple[str, ...] = ("padronizada", "bruta", "robusta")
INICIALIZACOES: tuple[str, ...] = ("k-means++", "random")
METRICAS_INTERNAS: tuple[str, ...] = ("silhueta", "calinski_harabasz", "davies_bouldin")


@dataclass(frozen=True)
class Configuracao:
    """Hiperparâmetros do K-Means mais a decisão de escala.

    `escala` não é hiperparâmetro do K-Means, mas muda o resultado tanto quanto:
    distância euclidiana em centímetros trata pétala e sépala como se tivessem a
    mesma importância.
    """

    n_clusters: int = 3
    init: str = "k-means++"
    n_init: int = 10
    max_iter: int = 300
    tol: float = 1e-4
    escala: str = "padronizada"
    random_state: int = 42

    def __post_init__(self) -> None:
        if self.n_clusters < 2:
            raise ValueError("n_clusters deve ser pelo menos 2")
        if self.init not in INICIALIZACOES:
            raise ValueError(f"init deve ser um de {INICIALIZACOES}")
        if self.n_init < 1:
            raise ValueError("n_init deve ser pelo menos 1")
        if self.max_iter < 1:
            raise ValueError("max_iter deve ser pelo menos 1")
        if self.tol <= 0:
            raise ValueError("tol deve ser positivo")
        if self.escala not in ESCALAS:
            raise ValueError(f"escala deve ser uma de {ESCALAS}")
        if self.random_state < 0:
            raise ValueError("random_state deve ser não negativo")

    def como_dicionario(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def de_dicionario(cls, valores: dict[str, object]) -> Configuracao:
        campos = set(cls.__dataclass_fields__)
        return cls(**{chave: valor for chave, valor in valores.items() if chave in campos})


def _escalonador(modo: str):
    if modo == "padronizada":
        return StandardScaler()
    if modo == "robusta":
        return RobustScaler()
    if modo == "bruta":
        return "passthrough"
    raise ValueError(f"escala desconhecida: {modo}")


def construir(configuracao: Configuracao) -> Pipeline:
    """Pipeline escala → K-Means, para que inferência nunca esqueça a escala."""
    kmeans = KMeans(
        n_clusters=configuracao.n_clusters,
        init=configuracao.init,
        n_init=configuracao.n_init,
        max_iter=configuracao.max_iter,
        tol=configuracao.tol,
        random_state=configuracao.random_state,
    )
    return Pipeline([("escala", _escalonador(configuracao.escala)), ("kmeans", kmeans)])


def ajustar(matriz: np.ndarray, configuracao: Configuracao) -> Pipeline:
    modelo = construir(configuracao)
    modelo.fit(matriz)
    return modelo


def rotular(modelo: Pipeline, matriz: np.ndarray) -> np.ndarray:
    return modelo.predict(matriz).astype(int)


def matriz_modelada(modelo: Pipeline, matriz: np.ndarray) -> np.ndarray:
    """Matriz no espaço em que o K-Means realmente calculou as distâncias."""
    return np.asarray(modelo[:-1].transform(matriz), dtype=float)


def centroides_originais(modelo: Pipeline, configuracao: Configuracao) -> pd.DataFrame:
    """Centroides de volta às unidades originais (cm)."""
    kmeans: KMeans = modelo.named_steps["kmeans"]
    escala = modelo.named_steps["escala"]
    centros = kmeans.cluster_centers_
    if hasattr(escala, "inverse_transform"):
        centros = escala.inverse_transform(centros)
    tabela = pd.DataFrame(centros, columns=ATRIBUTOS)
    tabela.index = pd.Index(range(len(tabela)), name="cluster")
    return tabela


def curva_k(
    matriz: np.ndarray,
    k_min: int = 2,
    k_max: int = 10,
    configuracao: Configuracao | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Inércia e métricas internas para cada k, com semente fixa.

    A curva é calculada sem os rótulos: é exatamente o que se pode fazer antes de
    decidir quantos clusters existem.
    """
    if k_min < 2:
        raise ValueError("k_min deve ser pelo menos 2")
    if k_max <= k_min:
        raise ValueError("k_max deve ser maior que k_min")
    if k_max >= len(matriz):
        raise ValueError("k_max deve ser menor que o número de amostras")

    base = configuracao or Configuracao()
    base = replace(base, random_state=seed)
    linhas = []

    for k in range(k_min, k_max + 1):
        config = replace(base, n_clusters=k)
        modelo = ajustar(matriz, config)
        rotulos = rotular(modelo, matriz)
        modelada = matriz_modelada(modelo, matriz)
        linhas.append(
            {
                "k": k,
                "inercia": float(modelo.named_steps["kmeans"].inertia_),
                "silhueta": float(silhouette_score(modelada, rotulos)),
                "calinski_harabasz": float(calinski_harabasz_score(modelada, rotulos)),
                "davies_bouldin": float(davies_bouldin_score(modelada, rotulos)),
            }
        )

    tabela = pd.DataFrame(linhas).set_index("k")
    tabela.index.name = "k"
    return tabela


def cotovelo(curva: pd.DataFrame) -> int:
    """k do cotovelo: ponto mais distante da reta entre o primeiro e o último k.

    É uma leitura geométrica da inércia, não uma verdade estatística. O relatório
    mostra a curva, o cotovelo e a silhueta lado a lado justamente porque eles
    podem discordar.
    """
    if curva.empty:
        raise ValueError("curva vazia")
    if len(curva) == 1:
        return int(curva.index[0])

    ks = curva.index.to_numpy(dtype=float)
    inercia = curva["inercia"].to_numpy(dtype=float)

    ks_norm = _min_max(ks)
    inercia_norm = _min_max(inercia)

    x1, y1 = ks_norm[0], inercia_norm[0]
    x2, y2 = ks_norm[-1], inercia_norm[-1]
    denominador = np.hypot(x2 - x1, y2 - y1)
    if denominador == 0:
        return int(ks[0])

    distancias = np.abs((y2 - y1) * ks_norm - (x2 - x1) * inercia_norm + x2 * y1 - y2 * x1)
    distancias = distancias / denominador
    return int(ks[int(np.argmax(distancias))])


def comparar_escalas(
    matriz: np.ndarray,
    k: int = 3,
    configuracao: Configuracao | None = None,
) -> pd.DataFrame:
    """Efeito da escala no mesmo K-Means, medido só com métricas internas."""
    base = replace(configuracao or Configuracao(), n_clusters=k)
    linhas = []
    for escala in ESCALAS:
        config = replace(base, escala=escala)
        modelo = ajustar(matriz, config)
        rotulos = rotular(modelo, matriz)
        modelada = matriz_modelada(modelo, matriz)
        linhas.append(
            {
                "escala": escala,
                "inercia": float(modelo.named_steps["kmeans"].inertia_),
                "silhueta": float(silhouette_score(modelada, rotulos)),
                "calinski_harabasz": float(calinski_harabasz_score(modelada, rotulos)),
                "davies_bouldin": float(davies_bouldin_score(modelada, rotulos)),
            }
        )
    return pd.DataFrame(linhas).set_index("escala")


def _min_max(valores: np.ndarray) -> np.ndarray:
    minimo, maximo = float(valores.min()), float(valores.max())
    if maximo == minimo:
        return np.zeros_like(valores, dtype=float)
    return (valores - minimo) / (maximo - minimo)

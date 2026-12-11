"""Testes de avaliação externa e interna."""

from __future__ import annotations

import numpy as np
import pytest

from kmeans_iris import avaliacao
from kmeans_iris.dados import CLASSES


def test_mapeamento_perfeito():
    rotulos = np.array([0, 0, 1, 1, 2, 2])
    clusters = np.array([2, 2, 0, 0, 1, 1])
    mapeamento = avaliacao.mapear_clusters(clusters, rotulos)
    assert mapeamento == {2: 0, 0: 1, 1: 2}


def test_rotulos_perfeitos_metricas_maximas():
    rotulos = np.repeat([0, 1, 2], 10)
    metricas = avaliacao.metricas(rotulos.copy(), rotulos)
    assert metricas["ari"] == pytest.approx(1.0)
    assert metricas["nmi"] == pytest.approx(1.0)
    assert metricas["pureza"] == pytest.approx(1.0)
    assert metricas["acuracia_mapeada"] == pytest.approx(1.0)


def test_permutacao_nao_altera_ari():
    rotulos = np.repeat([0, 1, 2], 10)
    clusters = np.repeat([2, 0, 1], 10)
    metricas = avaliacao.metricas(clusters, rotulos)
    assert metricas["ari"] == pytest.approx(1.0)


def test_metricas_ficam_no_intervalo(dados):
    rng = np.random.default_rng(0)
    clusters = rng.integers(0, 3, size=len(dados.rotulos))
    metricas = avaliacao.metricas(clusters, dados.vetor_rotulos)
    for nome in ("ari", "nmi", "ami", "homogeneidade", "completude", "v_measure"):
        assert -1 <= metricas[nome] <= 1
    assert 0 <= metricas["pureza"] <= 1
    assert 0 <= metricas["acuracia_mapeada"] <= 1


def test_matriz_confusao_soma_tudo(dados):
    clusters = np.array([0] * 50 + [1] * 50 + [2] * 50)
    tabela = avaliacao.matriz_confusao(clusters, dados.vetor_rotulos)
    assert int(tabela.to_numpy().sum()) == 150
    assert list(tabela.index) == list(CLASSES)
    assert list(tabela.columns) == [0, 1, 2]


def test_pureza_manual():
    import pandas as pd

    tabela = pd.DataFrame(
        [[10, 0], [0, 8], [0, 2]],
        index=list(CLASSES),
        columns=[0, 1],
    )
    assert avaliacao.pureza(tabela) == pytest.approx(18 / 20)


def test_acuracia_mapeada_manual():
    import pandas as pd

    tabela = pd.DataFrame(
        [[10, 0], [0, 8], [0, 2]],
        index=list(CLASSES),
        columns=[0, 1],
    )
    mapeamento = avaliacao.mapear_clusters(
        np.array([0] * 10 + [1] * 10),
        np.array([0] * 10 + [1] * 8 + [2] * 2),
    )
    assert avaliacao.acuracia_mapeada(tabela, mapeamento) == pytest.approx(0.9)


def test_qualidade_interna_chaves(matriz):
    clusters = np.repeat([0, 1, 2], 50)
    qualidade = avaliacao.qualidade_interna(matriz, clusters)
    assert set(qualidade) == {"silhueta", "calinski_harabasz", "davies_bouldin"}
    assert qualidade["calinski_harabasz"] > 0


def test_composicao_clusters(dados):
    clusters = np.repeat([0, 1, 2], 50)
    composicao = avaliacao.composicao_clusters(clusters, dados.vetor_rotulos)
    assert composicao["n"].sum() == 150
    assert set(composicao["classe_dominante"]) <= {0, 1, 2}
    assert (composicao["pureza"] >= 0).all()
    assert (composicao["pureza"] <= 1).all()

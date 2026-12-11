"""Testes de estabilidade por subamostragem."""

from __future__ import annotations

import numpy as np
import pytest

from kmeans_iris.clustering import Configuracao
from kmeans_iris.estabilidade import (
    aris_subamostragem,
    estabilidade_por_cluster,
    matriz_consenso,
    resumo,
)


def test_aris_no_intervalo(matriz):
    valores = aris_subamostragem(matriz, Configuracao(), n_repeticoes=6, fracao=0.8, seed=3)
    assert valores.shape == (6,)
    assert np.all((valores >= -1) & (valores <= 1))


def test_aris_reprodutiveis(matriz):
    a = aris_subamostragem(matriz, Configuracao(), n_repeticoes=4, seed=9)
    b = aris_subamostragem(matriz, Configuracao(), n_repeticoes=4, seed=9)
    assert np.array_equal(a, b)


@pytest.mark.parametrize("fracao", [0, 1.2, -0.1])
def test_fracao_invalida(matriz, fracao):
    with pytest.raises(ValueError, match="fração"):
        aris_subamostragem(matriz, Configuracao(), n_repeticoes=2, fracao=fracao)


def test_numero_de_repeticoes_invalido(matriz):
    with pytest.raises(ValueError, match="n_repeticoes"):
        aris_subamostragem(matriz, Configuracao(), n_repeticoes=0)


def test_resumo_estatisticas():
    valores = np.array([0.8, 0.9, 1.0])
    tabela = resumo(valores)
    assert tabela["media"] == pytest.approx(0.9)
    assert tabela["minimo"] == 0.8
    assert tabela["maximo"] == 1.0
    assert tabela["n_repeticoes"] == 3


def test_resumo_vazio():
    with pytest.raises(ValueError, match="sem repetições"):
        resumo(np.array([]))


def test_consenso_propriedades(matriz):
    consenso = matriz_consenso(matriz, Configuracao(), n_repeticoes=5, fracao=0.8, seed=4)
    assert consenso.shape == (150, 150)
    assert np.allclose(np.diag(consenso), 1.0)
    assert np.allclose(consenso, consenso.T)
    assert consenso.min() >= 0
    assert consenso.max() <= 1


def test_estabilidade_por_cluster(dados, matriz):
    consenso = matriz_consenso(matriz, Configuracao(), n_repeticoes=4, fracao=0.8, seed=5)
    clusters = np.repeat([0, 1, 2], 50)
    tabela = estabilidade_por_cluster(consenso, clusters, dados.vetor_rotulos)
    assert list(tabela.index) == [0, 1, 2]
    assert (tabela["n"] == 50).all()
    assert (tabela["coesao_consenso"] >= 0).all()
    assert (tabela["coesao_consenso"] <= 1).all()

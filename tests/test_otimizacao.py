"""Testes da otimização com Optuna."""

from __future__ import annotations

import numpy as np
import pytest

from kmeans_iris.clustering import Configuracao
from kmeans_iris.otimizacao import otimizar, otimizar_com_rotulos


def test_otimizar_retorna_configuracao_valida(matriz):
    resultado = otimizar(matriz, n_trials=4, seed=7)
    assert isinstance(resultado.configuracao, Configuracao)
    assert resultado.n_trials == 4
    assert -1 <= resultado.valor <= 1
    assert 2 <= resultado.configuracao.n_clusters <= 10


def test_otimizar_com_k_fixo(matriz):
    resultado = otimizar(matriz, n_trials=3, faixa_k=(3, 3), seed=7)
    assert resultado.configuracao.n_clusters == 3
    assert set(resultado.trials["n_clusters"]) == {3}


def test_trials_tem_parametros_e_ordenacao(matriz):
    resultado = otimizar(matriz, n_trials=5, seed=7)
    tabela = resultado.trials
    assert {"trial", "valor", "n_clusters", "init", "n_init", "tol", "escala"} <= set(
        tabela.columns
    )
    assert tabela["valor"].is_monotonic_decreasing


def test_importancias_estao_entre_os_parametros(matriz):
    resultado = otimizar(matriz, n_trials=5, seed=7)
    assert set(resultado.importancias.index) <= {
        "n_clusters",
        "init",
        "n_init",
        "max_iter",
        "tol",
        "escala",
        "random_state",
    }


@pytest.mark.parametrize(
    ("campo", "valor"),
    [
        ("metrica", "ari"),
        ("n_trials", 0),
        ("faixa_k", (1, 3)),
        ("faixa_k", (4, 3)),
    ],
)
def test_parametros_invalidos(matriz, campo, valor):
    with pytest.raises(ValueError):
        otimizar(matriz, **{campo: valor})


def test_otimizar_davies_bouldin(matriz):
    resultado = otimizar(matriz, n_trials=3, metrica="davies_bouldin", seed=7)
    assert resultado.valor > 0
    assert resultado.metrica == "davies_bouldin"


def test_otimizar_com_rotulos_usa_ari(matriz, dados):
    resultado = otimizar_com_rotulos(
        matriz, dados.vetor_rotulos, n_trials=4, faixa_k=(3, 3), seed=7
    )
    assert resultado.metrica.startswith("ari")
    assert resultado.valor > 0.5
    assert resultado.configuracao.n_clusters == 3


def test_otimizacao_reprodutivel(matriz):
    primeiro = otimizar(matriz, n_trials=4, seed=11)
    segundo = otimizar(matriz, n_trials=4, seed=11)
    assert primeiro.valor == segundo.valor
    assert primeiro.configuracao == segundo.configuracao


def test_resumo_do_resultado(matriz):
    resultado = otimizar(matriz, n_trials=3, seed=7)
    resumo = resultado.resumo()
    assert resumo["n_trials"] == 3
    assert resumo["metrica"] == "silhueta"
    assert np.isfinite(resumo["valor"])

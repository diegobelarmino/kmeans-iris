"""Testes de configuração, pipeline e curva de k."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from kmeans_iris.clustering import (
    ESCALAS,
    Configuracao,
    ajustar,
    centroides_originais,
    comparar_escalas,
    construir,
    cotovelo,
    curva_k,
    matriz_modelada,
    rotular,
)
from kmeans_iris.dados import ATRIBUTOS


def test_configuracao_padrao_valida():
    config = Configuracao()
    assert config.n_clusters == 3
    assert config.escala == "padronizada"
    assert config.como_dicionario()["init"] == "k-means++"


@pytest.mark.parametrize(
    ("campo", "valor"),
    [
        ("n_clusters", 1),
        ("n_clusters", 0),
        ("init", "aleatorio"),
        ("n_init", 0),
        ("max_iter", 0),
        ("tol", 0),
        ("tol", -1),
        ("escala", "minmax"),
        ("random_state", -1),
    ],
)
def test_configuracao_invalida(campo, valor):
    with pytest.raises(ValueError):
        replace(Configuracao(), **{campo: valor})


def test_pipeline_tem_escala_e_kmeans():
    pipeline = construir(Configuracao())
    assert [nome for nome, _ in pipeline.steps] == ["escala", "kmeans"]


def test_ajustar_e_rotular(matriz):
    config = Configuracao(n_clusters=3)
    modelo = ajustar(matriz, config)
    clusters = rotular(modelo, matriz)
    assert clusters.shape == (150,)
    assert set(np.unique(clusters)) == {0, 1, 2}


def test_k_diferente_muda_quantidade_de_rotulos(matriz):
    for k in (2, 4):
        clusters = rotular(ajustar(matriz, Configuracao(n_clusters=k)), matriz)
        assert len(np.unique(clusters)) == k


def test_matriz_modelada_tem_mesmo_tamanho(matriz):
    for escala in ESCALAS:
        modelo = ajustar(matriz, Configuracao(escala=escala))
        assert matriz_modelada(modelo, matriz).shape == matriz.shape


def test_padronizada_tem_media_zero(matriz):
    modelo = ajustar(matriz, Configuracao(escala="padronizada"))
    transformada = matriz_modelada(modelo, matriz)
    assert np.allclose(transformada.mean(axis=0), 0, atol=1e-9)


def test_centroides_em_unidades_originais(matriz):
    modelo = ajustar(matriz, Configuracao())
    centros = centroides_originais(modelo, Configuracao())
    assert list(centros.columns) == list(ATRIBUTOS)
    assert list(centros.index) == [0, 1, 2]
    assert (centros["comprimento_sepala"] >= 4.0).all()
    assert (centros["comprimento_sepala"] <= 8.0).all()


def test_curva_k_estrutura(matriz):
    curva = curva_k(matriz, k_min=2, k_max=5)
    assert list(curva.index) == [2, 3, 4, 5]
    assert list(curva.columns) == [
        "inercia",
        "silhueta",
        "calinski_harabasz",
        "davies_bouldin",
    ]
    assert (curva["silhueta"] <= 1).all()


def test_inercia_decresce_com_k(matriz):
    curva = curva_k(matriz, k_min=2, k_max=6)
    assert (curva["inercia"].diff().dropna() < 0).all()


@pytest.mark.parametrize(
    ("k_min", "k_max"),
    [(1, 5), (3, 3), (2, 150), (5, 4)],
)
def test_curva_k_parametros_invalidos(matriz, k_min, k_max):
    with pytest.raises(ValueError):
        curva_k(matriz, k_min=k_min, k_max=k_max)


def test_cotovelo_esta_na_faixa(matriz):
    curva = curva_k(matriz, k_min=2, k_max=6)
    assert cotovelo(curva) in set(curva.index)


def test_cotovelo_com_uma_linha():
    import pandas as pd

    curva = pd.DataFrame({"inercia": [10.0]}, index=pd.Index([3], name="k"))
    assert cotovelo(curva) == 3


def test_cotovelo_com_curva_vazia():
    import pandas as pd

    with pytest.raises(ValueError, match="vazia"):
        cotovelo(pd.DataFrame({"inercia": []}))


def test_comparar_escalas(matriz):
    tabela = comparar_escalas(matriz, k=3)
    assert list(tabela.index) == list(ESCALAS)
    assert (tabela["silhueta"] <= 1).all()
    assert (tabela["inercia"] > 0).all()


def test_de_dicionario_ignora_campos_extras():
    config = Configuracao.de_dicionario({"n_clusters": 4, "init": "random", "desconhecido": 10})
    assert config.n_clusters == 4
    assert config.init == "random"

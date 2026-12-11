"""Testes da análise exploratória."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kmeans_iris import perfil
from kmeans_iris.dados import ATRIBUTOS


def test_descritivas_tem_uma_linha_por_atributo(dados):
    tabela = perfil.descritivas(dados)
    assert list(tabela.index) == list(ATRIBUTOS)
    assert tabela.loc[ATRIBUTOS[0], "n"] == 150
    assert "assimetria" in tabela.columns
    assert "curtose" in tabela.columns


def test_descritivas_batem_com_pandas(dados):
    tabela = perfil.descritivas(dados)
    for atributo in ATRIBUTOS:
        assert tabela.loc[atributo, "media"] == pytest.approx(dados.atributos[atributo].mean())
        assert tabela.loc[atributo, "desvio_padrao"] == pytest.approx(
            dados.atributos[atributo].std()
        )
        assert tabela.loc[atributo, "amplitude"] == pytest.approx(
            dados.atributos[atributo].max() - dados.atributos[atributo].min()
        )


def test_correlacao_e_simetrica_com_diagonal_um(dados):
    matriz = perfil.correlacoes(dados)
    valores = matriz.to_numpy()
    assert np.allclose(valores, valores.T)
    assert np.allclose(np.diag(valores), 1.0)
    assert matriz.shape == (4, 4)


def test_spearman_tambem_funciona(dados):
    pearson = perfil.correlacoes(dados, "pearson")
    spearman = perfil.correlacoes(dados, "spearman")
    assert not np.allclose(pearson.to_numpy(), spearman.to_numpy())


def test_metodo_invalido(dados):
    with pytest.raises(ValueError, match="pearson"):
        perfil.correlacoes(dados, "kendall")


def test_correlacoes_fortes_encontra_petalas(dados):
    pares = perfil.correlacoes_fortes(dados, limiar=0.8)
    assert not pares.empty
    assert all(abs(valor) >= 0.8 for valor in pares["correlacao"])
    assert pares["par"].is_unique


def test_correlacoes_fortes_com_limiar_alto(dados):
    assert perfil.correlacoes_fortes(dados, limiar=0.999).empty


def test_outliers_iqr_estrutura(dados):
    tabela = perfil.outliers_iqr(dados)
    assert list(tabela.index) == list(ATRIBUTOS)
    assert (tabela["n_outliers"] >= 0).all()
    assert (tabela["limite_inferior"] <= tabela["limite_superior"]).all()
    assert ((tabela["percentual"] >= 0) & (tabela["percentual"] <= 100)).all()


def test_outliers_iqr_detecta_valor_extremo(dados):
    atributos = dados.atributos.copy()
    atributos.iloc[0, 0] = 100.0
    alterado = type(dados)(atributos, dados.rotulos)
    assert perfil.outliers_iqr(alterado).loc["comprimento_sepala", "n_outliers"] >= 1


def test_assimetria_por_atributo(dados):
    valores = perfil.assimetria(dados)
    assert list(valores.index) == list(ATRIBUTOS)
    assert isinstance(valores, pd.Series)

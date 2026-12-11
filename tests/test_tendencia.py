"""Testes da estatística de Hopkins."""

from __future__ import annotations

import pytest

from kmeans_iris import tendencia


def test_hopkins_no_intervalo(dados):
    resultado = tendencia.hopkins(dados, seed=42)
    assert 0 <= resultado["estatistica"] <= 1
    assert resultado["n_pontos"] == 15
    assert "agrupamento" in resultado["interpretacao"]


def test_hopkins_detecta_estrutura_no_iris(dados):
    resultado = tendencia.hopkins(dados, fracao=0.2, seed=7)
    assert resultado["estatistica"] > 0.7


def test_hopkins_reprodutivel(dados):
    primeiro = tendencia.hopkins(dados, seed=11)
    segundo = tendencia.hopkins(dados, seed=11)
    assert primeiro["estatistica"] == segundo["estatistica"]


def test_hopkins_muda_com_semente(dados):
    a = tendencia.hopkins(dados, seed=1)
    b = tendencia.hopkins(dados, seed=2)
    assert a["estatistica"] != b["estatistica"]


@pytest.mark.parametrize("fracao", [0, -0.1, 1.1])
def test_hopkins_fracao_invalida(dados, fracao):
    with pytest.raises(ValueError, match="fração"):
        tendencia.hopkins(dados, fracao=fracao)


def test_interpretar_limiares():
    assert "forte" in tendencia.interpretar(0.9)
    assert "moderada" in tendencia.interpretar(0.65)
    assert "sem tendência" in tendencia.interpretar(0.5)

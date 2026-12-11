"""Testes de reprodução da resolução oficial e dos conjuntos de atributos."""

from __future__ import annotations

import numpy as np

from kmeans_iris import experimentos
from kmeans_iris.clustering import Configuracao


def test_resolucao_oficial_estrutura(matriz, dados):
    resultado = experimentos.reproduzir_resolucao_oficial(matriz, dados.vetor_rotulos)
    assert resultado.k in range(3, 11)
    assert resultado.k_avaliados == tuple(range(3, 11))
    assert 0 <= resultado.ari <= 1
    assert 0 <= resultado.acuracia_mapeada <= 1
    assert resultado.random_state == 51


def test_resolucao_oficial_reprodutivel(matriz, dados):
    a = experimentos.reproduzir_resolucao_oficial(matriz, dados.vetor_rotulos)
    b = experimentos.reproduzir_resolucao_oficial(matriz, dados.vetor_rotulos)
    assert a == b


def test_resolucao_oficial_encontra_k3(matriz, dados):
    resultado = experimentos.reproduzir_resolucao_oficial(matriz, dados.vetor_rotulos)
    assert resultado.k == 3
    assert resultado.ari > 0.6


def test_resolucao_oficial_petalas_e_melhor(matriz, dados):
    todas = experimentos.reproduzir_resolucao_oficial(matriz, dados.vetor_rotulos)
    petalas = experimentos.reproduzir_resolucao_oficial(matriz[:, [2, 3]], dados.vetor_rotulos)
    assert petalas.ari > todas.ari
    assert petalas.acuracia_mapeada > 0.9


def test_comparar_conjuntos_estrutura(matriz, dados):
    tabela = experimentos.comparar_conjuntos(matriz, dados.vetor_rotulos, Configuracao())
    assert list(tabela.index) == list(experimentos.CONJUNTOS)
    assert (tabela["n_atributos"] == [4, 2, 2]).all()
    assert ((tabela["ari"] >= -1) & (tabela["ari"] <= 1)).all()


def test_petalas_superam_sepalas(matriz, dados):
    tabela = experimentos.comparar_conjuntos(matriz, dados.vetor_rotulos, Configuracao())
    assert tabela.loc["2 pétalas", "ari"] > tabela.loc["2 sépalas", "ari"]


def test_efeito_escala_estrutura(matriz, dados):
    tabela = experimentos.efeito_escala(matriz, dados.vetor_rotulos, k=3)
    assert list(tabela.index) == list(experimentos.clustering.ESCALAS)
    assert ((tabela["ari"] >= -1) & (tabela["ari"] <= 1)).all()
    assert (tabela["silhueta"] <= 1).all()


def test_correlacao_com_rotulos(matriz, dados):
    correlacao = experimentos.correlacao_com_rotulos(matriz, dados.vetor_rotulos)
    assert list(correlacao.index) == [
        "comprimento_sepala",
        "largura_sepala",
        "comprimento_petala",
        "largura_petala",
    ]
    assert correlacao.loc["comprimento_petala"] > 0.9
    assert correlacao.loc["largura_petala"] > 0.9
    assert correlacao.loc["largura_sepala"] < 0


def test_constantes_da_resolucao():
    assert experimentos.K_MIN_OFICIAL == 3
    assert experimentos.K_MAX_OFICIAL == 10
    assert experimentos.RANDOM_STATE_OFICIAL == 51
    assert set(experimentos.CONJUNTOS) == {"4 atributos", "2 pétalas", "2 sépalas"}
    assert np.isfinite(experimentos.K_MIN_OFICIAL)

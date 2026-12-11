"""Testes da análise completa."""

from __future__ import annotations

import numpy as np

from kmeans_iris.analise import K_MAX_CURVA


def test_dimensoes_da_analise(analise):
    assert analise.dados.n_amostras == 150
    assert analise.clusters.shape == (150,)
    assert len(np.unique(analise.clusters)) == 3
    assert analise.projecao.shape == (150, 2)
    assert analise.consenso.shape == (150, 150)


def test_k_final_e_tres(analise):
    assert analise.configuracao.n_clusters == 3
    assert analise.otimizacao_k3.configuracao.n_clusters == 3


def test_curva_cobre_a_faixa(analise):
    assert list(analise.curva.index) == list(range(2, K_MAX_CURVA + 1))
    assert analise.k_cotovelo in analise.curva.index


def test_silhueta_prefere_k2(analise):
    assert analise.curva.loc[2, "silhueta"] > analise.curva.loc[3, "silhueta"]


def test_metricas_plausiveis(analise):
    assert 0.5 < analise.metricas["ari"] <= 1.0
    assert 0.5 < analise.metricas["nmi"] <= 1.0
    assert analise.metricas["pureza"] > 0.6
    assert analise.metricas["acuracia_mapeada"] > 0.6
    assert analise.qualidade["silhueta"] <= 1


def test_resolucao_oficial_reproduzida(analise):
    oficial = analise.resolucao_oficial
    assert oficial.k == 3
    assert oficial.ari > 0.6
    assert analise.resolucao_oficial_petalas.ari > oficial.ari


def test_comparacao_de_conjuntos(analise):
    assert list(analise.comparacao_conjuntos.index) == [
        "4 atributos",
        "2 pétalas",
        "2 sépalas",
    ]
    assert analise.comparacao_conjuntos.loc["2 pétalas", "ari"] > 0.8


def test_comparacao_de_modelos(analise):
    assert list(analise.comparacao_modelos.index) == [
        "K-Means padrão (k=3)",
        "Optuna livre",
        "Optuna com k=3",
    ]
    assert (analise.comparacao_modelos["k"] >= 2).all()


def test_estabilidade_foi_executada(analise):
    assert len(analise.estabilidade_aris) == analise.estabilidade_resumo["n_repeticoes"]
    assert analise.estabilidade_resumo["media"] > 0.5
    assert set(analise.estabilidade_clusters.index) == set(analise.clusters)


def test_vazamento_medido(analise):
    vaz = analise.otimizacao_vazamento
    assert vaz is not None
    assert 2 <= vaz.configuracao.n_clusters <= K_MAX_CURVA
    assert vaz.valor >= analise.metricas["ari"] - 1e-9


def test_pca_explica_parte_da_variancia(analise):
    total = float(analise.variancia_pca.sum())
    assert 0.5 < total <= 1.0
    assert analise.variancia_pca[0] >= analise.variancia_pca[1]


def test_hopkins_forte(analise):
    assert analise.hopkins["estatistica"] > 0.7

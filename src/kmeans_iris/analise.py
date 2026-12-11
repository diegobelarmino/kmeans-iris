"""Execução completa da análise, reaproveitada por CLI, relatório e notebook."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

from . import avaliacao, clustering, estabilidade, experimentos, otimizacao, perfil, tendencia
from .clustering import Configuracao
from .dados import DadosIris, carregar
from .experimentos import ResultadoOficial
from .otimizacao import ResultadoOtimizacao

K_MAX_CURVA = 10


@dataclass(frozen=True)
class Analise:
    dados: DadosIris
    descritivas: pd.DataFrame
    correlacoes: pd.DataFrame
    outliers: pd.DataFrame
    hopkins: dict[str, object]
    curva: pd.DataFrame
    k_cotovelo: int
    comparacao_escalas: pd.DataFrame
    otimizacao_livre: ResultadoOtimizacao
    otimizacao_k3: ResultadoOtimizacao
    otimizacao_vazamento: ResultadoOtimizacao | None
    configuracao: Configuracao
    modelo: Pipeline
    clusters: np.ndarray
    metricas: dict[str, float]
    qualidade: dict[str, float]
    confusao: pd.DataFrame
    mapeamento: dict[int, int]
    composicao: pd.DataFrame
    comparacao_modelos: pd.DataFrame
    resolucao_oficial: ResultadoOficial
    resolucao_oficial_petalas: ResultadoOficial
    comparacao_conjuntos: pd.DataFrame
    efeito_escala: pd.DataFrame
    estabilidade_aris: np.ndarray
    estabilidade_resumo: dict[str, float]
    estabilidade_clusters: pd.DataFrame
    consenso: np.ndarray
    projecao: np.ndarray
    variancia_pca: np.ndarray
    pca: PCA

    @property
    def k_escolhido_livre(self) -> int:
        return self.otimizacao_livre.configuracao.n_clusters

    @property
    def silhueta_livre(self) -> float:
        return float(self.curva.loc[self.k_escolhido_livre, "silhueta"])


def executar(
    n_trials: int = 60,
    n_bootstrap: int = 100,
    seed: int = 42,
    com_vazamento: bool = True,
    fracao_bootstrap: float = 0.8,
) -> Analise:
    """Roda o pipeline inteiro: EDA, curva de k, Optuna, avaliação e estabilidade."""
    dados = carregar()
    matriz = dados.matriz
    rotulos = dados.vetor_rotulos

    descritivas = perfil.descritivas(dados)
    correlacoes = perfil.correlacoes(dados)
    outliers = perfil.outliers_iqr(dados)
    hopkins = tendencia.hopkins(dados, seed=seed)

    curva = clustering.curva_k(matriz, k_min=2, k_max=K_MAX_CURVA, seed=seed)
    k_cotovelo = clustering.cotovelo(curva)
    escalas = clustering.comparar_escalas(matriz, k=3)

    otimizacao_livre = otimizacao.otimizar(
        matriz,
        n_trials=n_trials,
        faixa_k=(2, K_MAX_CURVA),
        metrica="silhueta",
        seed=seed,
    )
    otimizacao_k3 = otimizacao.otimizar(
        matriz,
        n_trials=n_trials,
        faixa_k=(3, 3),
        metrica="silhueta",
        seed=seed,
    )

    configuracao = otimizacao_k3.configuracao
    modelo = clustering.ajustar(matriz, configuracao)
    clusters = clustering.rotular(modelo, matriz)
    modelada = clustering.matriz_modelada(modelo, matriz)

    avaliado = avaliacao.avaliar(modelada, clusters, rotulos)
    metricas = avaliado["metricas"]
    qualidade = avaliado["qualidade"]
    confusao = avaliado["confusao"]
    mapeamento = avaliado["mapeamento"]
    composicao = avaliado["composicao"]

    comparacao_modelos = _comparar_modelos(
        matriz,
        rotulos,
        configuracao,
        otimizacao_livre.configuracao,
        seed,
    )
    resolucao_oficial = experimentos.reproduzir_resolucao_oficial(matriz, rotulos)
    resolucao_oficial_petalas = experimentos.reproduzir_resolucao_oficial(
        matriz[:, [2, 3]], rotulos
    )
    comparacao_conjuntos = experimentos.comparar_conjuntos(matriz, rotulos, configuracao)
    efeito_escala = experimentos.efeito_escala(matriz, rotulos, k=3)

    aris = estabilidade.aris_subamostragem(
        matriz,
        configuracao,
        n_repeticoes=n_bootstrap,
        fracao=fracao_bootstrap,
        seed=seed,
    )
    resumo_estabilidade = estabilidade.resumo(aris)
    consenso = estabilidade.matriz_consenso(
        matriz,
        configuracao,
        n_repeticoes=n_bootstrap,
        fracao=fracao_bootstrap,
        seed=seed,
    )
    estabilidade_clusters = estabilidade.estabilidade_por_cluster(consenso, clusters, rotulos)

    pca = PCA(n_components=2, random_state=seed).fit(modelada)
    projecao = pca.transform(modelada)
    variancia_pca = pca.explained_variance_ratio_

    vazamento = (
        otimizacao.otimizar_com_rotulos(
            matriz,
            rotulos,
            n_trials=n_trials,
            faixa_k=(2, K_MAX_CURVA),
            seed=seed,
        )
        if com_vazamento
        else None
    )

    return Analise(
        dados=dados,
        descritivas=descritivas,
        correlacoes=correlacoes,
        outliers=outliers,
        hopkins=hopkins,
        curva=curva,
        k_cotovelo=k_cotovelo,
        comparacao_escalas=escalas,
        otimizacao_livre=otimizacao_livre,
        otimizacao_k3=otimizacao_k3,
        otimizacao_vazamento=vazamento,
        configuracao=configuracao,
        modelo=modelo,
        clusters=clusters,
        metricas=metricas,
        qualidade=qualidade,
        confusao=confusao,
        mapeamento=mapeamento,
        composicao=composicao,
        comparacao_modelos=comparacao_modelos,
        resolucao_oficial=resolucao_oficial,
        resolucao_oficial_petalas=resolucao_oficial_petalas,
        comparacao_conjuntos=comparacao_conjuntos,
        efeito_escala=efeito_escala,
        estabilidade_aris=aris,
        estabilidade_resumo=resumo_estabilidade,
        estabilidade_clusters=estabilidade_clusters,
        consenso=consenso,
        projecao=projecao,
        variancia_pca=variancia_pca,
        pca=pca,
    )


def _comparar_modelos(
    matriz: np.ndarray,
    rotulos: np.ndarray,
    configuracao_final: Configuracao,
    configuracao_livre: Configuracao,
    seed: int,
) -> pd.DataFrame:
    """Linha de base, Optuna livre e Optuna com k=3, avaliados do mesmo jeito."""
    cenarios = [
        ("K-Means padrão (k=3)", Configuracao(random_state=seed)),
        ("Optuna livre", configuracao_livre),
        ("Optuna com k=3", configuracao_final),
    ]

    linhas = []
    for nome, config in cenarios:
        modelo = clustering.ajustar(matriz, config)
        clusters = clustering.rotular(modelo, matriz)
        modelada = clustering.matriz_modelada(modelo, matriz)
        externas = avaliacao.metricas(clusters, rotulos)
        internas = avaliacao.qualidade_interna(modelada, clusters)
        linhas.append(
            {
                "modelo": nome,
                "k": config.n_clusters,
                "escala": config.escala,
                "silhueta": internas["silhueta"],
                "ari": externas["ari"],
                "nmi": externas["nmi"],
                "pureza": externas["pureza"],
                "acuracia_mapeada": externas["acuracia_mapeada"],
            }
        )
    return pd.DataFrame(linhas).set_index("modelo")

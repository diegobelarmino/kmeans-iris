"""Fixtures compartilhadas pelos testes."""

from __future__ import annotations

import pytest

from kmeans_iris.analise import Analise, executar
from kmeans_iris.dados import DadosIris, carregar


@pytest.fixture(scope="session")
def dados() -> DadosIris:
    return carregar()


@pytest.fixture(scope="session")
def matriz(dados: DadosIris):
    return dados.matriz


@pytest.fixture(scope="session")
def analise() -> Analise:
    return executar(n_trials=4, n_bootstrap=10, seed=42, com_vazamento=True)

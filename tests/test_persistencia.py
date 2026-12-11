"""Testes de persistência do modelo."""

from __future__ import annotations

import numpy as np
import pytest

from kmeans_iris.clustering import Configuracao, ajustar, rotular
from kmeans_iris.persistencia import carregar, salvar


def test_salvar_e_carregar(matriz, tmp_path):
    config = Configuracao(n_clusters=3)
    modelo = ajustar(matriz, config)
    caminho = salvar(modelo, config, tmp_path / "modelo.joblib", {"origem": "teste"})

    salvo = carregar(caminho)
    assert salvo.configuracao == config
    assert salvo.metadados["origem"] == "teste"
    assert np.array_equal(rotular(salvo.modelo, matriz), rotular(modelo, matriz))


def test_cria_diretorios(matriz, tmp_path):
    caminho = salvar(
        ajustar(matriz, Configuracao()), Configuracao(), tmp_path / "a" / "b" / "modelo.joblib"
    )
    assert caminho.exists()


def test_arquivo_inexistente(tmp_path):
    with pytest.raises(FileNotFoundError):
        carregar(tmp_path / "nao_existe.joblib")


def test_arquivo_sem_modelo(tmp_path):
    import joblib

    caminho = tmp_path / "invalido.joblib"
    joblib.dump({"outra": "coisa"}, caminho)
    with pytest.raises(ValueError, match="não é um modelo"):
        carregar(caminho)


def test_arquivo_corrompido(tmp_path):
    caminho = tmp_path / "corrompido.joblib"
    caminho.write_text("isto não é um joblib", encoding="utf-8")
    with pytest.raises((ValueError, OSError, EOFError, ImportError)):
        carregar(caminho)


def test_metadados_padrao(matriz, tmp_path):
    caminho = salvar(ajustar(matriz, Configuracao()), Configuracao(), tmp_path / "m.joblib")
    assert carregar(caminho).metadados == {}

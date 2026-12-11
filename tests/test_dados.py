"""Testes de carga, validação e snapshot do dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kmeans_iris import dados as modulo
from kmeans_iris.dados import (
    AMOSTRAS_POR_CLASSE,
    ATRIBUTOS,
    CLASSES,
    N_AMOSTRAS,
    DadosIris,
    carregar,
    carregar_csv,
    exportar_csv,
    snapshot_confere,
)


def test_dimensoes_do_dataset(dados):
    assert dados.n_amostras == N_AMOSTRAS
    assert dados.n_atributos == len(ATRIBUTOS)
    assert dados.matriz.shape == (N_AMOSTRAS, len(ATRIBUTOS))


def test_colunas_em_portugues(dados):
    assert list(dados.atributos.columns) == list(ATRIBUTOS)


def test_classes_balanceadas(dados):
    contagem = dados.distribuicao_classes()
    assert list(contagem.index) == list(CLASSES)
    assert (contagem == AMOSTRAS_POR_CLASSE).all()


def test_sem_valores_ausentes(dados):
    assert not dados.atributos.isna().any().any()
    assert not dados.rotulos.isna().any()


def test_rotulos_apenas_0_1_2(dados):
    assert set(np.unique(dados.vetor_rotulos)) == {0, 1, 2}


def test_impressao_digital_reprodutivel(dados):
    assert dados.impressao_digital() == carregar().impressao_digital()
    assert len(dados.impressao_digital()) == 64


def test_resumo_tem_todas_as_chaves(dados):
    resumo = dados.resumo()
    assert resumo["amostras"] == N_AMOSTRAS
    assert resumo["atributos"] == len(ATRIBUTOS)
    assert resumo["classes"] == len(CLASSES)
    assert resumo["amostras_por_classe"] == AMOSTRAS_POR_CLASSE
    assert resumo["valores_ausentes"] == 0


def test_nomes_dos_rotulos(dados):
    nomes = dados.nomes_rotulos()
    assert set(nomes.unique()) == set(CLASSES)
    assert nomes.iloc[0] == "setosa"


def test_exportar_e_reler(tmp_path, dados):
    destino = tmp_path / "iris.csv"
    exportar_csv(destino, dados)
    recarregado = carregar_csv(destino)
    assert recarregado.impressao_digital() == dados.impressao_digital()
    assert recarregado.matriz.shape == dados.matriz.shape


def test_snapshot_versionado_confere_com_sklearn():
    assert snapshot_confere() is True


def test_snapshot_ausente_nao_confere(tmp_path):
    assert snapshot_confere(tmp_path / "nao_existe.csv") is False


def test_rejeita_colunas_fora_da_ordem(dados):
    trocado = dados.atributos.rename(columns={ATRIBUTOS[0]: "outra"})
    with pytest.raises(ValueError, match="colunas"):
        DadosIris(trocado, dados.rotulos)


def test_rejeita_rotulo_invalido(dados):
    rotulos = dados.rotulos.copy()
    rotulos.iloc[0] = 7
    with pytest.raises(ValueError, match="rótulos"):
        DadosIris(dados.atributos, rotulos)


def test_rejeita_nulo(dados):
    atributos = dados.atributos.copy()
    atributos.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="ausentes"):
        DadosIris(atributos, dados.rotulos)


def test_rejeita_tamanhos_diferentes(dados):
    with pytest.raises(ValueError, match="tamanhos"):
        DadosIris(dados.atributos, dados.rotulos.iloc[:-1])


def test_rejeita_dataframe_vazio():
    vazio = pd.DataFrame(columns=list(ATRIBUTOS))
    with pytest.raises(ValueError):
        DadosIris(vazio, pd.Series(dtype="int64"))


def test_csv_inexistente(tmp_path):
    with pytest.raises(FileNotFoundError):
        carregar_csv(tmp_path / "nada.csv")


def test_csv_com_coluna_faltando(tmp_path):
    caminho = tmp_path / "incompleto.csv"
    pd.DataFrame({"comprimento_sepala": [5.1]}).to_csv(caminho, index=False)
    with pytest.raises(ValueError, match="ausentes"):
        carregar_csv(caminho)


def test_caminho_csv_aponta_para_data_raw():
    assert modulo.CAMINHO_CSV.as_posix() == "data/raw/iris.csv"

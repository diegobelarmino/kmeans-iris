"""Perfilamento não supervisionado do dataset: descritivas, correlação, outliers."""

from __future__ import annotations

import pandas as pd

from .dados import DadosIris

COLUNAS_DESCRITIVAS = {
    "count": "n",
    "mean": "media",
    "std": "desvio_padrao",
    "min": "minimo",
    "25%": "q1",
    "50%": "mediana",
    "75%": "q3",
    "max": "maximo",
}


def descritivas(dados: DadosIris) -> pd.DataFrame:
    """Estatísticas descritivas por atributo, em unidades originais."""
    tabela = dados.atributos.describe().T.rename(columns=COLUNAS_DESCRITIVAS)
    tabela["n"] = tabela["n"].astype(int)
    tabela["amplitude"] = dados.atributos.max() - dados.atributos.min()
    tabela["assimetria"] = dados.atributos.skew()
    tabela["curtose"] = dados.atributos.kurt()
    tabela.index.name = "atributo"
    return tabela[
        [
            "n",
            "media",
            "desvio_padrao",
            "minimo",
            "q1",
            "mediana",
            "q3",
            "maximo",
            "amplitude",
            "assimetria",
            "curtose",
        ]
    ]


def correlacoes(dados: DadosIris, metodo: str = "pearson") -> pd.DataFrame:
    """Matriz de correlação entre atributos.

    A correlação é calculada sem os rótulos: é uma leitura dos atributos, não da
    separação entre espécies.
    """
    if metodo not in {"pearson", "spearman"}:
        raise ValueError("método deve ser 'pearson' ou 'spearman'")
    matriz = dados.atributos.corr(method=metodo)
    matriz.index.name = "atributo"
    return matriz


def correlacoes_fortes(dados: DadosIris, limiar: float = 0.8) -> pd.DataFrame:
    """Pares de atributos com |correlação| acima do limiar, sem repetição."""
    matriz = correlacoes(dados)
    linhas = []
    colunas = list(matriz.columns)
    for i, primeira in enumerate(colunas):
        for segunda in colunas[i + 1 :]:
            valor = float(matriz.loc[primeira, segunda])
            if abs(valor) >= limiar:
                linhas.append({"par": f"{primeira} × {segunda}", "correlacao": valor})
    return pd.DataFrame(linhas, columns=["par", "correlacao"])


def outliers_iqr(dados: DadosIris, fator: float = 1.5) -> pd.DataFrame:
    """Contagem de outliers pela regra de 1,5 × IQR, por atributo."""
    q1 = dados.atributos.quantile(0.25)
    q3 = dados.atributos.quantile(0.75)
    iqr = q3 - q1
    inferior = q1 - fator * iqr
    superior = q3 + fator * iqr
    mascara = (dados.atributos < inferior) | (dados.atributos > superior)

    tabela = pd.DataFrame(
        {
            "limite_inferior": inferior,
            "limite_superior": superior,
            "n_outliers": mascara.sum(),
            "percentual": mascara.mean() * 100,
        }
    )
    tabela.index.name = "atributo"
    return tabela


def assimetria(dados: DadosIris) -> pd.Series:
    """Assimetria de cada atributo, com o sinal interpretado em texto."""
    valores = dados.atributos.skew()
    valores.index.name = "atributo"
    return valores

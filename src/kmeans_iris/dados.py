"""Carga, validação e exportação do dataset Iris.

O desafio pede o dataset importado do scikit-learn. Este módulo faz isso e ainda
permite versionar um snapshot em CSV, com validação de integridade — o CSV serve
para inspeção e para uso offline, não para substituir a fonte original.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

ATRIBUTOS: tuple[str, ...] = (
    "comprimento_sepala",
    "largura_sepala",
    "comprimento_petala",
    "largura_petala",
)
NOMES_ORIGINAIS: tuple[str, ...] = (
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
)
CLASSES: tuple[str, ...] = ("setosa", "versicolor", "virginica")
COLUNA_ROTULO = "especie"

CAMINHO_CSV = Path("data/raw/iris.csv")
N_AMOSTRAS = 150
N_CLASSES = 3
AMOSTRAS_POR_CLASSE = 50


@dataclass(frozen=True)
class DadosIris:
    """Atributos e rótulos do Iris, já validados.

    Os rótulos existem apenas para avaliação: nenhuma etapa de modelagem
    (escolha de k, treino ou otimização) pode enxergá-los.
    """

    atributos: pd.DataFrame
    rotulos: pd.Series

    def __post_init__(self) -> None:
        _validar(self.atributos, self.rotulos)

    @property
    def n_amostras(self) -> int:
        return len(self.atributos)

    @property
    def n_atributos(self) -> int:
        return self.atributos.shape[1]

    @property
    def classes(self) -> tuple[str, ...]:
        return CLASSES

    @property
    def matriz(self) -> np.ndarray:
        return self.atributos.to_numpy(dtype=float)

    @property
    def vetor_rotulos(self) -> np.ndarray:
        return self.rotulos.to_numpy(dtype=int)

    def nomes_rotulos(self) -> pd.Series:
        """Rótulos numéricos convertidos para os nomes das espécies."""
        return self.rotulos.map(dict(enumerate(CLASSES))).rename(COLUNA_ROTULO)

    def distribuicao_classes(self) -> pd.Series:
        contagem = self.nomes_rotulos().value_counts().reindex(CLASSES)
        contagem.index.name = "classe"
        contagem.name = "amostras"
        return contagem

    def impressao_digital(self) -> str:
        """SHA-256 da matriz e dos rótulos — identifica a versão dos dados."""
        digest = hashlib.sha256()
        digest.update(np.ascontiguousarray(self.matriz).tobytes())
        digest.update(np.ascontiguousarray(self.vetor_rotulos).tobytes())
        return digest.hexdigest()

    def resumo(self) -> dict[str, object]:
        return {
            "amostras": self.n_amostras,
            "atributos": self.n_atributos,
            "classes": len(self.classes),
            "amostras_por_classe": int(self.distribuicao_classes().to_numpy()[0]),
            "valores_ausentes": int(self.atributos.isna().sum().sum() + self.rotulos.isna().sum()),
            "impressao_digital": self.impressao_digital(),
        }


def _validar(atributos: pd.DataFrame, rotulos: pd.Series) -> None:
    if list(atributos.columns) != list(ATRIBUTOS):
        raise ValueError(f"as colunas devem ser exatamente {ATRIBUTOS}")
    if len(atributos) != len(rotulos):
        raise ValueError("atributos e rótulos têm tamanhos diferentes")
    if atributos.empty:
        raise ValueError("dataset vazio")
    if atributos.isna().any().any() or rotulos.isna().any():
        raise ValueError("o dataset não pode conter valores ausentes")

    valores = atributos.to_numpy()
    if not np.issubdtype(valores.dtype, np.number):
        raise ValueError("os atributos precisam ser numéricos")

    esperado = set(range(N_CLASSES))
    if set(rotulos.astype(int).unique()) != esperado:
        raise ValueError(f"os rótulos devem ser exatamente {sorted(esperado)}")


def carregar() -> DadosIris:
    """Importa o Iris do scikit-learn, como pede o desafio."""
    bruto = load_iris()
    atributos = pd.DataFrame(bruto.data, columns=ATRIBUTOS)
    rotulos = pd.Series(bruto.target, name=COLUNA_ROTULO, dtype="int64")
    dados = DadosIris(atributos, rotulos)

    if dados.n_amostras != N_AMOSTRAS:
        raise ValueError(f"esperadas {N_AMOSTRAS} amostras, encontradas {dados.n_amostras}")
    if dados.n_atributos != len(ATRIBUTOS):
        raise ValueError(f"esperados {len(ATRIBUTOS)} atributos, encontrados {dados.n_atributos}")
    if list(dados.distribuicao_classes().index) != list(CLASSES):
        raise ValueError("classes inesperadas no dataset")
    return dados


def carregar_csv(caminho: Path | str = CAMINHO_CSV) -> DadosIris:
    """Lê o snapshot versionado do Iris."""
    caminho = Path(caminho)
    if not caminho.exists():
        raise FileNotFoundError(f"snapshot não encontrado: {caminho}")

    tabela = pd.read_csv(caminho)
    faltando = set(ATRIBUTOS) | {COLUNA_ROTULO}
    if not faltando.issubset(tabela.columns):
        raise ValueError(f"colunas ausentes no CSV: {sorted(faltando - set(tabela.columns))}")

    atributos = tabela[list(ATRIBUTOS)].copy()
    rotulos = tabela[COLUNA_ROTULO].astype("int64")
    return DadosIris(atributos, rotulos)


def exportar_csv(destino: Path | str = CAMINHO_CSV, dados: DadosIris | None = None) -> Path:
    """Grava o snapshot do dataset, preservando os floats exatamente."""
    dados = dados or carregar()
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)

    tabela = dados.atributos.copy()
    tabela[COLUNA_ROTULO] = dados.vetor_rotulos
    tabela.to_csv(destino, index=False)
    return destino


def snapshot_confere(caminho: Path | str = CAMINHO_CSV) -> bool:
    """Verifica se o CSV versionado reproduz exatamente o dataset do sklearn."""
    try:
        return carregar_csv(caminho).impressao_digital() == carregar().impressao_digital()
    except (FileNotFoundError, ValueError):
        return False

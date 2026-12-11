"""Persistência do pipeline treinado com joblib."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import sklearn
from sklearn.pipeline import Pipeline

from .clustering import Configuracao

VERSAO_FORMATO = 1


@dataclass(frozen=True)
class ModeloSalvo:
    modelo: Pipeline
    configuracao: Configuracao
    metadados: dict[str, object]


def salvar(
    modelo: Pipeline,
    configuracao: Configuracao,
    caminho: Path | str,
    metadados: dict[str, object] | None = None,
) -> Path:
    """Grava pipeline + configuração + metadados em um único arquivo."""
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)

    pacote = {
        "versao_formato": VERSAO_FORMATO,
        "versao_sklearn": sklearn.__version__,
        "configuracao": configuracao.como_dicionario(),
        "metadados": metadados or {},
        "modelo": modelo,
    }
    joblib.dump(pacote, caminho)
    return caminho


def carregar(caminho: Path | str) -> ModeloSalvo:
    caminho = Path(caminho)
    if not caminho.exists():
        raise FileNotFoundError(f"modelo não encontrado: {caminho}")

    pacote = joblib.load(caminho)
    if not isinstance(pacote, dict) or "modelo" not in pacote:
        raise ValueError("arquivo não é um modelo deste projeto")
    if pacote.get("versao_formato") != VERSAO_FORMATO:
        raise ValueError("versão de formato de modelo incompatível")

    return ModeloSalvo(
        modelo=pacote["modelo"],
        configuracao=Configuracao.de_dicionario(pacote["configuracao"]),
        metadados=pacote.get("metadados", {}),
    )

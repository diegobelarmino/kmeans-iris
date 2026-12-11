"""Otimização de hiperparâmetros com Optuna.

Regra de ouro: o objetivo da otimização é uma métrica interna (silhueta, por
padrão), calculada sem os rótulos. Otimizar ARI exigiria as classes reais e
transformaria a avaliação em vazamento — existe uma função separada para
demonstrar esse erro, e ela não é usada para escolher o modelo final.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from .clustering import (
    ESCALAS,
    INICIALIZACOES,
    METRICAS_INTERNAS,
    Configuracao,
    ajustar,
    matriz_modelada,
    rotular,
)

DIRECAO = {
    "silhueta": "maximize",
    "calinski_harabasz": "maximize",
    "davies_bouldin": "minimize",
}


@dataclass(frozen=True)
class ResultadoOtimizacao:
    estudo: optuna.Study
    configuracao: Configuracao
    valor: float
    metrica: str
    trials: pd.DataFrame
    importancias: pd.Series

    @property
    def n_trials(self) -> int:
        return len(self.estudo.trials)

    def resumo(self) -> dict[str, object]:
        return {
            "metrica": self.metrica,
            "valor": self.valor,
            "n_trials": self.n_trials,
            **self.configuracao.como_dicionario(),
        }


def _sugerir_configuracao(
    trial: optuna.Trial,
    faixa_k: tuple[int, int],
    escalas: tuple[str, ...],
) -> Configuracao:
    return Configuracao(
        n_clusters=trial.suggest_int("n_clusters", faixa_k[0], faixa_k[1]),
        init=trial.suggest_categorical("init", list(INICIALIZACOES)),
        n_init=trial.suggest_int("n_init", 1, 50, log=True),
        max_iter=trial.suggest_int("max_iter", 100, 1000, step=100),
        tol=trial.suggest_float("tol", 1e-6, 1e-2, log=True),
        escala=trial.suggest_categorical("escala", list(escalas)),
        random_state=trial.suggest_int("random_state", 0, 1000),
    )


def _metrica_interna(matriz: np.ndarray, rotulos: np.ndarray, metrica: str) -> float:
    modelada = matriz
    if metrica == "silhueta":
        return float(silhouette_score(modelada, rotulos))
    if metrica == "calinski_harabasz":
        return float(calinski_harabasz_score(modelada, rotulos))
    if metrica == "davies_bouldin":
        return float(davies_bouldin_score(modelada, rotulos))
    raise ValueError(f"métrica desconhecida: {metrica}")


def otimizar(
    matriz: np.ndarray,
    n_trials: int = 60,
    faixa_k: tuple[int, int] = (2, 10),
    metrica: str = "silhueta",
    escalas: tuple[str, ...] = ESCALAS,
    seed: int = 42,
    timeout: float | None = None,
) -> ResultadoOtimizacao:
    """Busca a configuração que maximiza a métrica interna escolhida.

    Toda a busca acontece sem acesso aos rótulos. Para k=3 fixo (decisão de
    domínio), passe `faixa_k=(3, 3)`.
    """
    if metrica not in METRICAS_INTERNAS:
        raise ValueError(f"métrica deve ser uma de {METRICAS_INTERNAS}")
    if n_trials < 1:
        raise ValueError("n_trials deve ser pelo menos 1")
    if faixa_k[0] < 2 or faixa_k[1] < faixa_k[0]:
        raise ValueError("faixa de k inválida")

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objetivo(trial: optuna.Trial) -> float:
        config = _sugerir_configuracao(trial, faixa_k, escalas)
        modelo = ajustar(matriz, config)
        rotulos = rotular(modelo, matriz)
        modelada = matriz_modelada(modelo, matriz)
        valor = _metrica_interna(modelada, rotulos, metrica)
        trial.set_user_attr("configuracao", config.como_dicionario())
        return -valor if DIRECAO[metrica] == "minimize" else valor

    estudo = optuna.create_study(
        direction=DIRECAO[metrica],
        sampler=optuna.samplers.TPESampler(seed=seed, multivariate=True),
    )
    estudo.optimize(objetivo, n_trials=n_trials, timeout=timeout, show_progress_bar=False)

    return _empacotar(estudo, metrica)


def otimizar_com_rotulos(
    matriz: np.ndarray,
    rotulos_reais: np.ndarray,
    n_trials: int = 60,
    faixa_k: tuple[int, int] = (2, 10),
    seed: int = 42,
) -> ResultadoOtimizacao:
    """DEMONSTRAÇÃO DE VAZAMENTO: otimiza ARI, que usa as classes reais.

    O resultado tende a ser bonito e inválido: escolher k e os hiperparâmetros
    olhando para y é usar a resposta no momento da pergunta. Serve para mostrar o
    tamanho da diferença, nunca para escolher o modelo entregue.
    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objetivo(trial: optuna.Trial) -> float:
        config = _sugerir_configuracao(trial, faixa_k, ESCALAS)
        modelo = ajustar(matriz, config)
        clusters = rotular(modelo, matriz)
        valor = float(adjusted_rand_score(rotulos_reais, clusters))
        trial.set_user_attr("configuracao", config.como_dicionario())
        return valor

    estudo = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed, multivariate=True),
    )
    estudo.optimize(objetivo, n_trials=n_trials, show_progress_bar=False)
    return _empacotar(estudo, "ari (vazamento)")


def _empacotar(estudo: optuna.Study, metrica: str) -> ResultadoOtimizacao:
    melhor = estudo.best_trial
    configuracao = Configuracao.de_dicionario(melhor.user_attrs["configuracao"])
    valor = float(melhor.value)
    if DIRECAO.get(metrica) == "minimize":
        valor = -valor

    trials = pd.DataFrame(
        [
            {
                "trial": trial.number,
                "valor": (
                    -float(trial.value)
                    if DIRECAO.get(metrica) == "minimize" and trial.value is not None
                    else float(trial.value)
                ),
                **trial.params,
            }
            for trial in estudo.trials
            if trial.value is not None
        ]
    ).sort_values("valor", ascending=DIRECAO.get(metrica) == "minimize", ignore_index=True)

    return ResultadoOtimizacao(
        estudo=estudo,
        configuracao=configuracao,
        valor=valor,
        metrica=metrica,
        trials=trials,
        importancias=_importancias(estudo),
    )


def _importancias(estudo: optuna.Study) -> pd.Series:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            valores = optuna.importance.get_param_importances(estudo)
    except (ValueError, RuntimeError):
        return pd.Series(dtype=float)
    serie = pd.Series(valores, dtype=float).sort_values(ascending=False)
    serie.index.name = "hiperparametro"
    serie.name = "importancia"
    return serie

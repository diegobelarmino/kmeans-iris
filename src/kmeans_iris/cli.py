"""Linha de comando do projeto de clusterização do Iris."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

import pandas as pd

from . import dados as modulo_dados
from .analise import executar
from .clustering import rotular
from .dados import ATRIBUTOS, CLASSES
from .persistencia import carregar, salvar
from .relatorio import gerar as gerar_relatorio

MODELO_PADRAO = "models/modelo_kmeans_iris.joblib"


def _comando_resumo(args: argparse.Namespace) -> int:
    analise = executar(
        n_trials=args.n_trials,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        com_vazamento=False,
    )
    dados = analise.dados
    metricas = analise.metricas

    print(f"amostras:        {dados.n_amostras}")
    print(f"atributos:       {dados.n_atributos}")
    print(f"classes:         {', '.join(CLASSES)}")
    hopkins = f"{analise.hopkins['estatistica']:.3f} ({analise.hopkins['interpretacao']})"
    print(f"Hopkins:         {hopkins}")
    print(f"cotovelo:        k={analise.k_cotovelo}")
    print(
        f"Optuna (livre):  k={analise.k_escolhido_livre} "
        f"silhueta={analise.otimizacao_livre.valor:.4f}"
    )
    print(
        f"modelo (k=3):    silhueta={analise.qualidade['silhueta']:.4f} "
        f"escala={analise.configuracao.escala}"
    )
    print(f"ARI:             {metricas['ari']:.4f}")
    print(f"NMI:             {metricas['nmi']:.4f}")
    print(f"pureza:          {metricas['pureza']:.4f}")
    print(f"acuracia:        {metricas['acuracia_mapeada']:.4f}")
    print(
        f"estabilidade:    ARI {analise.estabilidade_resumo['media']:.4f} "
        f"(p05 {analise.estabilidade_resumo['p05']:.4f})"
    )
    oficial = analise.resolucao_oficial
    print(
        f"res. oficial:    k={oficial.k} ARI={oficial.ari:.4f} "
        "(otimizou ARI; reprodução para comparação)"
    )
    print()
    print("a divergência entre k livre e k=3 está explicada em `kmeans-iris relatorio`")
    return 0


def _comando_relatorio(args: argparse.Namespace) -> int:
    analise = executar(
        n_trials=args.n_trials,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        com_vazamento=True,
    )
    destino = gerar_relatorio(
        analise,
        args.saida,
        None if args.sem_figuras else args.figuras,
    )
    print(f"relatório: {destino}")
    if not args.sem_figuras:
        print(f"figuras:   {args.figuras}")
    return 0


def _comando_tunar(args: argparse.Namespace) -> int:
    from .otimizacao import otimizar

    dados = modulo_dados.carregar()
    faixa = (args.k, args.k) if args.k else (2, 10)
    resultado = otimizar(
        dados.matriz,
        n_trials=args.n_trials,
        faixa_k=faixa,
        metrica=args.metrica,
        seed=args.seed,
    )

    print(f"melhor {resultado.metrica}: {resultado.valor:.6f}")
    for chave, valor in resultado.configuracao.como_dicionario().items():
        print(f"{chave:>13}: {valor}")
    return 0


def _comando_treinar(args: argparse.Namespace) -> int:
    analise = executar(
        n_trials=args.n_trials,
        n_bootstrap=10,
        seed=args.seed,
        com_vazamento=False,
    )
    caminho = salvar(
        analise.modelo,
        analise.configuracao,
        args.saida,
        metadados={
            "impressao_digital": analise.dados.impressao_digital(),
            "metricas": analise.metricas,
            "mapeamento": analise.mapeamento,
            "classes": CLASSES,
            "atributos": ATRIBUTOS,
        },
    )
    print(f"modelo salvo em: {caminho}")
    print(f"k:               {analise.configuracao.n_clusters}")
    print(f"ARI:             {analise.metricas['ari']:.4f}")
    return 0


def _comando_prever(args: argparse.Namespace) -> int:
    salvo = carregar(args.modelo)
    linha = pd.DataFrame(
        [
            {
                "comprimento_sepala": args.comprimento_sepala,
                "largura_sepala": args.largura_sepala,
                "comprimento_petala": args.comprimento_petala,
                "largura_petala": args.largura_petala,
            }
        ]
    )
    cluster = int(rotular(salvo.modelo, linha.to_numpy(dtype=float))[0])
    distancias = salvo.modelo.named_steps["kmeans"].transform(
        salvo.modelo[:-1].transform(linha.to_numpy(dtype=float))
    )[0]

    print(f"cluster:      {cluster}")
    mapeamento = salvo.metadados.get("mapeamento")
    if isinstance(mapeamento, dict) and cluster in mapeamento:
        classe = int(mapeamento[cluster])
        print(f"espécie:      {CLASSES[classe]} (mapeamento feito na avaliação)")
    print("distâncias:")
    for indice, distancia in enumerate(distancias):
        print(f"  cluster {indice}: {distancia:.4f}")
    return 0


def _comando_exportar(args: argparse.Namespace) -> int:
    destino = modulo_dados.exportar_csv(args.saida)
    confere = modulo_dados.snapshot_confere(destino)
    print(f"csv:   {destino}")
    print(f"confere com o sklearn: {'sim' if confere else 'não'}")
    return 0


def _construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kmeans-iris",
        description="Clusterização do dataset Iris com K-Means e Optuna.",
    )
    sub = parser.add_subparsers(dest="comando", required=True)

    resumo = sub.add_parser("resumo", help="Números principais no terminal.")
    resumo.add_argument("--n-trials", type=int, default=40)
    resumo.add_argument("--n-bootstrap", type=int, default=50)
    resumo.add_argument("--seed", type=int, default=42)
    resumo.set_defaults(func=_comando_resumo)

    relatorio = sub.add_parser("relatorio", help="Gera reports/relatorio.md e as figuras.")
    relatorio.add_argument("--n-trials", type=int, default=60)
    relatorio.add_argument("--n-bootstrap", type=int, default=100)
    relatorio.add_argument("--seed", type=int, default=42)
    relatorio.add_argument("--saida", default="reports/relatorio.md")
    relatorio.add_argument("--figuras", default="reports/figuras")
    relatorio.add_argument("--sem-figuras", action="store_true")
    relatorio.set_defaults(func=_comando_relatorio)

    tunar = sub.add_parser("tunar", help="Roda o Optuna e imprime a melhor configuração.")
    tunar.add_argument("--n-trials", type=int, default=60)
    tunar.add_argument("--k", type=int, default=None, help="Fixa k; sem isso, busca de 2 a 10.")
    tunar.add_argument(
        "--metrica",
        default="silhueta",
        choices=["silhueta", "calinski_harabasz", "davies_bouldin"],
    )
    tunar.add_argument("--seed", type=int, default=42)
    tunar.set_defaults(func=_comando_tunar)

    treinar = sub.add_parser("treinar", help="Treina e salva o modelo final em disco.")
    treinar.add_argument("--n-trials", type=int, default=60)
    treinar.add_argument("--seed", type=int, default=42)
    treinar.add_argument("--saida", default=MODELO_PADRAO)
    treinar.set_defaults(func=_comando_treinar)

    prever = sub.add_parser("prever", help="Atribui uma flor a um cluster.")
    prever.add_argument("--comprimento-sepala", type=float, required=True)
    prever.add_argument("--largura-sepala", type=float, required=True)
    prever.add_argument("--comprimento-petala", type=float, required=True)
    prever.add_argument("--largura-petala", type=float, required=True)
    prever.add_argument("--modelo", default=MODELO_PADRAO)
    prever.set_defaults(func=_comando_prever)

    exportar = sub.add_parser("exportar", help="Grava o snapshot CSV do Iris.")
    exportar.add_argument("--saida", default=str(modulo_dados.CAMINHO_CSV))
    exportar.set_defaults(func=_comando_exportar)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _construir_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as saida:
        return int(saida.code or 0)

    try:
        return int(args.func(args))
    except (ValueError, OSError) as erro:
        print(f"erro: {erro}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

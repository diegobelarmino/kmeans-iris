"""Testes da linha de comando."""

from __future__ import annotations

from kmeans_iris.cli import main


def test_resumo(capsys):
    assert main(["resumo", "--n-trials", "2", "--n-bootstrap", "4"]) == 0
    saida = capsys.readouterr().out
    assert "amostras:" in saida
    assert "ARI:" in saida
    assert "res. oficial:" in saida


def test_exportar(tmp_path, capsys):
    destino = tmp_path / "iris.csv"
    assert main(["exportar", "--saida", str(destino)]) == 0
    assert destino.exists()
    assert "confere com o sklearn: sim" in capsys.readouterr().out


def test_tunar_com_k_fixo(capsys):
    assert main(["tunar", "--k", "3", "--n-trials", "2"]) == 0
    saida = capsys.readouterr().out
    assert "melhor silhueta" in saida
    assert "n_clusters" in saida


def test_treinar_e_prever(tmp_path, capsys):
    modelo = tmp_path / "modelo.joblib"
    assert main(["treinar", "--n-trials", "2", "--saida", str(modelo)]) == 0
    assert modelo.exists()

    codigo = main(
        [
            "prever",
            "--comprimento-sepala",
            "5.1",
            "--largura-sepala",
            "3.5",
            "--comprimento-petala",
            "1.4",
            "--largura-petala",
            "0.2",
            "--modelo",
            str(modelo),
        ]
    )
    assert codigo == 0
    saida = capsys.readouterr().out
    assert "cluster:" in saida
    assert "distâncias:" in saida
    assert "setosa" in saida


def test_prever_sem_modelo(tmp_path, capsys):
    codigo = main(
        [
            "prever",
            "--comprimento-sepala",
            "5.1",
            "--largura-sepala",
            "3.5",
            "--comprimento-petala",
            "1.4",
            "--largura-petala",
            "0.2",
            "--modelo",
            str(tmp_path / "nao_existe.joblib"),
        ]
    )
    assert codigo == 2
    assert "erro:" in capsys.readouterr().err


def test_relatorio_sem_figuras(tmp_path, capsys):
    destino = tmp_path / "relatorio.md"
    codigo = main(
        [
            "relatorio",
            "--n-trials",
            "2",
            "--n-bootstrap",
            "4",
            "--sem-figuras",
            "--saida",
            str(destino),
        ]
    )
    assert codigo == 0
    assert destino.exists()
    assert "relatório:" in capsys.readouterr().out


def test_comando_invalido():
    assert main(["nao-existe"]) == 2


def test_sem_comando():
    assert main([]) == 2

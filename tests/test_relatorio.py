"""Testes do relatório gerado."""

from __future__ import annotations

from kmeans_iris.relatorio import gerar


def test_gerar_com_figuras(analise, tmp_path):
    figuras = tmp_path / "figuras"
    destino = tmp_path / "relatorio.md"
    caminho = gerar(analise, destino, figuras)

    assert caminho == destino
    assert destino.exists()
    assert len(list(figuras.glob("*.png"))) == 15

    texto = destino.read_text(encoding="utf-8")
    for secao in (
        "## Resumo",
        "## 2. Análise exploratória",
        "## 4. Otimização com Optuna",
        "## 5. Avaliação contra as classes reais",
        "## 6. Estabilidade",
        "## 8. Pétalas bastam?",
        "## 9. Comparação com a resolução oficial",
        "## 11. Limitações",
    ):
        assert secao in texto
    assert "figuras/distribuicoes.png" in texto
    assert "figuras/comparacao_modelos.png" in texto
    assert "None" not in texto


def test_numeros_do_relatorio_batem(analise, tmp_path):
    destino = tmp_path / "relatorio.md"
    gerar(analise, destino, None)
    texto = destino.read_text(encoding="utf-8")
    assert f"{analise.resolucao_oficial.ari:.4f}".replace(".", ",") in texto
    assert "K-Means padrão" in texto


def test_sem_figuras_nao_referencia_pngs(analise, tmp_path):
    destino = tmp_path / "relatorio.md"
    gerar(analise, destino, None)
    texto = destino.read_text(encoding="utf-8")
    assert "figuras/" not in texto
    assert not (tmp_path / "figuras").exists()


def test_relatorio_nao_tem_placeholder(analise, tmp_path):
    destino = tmp_path / "relatorio.md"
    gerar(analise, destino, None)
    texto = destino.read_text(encoding="utf-8")
    for marca in ("TODO", "TBD", "{{", "}}", "NaN", "None"):
        assert marca not in texto

# Changelog

Todas as mudanças relevantes deste projeto são registradas aqui.
O formato segue [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/) e o
projeto adere ao [Versionamento Semântico](https://semver.org/lang/pt-BR/).

## [Não lançado]

## [0.1.0] - 2026-12-11

### Adicionado

- Carga e validação do Iris via scikit-learn, com snapshot CSV conferido por
  impressão digital SHA-256.
- EDA sem rótulos: descritivas, correlação de Pearson, outliers por IQR e
  estatística de Hopkins.
- Pipeline escala → K-Means com configuração validada, curva de k de 2 a 10,
  detecção de cotovelo e comparação de três escalas.
- Otimização de seis hiperparâmetros com Optuna, usando silhueta como objetivo e
  sem acesso aos rótulos.
- Avaliação externa com ARI, NMI, AMI, homogeneidade, completude, V-measure,
  pureza, acurácia após emparelhamento húngaro e matriz de confusão.
- Estabilidade por subamostragem com ARI e matriz de consenso, incluindo coesão por
  cluster.
- Reprodução da resolução oficial (ARI como objetivo, grade 3–10, escala bruta) e
  comparação de conjuntos de atributos (4 atributos, pétalas, sépalas).
- Demonstração de vazamento ao otimizar ARI com `y`, sem usar o resultado no modelo.
- Relatório em Markdown e 14 figuras geradas por código.
- CLI `kmeans-iris resumo | relatorio | tunar | treinar | prever | exportar`.
- Notebook executável de 40 células, validado pela CI.
- 133 testes, `ruff` e CI em Python 3.12–3.13.

[Não lançado]: https://github.com/diegobelarmino/kmeans-iris/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/diegobelarmino/kmeans-iris/releases/tag/v0.1.0

# AGENTS.md

Instruções para agentes que trabalharem neste repositório.

## Comandos

```bash
pip install -e ".[dev]"
kmeans-iris resumo
kmeans-iris relatorio
pytest
ruff check .
ruff format .
```

## Regras

- **Os rótulos só entram na avaliação.** Nenhuma etapa de modelagem — EDA, curva de
  k, escolha de escala ou Optuna — pode ver `y`. A única exceção é
  `otimizacao.otimizar_com_rotulos`, que existe para demonstrar vazamento e nunca
  fornece o modelo entregue.
- **k=3 é decisão de domínio, não resultado de métrica.** A silhueta escolhe k=2
  neste dataset; o relatório precisa mostrar a divergência, não escondê-la.
- **Nunca selecionar atributos pelo ARI.** A comparação pétalas × sépalas é
  diagnóstica; a justificativa para usar pétalas vem da EDA.
- **Escala é hiperparâmetro.** Toda mudança no tratamento de escala precisa aparecer
  na tabela comparativa e nos testes.
- **Nenhum número à mão no relatório.** Tudo vem de `src/kmeans_iris/`.
- **Reprodução da resolução oficial é comparação, não método.** Manter
  `random_state=51`, grade 3–10 e escala bruta em `experimentos.py`.
- **Mudança de comportamento exige teste.**
- **Estabilidade não é acerto.** Não remover a matriz de confusão nem a seção que
  explica a diferença.

## Estrutura

```text
src/kmeans_iris/dados.py         carga e validação
src/kmeans_iris/perfil.py        descritivas e correlação
src/kmeans_iris/tendencia.py     Hopkins
src/kmeans_iris/clustering.py    K-Means e curva de k
src/kmeans_iris/otimizacao.py    Optuna
src/kmeans_iris/avaliacao.py     métricas externas
src/kmeans_iris/estabilidade.py  subamostragem e consenso
src/kmeans_iris/experimentos.py  pétalas e resolução oficial
src/kmeans_iris/analise.py       execução completa
src/kmeans_iris/graficos.py      figuras (Agg)
src/kmeans_iris/relatorio.py     Markdown
src/kmeans_iris/cli.py           argparse
```

## Armadilhas conhecidas

- Silhueta alta em k=2 não significa que existam dois grupos: significa que o grupo
  setosa é bem separado do resto.
- O estudo com ARI pode empatar com a busca honesta neste dataset. Isso não valida o
  vazamento; significa apenas que o ótimo coincide.
- O cluster que mistura versicolor e virginica tem coesão de consenso alta. É
  reprodutível e impuro ao mesmo tempo.
- A grade oficial começa em 3, então o "melhor k" da referência é o mínimo permitido.
- O notebook é executado pela CI; mantenha-o executável e com saídas atualizadas.

#!/usr/bin/env bash
# Estudo de tokenizador e vocabulário (extensão, H8): BPEs próprios de 8k, 16k e 32k treinados só no train.txt,
# fertilidade e segmentação contra a referência e o gpt2 do tiktoken, e um vanilla por vocabulário (mesmo orçamento).
# Uso: bash scripts/rodar_vocabulario.sh
set -e
cd "$(dirname "$0")/.."
[ -f scripts/ambiente_local.sh ] && source scripts/ambiente_local.sh
PY=${PY:-python}
echo "================ tokenizadores ($(date '+%d/%m %H:%M:%S'))"
$PY src/tokenizador.py --treinar 8000 16000 32000 --analisar
# o BPE próprio de 16k sai idêntico ao de referência (mesmos ids e merges): o vanilla já é o ponto de 16k
for c in vocab_8k vocab_32k; do
  echo "================ $c ($(date '+%d/%m %H:%M:%S'))"
  $PY src/train.py --config configs/$c.json
done
$PY src/tokenizador.py --tabela
echo "================ fim ($(date '+%d/%m %H:%M:%S'))"

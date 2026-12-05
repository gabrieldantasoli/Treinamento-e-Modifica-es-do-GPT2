#!/usr/bin/env bash
# Roda os 4 treinos da trilha de pós em sequência (cada um retoma sozinho se for interrompido).
# Uso: bash scripts/rodar_treinos.sh [configs...]   (padrão: os 4 treinos)
set -e
cd "$(dirname "$0")/.."
[ -f scripts/ambiente_local.sh ] && source scripts/ambiente_local.sh
PY=${PY:-python}
CONFIGS=${@:-vanilla moe_ativos moe_totais rope}
for c in $CONFIGS; do
  echo "================ $c ($(date '+%d/%m %H:%M:%S'))"
  $PY src/train.py --config configs/$c.json
done
echo "================ fim ($(date '+%d/%m %H:%M:%S'))"

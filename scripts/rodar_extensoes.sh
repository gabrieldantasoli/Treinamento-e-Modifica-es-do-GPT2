#!/usr/bin/env bash
# Extensões: MoE sem loss de balanceamento, GQA/MQA e duas sementes extras (124, 125) dos 4 treinos principais.
# Uso: bash scripts/rodar_extensoes.sh
set -e
cd "$(dirname "$0")/.."
[ -f scripts/ambiente_local.sh ] && source scripts/ambiente_local.sh
PY=${PY:-python}
for c in moe_sem_balanceamento gqa mqa vanilla_pos_init; do
  echo "================ $c ($(date '+%d/%m %H:%M:%S'))"
  $PY src/train.py --config configs/$c.json
done
for s in 124 125; do
  for c in vanilla moe_ativos moe_totais rope; do
    echo "================ ${c}_s$s ($(date '+%d/%m %H:%M:%S'))"
    $PY src/train.py --config configs/$c.json --set train.seed=$s --run-name ${c}_s$s --no-samples
  done
done
echo "================ fim ($(date '+%d/%m %H:%M:%S'))"

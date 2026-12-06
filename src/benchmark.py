"""Mede tokens/s e memória de pico antes e depois de cada otimização do treino (rodadas curtas).

Uso:  python src/benchmark.py            (padrão: 200 passos por configuração)

As otimizações entram uma de cada vez, na ordem do material bônus "PyTorch Performance Tips for
Faster LLM Training" (Raschka), para isolar o ganho de cada uma:
  0. base          fp32, atenção explícita do livro, AdamW comum, sem compile
  1. +fp16         precisão mista: torch.autocast(float16) + GradScaler
  2. +sdpa         F.scaled_dot_product_attention (no Windows, kernel memory-efficient; sem FlashAttention)
  3. +fused        AdamW fused (um kernel para atualizar todos os parâmetros)
  4. +compile      torch.compile do modelo
Cada configuração roda num processo separado (memória de pico limpa). Resultado em results/bench.csv.
"""
import argparse
import csv
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ETAPAS = [
    ("0_base", ['train.amp="none"', 'model.attn_impl="manual"', "train.fused_adamw=false", "train.compile=false"]),
    ("1_fp16", ['train.amp="fp16"', 'model.attn_impl="manual"', "train.fused_adamw=false", "train.compile=false"]),
    ("2_sdpa", ['train.amp="fp16"', 'model.attn_impl="sdpa"', "train.fused_adamw=false", "train.compile=false"]),
    ("3_fused", ['train.amp="fp16"', 'model.attn_impl="sdpa"', "train.fused_adamw=true", "train.compile=false"]),
    ("4_compile", ['train.amp="fp16"', 'model.attn_impl="sdpa"', "train.fused_adamw=true", "train.compile=true"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "vanilla.json"))
    ap.add_argument("--passos", type=int, default=200)
    ap.add_argument("--micro-batch", type=int, help="micro-lote igual para todas as etapas (padrão: o da config)")
    ap.add_argument("--etapas", nargs="*", help="subconjunto das etapas (ex.: 0_base 4_compile)")
    ap.add_argument("--prefixo", default="bench")
    args = ap.parse_args()

    linhas = []
    for nome, sets in ETAPAS:
        if args.etapas and nome not in args.etapas:
            continue
        run = f"{args.prefixo}_{nome}"
        cmd = [sys.executable, os.path.join(ROOT, "src", "train.py"), "--config", args.config, "--run-name", run,
               "--max-steps", str(args.passos), "--no-eval", "--no-ckpt", "--no-samples", "--fresh"]
        for s in sets + ([f"train.micro_batch_size={args.micro_batch}"] if args.micro_batch else []):
            cmd += ["--set", s]
        print(f"\n=== {run}: {' '.join(sets)}", flush=True)
        r = subprocess.run(cmd)
        resumo_path = os.path.join(ROOT, "logs", run, "summary.json")
        if r.returncode != 0 or not os.path.exists(resumo_path):
            linhas.append({"etapa": nome, "status": f"falhou (código {r.returncode})"})
            continue
        resumo = json.load(open(resumo_path, encoding="utf-8"))
        treino = list(csv.DictReader(open(os.path.join(ROOT, "logs", run, "train.csv"), encoding="utf-8")))
        primeiro = float(treino[0]["tempo_treino_s"]) if treino else None
        linhas.append({"etapa": nome, "status": "ok", "tokens_por_s": resumo.get("tokens_por_s_medio"),
                       "mem_pico_mb": resumo["mem_pico_mb"], "tempo_primeiros_10_passos_s": primeiro,
                       "tempo_treino_s": resumo["tempo_treino_s"], "gpu": resumo["gpu"]})

    base = next((l for l in linhas if l["etapa"] == "0_base" and l["status"] == "ok"), None)
    for l in linhas:
        if base and l["status"] == "ok":
            l["speedup_vs_base"] = round(l["tokens_por_s"] / base["tokens_por_s"], 2)
            l["mem_vs_base"] = round(l["mem_pico_mb"] / base["mem_pico_mb"], 2)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    saida = os.path.join(ROOT, "results", f"{args.prefixo}.csv")
    campos = ["etapa", "status", "tokens_por_s", "speedup_vs_base", "mem_pico_mb", "mem_vs_base",
              "tempo_primeiros_10_passos_s", "tempo_treino_s", "gpu"]
    with open(saida, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(linhas)
    print(f"\nResultado em {saida}")
    for l in linhas:
        print(l)


if __name__ == "__main__":
    main()

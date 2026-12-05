"""Tabelas e figuras de comparação a partir dos logs versionados (logs/<run>/*.csv e summary.json).

Uso:  python src/graficos.py --runs vanilla moe_ativos moe_totais rope

Saídas em results/:
  curvas_loss.png          loss de treino (suavizada) e de validação × tokens vistos, todas as rodadas
  curvas_val_zoom.png      validação na metade final do treino (onde as diferenças aparecem)
  tabela_resultados.csv/md parâmetros totais/ativos, tokens/s, memória, tempo de parede, loss/ppl/BPB finais
  benchmark.png            tokens/s e memória de pico de cada etapa de otimização (results/bench.csv)
"""
import argparse
import csv
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOMES = {"vanilla": "Vanilla (denso)", "moe_ativos": "MoE, mesmos ativos", "moe_totais": "MoE, mesmos totais",
         "rope": "RoPE"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["vanilla", "moe_ativos", "moe_totais", "rope"])
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = os.path.join(ROOT, "results")
    os.makedirs(res, exist_ok=True)

    runs = [r for r in args.runs if os.path.exists(os.path.join(ROOT, "logs", r, "summary.json"))]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    fig2, ax2 = plt.subplots(figsize=(5.5, 3.4))
    linhas = []
    for r in runs:
        tr = pd.read_csv(os.path.join(ROOT, "logs", r, "train.csv"))
        va = pd.read_csv(os.path.join(ROOT, "logs", r, "val.csv"))
        s = json.load(open(os.path.join(ROOT, "logs", r, "summary.json"), encoding="utf-8"))
        nome = NOMES.get(r, r)
        axs[0].plot(tr.tokens / 1e6, tr.loss.rolling(10, min_periods=1).mean(), lw=1, label=nome)
        axs[1].plot(va.tokens / 1e6, va.val_loss, marker="o", ms=3, lw=1.2, label=nome)
        meio = va[va.tokens >= va.tokens.max() / 2]
        ax2.plot(meio.tokens / 1e6, meio.val_loss, marker="o", ms=3, lw=1.2, label=nome)
        fim = va.iloc[-1]
        linhas.append({"modelo": nome, "run": r, "params_totais": s["params"]["total"], "params_ativos": s["params"]["active"],
                       "params_ativos_sem_emb": s["params"]["active_sem_embeddings"],
                       "tokens_treino": s["tokens_treino"], "tokens_por_s": s.get("tokens_por_s_medio"),
                       "mem_pico_mb": s["mem_pico_mb"], "tempo_parede_min": round(s["tempo_parede_s"] / 60, 1),
                       "val_loss": fim.val_loss, "val_ppl": fim.val_ppl, "val_bpb": fim.val_bpb,
                       "sha256": s.get("final_model_sha256", "")[:16]})
    for ax, t in zip(axs, ["Loss de treino (média móvel de 10 registros)", "Loss de validação (a cada 10% do treino)"]):
        ax.set_xlabel("tokens de treino (milhões)"); ax.set_ylabel("loss (nats)"); ax.set_title(t, fontsize=9)
        ax.legend(fontsize=7); ax.grid(alpha=0.3)
    axs[0].set_ylim(top=min(8, axs[0].get_ylim()[1]))
    fig.tight_layout(); fig.savefig(os.path.join(res, "curvas_loss.png"), dpi=160)
    ax2.set_xlabel("tokens de treino (milhões)"); ax2.set_ylabel("loss de validação"); ax2.grid(alpha=0.3)
    ax2.set_title("Validação na segunda metade do treino", fontsize=9); ax2.legend(fontsize=7)
    fig2.tight_layout(); fig2.savefig(os.path.join(res, "curvas_val_zoom.png"), dpi=160)

    df = pd.DataFrame(linhas)
    df.to_csv(os.path.join(res, "tabela_resultados.csv"), index=False)
    with open(os.path.join(res, "tabela_resultados.md"), "w", encoding="utf-8") as f:
        f.write(df.to_markdown(index=False) if hasattr(df, "to_markdown") else df.to_string(index=False))
    print(df.to_string(index=False))

    bench = os.path.join(res, "bench.csv")
    if os.path.exists(bench):
        b = [r for r in csv.DictReader(open(bench, encoding="utf-8")) if r["status"] == "ok"]
        rot = {"0_base": "fp32\n(livro)", "1_fp16": "+ fp16\nGradScaler", "2_sdpa": "+ SDPA", "3_fused": "+ AdamW\nfused",
               "4_compile": "+ torch\n.compile"}
        fig3, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2))
        x = [rot.get(r["etapa"], r["etapa"]) for r in b]
        a1.bar(x, [float(r["tokens_por_s"]) / 1e3 for r in b], color="#3b6fb6")
        a1.set_ylabel("mil tokens/s"); a1.set_title("Throughput de treino (200 passos)", fontsize=9)
        a2.bar(x, [float(r["mem_pico_mb"]) / 1024 for r in b], color="#c0504d")
        a2.set_ylabel("GB"); a2.set_title("Memória de pico alocada", fontsize=9)
        for a in (a1, a2):
            a.tick_params(axis="x", labelsize=7)
        fig3.tight_layout(); fig3.savefig(os.path.join(res, "benchmark.png"), dpi=160)


if __name__ == "__main__":
    main()

"""Tabelas e figuras de comparação a partir dos logs versionados (logs/<run>/*.csv e summary.json).

Uso:  python src/graficos.py            (usa todas as rodadas que já tiverem summary.json)

Saídas em results/:
  curvas_loss.png          (artigo) loss de treino suavizada e de validação na 2ª metade × tokens, 4 treinos principais
  curvas_val_zoom.png      validação na metade final do treino (onde as diferenças aparecem)
  curvas_extensoes.png     validação das extensões (MoE sem balanceamento, GQA, MQA) contra as referências
  tabela_resultados.csv/md parâmetros, tokens/s, memória, tempo, loss/ppl/BPB finais e cache de K/V
  sementes.csv/md          loss final por semente (123, 124, 125): média, desvio e diferença pareada vs vanilla
  sementes.png             loss final de validação de cada semente, por modelo
  benchmark.png            tokens/s e memória de pico de cada etapa de otimização (results/bench.csv)
  amostras.md              amostras dos 3 prompts fixos (gulosa e amostrada) de cada rodada, de logs/<run>/summary.json
"""
import argparse
import csv
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from model import kv_cache_bytes  # noqa: E402

PRINCIPAIS = ["vanilla", "moe_ativos", "moe_totais", "rope"]
EXTENSOES = ["moe_sem_balanceamento", "gqa", "mqa"]
DIAGNOSTICOS = ["vanilla_pos_init"]      # vanilla com pos_emb inicializado com desvio 0,01 (análise post hoc)
SEMENTES_EXTRAS = [124, 125]
NOMES = {"vanilla": "Vanilla (denso)", "moe_ativos": "MoE-ativos", "moe_totais": "MoE-totais",
         "rope": "RoPE", "moe_sem_balanceamento": "MoE-ativos sem loss aux.", "gqa": "GQA (2 cab. K/V)",
         "mqa": "MQA (1 cab. K/V)", "vanilla_pos_init": "Vanilla, pos. init 0,01"}
# Paleta validada para daltonismo (azul, laranja, verde-azulado, magenta); o MoE-totais também é tracejado.
CORES = {"vanilla": "#333333", "moe_ativos": "#0077BB", "moe_totais": "#CC6600", "rope": "#009988",
         "moe_sem_balanceamento": "#AA3377", "gqa": "#33AA55", "mqa": "#99CC66",
         "vanilla_pos_init": "#999999"}
ESTILO = {"moe_totais": "--"}
FONTES_ARTIGO = {"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                 "ytick.labelsize": 6.5, "legend.fontsize": 6}   # figura gerada no tamanho em que é impressa


def tem(run):
    return os.path.exists(os.path.join(ROOT, "logs", run, "summary.json"))


def ler(run):
    d = os.path.join(ROOT, "logs", run)
    return (pd.read_csv(os.path.join(d, "train.csv")), pd.read_csv(os.path.join(d, "val.csv")),
            json.load(open(os.path.join(d, "summary.json"), encoding="utf-8")))


def tabela_md(df):
    try:
        return df.to_markdown(index=False)          # precisa do pacote tabulate
    except ImportError:
        return df.to_string(index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=PRINCIPAIS + EXTENSOES + DIAGNOSTICOS)
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = os.path.join(ROOT, "results")
    os.makedirs(res, exist_ok=True)

    runs = [r for r in args.runs if tem(r)]
    dados = {r: ler(r) for r in runs}

    # ---- Curvas dos 4 treinos principais
    # curvas_loss.png (artigo, Fig. 1a-b): treino (média móvel de 10 registros) e validação na 2ª metade do treino,
    # onde as diferenças aparecem; gerada no tamanho impresso (3,75 pol. de largura) para as fontes ficarem legíveis.
    with plt.rc_context(FONTES_ARTIGO):
        fig, axs = plt.subplots(1, 2, figsize=(3.75, 1.55))
        for r in [r for r in runs if r in PRINCIPAIS]:
            tr, va, _ = dados[r]
            kw = dict(label=NOMES.get(r, r), color=CORES.get(r), ls=ESTILO.get(r, "-"))
            axs[0].plot(tr.tokens / 1e6, tr.loss.rolling(10, min_periods=1).mean(), lw=0.9, **kw)
            meio = va[va.tokens >= va.tokens.max() / 2]
            axs[1].plot(meio.tokens / 1e6, meio.val_loss, marker="o", ms=2.5, lw=1.1, **kw)
        axs[0].set_title("(a) treino"); axs[1].set_title("(b) validação, 2ª metade")
        axs[0].set_ylabel("loss (nats)"); axs[0].set_ylim(top=min(8, axs[0].get_ylim()[1]))
        for ax in axs:
            ax.set_xlabel("tokens (milhões)"); ax.grid(alpha=0.3)
        axs[0].legend(handlelength=2.2, borderpad=0.3, labelspacing=0.25, loc="upper right")   # (a) tem espaço livre
        fig.tight_layout(pad=0.3, w_pad=0.6); fig.savefig(os.path.join(res, "curvas_loss.png"), dpi=300)
        plt.close(fig)
    fig2, ax2 = plt.subplots(figsize=(5.5, 3.4))
    for r in [r for r in runs if r in PRINCIPAIS]:
        _, va, _ = dados[r]
        meio = va[va.tokens >= va.tokens.max() / 2]
        ax2.plot(meio.tokens / 1e6, meio.val_loss, marker="o", ms=3, lw=1.2, label=NOMES.get(r, r),
                 color=CORES.get(r), ls=ESTILO.get(r, "-"))
    ax2.set_xlabel("tokens de treino (milhões)"); ax2.set_ylabel("loss de validação"); ax2.grid(alpha=0.3)
    ax2.set_title("Validação na segunda metade do treino", fontsize=9); ax2.legend(fontsize=7)
    fig2.tight_layout(); fig2.savefig(os.path.join(res, "curvas_val_zoom.png"), dpi=160)

    # ---- Curvas das extensões, com as referências de comparação
    ext = [r for r in ["vanilla", "moe_ativos"] + EXTENSOES if r in runs]
    if any(r in runs for r in EXTENSOES):
        fig4, ax4 = plt.subplots(figsize=(5.5, 3.4))
        for r in ext:
            _, va, _ = dados[r]
            meio = va[va.tokens >= va.tokens.max() / 2]
            ax4.plot(meio.tokens / 1e6, meio.val_loss, marker="o", ms=3, lw=1.2, label=NOMES.get(r, r),
                     color=CORES.get(r), ls="--" if r in ("vanilla", "moe_ativos") else "-")
        ax4.set_xlabel("tokens de treino (milhões)"); ax4.set_ylabel("loss de validação"); ax4.grid(alpha=0.3)
        ax4.set_title("Extensões: validação na segunda metade do treino", fontsize=9); ax4.legend(fontsize=7)
        fig4.tight_layout(); fig4.savefig(os.path.join(res, "curvas_extensoes.png"), dpi=160)

    # ---- Tabela de resultados (semente 123)
    linhas = []
    for r in runs:
        _, va, s = dados[r]
        fim = va.iloc[-1]
        cfg = s["config"]["model"]
        linhas.append({"modelo": NOMES.get(r, r), "run": r, "params_totais": s["params"]["total"],
                       "params_ativos": s["params"]["active"],
                       "params_ativos_sem_emb": s["params"]["active_sem_embeddings"],
                       "tokens_treino": s["tokens_treino"], "tokens_por_s": s.get("tokens_por_s_medio"),
                       "mem_pico_mb": s["mem_pico_mb"], "tempo_treino_min": round(s["tempo_treino_s"] / 60, 1),
                       "tempo_parede_min": round(s["tempo_parede_s"] / 60, 1),
                       "kv_cache_kib_256": kv_cache_bytes(cfg, cfg["context_length"]) // 1024,
                       "val_loss": fim.val_loss, "val_ppl": fim.val_ppl, "val_bpb": fim.val_bpb,
                       "sha256": s.get("final_model_sha256", "")[:16]})
    df = pd.DataFrame(linhas)
    df.to_csv(os.path.join(res, "tabela_resultados.csv"), index=False)
    with open(os.path.join(res, "tabela_resultados.md"), "w", encoding="utf-8") as f:
        f.write(tabela_md(df) + "\n")
    print(df.to_string(index=False))

    # ---- Variação entre sementes (123 = rodada principal; 124 e 125 = extras)
    sem = []
    for r in PRINCIPAIS:
        for seed, nome_run in [(123, r)] + [(s_, f"{r}_s{s_}") for s_ in SEMENTES_EXTRAS]:
            if tem(nome_run):
                _, va, s = ler(nome_run)
                sem.append({"run": r, "semente": seed, "val_loss": va.iloc[-1].val_loss,
                            "val_bpb": va.iloc[-1].val_bpb})
    if sem:
        ds = pd.DataFrame(sem)
        ds.to_csv(os.path.join(res, "sementes_bruto.csv"), index=False)
        van = ds[ds.run == "vanilla"].set_index("semente").val_loss
        agg = []
        for r, g in ds.groupby("run", sort=False):
            g = g.set_index("semente")
            diff = (g.val_loss - van).dropna()          # diferença pareada: mesma semente, mesma ordem dos dados
            agg.append({"modelo": NOMES.get(r, r), "run": r, "n_sementes": len(g),
                        # 6 casas: o arredondamento para exibição (3 casas) é feito uma única vez, nas tabelas
                        "val_loss_media": round(g.val_loss.mean(), 6),
                        "val_loss_desvio": round(g.val_loss.std(ddof=1), 6) if len(g) > 1 else None,
                        "val_loss_min": round(g.val_loss.min(), 6), "val_loss_max": round(g.val_loss.max(), 6),
                        "val_bpb_media": round(g.val_bpb.mean(), 6),
                        "dif_vs_vanilla_media": round(diff.mean(), 6) if r != "vanilla" and len(diff) else None,
                        "dif_vs_vanilla_desvio": round(diff.std(ddof=1), 6) if r != "vanilla" and len(diff) > 1 else None,
                        "dif_vs_vanilla_mesmo_sinal": (bool((diff < 0).all() or (diff > 0).all())
                                                       if r != "vanilla" and len(diff) else None)})
        da = pd.DataFrame(agg)
        da.to_csv(os.path.join(res, "sementes.csv"), index=False)
        with open(os.path.join(res, "sementes.md"), "w", encoding="utf-8") as f:
            f.write(tabela_md(da) + "\n")
        print(da.to_string(index=False))

        fig5, ax5 = plt.subplots(figsize=(5.5, 3.2))
        ordem = [r for r in PRINCIPAIS if r in set(ds.run)]
        for i, r in enumerate(ordem):
            g = ds[ds.run == r]
            ax5.scatter([i] * len(g), g.val_loss, color=CORES.get(r), s=28, zorder=3)
            ax5.hlines(g.val_loss.mean(), i - 0.25, i + 0.25, color=CORES.get(r), lw=2)
        ax5.set_xticks(range(len(ordem)), [NOMES[r] for r in ordem], fontsize=7)
        ax5.set_ylabel("loss de validação final"); ax5.grid(alpha=0.3, axis="y")
        ax5.set_title("Três sementes por modelo (traço = média)", fontsize=9)
        fig5.tight_layout(); fig5.savefig(os.path.join(res, "sementes.png"), dpi=160)

    # ---- Benchmark das otimizações
    bench = os.path.join(res, "bench.csv")
    if os.path.exists(bench):
        b = [r for r in csv.DictReader(open(bench, encoding="utf-8")) if r["status"] == "ok"]
        rot = {"0_base": "fp32\n(referência)", "1_fp16": "+ fp16\nGradScaler", "2_sdpa": "+ SDPA", "3_fused": "+ AdamW\nfused",
               "4_compile": "+ torch\n.compile"}
        fig3, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2))
        x = [rot.get(r["etapa"], r["etapa"]) for r in b]
        a1.bar(x, [float(r["tokens_por_s"]) / 1e3 for r in b], color="#3b6fb6")
        a1.set_ylabel("mil tokens/s"); a1.set_title("Throughput de treino (200 passos)", fontsize=9)
        a2.bar(x, [float(r["mem_pico_mb"]) / 1024 for r in b], color="#c0504d")
        a2.set_ylabel("GiB"); a2.set_title("Memória de pico alocada", fontsize=9)
        for a in (a1, a2):
            a.tick_params(axis="x", labelsize=7)
        fig3.tight_layout(); fig3.savefig(os.path.join(res, "benchmark.png"), dpi=160)

    escrever_amostras(res, [r for r in runs if r in PRINCIPAIS + EXTENSOES + DIAGNOSTICOS])


def escrever_amostras(res, runs):
    """results/amostras.md: amostras dos 3 prompts fixos (gulosa e amostrada), lidas de logs/<run>/summary.json."""
    L = ["# Amostras geradas para os 3 prompts fixos", "",
         "Geradas pelo `train.py` ao fim de cada treino (semente 123), com o checkpoint final, 60 tokens novos:",
         "decodificação gulosa (temperatura 0) e amostrada (temperatura 0,8, top-k 50, top-p 0,95).",
         "Fonte: o campo `amostras` de `logs/<run>/summary.json` (este arquivo é gerado por `src/graficos.py`).", ""]
    for r in runs:
        s = json.load(open(os.path.join(ROOT, "logs", r, "summary.json"), encoding="utf-8"))
        if not s.get("amostras"):
            continue
        L += [f"## {NOMES.get(r, r)} (`{r}`)", ""]
        for a in s["amostras"]:
            L.append(f"**Prompt:** {a['prompt']}")
            L.append("")
            for k, v in a.items():
                if k != "prompt":
                    rot = "gulosa" if k == "gulosa" else "amostrada (T = 0,8, top-k 50, top-p 0,95)"
                    L.append(f"- *{rot}:* " + " ".join(v.split()))
            L.append("")
    with open(os.path.join(res, "amostras.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("amostras:", os.path.join(res, "amostras.md"))


if __name__ == "__main__":
    main()

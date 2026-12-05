"""Gera as tabelas LaTeX do artigo e copia as figuras, a partir dos resultados versionados em results/.

Uso:  python src/tabelas_artigo.py     (depois de graficos.py, extrapolacao.py e analise_moe.py)

Saídas:
  artigo/tabelas/*.tex   tabelas incluídas com \\input no artigo (números com vírgula decimal)
  artigo/figuras/*.png   cópias das figuras usadas no artigo (a pasta artigo/ sobe inteira para o Overleaf)
"""
import csv
import json
import os
import shutil

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
TAB = os.path.join(ROOT, "artigo", "tabelas")
FIG = os.path.join(ROOT, "artigo", "figuras")
NOMES = {"vanilla": "Vanilla (denso)", "moe_ativos": "MoE-ativos", "moe_totais": "MoE-totais", "rope": "RoPE",
         "moe_sem_balanceamento": "MoE-ativos sem $\\mathcal{L}_{aux}$", "gqa": "GQA (2 cab. K/V)",
         "mqa": "MQA (1 cab. K/V)", "vanilla_pos_init": "Vanilla, emb. pos. $\\sigma{=}0{,}01$"}


def br(x, casas=3, sinal=False):
    """Número com vírgula decimal e ponto de milhar (padrão brasileiro)."""
    if x is None or (isinstance(x, float) and x != x):
        return "--"
    s = f"{x:+,.{casas}f}" if sinal else f"{x:,.{casas}f}"
    s = s.replace(",", "X").replace(".", ",").replace("X", ".")
    return s.replace("-", "$-$") if sinal or s.startswith("-") else s


def inteiro(x):
    return br(round(float(x)), 0)          # arredonda (não trunca)


def milhoes(x):
    return br(x / 1e6, 2) + "M"


def escrever(nome, linhas):
    with open(os.path.join(TAB, nome), "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
    print("tabela:", nome)


def tabela_benchmark():
    b = [r for r in csv.DictReader(open(os.path.join(RES, "bench.csv"), encoding="utf-8")) if r["status"] == "ok"]
    rot = {"0_base": "fp32 (referência)", "1_fp16": "+ precisão mista (fp16)", "2_sdpa": "+ SDPA (\\textit{memory-efficient})",
           "3_fused": "+ AdamW \\textit{fused}", "4_compile": "+ \\texttt{torch.compile}"}
    L = ["\\begin{tabular}{lrrr}", "\\toprule",
         "Etapa (cumulativa) & tokens/s & \\textit{speedup} & memória de pico (GiB) \\\\", "\\midrule"]
    for r in b:
        L.append(f"{rot.get(r['etapa'], r['etapa'])} & {inteiro(float(r['tokens_por_s']))} & "
                 f"{br(float(r['speedup_vs_base']), 2)}$\\times$ & {br(float(r['mem_pico_mb']) / 1024, 2)} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    escrever("benchmark.tex", L)


def tabela_principal():
    t = pd.read_csv(os.path.join(RES, "tabela_resultados.csv")).set_index("run")
    sem = pd.read_csv(os.path.join(RES, "sementes.csv")).set_index("run") if os.path.exists(
        os.path.join(RES, "sementes.csv")) else None
    L = ["\\begin{tabular}{lrrrrrrrr}", "\\toprule",
         "& \\multicolumn{2}{c}{Parâmetros} & & & \\multicolumn{2}{c}{Semente 123} & "
         "\\multicolumn{2}{c}{Três sementes (loss)} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}",
         "Modelo & totais & ativos & tokens/s & GiB & loss & BPB & média $\\pm$ dp & $\\Delta$ pareada \\\\",
         "\\midrule"]
    # Abaixo da linha: extensões e diagnóstico, só com a semente 123 (Delta = diferença para o vanilla da semente 123)
    for r in ["vanilla", "moe_ativos", "moe_totais", "rope", "|", "moe_sem_balanceamento", "gqa", "mqa",
              "vanilla_pos_init"]:
        if r == "|":
            L.append("\\midrule")
            continue
        if r not in t.index:
            continue
        x = t.loc[r]
        if r not in ["vanilla", "moe_ativos", "moe_totais", "rope"]:
            ms, d = "--", br(x.val_loss - t.loc["vanilla"].val_loss, sinal=True)
        elif sem is not None and r in sem.index:
            s = sem.loc[r]
            ms = f"{br(s.val_loss_media)} $\\pm$ {br(s.val_loss_desvio)}" if s.n_sementes > 1 else br(s.val_loss_media)
            if r == "vanilla":
                d = "--"
            else:
                d = br(s.dif_vs_vanilla_media, sinal=True)
                if s.n_sementes > 1 and s.dif_vs_vanilla_desvio == s.dif_vs_vanilla_desvio:
                    d += f" $\\pm$ {br(s.dif_vs_vanilla_desvio)}"
        else:
            ms, d = "--", "--"
        L.append(f"{NOMES[r]} & {milhoes(x.params_totais)} & {milhoes(x.params_ativos)} & "
                 f"{inteiro(x.tokens_por_s)} & {br(x.mem_pico_mb / 1024, 2)} & {br(x.val_loss)} & {br(x.val_bpb)} & "
                 f"{ms} & {d} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    escrever("principal.tex", L)


def tabela_extensoes():
    t = pd.read_csv(os.path.join(RES, "tabela_resultados.csv")).set_index("run")
    van = t.loc["vanilla"]
    L = ["\\begin{tabular}{lrrrrrrr}", "\\toprule",
         "Modelo & parâmetros & cache K/V (KiB) & tokens/s & GiB & loss & BPB & $\\Delta$ loss \\\\", "\\midrule"]
    for r in ["vanilla", "gqa", "mqa", "moe_ativos", "moe_sem_balanceamento"]:
        if r not in t.index:
            continue
        x = t.loc[r]
        d = "--" if r == "vanilla" else br(x.val_loss - van.val_loss, sinal=True)
        L.append(f"{NOMES[r]} & {milhoes(x.params_totais)} & {inteiro(x.kv_cache_kib_256)} & {inteiro(x.tokens_por_s)} & "
                 f"{br(x.mem_pico_mb / 1024, 2)} & {br(x.val_loss)} & {br(x.val_bpb)} & {d} \\\\")
        if r == "mqa":
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    escrever("extensoes.tex", L)


def tabela_extrapolacao():
    p = os.path.join(RES, "extrapolacao", "extrapolacao.json")
    if not os.path.exists(p):
        return
    res = json.load(open(p, encoding="utf-8"))["resultados"]
    ctx = sorted({r["contexto"] for r in res})
    L = ["\\begin{tabular}{l" + "rr" * len(ctx) + "}", "\\toprule",
         "& " + " & ".join(f"\\multicolumn{{2}}{{c}}{{contexto {c}}}" for c in ctx) + " \\\\",
         "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(ctx))),
         "Modelo" + " & loss & BPB" * len(ctx) + " \\\\", "\\midrule"]
    for run in dict.fromkeys(r["run"] for r in res):
        cel = []
        for c in ctx:
            r = next(x for x in res if x["run"] == run and x["contexto"] == c)
            cel += [br(r["loss"]), br(r["bpb"])] if r["loss"] is not None else ["n/a", "n/a"]
        L.append(f"{NOMES.get(run, run)} & " + " & ".join(cel) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    escrever("extrapolacao.tex", L)


def tabela_moe():
    runs = [r for r in ["moe_ativos", "moe_totais", "moe_sem_balanceamento"]
            if os.path.exists(os.path.join(RES, "moe", f"resumo_{r}.json"))]
    if not runs:
        return
    L = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
         "& \\multicolumn{3}{c}{Utilização no fim do treino} & \\multicolumn{2}{c}{Informação mútua norm.} & \\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}",
         "Modelo & entropia norm. & fração máx. & fração mín. & categoria & centro & consist. por token \\\\",
         "\\midrule"]
    for r in runs:
        s = json.load(open(os.path.join(RES, "moe", f"resumo_{r}.json"), encoding="utf-8"))
        col = pd.DataFrame(s["colapso_fim_do_treino"])
        cam = pd.DataFrame(s["camadas"]).T
        L.append(f"{NOMES[r]} & {br(col.entropia_norm.mean())} & {br(col.fracao_max.max())} & "
                 f"{br(col.fracao_min.min())} & {br(cam.MI_norm_especialista_categoria.astype(float).mean())} & "
                 f"{br(cam.MI_norm_especialista_centro.astype(float).mean())} & "
                 f"{br(cam.consistencia_por_token.astype(float).mean()) if 'consistencia_por_token' in cam else '--'} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    escrever("moe.tex", L)


def copiar_figuras():
    for rel in ["curvas_loss.png", "curvas_val_zoom.png", "curvas_extensoes.png", "sementes.png", "benchmark.png",
                "extrapolacao/loss_por_posicao.png", "moe/fig_utilizacao.png", "moe/fig_lift.png"]:
        src = os.path.join(RES, rel)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(FIG, os.path.basename(rel)))
            print("figura:", os.path.basename(rel))


def main():
    os.makedirs(TAB, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    tabela_benchmark()
    if os.path.exists(os.path.join(RES, "tabela_resultados.csv")):
        tabela_principal()
        tabela_extensoes()
    tabela_extrapolacao()
    tabela_moe()
    copiar_figuras()


if __name__ == "__main__":
    main()

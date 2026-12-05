"""Análise dos especialistas do MoE: utilização ao longo do treino e que tokens cada especialista recebe.

Uso:  python src/analise_moe.py --runs moe_ativos moe_totais moe_sem_balanceamento

Saídas em results/moe/:
  utilizacao_<run>.png         fração de tokens por especialista e camada ao longo do treino (logs/<run>/experts.csv)
  colapso_<run>.csv            entropia normalizada da utilização e fração do especialista mais usado, por passo
  categorias_<run>.csv/.png    P(especialista | categoria de token) / P(especialista): "lift" > 1 = preferência
  centros_<run>.csv/.png       idem por centro acadêmico (coluna sigla_centro), para checar especialização por área
  top_tokens_<run>.csv         tokens mais sobrerrepresentados em cada especialista (top-1), por camada
  resumo_<run>.json            informação mútua especialista×categoria e especialista×centro, por camada
  fig_utilizacao.png           (artigo) entropia da utilização e fração do especialista mais usado, todas as rodadas
  fig_lift.png                 (artigo) lift por categoria e por centro na camada de maior MI com a categoria

Categorias de token (heurísticas, sobre o token decodificado):
  pontuacao, numero, citacao (dentro de "(AUTOR, ano)"), funcional (stopwords do português),
  continuacao (pedaço de palavra sem espaço antes), conteudo (demais palavras), especial (<|endoftext|>).
"""
import argparse
import csv
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import DATA_DIR, ROOT, SEP, TokenizadorUFCG  # noqa: E402
from model import GPTModel  # noqa: E402

STOPWORDS = set("""a à às ao aos as o os um uma uns umas de do da dos das dum duma em no na nos nas num numa
por pelo pela pelos pelas para pra com sem sob sobre entre até após ante desde contra perante e ou mas nem que
se como quando onde porque pois porém contudo todavia embora caso enquanto logo também já não sim mais menos
muito muita muitos muitas pouco pouca seu sua seus suas meu minha meus minhas nosso nossa nossos nossas este
esta estes estas esse essa esses essas aquele aquela aqueles aquelas isto isso aquilo ele ela eles elas eu nós
você vocês lhe lhes me te se nos vos qual quais cujo cuja cujos cujas quem tal tais todo toda todos todas outro
outra outros outras mesmo mesma mesmos mesmas cada é são foi ser ter há está estão era""".split())
CITACAO = re.compile(r"\((?:[A-ZÁÉÍÓÚÂÊÔÃÕÇ][A-Za-zÁÉÍÓÚÂÊÔÃÕÇáéíóúâêôãõç'\-]+(?:\s+(?:et\s+al\.?|[A-ZÁÉÍÓÚÂÊÔÃÕÇ][A-Za-zÁÉÍÓÚÂÊÔÃÕÇáéíóúâêôãõç'\-]*\.?))*"
                     r"[,;]?\s*)+\d{4}[a-z]?(?:\s*[;,]\s*[^()]{0,80}?\d{4}[a-z]?)*(?:,\s*p\.\s*\d+)?\)")
PONTUACAO = re.compile(r"^[\s\W_]+$", re.UNICODE)
NUMERO = re.compile(r"^\s*[\d.,/%º°ª-]*\d[\d.,/%º°ª-]*\s*$")
CATEGORIAS = ["funcional", "conteudo", "continuacao", "pontuacao", "numero", "citacao", "especial"]


def categorizar_val(tokenizer):
    """Tokeniza val.txt como em data.pre_tokenizar e devolve (ids, categoria por token, documento por token)."""
    docs = [d for d in open(os.path.join(DATA_DIR, "val.txt"), encoding="utf-8").read().split(SEP) if d.strip()]
    ids_all, cat_all, doc_all = [], [], []
    for di, doc in enumerate(docs):
        enc = tokenizer.tok.encode(doc)
        spans = [m.span() for m in CITACAO.finditer(doc)]
        for tid, (a, b) in zip(enc.ids, enc.offsets):
            s = tokenizer.decode([tid])
            if any(a < fim and b > ini for ini, fim in spans):
                c = "citacao"
            elif NUMERO.match(s):
                c = "numero"
            elif PONTUACAO.match(s):
                c = "pontuacao"
            elif s.strip().lower() in STOPWORDS and s[:1].isspace() or (a == 0 and s.strip().lower() in STOPWORDS):
                c = "funcional"
            elif not s[:1].isspace() and a > 0 and doc[a - 1:a].isalnum():
                c = "continuacao"
            else:
                c = "conteudo"
            ids_all.append(tid); cat_all.append(c); doc_all.append(di)
        ids_all.append(tokenizer.eot_id); cat_all.append("especial"); doc_all.append(di)
    return np.array(ids_all, dtype=np.int64), np.array(cat_all), np.array(doc_all)


@torch.no_grad()
def rotear(model, ids, L, device, batch=16):
    """Top-1 e top-k de cada token (posição de entrada) em cada camada MoE, janelas sem sobreposição."""
    n = (len(ids) // L) * L
    x = torch.from_numpy(ids[:n]).view(-1, L)
    top1 = []
    for i in range(0, len(x), batch):
        _, aux = model(x[i:i + batch].to(device), return_aux=True)
        top1.append(torch.stack([t[:, 0] for t in aux["topk_idx"]]).cpu())   # (camadas, tokens do lote)
    return torch.cat(top1, dim=1).numpy(), n                                  # (camadas, n)


def lift(tab):
    """tab: DataFrame contagens (grupo x especialista) -> P(e|g)/P(e)."""
    p_e = tab.sum(0) / tab.values.sum()
    p_e_g = tab.div(tab.sum(1), axis=0)
    return p_e_g.div(p_e, axis=1)


def info_mutua(a, b):
    """Informação mútua normalizada (0 = independentes, 1 = um determina o outro)."""
    ct = pd.crosstab(a, b).values.astype(float)
    p = ct / ct.sum()
    pa, pb = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    mi = (p[nz] * np.log(p[nz] / (pa @ pb)[nz])).sum()
    ha = -(pa[pa > 0] * np.log(pa[pa > 0])).sum()
    hb = -(pb[pb > 0] * np.log(pb[pb > 0])).sum()
    return float(mi / min(ha, hb)) if min(ha, hb) > 0 else 0.0


def consistencia(tok, e, min_ocorrencias=10):
    """Fração das ocorrências de cada token que vai para o especialista top-1 mais comum daquele token,
    média ponderada pela frequência (tokens com pelo menos min_ocorrencias). 1 = o roteamento é função só
    do token, como num roteamento por hash; perto de 1/E = o contexto decide."""
    ct = pd.crosstab(tok, e)
    tot = ct.sum(1)
    ok = tot >= min_ocorrencias
    return float(ct[ok].max(1).sum() / tot[ok].sum())


def heatmap(df, titulo, caminho, fmt="{:.2f}"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(1.0 + 0.7 * df.shape[1], 0.8 + 0.42 * df.shape[0]))
    im = ax.imshow(np.log2(df.values.clip(1e-3)), cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
    ax.set_xticks(range(df.shape[1]), [f"E{c}" for c in df.columns])
    ax.set_yticks(range(df.shape[0]), df.index)
    for i in range(df.shape[0]):
        for j in range(df.shape[1]):
            ax.text(j, i, fmt.format(df.values[i, j]), ha="center", va="center", fontsize=7)
    ax.set_title(titulo, fontsize=9)
    fig.colorbar(im, ax=ax, label="log2(lift)")
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def utilizacao(run, saida):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.read_csv(os.path.join(ROOT, "logs", run, "experts.csv"))
    camadas = sorted(df.camada.unique())
    E = df.especialista.nunique()
    fig, axs = plt.subplots(1, len(camadas), figsize=(3.2 * len(camadas), 2.8), sharey=True)
    linhas = []
    for ax, c in zip(np.atleast_1d(axs), camadas):
        piv = df[df.camada == c].pivot(index="passo", columns="especialista", values="fracao")
        piv = piv.rolling(5, min_periods=1).mean()
        for e in piv.columns:
            ax.plot(piv.index, piv[e], lw=1, label=f"E{e}")
        ax.axhline(1 / E, color="k", ls="--", lw=0.7)
        ax.set_title(f"camada {c}", fontsize=9)
        ax.set_xlabel("passo")
    np.atleast_1d(axs)[0].set_ylabel("fração das atribuições")
    np.atleast_1d(axs)[-1].legend(fontsize=6, ncol=2)
    fig.suptitle(f"Utilização dos especialistas — {run} (linha tracejada = carga uniforme 1/{E})", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(saida, f"utilizacao_{run}.png"), dpi=150)
    plt.close(fig)
    for (passo, c), g in df.groupby(["passo", "camada"]):
        f = g.fracao.values.clip(1e-12)
        linhas.append({"passo": passo, "camada": c, "entropia_norm": float(-(f * np.log(f)).sum() / math.log(E)),
                       "fracao_max": float(f.max()), "fracao_min": float(f.min())})
    pd.DataFrame(linhas).to_csv(os.path.join(saida, f"colapso_{run}.csv"), index=False)
    return pd.DataFrame(linhas)


NOMES = {"moe_ativos": "MoE-ativos", "moe_totais": "MoE-totais",
         "moe_sem_balanceamento": r"MoE-ativos sem $\mathcal{L}_{aux}$"}
ROTULOS_CAT = {"funcional": "funcional", "conteudo": "conteúdo", "continuacao": "continuação", "pontuacao": "pontuação",
               "numero": "número", "citacao": "citação", "especial": "especial"}   # só para exibir nas figuras
CORES = {"moe_ativos": "#0077BB", "moe_totais": "#CC6600", "moe_sem_balanceamento": "#AA3377"}   # = graficos.py
ESTILO = {"moe_totais": "--"}
FONTES_ARTIGO = {"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                 "ytick.labelsize": 6.5, "legend.fontsize": 6}   # figuras geradas no tamanho em que são impressas


def figuras_artigo(saida, runs, run_lift="moe_ativos"):
    """Duas figuras compactas para o artigo, a partir dos CSVs/JSONs gerados acima, no tamanho impresso
    (5 pol. de largura = 0,85 da largura do texto do modelo SBC)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with plt.rc_context(FONTES_ARTIGO):
        _figuras_artigo(plt, saida, runs, run_lift)


def _figuras_artigo(plt, saida, runs, run_lift):
    # Utilização: (a) entropia normalizada média das 4 camadas; (b) maior fração entre camadas; média móvel de 5 registros
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.0, 1.45))
    for run in runs:
        col = pd.read_csv(os.path.join(saida, f"colapso_{run}.csv"))
        g = col.groupby("passo")
        ent = g.entropia_norm.mean().rolling(5, min_periods=1).mean()
        fmax = g.fracao_max.max().rolling(5, min_periods=1).mean()
        kw = dict(lw=1.0, label=NOMES.get(run, run), color=CORES.get(run), ls=ESTILO.get(run, "-"))
        a1.plot(ent.index, ent.values, **kw)
        a2.plot(fmax.index, fmax.values, **kw)
    a1.set_title("(a) entropia normalizada (média)"); a1.set_ylim(top=1.01)
    a2.axhline(1 / 8, color="k", ls=":", lw=0.7); a2.text(1650, 1 / 8 - 0.008, "uniforme (1/8)", fontsize=6, va="top", ha="right")
    a2.set_ylim(bottom=0.06)   # rótulo abaixo da linha, longe das curvas que correm logo acima dela
    a2.set_title("(b) fração do mais usado (máx.)")
    for a in (a1, a2):
        a.set_xlabel("passo"); a.grid(alpha=0.3)
        a.set_xticks([0, 500, 1000, 1500])   # sem o rótulo 1750, que era cortado na borda direita
    a1.legend(handlelength=2.2, borderpad=0.3, labelspacing=0.25, loc="lower right")
    fig.tight_layout(pad=0.3, w_pad=0.8); fig.savefig(os.path.join(saida, "fig_utilizacao.png"), dpi=300); plt.close(fig)

    if run_lift not in runs:
        return
    resumo = json.load(open(os.path.join(saida, f"resumo_{run_lift}.json"), encoding="utf-8"))
    c = max(resumo["camadas"], key=lambda k: resumo["camadas"][k]["MI_norm_especialista_categoria"])
    cat = pd.read_csv(os.path.join(saida, f"categorias_{run_lift}.csv"), index_col=0)
    cen = pd.read_csv(os.path.join(saida, f"centros_{run_lift}.csv"), index_col=0)
    cat = cat[cat.camada == int(c)].drop(columns="camada")
    cen = cen[cen.camada == int(c)].drop(columns="camada")
    cat = cat.reindex([k for k in CATEGORIAS if k in cat.index])
    fig, axs = plt.subplots(1, 2, figsize=(5.0, 1.75))
    for ax, df, tit in [(axs[0], cat, "(a) por categoria de token"), (axs[1], cen, "(b) por centro acadêmico")]:
        z = np.log2(df.values.clip(1e-3))
        im = ax.imshow(z, cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
        ax.set_xticks(range(df.shape[1]), [f"E{k}" for k in df.columns], fontsize=6)
        ax.set_yticks(range(df.shape[0]), [ROTULOS_CAT.get(k, k) for k in df.index], fontsize=6)
        ax.tick_params(length=0)
        for i in range(df.shape[0]):
            for j in range(df.shape[1]):
                v = df.values[i, j]
                ax.text(j, i, f"{v:.1f}" if v < 9.95 else f"{v:.0f}", ha="center", va="center", fontsize=5,
                        color="white" if abs(z[i, j]) > 0.9 else "black")   # texto branco nas células escuras
        ax.set_title(tit)
    cb = fig.colorbar(im, ax=axs, shrink=0.9, pad=0.02)
    cb.set_label("log$_2$(lift)", fontsize=6); cb.ax.tick_params(labelsize=6)
    fig.savefig(os.path.join(saida, "fig_lift.png"), dpi=300, bbox_inches="tight", pad_inches=0.02); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["moe_ativos", "moe_totais", "moe_sem_balanceamento"])
    ap.add_argument("--so-figuras", action="store_true",
                    help="só redesenha fig_utilizacao.png e fig_lift.png a partir dos CSV/JSON já salvos (sem GPU)")
    args = ap.parse_args()
    saida = os.path.join(ROOT, "results", "moe")
    os.makedirs(saida, exist_ok=True)
    if args.so_figuras:
        figuras_artigo(saida, [r for r in args.runs if os.path.exists(os.path.join(saida, f"colapso_{r}.csv"))])
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = TokenizadorUFCG()
    ids, cats, docs = categorizar_val(tokenizer)
    meta = pd.read_parquet(os.path.join(DATA_DIR, "val.parquet"), columns=["sigla_centro"])
    centro_doc = meta.sigla_centro.values
    print("categorias:", dict(Counter(cats)))

    for run in args.runs:
        col = utilizacao(run, saida)
        ck = torch.load(os.path.join(ROOT, "checkpoints", run, "final_model.pt"), map_location="cpu", weights_only=False)
        model = GPTModel(ck["config"])
        model.load_state_dict(ck["model"])
        model.to(device).eval()
        L = ck["config"]["context_length"]
        top1, n = rotear(model, ids, L, device)
        cat, cen, tok = cats[:n], centro_doc[docs[:n]], ids[:n]
        resumo = {"run": run, "tokens_analisados": int(n), "camadas": {}}
        frames_cat, frames_cen = [], []
        top_rows = []
        for c in range(top1.shape[0]):
            e = top1[c]
            tab_cat = pd.crosstab(pd.Series(cat, name="categoria"), pd.Series(e, name="especialista"))
            tab_cen = pd.crosstab(pd.Series(cen, name="centro"), pd.Series(e, name="especialista"))
            lc, ln = lift(tab_cat), lift(tab_cen)
            lc.insert(0, "camada", c); ln.insert(0, "camada", c)
            frames_cat.append(lc); frames_cen.append(ln)
            heatmap(lift(tab_cat).reindex([k for k in CATEGORIAS if k in tab_cat.index]),
                    f"{run} — camada {c}: lift por categoria de token", os.path.join(saida, f"categorias_{run}_c{c}.png"))
            heatmap(lift(tab_cen), f"{run} — camada {c}: lift por centro", os.path.join(saida, f"centros_{run}_c{c}.png"))
            resumo["camadas"][c] = {"MI_norm_especialista_categoria": round(info_mutua(e, cat), 4),
                                    "MI_norm_especialista_centro": round(info_mutua(e, cen), 4),
                                    "MI_norm_especialista_token": round(info_mutua(e, tok), 4),
                                    "consistencia_por_token": round(consistencia(tok, e), 4),
                                    "utilizacao_top1": {int(k): round(v / n, 4) for k, v in sorted(Counter(e).items())}}
            # Tokens mais sobrerrepresentados por especialista (mín. 50 ocorrências no total)
            freq_tok = Counter(tok)
            for esp in range(int(e.max()) + 1):
                cont = Counter(tok[e == esp])
                tot_e = sum(cont.values()) or 1
                cand = [(t, k) for t, k in cont.items() if freq_tok[t] >= 50]
                cand.sort(key=lambda tk: -(tk[1] / tot_e) / (freq_tok[tk[0]] / n))
                for t, k in cand[:15]:
                    top_rows.append({"camada": c, "especialista": esp, "token": tokenizer.decode([int(t)]),
                                     "ocorrencias_no_especialista": k, "fracao_do_token_neste_especialista": round(k / freq_tok[t], 3),
                                     "lift": round((k / tot_e) / (freq_tok[t] / n), 2)})
        pd.concat(frames_cat).to_csv(os.path.join(saida, f"categorias_{run}.csv"))
        pd.concat(frames_cen).to_csv(os.path.join(saida, f"centros_{run}.csv"))
        pd.DataFrame(top_rows).to_csv(os.path.join(saida, f"top_tokens_{run}.csv"), index=False)
        ult = col[col.passo == col.passo.max()]
        resumo["colapso_fim_do_treino"] = ult[["camada", "entropia_norm", "fracao_max", "fracao_min"]].to_dict("records")
        json.dump(resumo, open(os.path.join(saida, f"resumo_{run}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(json.dumps(resumo, ensure_ascii=False, indent=1)[:2000])
    figuras_artigo(saida, [r for r in args.runs if os.path.exists(os.path.join(saida, f"colapso_{r}.csv"))])


if __name__ == "__main__":
    main()

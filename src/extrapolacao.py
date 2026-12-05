"""Teste de extrapolação de contexto: modelos treinados com contexto 256, avaliados em 256, 512 e 1024.

Uso:  python src/extrapolacao.py --runs vanilla rope

Para cada contexto L, a validação é cortada em janelas sem sobreposição de L tokens e calcula-se
loss, perplexidade e BPB. O vanilla usa embedding posicional aprendido com 256 posições, então não
tem como representar a posição 256 em diante: para L > 256 ele fica "não se aplica".
Também salva a loss média por posição na janela (results/extrapolacao/loss_por_posicao.png):
se a extrapolação falha, a curva sobe a partir da posição 256.
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import ROOT, TokenizadorUFCG, bytes_por_token, criar_dataloader, pre_tokenizar  # noqa: E402
from evaluation import avaliar, loss_por_posicao  # noqa: E402
from model import GPTModel  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["vanilla", "rope"])
    ap.add_argument("--contextos", nargs="+", type=int, default=[256, 512, 1024])
    ap.add_argument("--tokens-por-lote", type=int, default=8192)
    ap.add_argument("--so-figura", action="store_true",
                    help="só redesenha loss_por_posicao.png a partir de extrapolacao.json (sem GPU)")
    args = ap.parse_args()
    saida = os.path.join(ROOT, "results", "extrapolacao")
    os.makedirs(saida, exist_ok=True)
    if args.so_figura:
        figura(json.load(open(os.path.join(saida, "extrapolacao.json"), encoding="utf-8"))["loss_por_posicao"], saida)
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = TokenizadorUFCG()
    val_ids = pre_tokenizar("val", tok)
    btok = bytes_por_token(tok)

    resultados, curvas = [], {}
    for run in args.runs:
        ck = torch.load(os.path.join(ROOT, "checkpoints", run, "final_model.pt"), map_location="cpu", weights_only=False)
        cfg = ck["config"]
        model = GPTModel(cfg)
        model.load_state_dict(ck["model"])
        model.to(device).eval()
        for L in args.contextos:
            linha = {"run": run, "contexto": L, "pos_emb": cfg.get("pos_emb", "learned")}
            if cfg.get("pos_emb", "learned") == "learned" and L > cfg["context_length"]:
                linha.update({"loss": None, "ppl": None, "bpb": None, "obs": "não se aplica: sem embedding para posições >= 256"})
            else:
                loader = criar_dataloader(val_ids, max(1, args.tokens_por_lote // L), L, L, shuffle=False, drop_last=False)
                r = avaliar(model, loader, device, btok, amp_dtype=torch.float16)
                linha.update({k: round(v, 5) for k, v in r.items() if k != "tokens"}, tokens=r["tokens"])
                curvas[f"{run}@{L}"] = loss_por_posicao(model, loader, device, amp_dtype=torch.float16).tolist()
            resultados.append(linha)
            print(linha)

    json.dump({"resultados": resultados, "loss_por_posicao": curvas},
              open(os.path.join(saida, "extrapolacao.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    figura(curvas, saida)


NOMES = {"vanilla": "Vanilla", "rope": "RoPE"}


def figura(curvas, saida):
    """Loss média por posição (média móvel de 9 posições); curvas = {"<run>@<janela>": [loss por posição]}."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for nome, c in curvas.items():
        run, janela = nome.split("@")
        t = torch.tensor(c)
        suav = torch.nn.functional.avg_pool1d(t.view(1, 1, -1), 9, stride=1, padding=4, count_include_pad=False).view(-1)
        ax.plot(range(len(c)), suav, lw=1.2, label=f"{NOMES.get(run, run)}, janela de {janela}")
    ax.axvline(256, color="k", ls="--", lw=0.8)
    ax.text(245, ax.get_ylim()[1] * 0.995, "contexto de treino", fontsize=7, va="top", ha="right")
    ax.set_xlabel("posição na janela")
    ax.set_ylabel("loss de validação (nats)")
    ax.set_xscale("log")
    ax.legend(fontsize=7)
    ax.set_title("Loss por posição: treino com 256, avaliação até 1024", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(saida, "loss_por_posicao.png"), dpi=160)
    print("figura:", os.path.join(saida, "loss_por_posicao.png"))


if __name__ == "__main__":
    main()

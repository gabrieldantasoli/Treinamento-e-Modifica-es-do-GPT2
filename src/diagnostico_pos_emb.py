"""Diagnóstico post hoc do embedding posicional aprendido (vanilla contra vanilla_pos_init).

Uso:  python src/diagnostico_pos_emb.py        (só lê os checkpoints finais; roda em CPU em segundos)

Para cada modelo, mede nos pesos finais:
  - norma média das linhas de pos_emb (uma linha por posição) e de tok_emb (uma linha por token);
  - cosseno médio entre os vetores de posições vizinhas (p, p+1) de pos_emb.
Referência: com a inicialização padrão N(0, 1) do nn.Embedding, cada linha de dimensão d tem norma ~ sqrt(d) = 16.
Saída: results/diagnostico_pos_emb.json (os números citados no artigo, seção de resultados).
"""
import json
import math
import os

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = ["vanilla", "vanilla_pos_init"]


def medir(run):
    ck = torch.load(os.path.join(ROOT, "checkpoints", run, "final_model.pt"), map_location="cpu", weights_only=False)
    sd = {k.replace("_orig_mod.", ""): v.float() for k, v in ck["model"].items()}
    pos, tok = sd["pos_emb.weight"], sd["tok_emb.weight"]
    cos = torch.nn.functional.cosine_similarity(pos[:-1], pos[1:], dim=-1)
    return {"pos_emb_norma_media": round(pos.norm(dim=-1).mean().item(), 4),
            "pos_emb_cos_vizinhas_media": round(cos.mean().item(), 4),
            "tok_emb_norma_media": round(tok.norm(dim=-1).mean().item(), 4),
            "pos_emb_init_std": ck["config"].get("pos_emb_init_std"),
            "dim": pos.shape[1], "posicoes": pos.shape[0]}


def main():
    res = {run: medir(run) for run in RUNS}
    res["referencia_norma_init_N01"] = round(math.sqrt(res["vanilla"]["dim"]), 4)
    saida = os.path.join(ROOT, "results", "diagnostico_pos_emb.json")
    with open(saida, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("salvo em", saida)


if __name__ == "__main__":
    main()

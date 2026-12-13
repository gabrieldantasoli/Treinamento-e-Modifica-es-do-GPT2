"""Bits por byte (BPB) de um checkpoint num arquivo de texto.

Uso:
    python evaluate.py --checkpoint checkpoints/vanilla/final_model.pt --texto corpus/test.txt
    python evaluate.py --checkpoint checkpoints/rope/final_model.pt --texto corpus/val.txt --contexto 1024
    python evaluate.py --checkpoint checkpoints/vanilla/final_model.pt --texto corpus/test.txt --saida results/teste/vanilla.json

O arquivo segue o formato do corpus: documentos separados por uma linha com <|endoftext|>.
Cada documento é tokenizado com o tokenizador de referência (16k) e recebe <|endoftext|> no fim;
o texto é cortado em janelas sem sobreposição de `contexto` tokens (padrão: o contexto de treino).

BPB = soma das losses em nats / (ln 2 × nº de bytes dos tokens avaliados), a mesma conta do notebook
inicial da disciplina. Também imprime o SHA-256 do checkpoint, para conferência com o README.
"""
import argparse
import hashlib
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from data import (TokenizadorUFCG, bytes_por_token, caminho_tokenizador, criar_dataloader,  # noqa: E402
                  ler_documentos, tokenizar_documentos)
from evaluation import avaliar  # noqa: E402
from model import GPTModel  # noqa: E402


def sha256(caminho):
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--texto", required=True)
    ap.add_argument("--contexto", type=int, help="tamanho da janela (padrão: contexto de treino)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--json", action="store_true", help="imprime o resultado em JSON")
    ap.add_argument("--saida", help="também grava o resultado em JSON neste arquivo (log versionado do BPB de teste)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = GPTModel(cfg)
    model.load_state_dict(ck["model"])
    model.to(device).eval()

    tokenizer = TokenizadorUFCG(caminho_tokenizador(cfg.get("tokenizer")))   # o do treino (referência ou próprio)
    ids, _ = tokenizar_documentos(ler_documentos(args.texto), tokenizer)
    L = args.contexto or cfg["context_length"]
    loader = criar_dataloader(ids, args.batch_size, L, L, shuffle=False, drop_last=False)
    r = avaliar(model, loader, device, bytes_por_token(tokenizer))   # fp32, sem autocast
    r.update({"checkpoint": args.checkpoint, "sha256": sha256(args.checkpoint), "texto": args.texto, "contexto": L})
    if args.json:
        print(json.dumps(r, ensure_ascii=False, indent=2))
    else:
        print(f"checkpoint : {args.checkpoint}\nsha256     : {r['sha256']}\ntexto      : {args.texto}\n"
              f"contexto   : {L} tokens | tokens avaliados: {r['tokens']:,}\n"
              f"loss       : {r['loss']:.4f} nats/token | perplexidade: {r['ppl']:.2f}\n"
              f"BPB        : {r['bpb']:.4f} bits/byte")
    if args.saida:
        os.makedirs(os.path.dirname(os.path.abspath(args.saida)), exist_ok=True)
        with open(args.saida, "w", encoding="utf-8") as f:
            json.dump(r, f, ensure_ascii=False, indent=2)
        print("resultado gravado em", args.saida)


if __name__ == "__main__":
    main()

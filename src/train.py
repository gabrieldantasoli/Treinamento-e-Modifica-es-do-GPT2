"""Treino do GPT com o loop do Apêndice D do livro, mais precisão mista, checkpoint/retomada e logs.

Uso (um comando por experimento; ver README):
    python src/train.py --config configs/vanilla.json

O que vem do livro (cap. 5 e Apêndice D):
  - warmup linear do learning rate (initial_lr -> peak_lr) e depois cosine decay até min_lr;
  - gradient clipping pela norma global (max_norm=1.0), aplicado após o warmup, como no Apêndice D;
  - AdamW; aqui com weight decay só nas matrizes de pesos (parâmetros com 2+ dimensões), sem decay
    em vieses e nos parâmetros scale/shift da LayerNorm.
O que foi acrescentado (exigências do enunciado):
  - precisão mista fp16 com GradScaler (torch.autocast);
  - acumulação de gradientes (lote de 64 sequências dividido em micro-lotes que cabem na GPU de 4 GB);
  - checkpoint a cada N passos com modelo, otimizador, scheduler, GradScaler, estados aleatórios e posição
    no data loader; ao rodar de novo o mesmo comando, o treino retoma de onde parou;
  - loss de validação a cada 10% do treino; logs em CSV (logs/<run>/), resumo em summary.json;
  - loss auxiliar de balanceamento quando o FFN é MoE.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from itertools import islice

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import (ROOT, TokenizadorUFCG, bytes_por_token, cache_ids, caminho_tokenizador,  # noqa: E402
                  criar_dataloader, pre_tokenizar)
from evaluation import avaliar  # noqa: E402
from generate import amostras  # noqa: E402
from model import GPTModel, count_params  # noqa: E402

AMP_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "none": None}


# ----------------------------------------------------------------------------- configuração
def carregar_config(caminho, overrides):
    with open(caminho, encoding="utf-8") as f:
        cfg = json.load(f)
    for ov in overrides:            # --set train.amp=\"none\"  ou  --set model.attn_impl=\"manual\"
        chave, valor = ov.split("=", 1)
        alvo = cfg
        partes = chave.split(".")
        for p in partes[:-1]:
            alvo = alvo[p]
        try:
            alvo[partes[-1]] = json.loads(valor)
        except json.JSONDecodeError:
            alvo[partes[-1]] = valor
    return cfg


# ----------------------------------------------------------------------------- otimizador e LR
def criar_otimizador(model, tcfg):
    """AdamW com weight decay só nas matrizes (dim >= 2): pesos das Linear e dos embeddings."""
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    grupos = [{"params": decay, "weight_decay": tcfg["weight_decay"]},
              {"params": no_decay, "weight_decay": 0.0}]
    extra = {"fused": True} if tcfg.get("fused_adamw", False) else {}
    return torch.optim.AdamW(grupos, lr=tcfg["peak_lr"], **extra)   # betas padrão (0.9, 0.999), como no livro


def fator_lr(passo, total, warmup, initial_lr, peak_lr, min_lr):
    """Learning rate do Apêndice D dividido por peak_lr (o LambdaLR multiplica pelo lr base = peak_lr)."""
    if passo < warmup:
        lr = initial_lr + passo * (peak_lr - initial_lr) / warmup
    else:
        progresso = (passo - warmup) / max(1, total - warmup)
        lr = min_lr + (peak_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progresso))
    return lr / peak_lr


# ----------------------------------------------------------------------------- checkpoint
def salvar_checkpoint(caminho, model, optimizer, scheduler, scaler, estado, cfg):
    ck = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
          "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
          "estado": estado, "config": cfg,
          "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                  "numpy": np.random.get_state(), "python": random.getstate()}}
    tmp = caminho + ".tmp"
    torch.save(ck, tmp)
    os.replace(tmp, caminho)        # escrita atômica: um checkpoint corrompido nunca substitui o anterior


def carregar_checkpoint(caminho, model, optimizer, scheduler, scaler, device):
    ck = torch.load(caminho, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    optimizer.load_state_dict(ck["optimizer"])
    scheduler.load_state_dict(ck["scheduler"])
    scaler.load_state_dict(ck["scaler"])
    torch.set_rng_state(ck["rng"]["torch"].cpu())
    if ck["rng"]["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in ck["rng"]["cuda"]])
    np.random.set_state(ck["rng"]["numpy"])
    random.setstate(ck["rng"]["python"])
    return ck["estado"]


def sha256(caminho):
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


class CSVLog:
    def __init__(self, caminho, campos, anexar, ate_passo=None):
        novo = not (anexar and os.path.exists(caminho))
        if not novo and ate_passo is not None:
            # Na retomada, descarta linhas registradas depois do checkpoint (seriam repetidas).
            with open(caminho, encoding="utf-8") as f:
                linhas = [r for r in csv.DictReader(f) if int(r["passo"]) <= ate_passo]
            with open(caminho, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=campos)
                w.writeheader()
                w.writerows(linhas)
        self.f = open(caminho, "w" if novo else "a", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=campos)
        if novo:
            self.w.writeheader()

    def escrever(self, linha):
        self.w.writerow(linha)
        self.f.flush()


# ----------------------------------------------------------------------------- principal
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], help="sobrescreve uma chave: model.attn_impl=\"manual\"")
    ap.add_argument("--run-name", help="nome da rodada (padrão: run_name da config)")
    ap.add_argument("--max-steps", type=int, help="limita o nº de passos (rodadas curtas de benchmark)")
    ap.add_argument("--stop-at", type=int, help="interrompe no passo N (simula queda da sessão)")
    ap.add_argument("--fresh", action="store_true", help="ignora checkpoint existente e começa do zero")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--no-ckpt", action="store_true")
    ap.add_argument("--no-samples", action="store_true")
    ap.add_argument("--ckpt-dir", default=os.environ.get("LLM_CKPT_DIR", os.path.join(ROOT, "checkpoints")))
    ap.add_argument("--log-dir", default=os.path.join(ROOT, "logs"))
    args = ap.parse_args()

    cfg = carregar_config(args.config, args.set)
    mcfg, tcfg = cfg["model"], cfg["train"]
    run = args.run_name or cfg["run_name"]
    log_dir = os.path.join(args.log_dir, run)
    ck_dir = os.path.join(args.ckpt_dir, run)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(ck_dir, exist_ok=True)
    ck_path = os.path.join(ck_dir, "last.pt")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = tcfg["seed"]
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    amp_dtype = AMP_DTYPES[tcfg.get("amp", "none")] if device.type == "cuda" else None

    # Dados: mesma tokenização e mesmas janelas para todas as rodadas. Só o estudo de vocabulário troca o
    # tokenizador (chave model.tokenizer); sem ela, vale o de referência da disciplina.
    tokenizer = TokenizadorUFCG(caminho_tokenizador(mcfg.get("tokenizer")))
    assert tokenizer.n_vocab == mcfg["vocab_size"], "vocab_size da config difere do tokenizador"
    train_ids = pre_tokenizar("train", tokenizer, cache_dir=cache_ids(mcfg.get("tokenizer")))
    val_ids = pre_tokenizar("val", tokenizer, cache_dir=cache_ids(mcfg.get("tokenizer")))
    L, B = mcfg["context_length"], tcfg["batch_size"]
    mb = tcfg.get("micro_batch_size", B)
    assert B % mb == 0, "batch_size precisa ser múltiplo de micro_batch_size"
    accum = B // mb
    passos_por_epoca = len(criar_dataloader(train_ids, B, L, L, seed=seed))
    total = args.max_steps or tcfg.get("max_steps") or passos_por_epoca
    warmup = int(tcfg["warmup_frac"] * total)
    val_loader = criar_dataloader(val_ids, B, L, L, shuffle=False, drop_last=False)
    bytes_tok = bytes_por_token(tokenizer)

    # Modelo, otimizador, scheduler e GradScaler.
    model = GPTModel(mcfg).to(device)
    n_params = count_params(model)
    is_moe = mcfg.get("ffn", "dense") == "moe"
    aux_coef = tcfg.get("moe_aux_coef", 0.0)
    optimizer = criar_otimizador(model, tcfg)
    scheduler = LambdaLR(optimizer, lambda p: fator_lr(p, total, warmup, tcfg["initial_lr"], tcfg["peak_lr"], tcfg["min_lr"]))
    scaler = torch.amp.GradScaler(device.type, enabled=(amp_dtype == torch.float16))

    estado = {"passo": 0, "tokens": 0, "tempo_treino": 0.0, "tempo_parede": 0.0, "retomadas": 0}
    retomando = os.path.exists(ck_path) and not args.fresh and not args.no_ckpt
    if retomando:
        estado = carregar_checkpoint(ck_path, model, optimizer, scheduler, scaler, device)
        estado["retomadas"] += 1
        if estado["passo"] >= total:
            # Treino já concluído: sai sem regravar summary.json, os CSV nem o final_model.pt (cujo hash está no
            # README). Para treinar de novo, use --fresh ou outro --run-name.
            print(f"{run} já terminou ({total} passos); nada foi alterado. Use --fresh ou outro --run-name.")
            return
        print(f"Retomando {run} do passo {estado['passo']} ({estado['tokens']:,} tokens)")

    if tcfg.get("compile", False) and is_moe:
        # O roteamento do MoE gera tensores de tamanho dependente dos dados (torch.where):
        # esta opção deixa o dynamo capturá-los no grafo em vez de quebrar o grafo a cada especialista.
        torch._dynamo.config.capture_dynamic_output_shape_ops = True
    fwd = torch.compile(model) if tcfg.get("compile", False) else model

    train_log = CSVLog(os.path.join(log_dir, "train.csv"),
                       ["passo", "tokens", "lr", "loss", "aux_loss", "grad_norm", "tokens_por_s", "mem_pico_mb",
                        "escala_fp16", "tempo_treino_s"], retomando, estado["passo"])
    val_log = CSVLog(os.path.join(log_dir, "val.csv"), ["passo", "tokens", "val_loss", "val_ppl", "val_bpb"],
                     retomando, estado["passo"])
    exp_log = CSVLog(os.path.join(log_dir, "experts.csv"), ["passo", "camada", "especialista", "fracao"],
                     retomando, estado["passo"]) if is_moe else None

    pontos_eval = sorted({round(total * k / 10) for k in range(11)}) if not args.no_eval else []
    log_every, ckpt_every = tcfg.get("log_every", 10), tcfg.get("ckpt_every", 250)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    print(f"[{run}] params total {n_params['total']:,} | ativos {n_params['active']:,} | passos {total} "
          f"(warmup {warmup}) | lote {B}x{L} = {B * L:,} tokens/passo | micro-lote {mb} x {accum} | amp {tcfg.get('amp')} "
          f"| compile {tcfg.get('compile', False)} | attn {mcfg.get('attn_impl', 'manual')}")

    def sincronizar():
        if device.type == "cuda":
            torch.cuda.synchronize()

    def avaliar_e_logar():
        # Avalia com o módulo sem torch.compile: o lote final menor recompilaria o grafo à toa.
        r = avaliar(model, val_loader, device, bytes_tok, amp_dtype=amp_dtype, micro_batch=mb)
        val_log.escrever({"passo": estado["passo"], "tokens": estado["tokens"], "val_loss": round(r["loss"], 5),
                          "val_ppl": round(r["ppl"], 3), "val_bpb": round(r["bpb"], 5)})
        print(f"  [val] passo {estado['passo']:>5} | loss {r['loss']:.4f} | ppl {r['ppl']:.2f} | bpb {r['bpb']:.4f}")
        return r

    t_parede0 = time.perf_counter()
    parede_base = estado["tempo_parede"]
    if estado["passo"] in pontos_eval and not retomando:
        avaliar_e_logar()

    # Data loader da época, com semente própria; na retomada, pula os lotes já vistos.
    def lotes(passo):
        epoca, pos = divmod(passo, passos_por_epoca)
        loader = criar_dataloader(train_ids, B, L, L, seed=seed + epoca)
        return epoca, islice(iter(loader), pos, None)

    epoca, it = lotes(estado["passo"])
    # Somas acumuladas na GPU (sem .item() a cada micro-lote, que sincronizaria e distorceria o tokens/s).
    soma_loss = torch.zeros((), device=device)
    soma_aux = torch.zeros((), device=device)
    n_janela = 0
    contagens = None
    sincronizar()
    t0 = time.perf_counter()
    tokens_janela = 0
    model.train()

    while estado["passo"] < total:
        if args.stop_at is not None and estado["passo"] >= args.stop_at:
            print(f"Interrompido de propósito no passo {estado['passo']} (--stop-at).")
            return
        e_atual = estado["passo"] // passos_por_epoca
        if e_atual != epoca:
            epoca, it = lotes(estado["passo"])
        xb, yb = next(it)
        xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)

        for x, y in zip(xb.chunk(accum), yb.chunk(accum)):
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                if is_moe:
                    logits, aux = fwd(x, return_aux=True)
                else:
                    logits, aux = fwd(x), None
                loss = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten())
                total_loss = loss + aux_coef * aux["aux_loss"] if is_moe else loss
            scaler.scale(total_loss / accum).backward()
            soma_loss += loss.detach() / accum
            if is_moe:
                soma_aux += aux["aux_loss"].detach() / accum
                c = aux["expert_counts"].float()
                contagens = c if contagens is None else contagens + c

        scaler.unscale_(optimizer)                       # gradientes de volta à escala real antes do clipping
        max_norm = tcfg["grad_clip"] if estado["passo"] >= warmup else float("inf")
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        scaler.step(optimizer)                           # pula o passo se houver inf/NaN nos gradientes
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        lr_usado = scheduler.get_last_lr()[0]
        scheduler.step()
        estado["passo"] += 1
        estado["tokens"] += B * L
        tokens_janela += B * L
        n_janela += 1

        fim = estado["passo"] == total
        precisa_eval = estado["passo"] in pontos_eval
        precisa_ck = (not args.no_ckpt) and (estado["passo"] % ckpt_every == 0 or fim)
        if estado["passo"] % log_every == 0 or fim or precisa_eval or precisa_ck:
            sincronizar()
            dt = time.perf_counter() - t0
            estado["tempo_treino"] += dt
            mem = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0.0
            train_log.escrever({"passo": estado["passo"], "tokens": estado["tokens"], "lr": f"{lr_usado:.3e}",
                                "loss": round(soma_loss.item() / n_janela, 5),
                                "aux_loss": round(soma_aux.item() / n_janela, 5) if is_moe else "",
                                "grad_norm": round(float(grad_norm), 4), "tokens_por_s": round(tokens_janela / dt, 1),
                                "mem_pico_mb": round(mem, 1), "escala_fp16": scaler.get_scale() if scaler.is_enabled() else "",
                                "tempo_treino_s": round(estado["tempo_treino"], 2)})
            if is_moe and contagens is not None:
                frac = contagens / contagens.sum(dim=1, keepdim=True)
                for camada in range(frac.shape[0]):
                    for e in range(frac.shape[1]):
                        exp_log.escrever({"passo": estado["passo"], "camada": camada, "especialista": e,
                                          "fracao": round(float(frac[camada, e]), 5)})
                contagens = None
            if estado["passo"] % (log_every * 10) == 0 or fim:
                print(f"passo {estado['passo']:>5}/{total} | loss {soma_loss.item() / n_janela:.4f} | lr {lr_usado:.2e} "
                      f"| {tokens_janela / dt:,.0f} tok/s | mem {mem:,.0f} MB")
            soma_loss.zero_()
            soma_aux.zero_()
            n_janela = tokens_janela = 0

            if precisa_eval:
                avaliar_e_logar()
            if precisa_ck:
                estado["tempo_parede"] = parede_base + time.perf_counter() - t_parede0
                salvar_checkpoint(ck_path, model, optimizer, scheduler, scaler, estado, cfg)
            sincronizar()
            t0 = time.perf_counter()                     # avaliação e checkpoint não entram no throughput

    estado["tempo_parede"] = parede_base + time.perf_counter() - t_parede0

    # ------------------------------------------------------------------ fim: modelo final, amostras, resumo
    resumo = {"run": run, "config": cfg, "params": n_params, "passos": total, "tokens_treino": estado["tokens"],
              "tempo_treino_s": round(estado["tempo_treino"], 1), "tempo_parede_s": round(estado["tempo_parede"], 1),
              "retomadas": estado["retomadas"],
              "mem_pico_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if device.type == "cuda" else None,
              "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "torch": torch.__version__}
    linhas = list(csv.DictReader(open(os.path.join(log_dir, "train.csv"), encoding="utf-8")))
    estaveis = [r for r in linhas if int(r["passo"]) > min(30, total // 5)]
    if estaveis:
        resumo["tokens_por_s_medio"] = round(sum(float(r["tokens_por_s"]) for r in estaveis) / len(estaveis), 1)
    if not args.no_eval:
        val = list(csv.DictReader(open(os.path.join(log_dir, "val.csv"), encoding="utf-8")))
        resumo["val_final"] = val[-1] if val else None
    if not args.no_ckpt:
        final_path = os.path.join(ck_dir, "final_model.pt")
        torch.save({"model": model.state_dict(), "config": mcfg, "run": run, "passo": estado["passo"]}, final_path)
        resumo["final_model"] = final_path
        resumo["final_model_sha256"] = sha256(final_path)
    if not args.no_samples:
        resumo["amostras"] = amostras(model, tokenizer, device, L)
        for a in resumo["amostras"]:
            print(f"\n>>> {a['prompt']}\n[gulosa] {a['gulosa']}\n[amostrada] {a['amostrada_T0.8_k50_p0.95']}")
    with open(os.path.join(log_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(resumo, f, ensure_ascii=False, indent=2)
    print(f"\nResumo salvo em {os.path.join(log_dir, 'summary.json')}")


if __name__ == "__main__":
    main()

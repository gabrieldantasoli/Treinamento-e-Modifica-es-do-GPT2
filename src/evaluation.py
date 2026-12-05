"""Avaliação: loss média, perplexidade e bits por byte (BPB) num conjunto de janelas sem sobreposição.

BPB = soma das losses em nats / (ln 2 × nº de bytes dos tokens avaliados)
É a mesma conta do notebook inicial da disciplina: os bytes de cada token-alvo vêm de bytes_por_token().
"""
import math

import torch
import torch.nn.functional as F


@torch.no_grad()
def avaliar(model, loader, device, bytes_tok, amp_dtype=None, max_lotes=None, micro_batch=None):
    """Devolve {"loss", "ppl", "bpb", "tokens"} somando sobre todas as janelas do loader."""
    was_training = model.training
    model.eval()
    soma_loss, soma_bytes, n_tokens = 0.0, 0, 0
    for k, (xb, yb) in enumerate(loader):
        if max_lotes is not None and k >= max_lotes:
            break
        partes = [(xb, yb)] if micro_batch is None else zip(xb.split(micro_batch), yb.split(micro_batch))
        for x, y in partes:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(x)
            soma_loss += F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), reduction="sum").item()
            soma_bytes += bytes_tok[y.cpu()].sum().item()
            n_tokens += y.numel()
    if was_training:
        model.train()
    loss = soma_loss / n_tokens
    return {"loss": loss, "ppl": math.exp(loss), "bpb": soma_loss / (math.log(2) * soma_bytes), "tokens": n_tokens}


@torch.no_grad()
def loss_por_posicao(model, loader, device, amp_dtype=None, max_lotes=None, micro_batch=None):
    """Loss média em cada posição da janela (usado no teste de extrapolação do RoPE)."""
    model.eval()
    soma, n = None, 0
    for k, (xb, yb) in enumerate(loader):
        if max_lotes is not None and k >= max_lotes:
            break
        partes = [(xb, yb)] if micro_batch is None else zip(xb.split(micro_batch), yb.split(micro_batch))
        for x, y in partes:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(x)
            l = F.cross_entropy(logits.float().transpose(1, 2), y, reduction="none").sum(0)   # (T,)
            soma = l if soma is None else soma + l
            n += y.shape[0]
    return (soma / n).cpu()

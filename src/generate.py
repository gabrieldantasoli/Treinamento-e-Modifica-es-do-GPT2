"""Geração de texto: a função generate do cap. 5 do livro (temperatura + top-k), com top-p acrescentado."""
import torch

PROMPTS_FIXOS = ["Nos últimos anos,", "Este trabalho tem como objetivo", "No contexto brasileiro,"]


@torch.no_grad()
def generate(model, idx, max_new_tokens, context_size, temperature=0.0, top_k=None, top_p=None, eos_id=None):
    """idx: (b, T) com os ids do prompt. temperature=0 -> decodificação gulosa (argmax)."""
    model.eval()
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]                 # corta o contexto ao tamanho suportado
        logits = model(idx_cond)[:, -1, :].float()        # só o último passo: (b, vocab)
        if top_k is not None:                             # top-k: mantém os k maiores logits
            top_logits, _ = torch.topk(logits, top_k)
            logits = torch.where(logits < top_logits[:, -1:], torch.full_like(logits, -torch.inf), logits)
        if temperature > 0.0:
            logits = logits / temperature
            probs = torch.softmax(logits, dim=-1)
            if top_p is not None:                         # top-p (nucleus): menor conjunto com massa >= p
                sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                acumulada = sorted_p.cumsum(dim=-1)
                remover = acumulada - sorted_p > top_p    # mantém o token que cruza o limiar
                sorted_p[remover] = 0.0
                probs = torch.zeros_like(probs).scatter(-1, sorted_idx, sorted_p)
                probs = probs / probs.sum(dim=-1, keepdim=True)
            idx_next = torch.multinomial(probs, num_samples=1)
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)
        if eos_id is not None and (idx_next == eos_id).all():
            break
        idx = torch.cat((idx, idx_next), dim=1)
    return idx


def amostras(model, tokenizer, device, context_size, max_new_tokens=60, seed=123):
    """Amostras para os 3 prompts fixos da disciplina: gulosa e amostrada (T=0,8, top-k=50, top-p=0,95)."""
    saida = []
    for prompt in PROMPTS_FIXOS:
        ids = torch.tensor([tokenizer.encode(prompt)], device=device)
        guloso = generate(model, ids, max_new_tokens, context_size, temperature=0.0, eos_id=tokenizer.eot_id)
        torch.manual_seed(seed)
        amostrado = generate(model, ids, max_new_tokens, context_size, temperature=0.8, top_k=50, top_p=0.95,
                             eos_id=tokenizer.eot_id)
        saida.append({"prompt": prompt,
                      "gulosa": tokenizer.decode(guloso[0].tolist()),
                      "amostrada_T0.8_k50_p0.95": tokenizer.decode(amostrado[0].tolist())})
    return saida

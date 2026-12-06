"""Camada Mixture of Experts (MoE) que substitui o FeedForward do bloco transformer.

Roteamento top-k (Shazeer et al., 2017; Mixtral/Qwen3 usam a mesma ideia):
  1. o roteador (uma Linear d -> E) dá um escore para cada especialista;
  2. softmax sobre os E escores = probabilidades p_e(x);
  3. cada token vai para os k especialistas de maior probabilidade;
  4. a saída é a média dos k especialistas, ponderada pelas probabilidades renormalizadas entre os k.

Sem descarte de tokens (dropless): todo token é processado pelos seus k especialistas,
sem o "capacity factor" do Switch Transformer.

Loss auxiliar de balanceamento de carga (Switch Transformer, Fedus et al., 2022, eq. 4):
      L_aux = E * sum_e f_e * P_e
  f_e = fração das atribuições (token, slot) enviadas ao especialista e   (contagem, sem gradiente)
  P_e = probabilidade média que o roteador dá ao especialista e           (diferenciável)
  Com carga perfeitamente uniforme, f_e = P_e = 1/E e L_aux = 1 (o mínimo).
"""
import torch
import torch.nn as nn


class MoEFeedForward(nn.Module):
    def __init__(self, emb_dim, hidden_dim, num_experts, top_k, expert_cls):
        super().__init__()
        assert 1 <= top_k <= num_experts
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(emb_dim, num_experts, bias=False)
        # Cada especialista é um FeedForward do livro (Linear -> GELU -> Linear), só que com hidden_dim próprio.
        self.experts = nn.ModuleList([expert_cls(emb_dim, hidden_dim) for _ in range(num_experts)])

    def forward(self, x):
        b, t, d = x.shape
        x_flat = x.reshape(b * t, d)                                    # (N, d), N = tokens do lote

        # Sob autocast, a matmul do roteador roda em fp16 e só o softmax vai para fp32. O Switch Transformer
        # recomenda o roteador inteiro em fp32; aqui, com d=256 e 8 especialistas, os logs não mostram instabilidade.
        router_logits = self.router(x_flat)                             # (N, E)
        probs = torch.softmax(router_logits.float(), dim=-1)            # softmax em fp32 por estabilidade
        topk_probs, topk_idx = probs.topk(self.top_k, dim=-1)           # (N, k)
        topk_weights = topk_probs / topk_probs.sum(dim=-1, keepdim=True)  # renormaliza entre os k escolhidos

        out = torch.zeros_like(x_flat)
        for e, expert in enumerate(self.experts):
            # Quais tokens escolheram o especialista e, e em qual dos k "slots".
            # (Sem "if vazio: continue": um especialista sem tokens recebe um tensor (0, d), e evitar o
            #  desvio dependente de dados deixa o grafo mais amigável ao torch.compile.)
            token_ids, slot = torch.where(topk_idx == e)
            y = expert(x_flat[token_ids])                               # só os tokens roteados para e
            w = topk_weights[token_ids, slot].unsqueeze(-1)
            out.index_add_(0, token_ids, (y * w).to(out.dtype))

        # Loss de balanceamento (Switch Transformer).
        flat_idx = topk_idx.reshape(-1)
        counts = torch.zeros(self.num_experts, device=x.device).scatter_add_(   # atribuições por especialista
            0, flat_idx, torch.ones_like(flat_idx, dtype=torch.float))
        f = counts / counts.sum()                                       # fração das atribuições (soma 1)
        P = probs.mean(dim=0)                                           # prob. média do roteador (soma 1)
        aux_loss = self.num_experts * torch.sum(f * P)

        aux = {"aux_loss": aux_loss, "expert_counts": counts.detach(), "topk_idx": topk_idx.detach()}
        return out.view(b, t, d), aux

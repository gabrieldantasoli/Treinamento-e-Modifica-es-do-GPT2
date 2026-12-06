"""GPT-2 do livro *Build a Large Language Model (From Scratch)* (Raschka, caps. 3 e 4),
com três variações ligadas por chaves da configuração.

Configuração (dicionário cfg), chaves do livro:
    vocab_size, context_length, emb_dim, n_heads, n_layers, drop_rate, qkv_bias

Chaves acrescentadas neste trabalho (todas opcionais; o padrão reproduz o livro):
    attn_impl     "manual" (livro, cap. 3) | "sdpa" (F.scaled_dot_product_attention: FlashAttention ou memory-efficient)
    n_kv_heads    cabeças de K/V (Grouped-Query Attention, Ainslie et al., 2023). Padrão = n_heads
                  (atenção multi-head do livro); 1 = Multi-Query Attention.
    pos_emb       "learned" (livro: nn.Embedding de posições) | "rope" (Su et al., 2021)
    pos_emb_init_std  desvio da inicialização do embedding posicional aprendido. Padrão: nenhum, o que mantém
                  a inicialização N(0, 1) do nn.Embedding usada no livro (o GPT-2 original usa 0,01).
    rope_base     base θ das frequências do RoPE (padrão 10000)
    ffn           "dense" (livro: FeedForward com GELU) | "moe" (Mixture of Experts)
    ffn_hidden    dimensão oculta do FeedForward denso (padrão 4 * emb_dim, como no livro)
    moe_experts   número de especialistas (ex.: 8)
    moe_top_k     especialistas ativos por token (ex.: 2)
    moe_hidden    dimensão oculta de cada especialista
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from moe import MoEFeedForward
from rope import compute_rope_params, apply_rope


class MultiHeadAttention(nn.Module):
    """Atenção multi-head causal do cap. 3 (listing 3.5), com três opções extras:
    attn_impl="sdpa" troca o cálculo explícito por F.scaled_dot_product_attention,
    use_rope=True aplica o RoPE em Q e K antes do produto escalar, e
    num_kv_heads < num_heads faz Grouped-Query Attention: cada grupo de num_heads/num_kv_heads cabeças
    de consulta compartilha uma mesma cabeça de chave e valor."""

    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False,
                 attn_impl="manual", use_rope=False, rope_base=10_000, num_kv_heads=None):
        super().__init__()
        assert d_out % num_heads == 0, "d_out precisa ser divisível por num_heads"
        num_kv_heads = num_kv_heads or num_heads
        assert num_heads % num_kv_heads == 0, "num_heads precisa ser múltiplo de num_kv_heads"
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.num_kv_heads = num_kv_heads
        self.group_size = num_heads // num_kv_heads      # cabeças de consulta por cabeça de K/V
        kv_dim = num_kv_heads * self.head_dim             # = d_out na atenção do livro
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, kv_dim, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, kv_dim, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.dropout_p = dropout
        self.attn_impl = attn_impl
        # Máscara causal do livro: 1 acima da diagonal = posições futuras, que serão bloqueadas.
        self.register_buffer("mask", torch.triu(torch.ones(context_length, context_length), diagonal=1),
                             persistent=False)
        self.use_rope = use_rope
        if use_rope:
            # Tabela de cossenos/senos para até 4096 posições (permite avaliar além do contexto de treino).
            cos, sin = compute_rope_params(self.head_dim, theta_base=rope_base, context_length=4096)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x):
        b, num_tokens, d_in = x.shape
        keys = self.W_key(x)          # (b, T, kv_heads * head_dim); = (b, T, d_out) sem GQA
        queries = self.W_query(x)     # (b, T, d_out)
        values = self.W_value(x)

        # Divide em cabeças: (b, T, h * head_dim) -> (b, T, h, head_dim) -> (b, h, T, head_dim)
        keys = keys.view(b, num_tokens, self.num_kv_heads, self.head_dim).transpose(1, 2)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        values = values.view(b, num_tokens, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if self.use_rope:
            # RoPE gira Q e K conforme a posição; V não é girado (ver docs/guia_oral.md).
            queries = apply_rope(queries, self.rope_cos, self.rope_sin)
            keys = apply_rope(keys, self.rope_cos, self.rope_sin)

        if self.group_size > 1:
            # GQA: repete cada cabeça de K/V para as group_size cabeças de consulta do seu grupo
            # ([k0, k1] -> [k0, k0, k1, k1]). Num cache de inferência guardaríamos só as num_kv_heads cabeças.
            keys = keys.repeat_interleave(self.group_size, dim=1)
            values = values.repeat_interleave(self.group_size, dim=1)

        if self.attn_impl == "sdpa":
            # Mesma conta do ramo "manual", num kernel fundido: FlashAttention quando disponível; no PyTorch para
            # Windows (sem FlashAttention), o kernel exato memory-efficient, que foi o usado nos treinos.
            context_vec = F.scaled_dot_product_attention(
                queries, keys, values, attn_mask=None,
                dropout_p=self.dropout_p if self.training else 0.0, is_causal=True)
        else:
            attn_scores = queries @ keys.transpose(2, 3)                    # (b, h, T, T)
            if num_tokens <= self.mask.shape[0]:
                mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
            else:  # avaliação com contexto maior que o de treino (teste de extrapolação)
                mask_bool = torch.triu(torch.ones(num_tokens, num_tokens, dtype=torch.bool,
                                                  device=x.device), diagonal=1)
            attn_scores.masked_fill_(mask_bool, -torch.inf)
            attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
            attn_weights = self.dropout(attn_weights)
            context_vec = attn_weights @ values                             # (b, h, T, head_dim)

        # Junta as cabeças de volta: (b, h, T, head_dim) -> (b, T, d_out)
        context_vec = context_vec.transpose(1, 2).contiguous().view(b, num_tokens, self.d_out)
        return self.out_proj(context_vec)


class LayerNorm(nn.Module):
    """LayerNorm do cap. 4: normaliza cada vetor para média 0 e variância 1 e aplica scale/shift."""

    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class GELU(nn.Module):
    """GELU na aproximação por tanh usada no GPT-2 (cap. 4)."""

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3))))


class FeedForward(nn.Module):
    """FFN do cap. 4: Linear(d -> hidden) -> GELU -> Linear(hidden -> d). No livro, hidden = 4d."""

    def __init__(self, emb_dim, hidden_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            GELU(),
            nn.Linear(hidden_dim, emb_dim),
        )

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    """Bloco Pre-LayerNorm do cap. 4: x + Atenção(LN(x)), depois x + FFN(LN(x))."""

    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"], d_out=cfg["emb_dim"], context_length=cfg["context_length"],
            num_heads=cfg["n_heads"], dropout=cfg["drop_rate"], qkv_bias=cfg["qkv_bias"],
            attn_impl=cfg.get("attn_impl", "manual"), use_rope=cfg.get("pos_emb", "learned") == "rope",
            rope_base=cfg.get("rope_base", 10_000), num_kv_heads=cfg.get("n_kv_heads"))
        self.is_moe = cfg.get("ffn", "dense") == "moe"
        if self.is_moe:
            self.ff = MoEFeedForward(cfg["emb_dim"], cfg["moe_hidden"], cfg["moe_experts"], cfg["moe_top_k"],
                                     expert_cls=FeedForward)
        else:
            self.ff = FeedForward(cfg["emb_dim"], cfg.get("ffn_hidden", 4 * cfg["emb_dim"]))
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        shortcut = x                      # atalho (conexão residual) em volta da atenção
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        shortcut = x                      # atalho em volta da FFN
        x = self.norm2(x)
        if self.is_moe:
            x, aux = self.ff(x)
        else:
            x, aux = self.ff(x), None
        x = self.drop_shortcut(x)
        x = x + shortcut
        return x, aux


class GPTModel(nn.Module):
    """GPTModel do cap. 4. forward(idx) devolve os logits (b, T, vocab_size), como no livro.
    forward(idx, return_aux=True) devolve também as informações do MoE (loss auxiliar e roteamento)."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = dict(cfg)
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.use_learned_pos = cfg.get("pos_emb", "learned") == "learned"
        if self.use_learned_pos:
            self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        # nn.ModuleList (e não nn.Sequential como no livro) porque cada bloco devolve (x, aux).
        self.trf_blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)
        if self.use_learned_pos and cfg.get("pos_emb_init_std") is not None:
            # Reinicializa só o embedding posicional, no fim do __init__: com a mesma semente, todos os
            # outros pesos saem idênticos aos do vanilla (análise post hoc, ver docs/hipoteses.md).
            nn.init.normal_(self.pos_emb.weight, mean=0.0, std=cfg["pos_emb_init_std"])

    def forward(self, in_idx, return_aux=False):
        batch_size, seq_len = in_idx.shape
        x = self.tok_emb(in_idx)                                            # (b, T, d)
        if self.use_learned_pos:
            x = x + self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = self.drop_emb(x)

        auxes = []
        for block in self.trf_blocks:
            x, aux = block(x)
            if aux is not None:
                auxes.append(aux)
        x = self.final_norm(x)
        logits = self.out_head(x)                                           # (b, T, vocab_size)
        if not return_aux:
            return logits
        return logits, merge_moe_aux(auxes)


def merge_moe_aux(auxes):
    """Junta as saídas auxiliares dos blocos MoE: soma das losses de balanceamento e contagens por camada."""
    if not auxes:
        return {"aux_loss": None, "expert_counts": None, "topk_idx": None}
    return {
        "aux_loss": torch.stack([a["aux_loss"] for a in auxes]).sum(),
        "expert_counts": torch.stack([a["expert_counts"] for a in auxes]),        # (camadas, especialistas)
        "topk_idx": [a["topk_idx"] for a in auxes],                               # por camada: (b*T, k)
    }


def count_params(model):
    """Parâmetros totais e ativos por token. Num modelo denso, todos estão ativos.
    No MoE, por token só contam o roteador e os top_k especialistas escolhidos (em cada camada)."""
    total = sum(p.numel() for p in model.parameters())
    active = total
    for block in model.trf_blocks:
        if block.is_moe:
            moe = block.ff
            per_expert = sum(p.numel() for p in moe.experts[0].parameters())
            active -= per_expert * (moe.num_experts - moe.top_k)
    emb = model.tok_emb.weight.numel() + (model.pos_emb.weight.numel() if model.use_learned_pos else 0)
    head = model.out_head.weight.numel()
    return {"total": total, "active": active,
            "total_sem_embeddings": total - emb - head, "active_sem_embeddings": active - emb - head}


def kv_cache_bytes(cfg, num_tokens, bytes_per_value=2):
    """Tamanho analítico do cache de K e V na geração (não usado no treino):
    2 (K e V) x camadas x cabeças de K/V x head_dim x tokens x bytes por valor (2 em fp16), por sequência."""
    head_dim = cfg["emb_dim"] // cfg["n_heads"]
    n_kv = cfg.get("n_kv_heads") or cfg["n_heads"]
    return 2 * cfg["n_layers"] * n_kv * head_dim * num_tokens * bytes_per_value

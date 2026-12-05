"""Rotary Position Embedding (RoPE; Su et al., 2021, "RoFormer").

Em vez de somar um vetor de posição ao embedding do token (pos_emb do livro), o RoPE gira
cada par de coordenadas de Q e K por um ângulo proporcional à posição m:
    ângulo(m, i) = m * θ_i,   θ_i = base^(-2i / head_dim),   i = 0 .. head_dim/2 - 1
Como as rotações de Q (posição m) e de K (posição n) se compõem, o produto escalar q_m · k_n
depende só da distância m - n: a atenção passa a "enxergar" posições relativas.

Usamos a forma "rotate_half" (a mesma do Llama e do material bônus do livro): a coordenada i
forma par com a coordenada i + head_dim/2.
"""
import torch


def compute_rope_params(head_dim, theta_base=10_000, context_length=4096):
    assert head_dim % 2 == 0, "head_dim precisa ser par"
    inv_freq = 1.0 / (theta_base ** (torch.arange(0, head_dim, 2).float() / head_dim))   # (head_dim/2,)
    positions = torch.arange(context_length).float()                                       # (T,)
    angles = positions[:, None] * inv_freq[None, :]                                        # (T, head_dim/2)
    angles = torch.cat([angles, angles], dim=1)                                            # (T, head_dim)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x, cos, sin, offset=0):
    """x: (b, heads, T, head_dim). Gira cada par (x_i, x_{i+head_dim/2}) pelo ângulo da sua posição."""
    b, h, T, head_dim = x.shape
    x1 = x[..., : head_dim // 2]
    x2 = x[..., head_dim // 2:]
    cos = cos[offset:offset + T].unsqueeze(0).unsqueeze(0)     # (1, 1, T, head_dim)
    sin = sin[offset:offset + T].unsqueeze(0).unsqueeze(0)
    rotated = torch.cat((-x2, x1), dim=-1)
    # [x1, x2] -> [x1 cos - x2 sin, x2 cos + x1 sin]: rotação 2D de cada par
    return (x * cos + rotated * sin).to(dtype=x.dtype)

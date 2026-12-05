"""Testes do modelo e do treino:  python -m pytest -q tests

Conferem formas dos tensores, máscara causal, equivalência SDPA = atenção do livro, contagem de
parâmetros, propriedades do RoPE e do MoE, o cronograma de learning rate e a retomada do treino.
"""
import json
import math
import os
import subprocess
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from model import GPTModel, count_params, kv_cache_bytes  # noqa: E402
from rope import apply_rope, compute_rope_params  # noqa: E402
from train import fator_lr  # noqa: E402

PEQ = {"vocab_size": 100, "context_length": 16, "emb_dim": 32, "n_heads": 4, "n_layers": 2,
       "drop_rate": 0.0, "qkv_bias": False}
VARIANTES = {
    "manual": {"attn_impl": "manual"},
    "sdpa": {"attn_impl": "sdpa"},
    "rope": {"attn_impl": "sdpa", "pos_emb": "rope"},
    "moe": {"attn_impl": "sdpa", "ffn": "moe", "moe_experts": 4, "moe_top_k": 2, "moe_hidden": 32},
    "gqa": {"attn_impl": "sdpa", "n_kv_heads": 2},
    "gqa_manual": {"attn_impl": "manual", "n_kv_heads": 2},
    "mqa_rope": {"attn_impl": "sdpa", "n_kv_heads": 1, "pos_emb": "rope"},
}
BASE = {"vocab_size": 16000, "context_length": 256, "emb_dim": 256, "n_heads": 4, "n_layers": 4,
        "drop_rate": 0.1, "qkv_bias": False}


def modelo(nome, **extra):
    torch.manual_seed(0)
    return GPTModel({**PEQ, **VARIANTES[nome], **extra}).eval()


@pytest.mark.parametrize("nome", VARIANTES)
def test_formas(nome):
    x = torch.randint(0, 100, (2, 16))
    assert modelo(nome)(x).shape == (2, 16, 100)


@pytest.mark.parametrize("nome", VARIANTES)
def test_mascara_causal(nome):
    """Mudar o token da posição j não pode alterar os logits das posições anteriores a j."""
    m = modelo(nome)
    x = torch.randint(0, 100, (1, 16))
    j = 9
    x2 = x.clone()
    x2[0, j] = (x[0, j] + 1) % 100
    a, b = m(x), m(x2)
    assert torch.allclose(a[:, :j], b[:, :j], atol=1e-6)
    assert not torch.allclose(a[:, j:], b[:, j:], atol=1e-6)


def test_sdpa_igual_atencao_do_livro():
    m1, m2 = modelo("manual"), modelo("sdpa")
    m2.load_state_dict(m1.state_dict())
    x = torch.randint(0, 100, (3, 16))
    assert torch.allclose(m1(x), m2(x), atol=1e-5)


def test_parametros_vanilla_base():
    p = count_params(GPTModel(BASE))
    assert p["total"] == 11_414_016            # mesmo valor do notebook inicial da disciplina
    assert p["active"] == p["total"]


def test_gqa_sdpa_igual_manual():
    m1, m2 = modelo("gqa_manual"), modelo("gqa")
    m2.load_state_dict(m1.state_dict())
    x = torch.randint(0, 100, (3, 16))
    assert torch.allclose(m1(x), m2(x), atol=1e-5)


def test_gqa_com_kv_igual_a_q_reproduz_o_livro():
    """n_kv_heads = n_heads é a atenção multi-head do livro: mesmos pesos, mesma saída."""
    m1, m2 = modelo("sdpa"), modelo("sdpa", n_kv_heads=4)
    assert m1.state_dict().keys() == m2.state_dict().keys()
    m2.load_state_dict(m1.state_dict())
    x = torch.randint(0, 100, (2, 16))
    assert torch.allclose(m1(x), m2(x), atol=1e-6)


def test_gqa_equivale_a_mha_com_kv_repetidos():
    """GQA com 2 cabeças de K/V = atenção multi-head cujas cabeças de K/V 0 e 1 são cópias da cabeça 0 do GQA
    (e 2 e 3, da cabeça 1). Isso confere que a cabeça de consulta i usa a cabeça de K/V i // grupo."""
    gqa, mha = modelo("gqa"), modelo("sdpa")
    sd = gqa.state_dict()
    hd = 32 // 4
    for k, v in sd.items():
        if k.endswith(("W_key.weight", "W_value.weight")):        # (2 * hd, d) -> (4 * hd, d)
            sd[k] = v.view(2, hd, -1).repeat_interleave(2, dim=0).reshape(4 * hd, -1)
    mha.load_state_dict(sd)
    x = torch.randint(0, 100, (2, 16))
    assert torch.allclose(gqa(x), mha(x), atol=1e-5)


def test_parametros_e_cache_gqa():
    d, L = 256, 4
    van = count_params(GPTModel(BASE))["total"]
    for n_kv in (2, 1):
        g = count_params(GPTModel({**BASE, "n_kv_heads": n_kv}))["total"]
        assert g == van - L * 2 * (d * d - d * n_kv * (d // 4))        # W_key e W_value menores
    assert count_params(GPTModel({**BASE, "n_kv_heads": 2}))["total"] == 11_151_872
    # Cache de K/V em fp16 para 256 tokens: 2 x 4 camadas x 4 cabeças x 64 x 256 x 2 bytes = 1 MiB
    assert kv_cache_bytes(BASE, 256) == 2 * 4 * 4 * 64 * 256 * 2 == 1_048_576
    assert kv_cache_bytes({**BASE, "n_kv_heads": 2}, 256) == 524_288
    assert kv_cache_bytes({**BASE, "n_kv_heads": 1}, 256) == 262_144


def test_init_do_embedding_posicional():
    """pos_emb_init_std muda só o embedding posicional; o resto sai idêntico ao vanilla com a mesma semente."""
    torch.manual_seed(0)
    a = GPTModel({**PEQ, "attn_impl": "sdpa"}).state_dict()
    torch.manual_seed(0)
    b = GPTModel({**PEQ, "attn_impl": "sdpa", "pos_emb_init_std": 0.01}).state_dict()
    for k in a:
        if k == "pos_emb.weight":
            assert b[k].std() < 0.02 < a[k].std()
        else:
            assert torch.equal(a[k], b[k]), k


def ffn(d, h):                                    # Linear(d,h) + Linear(h,d), com vieses
    return d * h + h + h * d + d


def test_parametros_moe():
    d, L, E = 256, 4, 8
    van = count_params(GPTModel(BASE))
    ativos = count_params(GPTModel({**BASE, "ffn": "moe", "moe_experts": E, "moe_top_k": 2, "moe_hidden": 512}))
    totais = count_params(GPTModel({**BASE, "ffn": "moe", "moe_experts": E, "moe_top_k": 2, "moe_hidden": 128}))
    roteador = d * E
    # Treino 2: ativos por token = vanilla + roteador + um viés de saída extra (2 especialistas x d)
    assert ativos["active"] == van["total"] + L * (2 * ffn(d, 512) - ffn(d, 1024) + roteador)
    assert abs(ativos["active"] - van["total"]) / van["total"] < 0.001
    # Treino 3: totais = vanilla + roteador + vieses extras dos 8 especialistas
    assert totais["total"] == van["total"] + L * (E * ffn(d, 128) - ffn(d, 1024) + roteador)
    assert abs(totais["total"] - van["total"]) / van["total"] < 0.002


def test_rope_depende_so_da_distancia():
    """q_m · k_n depois do RoPE depende só de m - n."""
    cos, sin = compute_rope_params(8, context_length=64)
    q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)

    def prod(m, n):
        return (apply_rope(q, cos, sin, offset=m) * apply_rope(k, cos, sin, offset=n)).sum()
    assert torch.allclose(prod(5, 2), prod(30, 27), atol=1e-5)
    assert not torch.allclose(prod(5, 2), prod(5, 4), atol=1e-3)


def test_rope_preserva_norma():
    cos, sin = compute_rope_params(8, context_length=32)
    x = torch.randn(2, 3, 32, 8)
    assert torch.allclose(apply_rope(x, cos, sin).norm(dim=-1), x.norm(dim=-1), atol=1e-5)


def test_extrapolacao_de_contexto():
    x = torch.randint(0, 100, (1, 40))            # contexto de treino é 16
    assert modelo("rope")(x).shape == (1, 40, 100)
    with pytest.raises(IndexError):               # embedding posicional aprendido não tem posição 16+
        modelo("sdpa")(x)


def test_moe_roteamento_e_loss_auxiliar():
    m = modelo("moe")
    moe = m.trf_blocks[0].ff
    x = torch.randn(2, 16, 32)
    out, aux = moe(x)
    idx = aux["topk_idx"]
    assert idx.shape == (32, 2)
    assert (idx[:, 0] != idx[:, 1]).all()                           # k especialistas distintos por token
    assert aux["expert_counts"].sum() == 32 * 2
    # Saída = soma ponderada dos k especialistas (pesos renormalizados), recalculada à mão.
    xf = x.reshape(-1, 32)
    probs = torch.softmax(moe.router(xf), dim=-1)
    p, i = probs.topk(2, dim=-1)
    w = p / p.sum(-1, keepdim=True)
    ref = torch.stack([sum(w[t, s] * moe.experts[i[t, s]](xf[t]) for s in range(2)) for t in range(32)])
    assert torch.allclose(out.reshape(-1, 32), ref, atol=1e-5)
    # Loss de balanceamento do Switch Transformer: E * sum_e f_e * P_e
    f = aux["expert_counts"] / aux["expert_counts"].sum()
    assert torch.allclose(aux["aux_loss"], 4 * (f * probs.mean(0)).sum(), atol=1e-6)


def test_loss_auxiliar_minima_com_carga_uniforme():
    """Com roteamento perfeitamente uniforme (f_e = P_e = 1/E) a loss vale 1; concentrada, vale mais."""
    E = 8
    f_unif = P_unif = torch.full((E,), 1 / E)
    assert math.isclose(float(E * (f_unif * P_unif).sum()), 1.0, rel_tol=1e-6)
    f_conc = torch.tensor([1.0] + [0.0] * (E - 1))
    P_conc = torch.tensor([0.9] + [0.1 / (E - 1)] * (E - 1))
    assert float(E * (f_conc * P_conc).sum()) > 7


def test_cronograma_lr():
    total, warm, ini, pico, mini = 1000, 200, 1e-4, 1e-3, 1e-5
    lr = [fator_lr(p, total, warm, ini, pico, mini) * pico for p in range(total + 1)]
    assert math.isclose(lr[0], ini) and math.isclose(lr[warm], pico) and math.isclose(lr[total], mini)
    assert all(a <= b for a, b in zip(lr[:warm], lr[1:warm + 1]))                # warmup crescente
    assert all(a >= b for a, b in zip(lr[warm:], lr[warm + 1:]))                 # cosine decrescente


@pytest.mark.slow
def test_retomada_reproduz_treino_continuo(tmp_path):
    """Treinar 8 passos direto == treinar 4, 'cair' e retomar até 8 (mesmos pesos finais)."""
    cfg = {"run_name": "teste", "model": {**PEQ, "vocab_size": 16000, "attn_impl": "manual"},
           "train": {"batch_size": 4, "micro_batch_size": 2, "seed": 1, "initial_lr": 1e-4, "peak_lr": 1e-3,
                     "min_lr": 1e-5, "warmup_frac": 0.25, "weight_decay": 0.1, "grad_clip": 1.0, "amp": "none",
                     "fused_adamw": False, "compile": False, "log_every": 2, "ckpt_every": 2}}
    caminho = tmp_path / "cfg.json"
    caminho.write_text(json.dumps(cfg))
    comum = [sys.executable, os.path.join(ROOT, "src", "train.py"), "--config", str(caminho), "--max-steps", "8",
             "--no-eval", "--no-samples", "--log-dir", str(tmp_path / "logs")]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}                 # CPU: resultado determinístico
    subprocess.run(comum + ["--run-name", "direto", "--ckpt-dir", str(tmp_path / "ck")], check=True, env=env)
    subprocess.run(comum + ["--run-name", "retomado", "--ckpt-dir", str(tmp_path / "ck"), "--stop-at", "4"],
                   check=True, env=env)
    subprocess.run(comum + ["--run-name", "retomado", "--ckpt-dir", str(tmp_path / "ck")], check=True, env=env)
    a = torch.load(tmp_path / "ck" / "direto" / "final_model.pt")["model"]
    b = torch.load(tmp_path / "ck" / "retomado" / "final_model.pt")["model"]
    for k in a:
        assert torch.allclose(a[k], b[k], atol=1e-6), k

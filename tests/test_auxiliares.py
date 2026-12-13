"""Testes rápidos (CPU) das peças auxiliares: grupos do AdamW, BPB, top-k/top-p e parada no <|endoftext|>."""
import math
import os
import sys

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from evaluation import avaliar  # noqa: E402
from generate import generate  # noqa: E402
from model import GPTModel  # noqa: E402
from train import criar_otimizador  # noqa: E402

PEQ = {"vocab_size": 100, "context_length": 16, "emb_dim": 32, "n_heads": 4, "n_layers": 2,
       "drop_rate": 0.0, "qkv_bias": False}


class LogitsFixos(nn.Module):
    """Modelo de mentira: devolve os mesmos logits em toda posição (para testar avaliação e decodificação)."""

    def __init__(self, logits):
        super().__init__()
        self.register_buffer("logits", torch.as_tensor(logits, dtype=torch.float))

    def forward(self, idx):
        b, t = idx.shape
        return self.logits.expand(b, t, -1)


def test_adamw_decay_so_nas_matrizes():
    model = GPTModel(PEQ)
    com, sem = criar_otimizador(model, {"weight_decay": 0.1, "peak_lr": 1e-3}).param_groups
    assert com["weight_decay"] == 0.1 and sem["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in com["params"]) and all(p.dim() < 2 for p in sem["params"])
    assert len(com["params"]) + len(sem["params"]) == len(list(model.parameters()))
    ids_com = {id(p) for p in com["params"]}
    assert id(model.tok_emb.weight) in ids_com and id(model.out_head.weight) in ids_com   # embeddings e Linear
    assert id(model.final_norm.scale) not in ids_com and id(model.final_norm.shift) not in ids_com   # LayerNorm


def test_bpb_bate_com_a_conta_a_mao():
    torch.manual_seed(0)
    V = 10
    model = LogitsFixos(torch.randn(V))
    x, y = torch.randint(0, V, (3, 5)), torch.randint(0, V, (3, 5))
    bytes_tok = torch.randint(1, 5, (V,))
    r = avaliar(model, [(x, y)], torch.device("cpu"), bytes_tok)
    soma_nats = -torch.log_softmax(model.logits, -1)[y].sum().item()
    assert math.isclose(r["loss"], soma_nats / y.numel(), rel_tol=1e-6)
    assert math.isclose(r["bpb"], soma_nats / (math.log(2) * bytes_tok[y].sum().item()), rel_tol=1e-6)
    assert math.isclose(r["ppl"], math.exp(r["loss"]), rel_tol=1e-9)


def test_top_k_so_sorteia_entre_os_k_maiores():
    model = LogitsFixos([0.0, 3.0, 1.0, 2.5, -1.0])
    torch.manual_seed(0)
    out = generate(model, torch.zeros(200, 1, dtype=torch.long), 1, context_size=8, temperature=1.0, top_k=2)
    assert set(out[:, -1].tolist()) == {1, 3}


def test_top_p_mantem_o_menor_conjunto_que_cruza_o_limiar():
    model = LogitsFixos(torch.log(torch.tensor([0.5, 0.3, 0.15, 0.05])))
    idx = torch.zeros(300, 1, dtype=torch.long)
    torch.manual_seed(0)
    assert set(generate(model, idx, 1, 8, temperature=1.0, top_p=0.6)[:, -1].tolist()) == {0, 1}   # 0,5 + 0,3
    torch.manual_seed(0)
    assert set(generate(model, idx, 1, 8, temperature=1.0, top_p=0.4)[:, -1].tolist()) == {0}      # 0,5 já cruza


def test_gulosa_para_no_endoftext():
    model = LogitsFixos([0.0, 5.0, 1.0])   # argmax = 1
    idx = torch.tensor([[2, 2]])
    assert generate(model, idx, 10, 8).tolist() == [[2, 2] + [1] * 10]
    assert generate(model, idx, 10, 8, eos_id=1).tolist() == [[2, 2]]   # para sem anexar o <|endoftext|>


def test_bpe_proprio_mesma_configuracao_da_referencia(tmp_path):
    """BPE em nível de byte treinado como em src/tokenizador.py: <|endoftext|> = id 0, os 256 bytes no alfabeto
    (nenhuma palavra fica sem token) e codificar + decodificar devolve o texto original, com acentos e clíticos."""
    from data import TokenizadorUFCG
    from tokenizador import BYTE_LEVEL, treinar
    docs = ["A análise da informação foi feita para dá-lo ao público.", "Analisamos e analisaram os dados."] * 20
    treinar(300, docs, saida=str(tmp_path))
    tok = TokenizadorUFCG(str(tmp_path / "tokenizer.json"))
    assert tok.eot_id == 0 and tok.n_vocab == 300
    texto = "Fazê-lo exigiu ação científica: ü, ç e ã."
    assert tok.decode(tok.encode(texto)) == texto
    assert len(BYTE_LEVEL) == 256 and sorted(BYTE_LEVEL.values()) == list(range(256))


def test_config_sem_tokenizer_usa_a_referencia():
    from data import DATA_DIR, ROOT, TOKENIZER_PATH, cache_ids, caminho_tokenizador
    assert caminho_tokenizador(None) == TOKENIZER_PATH and cache_ids(None) == DATA_DIR
    proprio = "tokenizador/bpe_8k/tokenizer.json"
    assert caminho_tokenizador(proprio) == os.path.join(ROOT, proprio)
    assert cache_ids(proprio) == os.path.join(DATA_DIR, "ids_bpe_8k")   # cache separado: ids de outro vocabulário

"""Tokenizador, pré-tokenização e DataLoaders.

Adaptado do notebook inicial da disciplina (atividade1_inicio.ipynb), que segue o cap. 2 do livro:
  - TokenizadorUFCG dá ao tokenizador da Hugging Face a interface do tiktoken usada no livro;
  - o corpus é tokenizado uma vez e salvo em .npy (uint16, pois o vocabulário tem 16.000 tokens);
  - GPTDatasetTokens produz as mesmas janelas do GPTDatasetV1 do livro, recortadas sob demanda.
"""
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("LLM_DATA_DIR", os.path.join(ROOT, "corpus"))
TOKENIZER_PATH = os.path.join(DATA_DIR, "tokenizer_16k", "tokenizer.json")
SEP = "\n<|endoftext|>\n"   # separador de documentos nos arquivos .txt


def caminho_tokenizador(tokenizer=None):
    """Caminho do tokenizer.json de uma config: None = referência da disciplina; senão, relativo à raiz
    (ex.: "tokenizador/bpe_8k/tokenizer.json", treinado por src/tokenizador.py)."""
    return TOKENIZER_PATH if not tokenizer else os.path.join(ROOT, tokenizer)


def cache_ids(tokenizer=None):
    """Pasta do cache de ids: corpus/ para a referência; corpus/ids_<nome>/ para os tokenizadores próprios."""
    if not tokenizer:
        return DATA_DIR
    return os.path.join(DATA_DIR, "ids_" + os.path.basename(os.path.dirname(tokenizer)))


class TokenizadorUFCG:
    """Envolve o tokenizador BPE (nível de byte, 16k) com a interface do tiktoken usada no livro."""

    def __init__(self, caminho=TOKENIZER_PATH):
        self.tok = Tokenizer.from_file(caminho)
        self.eot_id = self.tok.token_to_id("<|endoftext|>")
        self.n_vocab = self.tok.get_vocab_size()

    def encode(self, texto, allowed_special=None):
        # <|endoftext|> já é reconhecido como token especial pelo tokenizer.json
        return self.tok.encode(texto).ids

    def encode_batch(self, textos):
        return [e.ids for e in self.tok.encode_batch(textos)]

    def decode(self, ids):
        return self.tok.decode(list(ids), skip_special_tokens=False)


def ler_documentos(caminho_txt):
    with open(caminho_txt, encoding="utf-8") as f:
        return [d for d in f.read().split(SEP) if d.strip()]


def tokenizar_documentos(docs, tokenizer, tamanho_lote=1000):
    """Codifica cada documento e acrescenta <|endoftext|> no fim. Devolve (ids, inícios dos documentos)."""
    pedacos, inicios, pos = [], [], 0
    for i in range(0, len(docs), tamanho_lote):
        for ids in tokenizer.encode_batch(docs[i:i + tamanho_lote]):
            arr = np.asarray(ids + [tokenizer.eot_id], dtype=np.uint16)
            pedacos.append(arr)
            inicios.append(pos)
            pos += len(arr)
    return np.concatenate(pedacos), np.asarray(inicios, dtype=np.int64)


def pre_tokenizar(nome, tokenizer, caminho_txt=None, cache_dir=DATA_DIR):
    """Tokeniza train/val uma única vez e guarda em cache (<nome>_ids.npy e <nome>_doc_inicios.npy)."""
    destino = os.path.join(cache_dir, f"{nome}_ids.npy")
    destino_docs = os.path.join(cache_dir, f"{nome}_doc_inicios.npy")
    if os.path.exists(destino) and os.path.exists(destino_docs):
        return np.load(destino)
    os.makedirs(cache_dir, exist_ok=True)
    caminho_txt = caminho_txt or os.path.join(DATA_DIR, f"{nome}.txt")
    ids, inicios = tokenizar_documentos(ler_documentos(caminho_txt), tokenizer)
    np.save(destino, ids)
    np.save(destino_docs, inicios)
    return ids


class GPTDatasetTokens(Dataset):
    """Mesmas janelas do GPTDatasetV1 do livro: entrada = ids[i : i+L], alvo = ids[i+1 : i+L+1]."""

    def __init__(self, token_ids, max_length, stride):
        self.ids = torch.from_numpy(np.asarray(token_ids).astype(np.int64))
        self.max_length, self.stride = max_length, stride
        self.n = len(range(0, len(token_ids) - max_length, stride))

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        i = idx * self.stride
        return self.ids[i:i + self.max_length], self.ids[i + 1:i + self.max_length + 1]


def criar_dataloader(token_ids, batch_size=64, max_length=256, stride=256, shuffle=True,
                     drop_last=True, seed=123, num_workers=0, pin_memory=True):
    """create_dataloader_v1 do livro, com embaralhamento reprodutível (semente) para permitir a retomada.
    num_workers=0: recortar uma janela de um tensor é barato, e no Windows workers extras só atrasam."""
    dataset = GPTDatasetTokens(token_ids, max_length, stride)
    gerador = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last,
                      num_workers=num_workers, pin_memory=pin_memory and torch.cuda.is_available(),
                      generator=gerador)


def bytes_por_token(tokenizer):
    """Número de bytes UTF-8 de cada token do vocabulário (para o bits por byte)."""
    b = torch.tensor([len(tokenizer.decode([i]).encode("utf-8")) for i in range(tokenizer.n_vocab)])
    b[tokenizer.eot_id] = 1   # o separador conta como um caractere de quebra de linha (como no notebook)
    return b

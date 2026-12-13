"""Tokenizadores próprios (BPE em nível de byte) e estudo do tamanho do vocabulário.

Uso:
    python src/tokenizador.py --treinar 8000 16000 32000   # só no train.txt -> tokenizador/bpe_<v>k/tokenizer.json
    python src/tokenizador.py --analisar                    # fertilidade, sobreposição e segmentação -> results/tokenizador.*
    python src/tokenizador.py --tabela                      # BPB dos treinos do estudo -> results/vocabulario.*
    python src/tokenizador.py --segmentar "dá-lo"           # como cada tokenizador segmenta uma palavra

O BPE segue a configuração do tokenizador de referência da disciplina (corpus/tokenizer_16k): pré-tokenização
ByteLevel do GPT-2 (sem espaço inicial), alfabeto inicial com os 256 bytes, <|endoftext|> como token especial de id 0.
Fertilidade = tokens por palavra, com palavra = trecho entre espaços (a mesma conta do README do corpus).
"""
import argparse
import csv
import json
import os
import sys

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import DATA_DIR, ROOT, TOKENIZER_PATH, ler_documentos  # noqa: E402

VOCABS = [8000, 16000, 32000]
EXEMPLOS = {   # palavras do enunciado: acentos, clíticos e conjugações (com o espaço que as precede no texto)
    "acentos": ["ação", "informação", "análise", "científico"],
    "clíticos": ["dá-lo", "fazê-lo", "utilizá-la", "encontram-se"],
    "conjugações": ["analisar", "analisamos", "analisaram", "analisaria"],
}


def pasta(vocab):
    return os.path.join(ROOT, "tokenizador", f"bpe_{vocab // 1000}k")


def treinar(vocab, docs, saida=None):
    """Treina um BPE em nível de byte com `vocab` tokens (merges até completar o vocabulário)."""
    saida = saida or pasta(vocab)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.post_processor = processors.ByteLevel(trim_offsets=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab, special_tokens=["<|endoftext|>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(docs, trainer=trainer, length=len(docs))
    os.makedirs(saida, exist_ok=True)
    tok.save(os.path.join(saida, "tokenizer.json"))
    return tok


def bytes_do_byte_level():
    """Tabela inversa do GPT-2: caractere do vocabulário ByteLevel -> byte original."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


BYTE_LEVEL = bytes_do_byte_level()


def mostrar(pedaco):
    """Bytes de um token como texto legível: espaço vira ␣ e byte solto de um caractere vira \\xNN."""
    return pedaco.decode("utf-8", errors="backslashreplace").replace(" ", "␣")


class Comparado:
    """Interface comum para os tokenizadores da Hugging Face e o gpt2 do tiktoken."""

    def __init__(self, nome, caminho=None):
        self.nome = nome
        if caminho:
            self.hf = Tokenizer.from_file(caminho)
            self.n_vocab = self.hf.get_vocab_size()
        else:
            import tiktoken
            self.hf, self.tt = None, tiktoken.get_encoding("gpt2")
            self.n_vocab = self.tt.n_vocab

    def contar(self, docs):
        if self.hf:
            return sum(len(e.ids) for e in self.hf.encode_batch(docs))
        return sum(len(ids) for ids in self.tt.encode_ordinary_batch(docs))

    def pedacos(self, texto):
        if self.hf:
            return [mostrar(bytes(BYTE_LEVEL[c] for c in t)) for t in self.hf.encode(texto).tokens]
        return [mostrar(self.tt.decode_single_token_bytes(t)) for t in self.tt.encode_ordinary(texto)]


def comparados():
    lista = [Comparado("referência 16k", TOKENIZER_PATH)]
    lista += [Comparado(f"próprio {v // 1000}k", os.path.join(pasta(v), "tokenizer.json")) for v in VOCABS
              if os.path.exists(os.path.join(pasta(v), "tokenizer.json"))]
    return lista + [Comparado("gpt2 (tiktoken)")]


def analisar():
    docs = {p: ler_documentos(os.path.join(DATA_DIR, f"{p}.txt")) for p in ("train", "val")}
    palavras = {p: sum(len(d.split()) for d in ds) for p, ds in docs.items()}
    ref_vocab = set(Tokenizer.from_file(TOKENIZER_PATH).get_vocab())
    res = {"palavras": palavras, "tokenizadores": [], "exemplos": {}}
    for t in comparados():
        tokens = {p: t.contar(ds) for p, ds in docs.items()}
        item = {"nome": t.nome, "vocab": t.n_vocab, "tokens": tokens,
                "fertilidade": {p: round(tokens[p] / palavras[p], 4) for p in docs}}
        if t.hf and t.nome != "referência 16k":
            item["vocab_em_comum_com_referencia"] = round(len(set(t.hf.get_vocab()) & ref_vocab) / len(ref_vocab), 4)
        res["tokenizadores"].append(item)
        print(f"{t.nome:16s} vocab {t.n_vocab:6d} | fertilidade treino {item['fertilidade']['train']:.3f} "
              f"val {item['fertilidade']['val']:.3f}" + (f" | em comum com a referência "
              f"{item['vocab_em_comum_com_referencia']:.1%}" if "vocab_em_comum_com_referencia" in item else ""))
        for grupo, ws in EXEMPLOS.items():
            for w in ws:
                res["exemplos"].setdefault(w, {"grupo": grupo})[t.nome] = t.pedacos(" " + w)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "tokenizador.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    escrever_md(res)


def br(x, casas):
    """Número no formato brasileiro: 27.443.200 e 1,370."""
    return f"{x:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def escrever_md(res):
    nomes = [t["nome"] for t in res["tokenizadores"]]
    linhas = ["# Tokenizadores: fertilidade e segmentação", "",
              "Gerado por `python src/tokenizador.py --analisar`. Fertilidade = tokens por palavra (palavra = trecho "
              f"entre espaços; {br(res['palavras']['train'], 0)} palavras no treino e {br(res['palavras']['val'], 0)} na "
              "validação). Os BPEs próprios foram treinados só no `train.txt`.", "",
              "| Tokenizador | Vocabulário | Fertilidade (treino) | Fertilidade (validação) | Tokens no treino "
              "| Vocabulário em comum com a referência |", "|---|---|---|---|---|---|"]
    for t in res["tokenizadores"]:
        comum = (br(100 * t["vocab_em_comum_com_referencia"], 1) + "%") if "vocab_em_comum_com_referencia" in t else "—"
        linhas.append(f"| {t['nome']} | {br(t['vocab'], 0)} | {br(t['fertilidade']['train'], 3)} "
                      f"| {br(t['fertilidade']['val'], 3)} | {br(t['tokens']['train'] / 1e6, 1)}M | {comum} |")
    linhas += ["", "## Segmentação (palavra precedida de espaço, como no texto corrido; ␣ = espaço, \\xNN = byte solto)", "",
               "| Grupo | Palavra | " + " | ".join(nomes) + " |", "|---|---|" + "---|" * len(nomes)]
    for w, seg in res["exemplos"].items():
        linhas.append(f"| {seg['grupo']} | {w} | " + " | ".join("`" + " · ".join(seg[n]) + "`" for n in nomes) + " |")
    with open(os.path.join(ROOT, "results", "tokenizador.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
    print("results/tokenizador.md e results/tokenizador.json gravados")


def tabela():
    """BPB de validação dos vanilla do estudo (mesmo orçamento de tokens) -> results/vocabulario.{csv,md,png}."""
    runs = [("vanilla", "referência 16k")] + [(f"vocab_{v // 1000}k", f"próprio {v // 1000}k") for v in VOCABS]
    fert, tok_treino = {}, {}
    caminho = os.path.join(ROOT, "results", "tokenizador.json")
    if os.path.exists(caminho):
        res = json.load(open(caminho, encoding="utf-8"))
        n_docs = len(ler_documentos(os.path.join(DATA_DIR, "train.txt")))
        for t in res["tokenizadores"]:
            fert[t["nome"]] = t["fertilidade"]["train"]
            tok_treino[t["nome"]] = t["tokens"]["train"] + n_docs   # + um <|endoftext|> por documento
    linhas, curvas = [], {}
    t_ref = None   # tempo de treino do vanilla: compara também o BPB no mesmo tempo
    for run, nome in runs:
        p = os.path.join(ROOT, "logs", run, "summary.json")
        if not os.path.exists(p):
            continue
        s = json.load(open(p, encoding="utf-8"))
        v = s["val_final"]
        with open(os.path.join(ROOT, "logs", run, "train.csv"), encoding="utf-8") as f:
            tempo = {int(r["passo"]): float(r["tempo_treino_s"]) for r in csv.DictReader(f)}
        with open(os.path.join(ROOT, "logs", run, "val.csv"), encoding="utf-8") as f:
            val = [(int(r["passo"]), int(r["tokens"]), float(r["val_bpb"])) for r in csv.DictReader(f)]
        t_ref = t_ref or s["tempo_treino_s"]
        no_tempo = [b for passo, _, b in val if passo > 0 and tempo.get(passo, float("inf")) <= t_ref + 1.0]
        linhas.append({"run": run, "tokenizador": nome, "vocab": s["config"]["model"]["vocab_size"],
                       "fertilidade_treino": fert.get(nome), "params_totais": s["params"]["total"],
                       "params_sem_embeddings": s["params"]["total_sem_embeddings"], "tokens_treino": s["tokens_treino"],
                       "epocas_de_texto": round(s["tokens_treino"] / tok_treino[nome], 3) if nome in tok_treino else None,
                       "tokens_por_s": round(s["tokens_por_s_medio"]), "mem_pico_mb": s["mem_pico_mb"],
                       "tempo_treino_s": s["tempo_treino_s"], "tempo_parede_min": round(s["tempo_parede_s"] / 60, 1),
                       "val_loss": float(v["val_loss"]), "val_bpb": float(v["val_bpb"]),
                       "val_bpb_no_tempo_do_vanilla": no_tempo[-1] if no_tempo else None})
        curvas[nome] = [(tok, b) for _, tok, b in val]
    if not linhas:
        print("nenhum treino do estudo encontrado em logs/")
        return
    with open(os.path.join(ROOT, "results", "vocabulario.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    md = ["# Estudo do tamanho do vocabulário", "",
          "Gerado por `python src/tokenizador.py --tabela`. Vanilla com o mesmo orçamento (1.675 passos × 64 × 256 = "
          "27,4M tokens), semente 123; a loss por token não é comparável entre vocabulários, o BPB é.", "",
          "| Tokenizador | Fertilidade | Parâmetros (totais / sem embeddings) | Épocas de texto | tokens/s | Memória (GiB) "
          "| Tempo de parede | BPB de validação | BPB no tempo de treino do vanilla |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in linhas:
        md.append(f"| {r['tokenizador']} | {br(r['fertilidade_treino'], 3) if r['fertilidade_treino'] else '—'} "
                  f"| {br(r['params_totais'] / 1e6, 2)}M / {br(r['params_sem_embeddings'] / 1e6, 2)}M "
                  f"| {br(r['epocas_de_texto'], 2) if r['epocas_de_texto'] else '—'} "
                  f"| {br(r['tokens_por_s'], 0)} | {br(r['mem_pico_mb'] / 1024, 2)} | {br(r['tempo_parede_min'], 1)} min "
                  f"| {br(r['val_bpb'], 3)} | {br(r['val_bpb_no_tempo_do_vanilla'], 3)} |")
    md += ["", f"Épocas de texto: tokens de treino / tokens de uma época com aquele tokenizador (o mesmo orçamento de tokens "
           "cobre mais texto com vocabulário maior). BPB no tempo do vanilla: última validação feita até "
           f"{br(t_ref, 0)} s de treino (o tempo de treino do vanilla). O 32k usa micro-lote de 16 (a GPU de 4 GB não comporta "
           "32 com logits de 32 mil classes), o que também reduz o tokens/s. Uma semente; o desvio do BPB do vanilla entre "
           "as sementes 123–125 é 0,004. A contagem de bytes do BPB (`bytes_por_token`) erra menos de 0,05% nos três "
           "vocabulários (byte solto contado como caractere de substituição), o que muda o BPB em menos de 0,001."]
    with open(os.path.join(ROOT, "results", "vocabulario.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for nome, pts in curvas.items():
        pts = [(t, b) for t, b in pts if t > 0]
        ax.plot([t / 1e6 for t, _ in pts], [b for _, b in pts], marker="o", ms=3, lw=1.5, label=nome)
    ax.set_xlabel("tokens de treino (milhões)")
    ax.set_ylabel("BPB de validação")
    ax.set_ylim(top=min(2.0, ax.get_ylim()[1]))
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "results", "vocabulario.png"), dpi=150)
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--treinar", nargs="*", type=int, help=f"tamanhos de vocabulário (padrão: {VOCABS})")
    ap.add_argument("--analisar", action="store_true")
    ap.add_argument("--tabela", action="store_true")
    ap.add_argument("--segmentar", nargs="+", help="palavras para segmentar com cada tokenizador")
    args = ap.parse_args()
    if args.treinar is not None:
        docs = ler_documentos(os.path.join(DATA_DIR, "train.txt"))   # só o treino
        for v in args.treinar or VOCABS:
            treinar(v, docs)
            print(f"BPE de {v} tokens gravado em {pasta(v)}")
    if args.analisar:
        analisar()
    if args.tabela:
        tabela()
    if args.segmentar:
        for t in comparados():
            print(f"{t.nome:16s} " + " | ".join(" · ".join(t.pedacos(" " + w)) for w in args.segmentar))


if __name__ == "__main__":
    main()

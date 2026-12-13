# Estudo do tamanho do vocabulário

Gerado por `python src/tokenizador.py --tabela`. Vanilla com o mesmo orçamento (1.675 passos × 64 × 256 = 27,4M tokens), semente 123; a loss por token não é comparável entre vocabulários, o BPB é.

| Tokenizador | Fertilidade | Parâmetros (totais / sem embeddings) | Épocas de texto | tokens/s | Memória (GiB) | Tempo de parede | BPB de validação | BPB no tempo de treino do vanilla |
|---|---|---|---|---|---|---|---|---|
| referência 16k | 1,372 | 11,41M / 3,16M | 1,00 | 76.052 | 2,47 | 8,6 min | 1,333 | 1,333 |
| próprio 8k | 1,512 | 7,32M / 3,16M | 0,91 | 117.590 | 1,30 | 6,9 min | 1,374 | 1,374 |
| próprio 32k | 1,290 | 19,61M / 3,16M | 1,06 | 38.004 | 2,20 | 17,1 min | 1,306 | 1,453 |

Épocas de texto: tokens de treino / tokens de uma época com aquele tokenizador (o mesmo orçamento de tokens cobre mais texto com vocabulário maior). BPB no tempo do vanilla: última validação feita até 362 s de treino (o tempo de treino do vanilla). O 32k usa micro-lote de 16 (a GPU de 4 GB não comporta 32 com logits de 32 mil classes), o que também reduz o tokens/s. Uma semente; o desvio do BPB do vanilla entre as sementes 123–125 é 0,004. A contagem de bytes do BPB (`bytes_por_token`) erra menos de 0,05% nos três vocabulários (byte solto contado como caractere de substituição), o que muda o BPB em menos de 0,001.

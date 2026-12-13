# GPT-2 do zero em português: treino otimizado, Mixture of Experts, RoPE e GQA

Atividade 1 da disciplina *Modelos de Linguagem de Grande Escala* (UFCG), trilha de pós-graduação.
Autor: Gabriel Dantas de Oliveira.
Ponto de partida: o `GPTModel` dos caps. 3–5 e o loop de treino do Apêndice D do livro
*Build a Large Language Model (From Scratch)* (Raschka, 2024), treinado do zero no corpus de introduções
de trabalhos acadêmicos da UFCG (~27M tokens, tokenizador BPE de referência de 16k).

**Pergunta central:** o que um MoE ganha sobre o modelo denso, na mesma escala e com o mesmo orçamento de tokens?

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `src/model.py` | GPTModel do livro + chaves `attn_impl` (SDPA), `ffn` (MoE), `pos_emb` (RoPE) e `n_kv_heads` (GQA/MQA) |
| `src/moe.py` | camada MoE top-k com loss de balanceamento (Switch Transformer) |
| `src/rope.py` | Rotary Position Embedding |
| `src/train.py` | loop do Apêndice D + fp16/GradScaler, checkpoint e retomada, logs em CSV |
| `src/benchmark.py` | tokens/s e memória antes e depois de cada otimização |
| `src/analise_moe.py` | utilização dos especialistas e que tokens/centros cada um recebe |
| `src/extrapolacao.py` | avaliação em contexto 256, 512 e 1024 |
| `src/graficos.py` | curvas, tabela de resultados, variação entre sementes e `results/amostras.md` |
| `src/diagnostico_pos_emb.py` | diagnóstico post hoc do embedding posicional (normas e cossenos) |
| `src/tabelas_artigo.py` | tabelas LaTeX do artigo (`artigo/tabelas/`) e cópia das figuras (`artigo/figuras/`) |
| `src/tokenizador.py` | BPEs próprios (8k, 16k, 32k) treinados só no `train.txt`; fertilidade e segmentação contra a referência e o gpt2 do tiktoken; tabela do estudo de vocabulário |
| `tokenizador/bpe_*k/` | os três BPEs próprios (`tokenizer.json`); o de 16k é idêntico ao de referência |
| `docs/hipoteses.md` | hipóteses registradas antes dos resultados (ver datas dos commits) |
| `docs/guia_oral.md` | guia de estudo para a avaliação oral |
| `apresentacao/` | apresentação de 10 min: `apresentacao.html` (autônomo; setas avançam, N mostra as notas, F tela cheia) e `apresentacao.pdf` |
| `artigo/` | artigo SBC (`main.tex`, `refs.bib`, tabelas e figuras geradas, `sbc-template.sty` e `sbc.bst` do modelo); compila com pdflatex + bibtex (ex.: no Overleaf); `artigo.pdf` é o artigo compilado |
| `evaluate.py` | BPB de um checkpoint num arquivo de texto |
| `modelos/` | checkpoints entregues: `vanilla.pt` e `rope.pt` (o melhor modelo); mesmos bytes e hashes dos `final_model.pt` |
| `configs/*.json` | uma configuração por experimento |
| `logs/<run>/` | logs versionados: `train.csv`, `val.csv`, `experts.csv` (MoE), `summary.json` |
| `results/` | tabelas e figuras usadas no artigo; `amostras.md` (3 prompts fixos); `diagnostico_pos_emb.json` |
| `tests/` | testes (formas, máscara causal, SDPA = atenção do livro, parâmetros, RoPE, MoE, retomada) |

## Ambiente

```bash
python -m venv .venv && source .venv/Scripts/activate        # Linux/Mac: .venv/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126   # versão registrada nos logs
pip install -r requirements.txt
# Windows: o torch.compile precisa do Triton -> pip install triton-windows
```

Descompacte `corpus_ufcg_introducoes_alunos.zip` em `corpus/`. A primeira execução tokeniza o corpus e
guarda `corpus/train_ids.npy` e `corpus/val_ids.npy`.

## Reproduzir cada experimento (um comando por experimento)

```bash
python -m pytest -q                                  # testes
python src/benchmark.py                              # benchmark das otimizações (5 x 200 passos)
python src/train.py --config configs/vanilla.json    # treino 1: vanilla com pipeline otimizado
python src/train.py --config configs/moe_ativos.json # treino 2: MoE, mesmos parâmetros ativos
python src/train.py --config configs/moe_totais.json # treino 3: MoE, mesmos parâmetros totais
python src/train.py --config configs/rope.json       # treino 4: RoPE
python src/extrapolacao.py --runs vanilla rope       # extrapolação 256 / 512 / 1024
python src/analise_moe.py --runs moe_ativos moe_totais   # análise dos especialistas (sem a extensão)
```

Fila completa (Git Bash): `bash scripts/rodar_treinos.sh` roda os 4 treinos principais em sequência.

### Extensões (bônus)

```bash
python src/train.py --config configs/moe_sem_balanceamento.json   # MoE-ativos sem a loss de balanceamento
python src/train.py --config configs/gqa.json                     # Grouped-Query Attention (2 cabeças de K/V)
python src/train.py --config configs/mqa.json                     # Multi-Query Attention (1 cabeça de K/V)
python src/train.py --config configs/vanilla_pos_init.json        # diagnóstico post hoc: pos_emb inicializado com dp 0,01
# sementes extras dos 4 treinos principais (variância entre sementes)
python src/train.py --config configs/vanilla.json    --set train.seed=124 --run-name vanilla_s124    --no-samples
python src/train.py --config configs/vanilla.json    --set train.seed=125 --run-name vanilla_s125    --no-samples
python src/train.py --config configs/moe_ativos.json --set train.seed=124 --run-name moe_ativos_s124 --no-samples
python src/train.py --config configs/moe_ativos.json --set train.seed=125 --run-name moe_ativos_s125 --no-samples
python src/train.py --config configs/moe_totais.json --set train.seed=124 --run-name moe_totais_s124 --no-samples
python src/train.py --config configs/moe_totais.json --set train.seed=125 --run-name moe_totais_s125 --no-samples
python src/train.py --config configs/rope.json       --set train.seed=124 --run-name rope_s124       --no-samples
python src/train.py --config configs/rope.json       --set train.seed=125 --run-name rope_s125       --no-samples
```

Todas as extensões em sequência: `bash scripts/rodar_extensoes.sh`.

Estudo de tokenizador e vocabulário (extensão, H8), tudo em sequência com `bash scripts/rodar_vocabulario.sh`:

```bash
python src/tokenizador.py --treinar 8000 16000 32000 --analisar   # BPEs só no train.txt; fertilidade e segmentação
python src/train.py --config configs/vocab_8k.json                # vanilla com o BPE próprio de 8k (mesmo orçamento)
python src/train.py --config configs/vocab_32k.json               # vanilla com o BPE próprio de 32k
python src/tokenizador.py --tabela                                # BPB dos três vocabulários -> results/vocabulario.*
python src/tokenizador.py --segmentar "dá-lo" "análise"           # segmentação de qualquer palavra
```

O BPE próprio de 16k sai idêntico ao de referência (mesmo `tokenizer.json`, byte a byte), então o vanilla já é o
ponto de 16k do estudo.

### Análises, tabelas e figuras (depois dos treinos; só leem logs e checkpoints)

```bash
python src/analise_moe.py --runs moe_ativos moe_totais moe_sem_balanceamento   # os três MoE (precisa da extensão)
python src/diagnostico_pos_emb.py      # normas/cossenos do pos_emb -> results/diagnostico_pos_emb.json (CPU, segundos)
python src/graficos.py                 # tabelas, curvas, sementes e amostras (results/)
python src/tabelas_artigo.py           # tabelas e figuras do artigo (artigo/)
```

Sem GPU, as figuras do artigo podem ser redesenhadas a partir dos CSV/JSON salvos:
`python src/extrapolacao.py --so-figura` e `python src/analise_moe.py --so-figuras`.

Se o treino for interrompido, rodar o mesmo comando retoma do último checkpoint (`checkpoints/<run>/last.pt`,
salvo a cada 250 passos com modelo, otimizador, scheduler, GradScaler, estados aleatórios e posição no data loader).
Se o treino já terminou, o comando avisa e sai sem alterar logs nem checkpoints; para treinar de novo, use `--fresh`
(sobrescreve) ou outro `--run-name`.

## Avaliação (BPB)

```bash
python evaluate.py --checkpoint modelos/vanilla.pt --texto corpus/test.txt   # vanilla
python evaluate.py --checkpoint modelos/rope.pt --texto corpus/test.txt      # melhor modelo (RoPE)
```

## Checkpoints finais (SHA-256)

O vanilla e o melhor modelo (RoPE) estão no repositório, em `modelos/vanilla.pt` e `modelos/rope.pt` (cópias exatas
dos `final_model.pt`, com o mesmo hash). Os demais (29–78 MB cada) ficam fora do git e podem ser distribuídos à parte,
por exemplo como anexo de uma *release*. Cada `final_model.pt` guarda `{"model", "config", "run", "passo"}`; o hash também está em `logs/<run>/summary.json`.
Conferir: `sha256sum checkpoints/<run>/final_model.pt`.

| Modelo | Arquivo | SHA-256 |
|---|---|---|
| Vanilla | `checkpoints/vanilla/final_model.pt` | `4b481d13cd8e5e67ad34ae3e784bbff33273f63a16377056e03e9c3148bd3c50` |
| MoE, mesmos ativos (**melhor MoE**) | `checkpoints/moe_ativos/final_model.pt` | `6d4c10f62095ef1cee3a583cd06148ed7e46114801056fb8e6e5e22702450fd3` |
| MoE, mesmos totais | `checkpoints/moe_totais/final_model.pt` | `ac300f666b2f08f26ef1b6c248f5a27a53795f59094d415c22dca3fe5e0d026e` |
| RoPE (**melhor modelo**) | `checkpoints/rope/final_model.pt` | `d6bdf8c3fa24fa229c0dfac71967bba55560accf764d5c6eb09e80fe89af3d59` |
| MoE ativos sem loss aux. (extensão) | `checkpoints/moe_sem_balanceamento/final_model.pt` | `81061fd5244f7eba6bb16f9f931879351561c5b2fb9ce897d4bf02e4d01bdb85` |
| GQA (extensão) | `checkpoints/gqa/final_model.pt` | `4d111bca86b16925d197749dff6cb7d8e347188120e8558ebe9f7ff8aeac7e5e` |
| MQA (extensão) | `checkpoints/mqa/final_model.pt` | `61ad2f63f2f286151593af91f16b7483db59f8c8d636e69fcbfb77d0744691c6` |
| Vanilla, pos. init 0,01 (diagnóstico) | `checkpoints/vanilla_pos_init/final_model.pt` | `86862e996f1b75de750cf7c9bc6462cb3f809f814809dc164405e2570e1a38e3` |
| Vanilla, semente 124 (variância) | `checkpoints/vanilla_s124/final_model.pt` | `be9bdda4dd389b40dd4246a634691f5d18676590b2e582e812280c2350daa9d3` |
| Vanilla, semente 125 (variância) | `checkpoints/vanilla_s125/final_model.pt` | `494726773bbede535b06023d93a9cd8e1c81b07b5aedb27e707e96885361c1ad` |
| MoE-ativos, semente 124 (variância) | `checkpoints/moe_ativos_s124/final_model.pt` | `f8bf0cd544492ff8bfa37f7f42a391202c6e42e3f79188d81f52ae171fbc9d45` |
| MoE-ativos, semente 125 (variância) | `checkpoints/moe_ativos_s125/final_model.pt` | `f4e5b8617804d19ab09a6448e8fddd967600a2c578eb3e1725c47bbc0bb99405` |
| MoE-totais, semente 124 (variância) | `checkpoints/moe_totais_s124/final_model.pt` | `b47e3bb9177a4d4da38037cf46abd61fa1f6652a935ca6db9e15ce57eb80cb68` |
| MoE-totais, semente 125 (variância) | `checkpoints/moe_totais_s125/final_model.pt` | `083dc7a9d07e7d0ac2d4c5908a3f4865fef5b3a48cc31c516d4ca91da7f74269` |
| RoPE, semente 124 (variância) | `checkpoints/rope_s124/final_model.pt` | `6e508aed8dd4f4d6629067bb5f02908029ef84bad032e08bbfa3530a6be55829` |
| RoPE, semente 125 (variância) | `checkpoints/rope_s125/final_model.pt` | `f0a1bc2550e2fa324725124aba95bf0a73461fd1d094310f97bd51de5694f669` |
| Vanilla com BPE próprio de 8k (vocabulário) | `checkpoints/vocab_8k/final_model.pt` | `40d3f5780997d8889e23a1c3670305b9c7d90f35440fa4061552ca406597bd52` |
| Vanilla com BPE próprio de 32k (vocabulário) | `checkpoints/vocab_32k/final_model.pt` | `7a481aff4e485dbf711e88fd0374d1231295c7bae9f84ecb9d2d9928e582e13d` |

Na release, cada arquivo se chama `<run>.pt` (mesmos bytes, mesmo hash; a lista também está em `SHA256SUMS.txt`).
Para usar, coloque cada um no lugar esperado pelos comandos (Git Bash, na pasta com os `.pt` baixados):

```bash
for f in *.pt; do r=${f%.pt}; mkdir -p checkpoints/$r && mv "$f" checkpoints/$r/final_model.pt; done
sha256sum checkpoints/*/final_model.pt   # deve bater com a tabela acima
```

## Resultados

Validação ao fim de uma época (27,4M tokens), semente 123. Tabela completa: `results/tabela_resultados.md`;
variação entre sementes: `results/sementes.md`.

| Modelo | Parâmetros (totais / ativos) | tokens/s | Memória de pico | Tempo de parede | Loss | Perplexidade | BPB | Δ loss vs vanilla |
|---|---|---|---|---|---|---|---|---|
| Vanilla | 11,41M / 11,41M | 76.052 | 2,47 GiB | 8,6 min | 4,621 | 101,6 | 1,333 | — |
| MoE, mesmos ativos | 17,73M / 11,42M | 59.670 | 2,52 GiB | 11,0 min | 4,519 | 91,7 | 1,303 | −0,102 |
| MoE, mesmos totais | 11,43M / 9,85M | 66.367 | 2,36 GiB | 9,4 min | 4,691 | 108,9 | 1,353 | +0,070 |
| RoPE | 11,35M / 11,35M | 75.278 | 2,47 GiB | 8,9 min | 4,254 | 70,4 | 1,227 | −0,367 |
| MoE ativos sem loss aux. | 17,73M / 11,42M | 60.556 | 2,52 GiB | 10,9 min | 4,540 | 93,7 | 1,309 | −0,081 |
| GQA (2 cabeças de K/V) | 11,15M / 11,15M | 76.378 | 2,46 GiB | 8,6 min | 4,646 | 104,1 | 1,340 | +0,025 |
| MQA (1 cabeça de K/V) | 11,02M / 11,02M | 77.033 | 2,22 GiB | 8,7 min | 4,657 | 105,3 | 1,343 | +0,036 |
| Vanilla, pos. init 0,01 (diagnóstico) | 11,41M / 11,41M | 76.376 | 2,47 GiB | 8,6 min | 4,481 | 88,3 | 1,292 | −0,140 |

Tempo de parede: do início ao fim do processo de treino, incluindo compilação, 11 validações e checkpoints
(o tempo só de passos de treino, `tempo_treino_min`, está em `results/tabela_resultados.md`).

Três sementes (123, 124 e 125) dos quatro treinos principais (`results/sementes.md`). Δ pareada: loss do modelo
menos a do vanilla com a mesma semente (a ordem dos dados depende só da semente).

| Modelo | Loss (média ± dp) | Δ pareada vs vanilla | Mesmo sinal nas 3 sementes |
|---|---|---|---|
| Vanilla | 4,620 ± 0,014 | — | — |
| MoE, mesmos ativos | 4,512 ± 0,006 | −0,107 ± 0,014 | sim |
| MoE, mesmos totais | 4,702 ± 0,011 | +0,082 ± 0,014 | sim |
| RoPE | 4,256 ± 0,002 | −0,364 ± 0,015 | sim |

Benchmark das otimizações (200 passos do vanilla, RTX 2050): 8.045 → 76.020 tokens/s (9,45×) e
3,47 → 2,47 GiB de memória de pico (`results/bench.csv`). O tokens/s é a média dos passos 31 a 200 (exclui a
compilação e o aquecimento); a memória é o pico alocado pelo PyTorch (`torch.cuda.max_memory_allocated`). Extrapolação do RoPE (loss): 4,254 com contexto 256,
4,416 com 512 e 4,697 com 1024 (`results/extrapolacao/`).

### Tokenizador e vocabulário (extensão, H8)

BPEs próprios em nível de byte treinados só no `train.txt` (`src/tokenizador.py`). O de 16k saiu **idêntico** ao de
referência (mesmos tokens, ids e merges); os vocabulários são aninhados (o de 8k é o começo do de 16k, e o de 32k
contém o de 16k). Fertilidade e segmentação de palavras com acentos, clíticos e conjugações: `results/tokenizador.md`.

| Tokenizador | Fertilidade (tokens/palavra, treino) | `␣análise` | `␣informação` |
|---|---|---|---|
| Próprio 8k | 1,512 | 1 token | 1 token |
| Próprio 16k (= referência) | 1,372 | 1 token | 1 token |
| Próprio 32k | 1,290 | 1 token | 1 token |
| gpt2 do tiktoken (inglês, 50k) | 2,425 | `␣an · á · l · ise` | `␣inform · a · ç · ão` |

Efeito na modelagem: um vanilla por vocabulário, com o mesmo orçamento de 27,4M tokens e semente 123, comparado por
BPB (a loss por token não é comparável entre vocabulários). Tabela completa e curvas: `results/vocabulario.md` e
`results/vocabulario.png`.

| Vocabulário | Parâmetros (totais / fora dos embeddings) | Épocas de texto | tokens/s | Tempo de parede | BPB de validação |
|---|---|---|---|---|---|
| 8k | 7,32M / 3,16M | 0,91 | 117.590 | 6,9 min | 1,374 |
| 16k (vanilla) | 11,41M / 3,16M | 1,00 | 76.052 | 8,6 min | 1,333 |
| 32k | 19,61M / 3,16M | 1,06 | 38.004 | 17,1 min | 1,306 |

Com o mesmo número de tokens, o vocabulário maior dá BPB menor em todas as validações (diferenças 7 a 10 vezes o
desvio do BPB entre sementes do vanilla, 0,004; uma semente por vocabulário), em parte porque cobre mais texto. No
mesmo tempo de treino do vanilla (362 s), porém, o 32k ainda estava em BPB 1,453: a saída de 32 mil classes e o
micro-lote de 16 (exigido pelos 4 GB da GPU) o deixam 2× mais lento.

### Amostras (3 prompts fixos)

Cada treino gera, ao fim, 60 tokens para "Nos últimos anos,", "Este trabalho tem como objetivo" e
"No contexto brasileiro,", com decodificação gulosa e amostrada (temperatura 0,8, top-k 50, top-p 0,95), salvas em
`logs/<run>/summary.json` (campo `amostras`) e reunidas em [`results/amostras.md`](results/amostras.md). Exemplo (gulosa):

- **Vanilla:** "Este trabalho tem como objetivo geral analisar a importância da pesquisa, a partir da pesquisa, a pesquisa
  bibliográfica, a pesquisa, a partir da pesquisa, ..."
- **RoPE:** "Este trabalho tem como objetivo geral analisar o tema, a partir da análise dos dados coletados, a fim de
  contribuir para a compreensão do tema. 1.2 Objetivos ..."

### BPB no teste (preencher até 48 h após a liberação do teste)

Cada comando imprime o BPB e o SHA-256 do checkpoint e grava o resultado em `results/teste/<run>.json`
(versionar esses arquivos: são o log do número que vai para o artigo).

Os 18 checkpoints registrados acima, em sequência (cerca de 20 s cada na RTX 2050; Git Bash). O `evaluate.py` usa o
tokenizador gravado na config de cada checkpoint (o de referência ou o BPE próprio de 8k/32k):

```bash
for r in vanilla moe_ativos moe_totais rope moe_sem_balanceamento gqa mqa vanilla_pos_init vocab_8k vocab_32k \
         vanilla_s124 vanilla_s125 moe_ativos_s124 moe_ativos_s125 moe_totais_s124 moe_totais_s125 rope_s124 rope_s125; do
  python evaluate.py --checkpoint checkpoints/$r/final_model.pt --texto corpus/test.txt --saida results/teste/$r.json
done
```

| Modelo (semente 123) | BPB no teste |
|---|---|
| Vanilla | _a preencher_ |
| MoE, mesmos ativos | _a preencher_ |
| MoE, mesmos totais | _a preencher_ |
| RoPE | _a preencher_ |
| MoE ativos sem loss aux. | _a preencher_ |
| GQA (2 cabeças de K/V) | _a preencher_ |
| MQA (1 cabeça de K/V) | _a preencher_ |
| Vanilla, pos. init 0,01 (diagnóstico) | _a preencher_ |
| Vanilla com BPE próprio de 8k | _a preencher_ |
| Vanilla com BPE próprio de 32k | _a preencher_ |

As sementes 124 e 125 entram como média ± desvio dos quatro modelos principais (`results/teste/*_s12?.json`).

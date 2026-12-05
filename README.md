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
| `src/graficos.py` | curvas, tabela de resultados e variação entre sementes |
| `src/tabelas_artigo.py` | tabelas LaTeX do artigo (`artigo/tabelas/`) e cópia das figuras (`artigo/figuras/`) |
| `docs/hipoteses.md` | hipóteses registradas antes dos treinos (ver datas dos commits) |
| `docs/guia_oral.md` | guia de estudo para a avaliação oral |
| `artigo/` | artigo SBC (`main.tex`, `refs.bib`, tabelas e figuras geradas) |
| `evaluate.py` | BPB de um checkpoint num arquivo de texto |
| `configs/*.json` | uma configuração por experimento |
| `logs/<run>/` | logs versionados: `train.csv`, `val.csv`, `experts.csv` (MoE), `summary.json` |
| `results/` | tabelas e figuras usadas no artigo |
| `tests/` | testes (formas, máscara causal, SDPA = atenção do livro, parâmetros, RoPE, MoE, retomada) |

## Ambiente

```bash
python -m venv .venv && source .venv/Scripts/activate        # Linux/Mac: .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu126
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
python src/analise_moe.py --runs moe_ativos moe_totais moe_sem_balanceamento
python src/graficos.py                               # tabelas e curvas (results/)
python src/tabelas_artigo.py                         # tabelas e figuras do artigo (artigo/)
```

Fila completa (Git Bash): `bash scripts/rodar_treinos.sh` roda os 4 treinos principais em sequência.

### Extensões (bônus)

```bash
python src/train.py --config configs/moe_sem_balanceamento.json   # MoE-ativos sem a loss de balanceamento
python src/train.py --config configs/gqa.json                     # Grouped-Query Attention (2 cabeças de K/V)
python src/train.py --config configs/mqa.json                     # Multi-Query Attention (1 cabeça de K/V)
python src/train.py --config configs/vanilla_pos_init.json        # diagnóstico post hoc: pos_emb inicializado com dp 0,01
# sementes extras dos 4 treinos principais (exemplo para o vanilla; idem para moe_ativos, moe_totais e rope)
python src/train.py --config configs/vanilla.json --set train.seed=124 --run-name vanilla_s124 --no-samples
python src/train.py --config configs/vanilla.json --set train.seed=125 --run-name vanilla_s125 --no-samples
```

Todas as extensões em sequência: `bash scripts/rodar_extensoes.sh`.

Se o treino for interrompido, rodar o mesmo comando retoma do último checkpoint (`checkpoints/<run>/last.pt`,
salvo a cada 250 passos com modelo, otimizador, scheduler, GradScaler, estados aleatórios e posição no data loader).

## Avaliação (BPB)

```bash
python evaluate.py --checkpoint checkpoints/vanilla/final_model.pt --texto corpus/test.txt
```

## Checkpoints finais (SHA-256)

Os pesos ficam fora do git (45–71 MB cada; distribuídos à parte, por exemplo como anexo de uma *release*).
Cada `final_model.pt` guarda `{"model", "config", "run", "passo"}`; o hash também está em `logs/<run>/summary.json`.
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

## Resultados

Validação ao fim de uma época (27,4M tokens), semente 123. Tabela completa: `results/tabela_resultados.md`;
variação entre sementes: `results/sementes.md`.

| Modelo | Parâmetros (totais / ativos) | tokens/s | Memória de pico | Loss | BPB | Δ loss vs vanilla |
|---|---|---|---|---|---|---|
| Vanilla | 11,41M / 11,41M | 76.052 | 2,47 GiB | 4,621 | 1,333 | — |
| MoE, mesmos ativos | 17,73M / 11,42M | 59.670 | 2,52 GiB | 4,519 | 1,303 | −0,102 |
| MoE, mesmos totais | 11,43M / 9,85M | 66.367 | 2,36 GiB | 4,691 | 1,353 | +0,070 |
| RoPE | 11,35M / 11,35M | 75.278 | 2,47 GiB | 4,254 | 1,227 | −0,367 |
| MoE ativos sem loss aux. | 17,73M / 11,42M | 60.556 | 2,52 GiB | 4,540 | 1,309 | −0,081 |
| GQA (2 cabeças de K/V) | 11,15M / 11,15M | 76.378 | 2,46 GiB | 4,646 | 1,340 | +0,025 |
| MQA (1 cabeça de K/V) | 11,02M / 11,02M | 77.033 | 2,22 GiB | 4,657 | 1,343 | +0,036 |
| Vanilla, pos. init 0,01 (diagnóstico) | 11,41M / 11,41M | 76.376 | 2,47 GiB | 4,481 | 1,292 | −0,140 |

Três sementes (123, 124 e 125) dos quatro treinos principais (`results/sementes.md`). Δ pareada: loss do modelo
menos a do vanilla com a mesma semente (a ordem dos dados depende só da semente).

| Modelo | Loss (média ± dp) | Δ pareada vs vanilla | Mesmo sinal nas 3 sementes |
|---|---|---|---|
| Vanilla | 4,620 ± 0,014 | — | — |
| MoE, mesmos ativos | 4,513 ± 0,006 | −0,107 ± 0,014 | sim |
| MoE, mesmos totais | 4,702 ± 0,011 | +0,082 ± 0,014 | sim |
| RoPE | 4,256 ± 0,002 | −0,364 ± 0,015 | sim |

Benchmark das otimizações (200 passos do vanilla, RTX 2050): 8.045 → 76.020 tokens/s (9,45×) e
3,47 → 2,47 GiB de memória de pico (`results/bench.csv`). Extrapolação do RoPE (loss): 4,254 com contexto 256,
4,416 com 512 e 4,697 com 1024 (`results/extrapolacao/`).

### BPB no teste (preencher até 48 h após a liberação do teste)

```bash
python evaluate.py --checkpoint checkpoints/vanilla/final_model.pt    --texto corpus/test.txt
python evaluate.py --checkpoint checkpoints/moe_ativos/final_model.pt --texto corpus/test.txt
python evaluate.py --checkpoint checkpoints/moe_totais/final_model.pt --texto corpus/test.txt
python evaluate.py --checkpoint checkpoints/rope/final_model.pt       --texto corpus/test.txt
```

| Modelo | BPB no teste |
|---|---|
| Vanilla | _a preencher_ |
| MoE, mesmos ativos | _a preencher_ |
| MoE, mesmos totais | _a preencher_ |
| RoPE | _a preencher_ |

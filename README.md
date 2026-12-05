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

| Modelo | Arquivo | SHA-256 |
|---|---|---|
| _preenchido ao fim dos treinos_ | | |

## Resultados

_Preenchido ao fim dos treinos (ver `results/tabela_resultados.md`)._

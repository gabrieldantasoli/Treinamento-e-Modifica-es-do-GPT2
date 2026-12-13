# Guia de estudo para a avaliação oral

A oral é individual, sem IA, com o repositório aberto. O professor escolhe trechos do código e números do
artigo, pede para explicar "o que faz e por que foi escrito assim" e pode pedir uma pequena alteração ao vivo.
Este guia segue o código arquivo por arquivo e termina com as perguntas típicas e exercícios de alteração.
**Estude com o código aberto ao lado.**

---

## 1. Mapa do repositório (o que cada arquivo faz, em uma frase)

| Arquivo | Em uma frase |
|---|---|
| `src/data.py` | Tokeniza o corpus uma vez (BPE 16k), salva em `.npy` e corta em janelas de 256 tokens (entrada, alvo deslocado de 1). |
| `src/model.py` | O GPT do livro: embeddings → 4 blocos (LN → atenção → atalho; LN → FFN → atalho) → LN final → cabeça de saída. |
| `src/moe.py` | Troca o FFN por 8 FFNs menores ("especialistas") e um roteador que escolhe 2 por token. |
| `src/rope.py` | Gira Q e K por um ângulo que depende da posição, para a atenção enxergar distâncias relativas. |
| `src/train.py` | Loop do Apêndice D (warmup + cosseno + clipping + AdamW) com fp16, checkpoint e logs. |
| `src/evaluation.py` | Loss, perplexidade e bits por byte (BPB) na validação. |
| `src/generate.py` | Geração gulosa e amostrada (temperatura, top-k, top-p). |
| `evaluate.py` | BPB de um checkpoint num arquivo de texto (usado no teste final). |
| `src/benchmark.py` | Mede tokens/s e memória ligando uma otimização por vez. |
| `src/extrapolacao.py` | Avalia vanilla e RoPE com janelas de 256, 512 e 1024 tokens e a loss por posição. |
| `src/analise_moe.py` | Roteia a validação inteira e mede que tokens/centros cada especialista recebe (lift, informação mútua, consistência). |
| `src/graficos.py` | Curvas, tabela de resultados e variação entre sementes, a partir dos logs. |
| `src/tabelas_artigo.py` | Gera as tabelas LaTeX do artigo direto dos resultados (sem digitar número à mão). |
| `scripts/rodar_treinos.sh`, `scripts/rodar_extensoes.sh` | Filas de treino (4 principais; extensões e sementes). |

## 1b. Números para saber de cor (semente 123; validação no fim da época)

| Modelo | Parâmetros (totais / ativos) | tokens/s | Loss | BPB | Δ vs vanilla |
|---|---|---|---|---|---|
| Vanilla | 11,41M / 11,41M | 76.052 | 4,621 | 1,333 | — |
| MoE-ativos | 17,73M / 11,42M | 59.670 | 4,519 | 1,303 | −0,102 |
| MoE-totais | 11,43M / 9,85M | 66.367 | 4,691 | 1,353 | +0,070 |
| RoPE | 11,35M / 11,35M | 75.278 | 4,254 | 1,227 | −0,367 |

- **Três sementes (Δ pareada vs vanilla, média ± dp):** MoE-ativos −0,107 ± 0,014; MoE-totais +0,082 ± 0,014;
  RoPE −0,364 ± 0,015. Mesmo sinal nas três sementes; desvio do vanilla entre sementes 0,014 (loss 4,620 ± 0,014; MoE-ativos 4,512 ± 0,006).
  GQA (+0,025) e MQA (+0,036) têm uma semente só: 1,8× e 2,6× esse desvio → sugestivo, não conclusivo.
- **Benchmark:** 8.045 → 76.020 tokens/s (9,45×); memória 3,47 → 2,47 GiB (−29%).
- **MoE-ativos no mesmo tempo:** aos 362 s (fim do vanilla) está no passo ~1.300; a última validação até lá (passo
  1.172, 324 s) dá 4,617 contra 4,621 do vanilla final → no mesmo tempo fica ao menos empatado (4,553 só no passo 1.340, 373 s).
- **Utilização com loss aux.:** entropia normalizada ≥ 0,99 em todas as camadas; especialista mais usado ≤ 17,6% (uniforme 12,5%).
- **Especialização:** MI(especialista; categoria) 0,11 (camada 0) → 0,41 (camada 3); MI(especialista; centro) < 0,004;
  93–95% das ocorrências de um token vão ao mesmo especialista top-1 no MoE-ativos (92–94% no MoE-totais).
  Camada 3 do MoE-ativos: E4 = determinantes femininos (da, desta, as, sua…), E5 = masculinos (do, um, este, desse…),
  E3 = plurais; E6 = todos os `<|endoftext|>` + ~metade da pontuação (44%) e dos números (49%);
  E7 = a outra metade da pontuação (45%); E0 = a outra metade dos números (49%), siglas e 55% dos tokens de citação.
- **Loss por posição (Fig. 1c):** o vanilla é pior em 255 das 256 posições; as duas curvas estabilizam após ~30
  tokens, com diferença quase constante (0,36 nas posições 20–30; 0,38 nas 200–256).
- **Extrapolação do RoPE:** loss 4,254 (256) → 4,416 (512) → 4,697 (1024); BPB 1,227 → 1,273 → 1,354. A loss por
  posição começa a subir por volta da posição 290 (não exatamente em 256).
- **Diagnóstico do vanilla:** linhas do `pos_emb` com norma ~12,9 (inicialização N(0,1) dá ~16) e cosseno ~0,01 entre
  posições vizinhas → o embedding posicional continua parecido com ruído. **Teste `vanilla_pos_init`** (pos_emb
  inicializado com dp 0,01, resto igual): loss 4,481 (−0,140 vs vanilla, abaixo até do MoE-ativos), pos_emb termina
  com norma 0,96 e cosseno 0,78 entre vizinhas (token: 14,7; no vanilla, 14,8). Números em
  `results/diagnostico_pos_emb.json` (`python src/diagnostico_pos_emb.py`). A inicialização explica ~38% da vantagem do RoPE; o RoPE ainda fica 0,226 abaixo do
  vanilla corrigido. Uma semente só, análise post hoc (não é hipótese pré-registrada).
- **Hashes (SHA-256, prefixo):** vanilla `4b481d13cd8e5e67`, MoE-ativos `6d4c10f62095ef1c` (lista completa no README).

## 2. Dados (`src/data.py`)

- **Tokenizador:** BPE em nível de byte com 16.000 tokens, treinado só no `train.txt`. "Nível de byte" = o
  alfabeto inicial são os 256 bytes, então qualquer texto é representável (nunca há token desconhecido).
  `<|endoftext|>` tem id 0 e separa documentos. Fertilidade ≈ 1,37 token por palavra.
- **Por que `uint16`:** os ids vão de 0 a 15.999 < 65.536, cabem em 2 bytes (metade de `int32`).
- **Janelas:** `GPTDatasetTokens.__getitem__` devolve `ids[i:i+256]` e `ids[i+1:i+257]`. O alvo é a entrada
  deslocada de 1: em cada posição o modelo prevê o próximo token. Com `stride = 256` as janelas não se
  sobrepõem, e cada token é visto uma vez por época (= orçamento da atividade).
- **Semente no DataLoader:** o embaralhamento usa `torch.Generator().manual_seed(seed)`, então a ordem dos
  lotes é sempre a mesma. É isso que permite **retomar**: recria o loader e pula os lotes já vistos (`islice`).
- **Contas:** 27.451.491 tokens de treino → 107.232 janelas → 1.675 lotes de 64 (sobra descartada:
  `drop_last=True`). 1.675 × 64 × 256 = 27.443.200 tokens por época.

## 2b. Tokenizador próprio e estudo de vocabulário (`src/tokenizador.py`; extensão, H8)

- **Como o BPE treina:** começa com os 256 bytes (o alfabeto do ByteLevel) e repete: conta os pares de tokens
  vizinhos mais frequentes no treino e funde o par mais frequente num token novo (um *merge*), até o vocabulário
  chegar ao tamanho pedido. 16.000 = 1 especial (`<|endoftext|>`) + 256 bytes + 15.743 merges.
  A pré-tokenização ByteLevel do GPT-2 separa palavras, números e pontuação antes (um merge nunca atravessa
  um espaço), e o espaço fica grudado no início da palavra seguinte (`␣análise`).
- **O nosso BPE de 16k saiu idêntico ao de referência**: mesmos tokens, mesmos ids e os mesmos 15.743 merges
  na mesma ordem (o `tokenizer.json` é igual byte a byte). Motivo: mesmo algoritmo, mesma biblioteca e mesmo
  texto; o BPE é determinístico. Por isso o vanilla já é o ponto de 16k do estudo e o treino `vocab_16k` não foi feito.
- **Os vocabulários são aninhados:** o de 8k é exatamente o começo do de 16k (os primeiros 8.000 ids) e o de 32k
  contém o de 16k inteiro com os mesmos ids. Os merges são aprendidos em ordem de frequência; pedir mais tokens
  só continua a lista.
- **Fertilidade (tokens por palavra no treino):** 8k = 1,51; 16k = 1,37; 32k = 1,29; gpt2 do tiktoken = 2,43.
  O gpt2 foi treinado em inglês: parte acentos e sufixos (`␣an · á · l · ise`, `␣inform · a · ç · ão`), enquanto
  o nosso mantém `␣análise` e `␣informação` inteiros. Clíticos: todos separam o hífen (`␣dá · - · lo`);
  conjugações: `␣analisamos` é 1 token no 16k e `␣analis · amos` no 8k. Tabela completa em `results/tokenizador.md`.
- **Por que BPB e não loss para comparar vocabulários:** a loss é por token, e com 8k cada token carrega menos
  texto (mais tokens por palavra), então a loss por token cai sem o modelo ser melhor. O BPB divide pelo
  número de bytes do texto, que é o mesmo para todos.
- **Mesmo orçamento:** 1.675 passos × 64 × 256 = 27,4M tokens para todos (`max_steps` fixo). Com 8k isso cobre
  91% do texto do treino (30,2M tokens na época); com 32k, 1,06 época (25,8M tokens na época).
- **Resultado (H8c refutada):** BPB de validação 1,374 (8k), 1,333 (16k = vanilla) e 1,306 (32k), mesma ordem em
  todas as validações. Diferenças de 7 a 10 vezes o desvio do BPB do vanilla entre sementes (0,004), mas uma semente
  por vocabulário. Por que o maior ganha: com o mesmo nº de tokens ele vê mais texto (0,91 / 1,00 / 1,06 época) e tem
  mais parâmetros nos embeddings (7,3M / 11,4M / 19,6M totais; os mesmos 3,16M fora dos embeddings). Por que isso
  não é "ganho de graça": no mesmo tempo de treino do vanilla (362 s) o 32k estava em 1,453; a saída de 32 mil classes
  e o micro-lote de 16 (para caber nos 4 GB) o deixam 2× mais lento (38 mil contra 76 mil tokens/s).
- **Pergunta provável:** "por que a loss do 8k (4,33) é menor que a do vanilla (4,62) se o BPB é pior?" → com 8k
  cada token é um pedaço menor e mais previsível de texto; a loss por token cai, mas o modelo precisa de mais tokens
  para o mesmo texto. Por byte, ele é pior.
- **Segmentar uma palavra ao vivo:** `python src/tokenizador.py --segmentar "dá-lo" "análise"` (mostra a
  referência, os três próprios e o gpt2).

## 3. O modelo (`src/model.py`)

Formas: entrada `(b, T)` de ids → embeddings `(b, T, 256)` → blocos mantêm `(b, T, 256)` → logits `(b, T, 16000)`.

### 3.1 Atenção multi-head (`MultiHeadAttention`)
1. Projeções `W_query`, `W_key`, `W_value`: `(b, T, 256) → (b, T, 256)`.
2. `.view(b, T, 4, 64).transpose(1, 2)` → `(b, 4, T, 64)`: 4 cabeças de dimensão 64.
3. Escores `Q Kᵀ` → `(b, 4, T, T)`; divide por `√64 = 8` para os escores não crescerem com a dimensão
   (variância do produto escalar ∝ d; sem a escala o softmax satura e o gradiente some).
4. **Máscara causal**: `torch.triu(ones, diagonal=1)` marca as posições **acima da diagonal** = tokens futuros;
   `masked_fill(-inf)` faz o softmax dar peso 0 a eles. É **triangular** porque o token na posição i pode olhar
   as posições 0..i (linha i da matriz tem i+1 entradas liberadas): previsão autoregressiva, sem "colar" do futuro.
5. Softmax por linha, dropout nos pesos, `pesos @ V` → `(b, 4, T, 64)`, junta as cabeças → `(b, T, 256)`, `out_proj`.
- **`attn_impl="sdpa"`** faz exatamente a mesma conta com `F.scaled_dot_product_attention(..., is_causal=True)`.
  O teste `test_sdpa_igual_atencao_do_livro` confere que as saídas são iguais.

### 3.2 LayerNorm, GELU, FeedForward, bloco
- `LayerNorm`: `(x − média) / √(var + ε)` em cada vetor, depois `scale * x + shift` (parâmetros aprendidos).
  `unbiased=False` = divide por n (como o PyTorch). ε = 1e-5 evita divisão por zero.
- `GELU` (aproximação tanh do GPT-2): parecida com a ReLU, mas suave e com pequena parte negativa.
- `FeedForward`: 256 → 1024 → 256 (expande 4×).
- `TransformerBlock` é **Pre-LN**: `x = x + Drop(Atenção(LN1(x)))`, depois `x = x + Drop(FFN(LN2(x)))`.
  O "atalho" (conexão residual) deixa o gradiente passar direto pelas somas e estabiliza o treino.
- `nn.ModuleList` em vez de `nn.Sequential` (livro): cada bloco devolve `(x, aux)` por causa do MoE.

### 3.3 Contagem de parâmetros (saiba fazer de cabeça)
| Parte | Conta | Parâmetros |
|---|---|---|
| `tok_emb` | 16.000 × 256 | 4.096.000 |
| `pos_emb` | 256 × 256 | 65.536 |
| atenção (por bloco) | 3 × 256² (Q,K,V sem viés) + 256² + 256 (out_proj) | 262.400 |
| FFN (por bloco) | 256×1024 + 1024 + 1024×256 + 256 | 525.568 |
| 2 LayerNorms (por bloco) | 2 × (256 + 256) | 1.024 |
| bloco | soma das 3 linhas acima | 788.992 |
| 4 blocos | | 3.155.968 |
| LN final | 512 | 512 |
| `out_head` | 256 × 16.000 (sem viés) | 4.096.000 |
| **total** | | **11.414.016** |

- **Weight tying** (não usado aqui; pergunta típica): fazer `out_head.weight = tok_emb.weight` reaproveita a
  mesma matriz 16.000 × 256 na entrada e na saída → **−4.096.000** parâmetros (11,4M → 7,3M). A computação
  não muda; só o número de parâmetros (e a memória de pesos/otimizador).
- RoPE: sem `pos_emb` → 11.414.016 − 65.536 = **11.348.480**.

## 4. MoE (`src/moe.py`)

1. `router`: Linear 256 → 8, sem viés. `softmax` (em fp32) dá a probabilidade de cada especialista.
2. `topk(2)`: cada token escolhe os 2 especialistas mais prováveis; os 2 pesos são **renormalizados** para somar 1.
3. Laço sobre os 8 especialistas: `torch.where(topk_idx == e)` acha os tokens (e o slot) que escolheram `e`;
   o especialista processa só esses tokens; `index_add_` soma `peso × saída` na posição de cada token.
   Cada token recebe a soma ponderada dos seus 2 especialistas. Não há descarte de tokens (dropless).
4. **Loss de balanceamento (Switch Transformer):** `L_aux = E · Σ_e f_e · P_e`
   - `f_e` = fração das atribuições que foram para `e` (contagem; **sem gradiente**, vem de um `topk`);
   - `P_e` = probabilidade média que o roteador dá a `e` (**diferenciável**);
   - o gradiente empurra para baixo a probabilidade dos especialistas que estão recebendo muitos tokens.
   - Mínimo = 1 quando a carga é uniforme (f = P = 1/8). Entra na loss total com coeficiente 0,01.
   - A `L_aux` de cada camada é **somada nas 4 camadas** antes de multiplicar por 0,01 (o artigo diz isso).
5. **Roteador em fp16:** sob autocast, a matmul `x · W_r` roda em fp16 e só o softmax vai para fp32. O Switch
   Transformer recomenda o roteador inteiro em fp32 ("selective precision"). Aqui não houve instabilidade nos logs
   (loss e escala do GradScaler normais); se perguntarem, é um desvio consciente e de baixo risco nesta escala.
- **Sem a loss de balanceamento** (pergunta típica): o roteador tende ao **colapso** — os especialistas
  que começam um pouco melhores recebem mais tokens, aprendem mais, ficam ainda melhores e recebem ainda mais
  (realimentação positiva). Outros ficam ociosos: capacidade desperdiçada.
- **Duas comparações, duas perguntas diferentes:**
  - *Mesmos parâmetros ativos* (treino 2, especialistas com oculta 512): mesmo **custo por token** (FLOPs)
    que o vanilla, mas 4× mais parâmetros no FFN (17,7M totais). Pergunta: "com a mesma computação,
    mais capacidade ajuda?"
  - *Mesmos parâmetros totais* (treino 3, oculta 128): mesmo **tamanho/memória** que o vanilla, mas só
    1/4 do FFN usado por token (9,8M ativos). Pergunta: "com o mesmo tamanho, o MoE economiza computação
    sem perder qualidade?"
  - Contas: especialista 512 → 256·512+512+512·256+256 = 262.912; 2 ativos = 525.824 ≈ FFN denso (525.568).
    Especialista 128 → 65.920; 8 = 527.360 ≈ FFN denso. Roteador: 256 × 8 = 2.048 por camada.

## 5. RoPE (`src/rope.py`)

- Cada par de coordenadas (i, i+32) de Q e K é girado pelo ângulo `m · θ_i`, com `θ_i = 10000^(−2i/64)`:
  coordenadas iniciais giram rápido (posição fina), finais giram devagar (posição grossa).
- **Diferença para o RoFormer:** o artigo original gira pares adjacentes (2i, 2i+1); aqui, como no Llama e no
  material bônus do livro ("rotate_half"), os pares são (i, i+32). É só uma permutação fixa das coordenadas de
  Q e K, que `W_query` e `W_key` absorvem no treino: o modelo resultante é equivalente.
- Rotação preserva a norma; e como girar q por `m·θ` e k por `n·θ` dá um produto escalar que só depende de
  `(m − n)·θ`, **a atenção passa a depender da distância relativa** (teste `test_rope_depende_so_da_distancia`).
- **Por que em Q e K, mas não em V?** A posição só precisa influenciar **quanto** um token presta atenção no outro,
  e isso é decidido por `q · k`. V é o **conteúdo** que será misturado; girá-lo misturaria uma informação de posição
  absoluta ao conteúdo de saída e quebraria a propriedade relativa (o resultado dependeria da posição do token-fonte).
- Sem `pos_emb`, nada no modelo limita o comprimento: dá para avaliar com 512 e 1024 tokens (o vanilla não pode,
  porque `pos_emb` só tem 256 linhas → `IndexError`).

## 5b. GQA e MQA (extensão; `MultiHeadAttention` em `src/model.py`)

- **Ideia:** as 4 cabeças de consulta (Q) continuam, mas chaves e valores (K, V) têm menos cabeças:
  `n_kv_heads = 2` (GQA, grupos de 2 consultas por cabeça de K/V) ou `1` (MQA, uma única cabeça de K/V).
- **No código:** `W_key` e `W_value` saem de `d → n_kv · head_dim` (256 → 128 no GQA, 256 → 64 no MQA).
  Depois do `view` em cabeças, `repeat_interleave(group_size, dim=1)` repete cada cabeça de K/V para as
  consultas do seu grupo: `[k0, k1] → [k0, k0, k1, k1]`, então a consulta `i` usa a cabeça de K/V `i // group_size`
  (teste `test_gqa_equivale_a_mha_com_kv_repetidos`). Com `n_kv_heads = n_heads` é exatamente a atenção do livro
  (`test_gqa_com_kv_igual_a_q_reproduz_o_livro`). O RoPE, quando ligado, é aplicado em K **antes** de repetir.
- **Parâmetros:** cada camada perde `2 · (256·256 − 256·n_kv·64)`: GQA −32.768·2 = −65.536 por camada,
  −262.144 no total (11.151.872); MQA −393.216 (11.020.800).
- **Para que serve:** na **geração** com KV cache, guarda-se K e V de todos os tokens anteriores. Tamanho por
  sequência = `2 (K e V) × camadas × n_kv × head_dim × tokens × bytes`. Com 256 tokens em fp16:
  vanilla 2·4·4·64·256·2 = **1 MiB**; GQA **512 KiB**; MQA **256 KiB** (`kv_cache_bytes` em `model.py`).
  Menos cache = mais sequências/contexto cabendo na GPU e menos leitura de memória por token gerado.
- **Por que quase não muda o treino?** No treino não há cache; a atenção é pequena perto do FFN e da camada de saída
  (16.000 × 256), e o `repeat_interleave` recria K/V do tamanho cheio antes do SDPA. O custo cai pouco.
- **Memória de pico (pode ser perguntado):** MQA 2,22 GiB, contra 2,47 do vanilla e 2,46 do GQA
  (`logs/<run>/summary.json`). A economia de K/V antes do `repeat_interleave` é de poucos MiB (no MQA, K e V de um
  micro-lote têm 32·256·64·2 B = 1 MiB cada por camada, contra 4 MiB no vanilla), então não explica os ~250 MiB.
  **Não investiguei a causa**; a hipótese é o torch.compile organizar os buffers de outra forma. Resposta honesta:
  é um número medido e não explicado, e não sustenta nenhuma conclusão do artigo.
- **Pergunta típica:** "MQA e GQA, qual a diferença?" MQA é o extremo (1 cabeça de K/V); GQA é o meio-termo
  entre MQA (cache mínimo, mais perda) e MHA (cache máximo). Llama 2 70B, Llama 3 e Mistral usam GQA.

## 6. Treino (`src/train.py`)

- **Learning rate (Apêndice D):** warmup linear de 1e-4 a 1e-3 nos primeiros 20% dos passos (335), depois
  cosseno até 1e-5. Warmup evita passos grandes enquanto as estimativas do Adam (momentos) ainda são ruins.
- **AdamW com weight decay só em matrizes** (`p.dim() >= 2`): vieses e scale/shift da LayerNorm não sofrem
  decay (encolher um ganho/viés para 0 não regulariza nada útil e pode atrapalhar a normalização).
- **Gradient clipping** (norma global ≤ 1,0) só depois do warmup, como no Apêndice D.
- **Precisão mista fp16:** `torch.autocast` roda matmuls em fp16 (tensor cores); o **GradScaler** multiplica a loss
  por um fator grande antes do `backward` para gradientes pequenos não virarem 0 em fp16 (underflow).
  Ordem: `scaler.scale(loss).backward()` → `scaler.unscale_(opt)` (**antes** do clipping, senão a norma
  estaria multiplicada pela escala) → `clip_grad_norm_` → `scaler.step(opt)` (pula o passo se houver inf/NaN)
  → `scaler.update()` (ajusta a escala).
- **Acumulação de gradientes:** o lote de 64 sequências é dividido em 2 micro-lotes de 32 (memória da GPU de 4 GB);
  cada loss é dividida por 2 antes do `backward`, então o gradiente final é o mesmo de um lote de 64.
- **Checkpoint e retomada:** a cada 250 passos salva modelo, otimizador (momentos do Adam), scheduler, GradScaler,
  estados aleatórios e o passo atual (escrita atômica: grava `.tmp` e renomeia). Rodar o mesmo comando retoma:
  o loader é recriado com a mesma semente e os lotes já vistos são pulados. Teste `test_retomada_reproduz_treino_continuo`.

## 7. Otimizações (benchmark, `results/bench.csv`)

| Etapa | tokens/s | memória | Por que |
|---|---|---|---|
| fp32 (livro) | 8.045 | 3,47 GiB | referência |
| + fp16/GradScaler | 29.755 (3,7×) | 2,99 GiB (−14%) | matmuls em tensor cores; a memória cai pouco porque o pico vem das ativações e as maiores seguem em fp32: os logits de um micro-lote (32 × 256 × 16.000) convertidos para fp32 antes da cross-entropy ocupam 500 MiB por cópia. Pesos, gradientes e estados do AdamW somam só 11,4M × 16 B = 174 MiB (~5% do pico) |
| + SDPA | 38.454 (4,8×) | 2,77 GiB | kernel fundido que não materializa a matriz T×T. No PyTorch para Windows não há o kernel FlashAttention ("No available kernel"); o SDPA usa o kernel exato *memory-efficient* |
| + AdamW fused | 39.514 (4,9×) | 2,77 GiB | um kernel atualiza todos os parâmetros; ganho de só 2,8% (39.514 / 38.454) porque, com 11M parâmetros e uma atualização a cada 2 micro-lotes, o otimizador pesa pouco no passo |
| + torch.compile | 76.020 (9,5×) | 2,47 GiB (−11%) | funde as várias operações elementares (GELU, LayerNorm, somas) em poucos kernels Triton; nesta escala o modelo é limitado por overhead/memória, não por FLOPs, então fundir ajuda muito |

- **Por que o compile ajudou tanto aqui?** Com d = 256, cada operação é pequena: o tempo é dominado por lançar
  muitos kernels e ler/escrever memória entre eles. Fundir operações elimina idas e voltas à memória.
  Custo: a compilação na primeira execução entra no tempo de parede (vanilla: 8,6 min de parede contra 6,0 min de
  treino, diferença que inclui também as 11 validações e os checkpoints). No Windows exigiu `triton-windows`.

## 8. Avaliação

- **Perplexidade** = `exp(loss média)`: "número efetivo de escolhas" por token. Depende do tokenizador.
- **Bits por byte** = soma das losses (nats) / (ln 2 × bytes do texto avaliado): normaliza pelo tamanho do texto
  em bytes, então permite comparar modelos com tokenizadores diferentes. ln 2 converte nats em bits.

## 9. Perguntas típicas (treine responder em voz alta)

1. Por que a máscara causal é triangular? (seção 3.1)
2. O que muda na contagem de parâmetros com weight tying? (−4.096.000; seção 3.3)
3. Por que top-p gera textos diferentes de top-k para o mesmo prompt? Top-k corta sempre os k mais prováveis;
   top-p corta pela massa acumulada, então o número de candidatos varia: distribuição concentrada → poucos
   candidatos; espalhada → muitos.
4. Por que o RoPE é aplicado em Q e K, mas não em V? (seção 5)
5. O que acontece com o MoE sem a loss de balanceamento? (seção 4 + resultado da extensão, seção de resultados)
6. Por que o torch.compile ajudou (ou não) nessa escala? (seção 7)
7. Diferença entre comparar o MoE por parâmetros ativos e por totais? (seção 4)
8. Por que `unscale_` antes do clipping? Por que dividir a loss pelo nº de micro-lotes?
9. Como o tokenizador segmenta uma palavra escolhida na hora? → rode
   `python src/tokenizador.py --segmentar "dá-lo"` (referência, BPEs próprios de 8k/16k/32k e gpt2; seção 2b).
10. O que é salvo no checkpoint e como a retomada sabe de onde continuar?
11. O que o GQA economiza e por que isso não aparece no tokens/s do treino? (seção 5b)
12. Por que rodar três sementes? O que significa "a diferença tem o mesmo sinal nas três sementes"?
    (Mesma semente = mesma ordem dos dados para todos os modelos → comparação pareada; se a diferença
    MoE − vanilla tiver o mesmo sinal nas três e for maior que o desvio entre sementes, não é ruído do treino.)

## 10. Exercícios de alteração ao vivo (pratique cada um)

| Pedido | Onde e como |
|---|---|
| Ativar weight tying | `GPTModel.__init__`, depois de criar `out_head`: `self.out_head.weight = self.tok_emb.weight` |
| Usar top-1 (Switch) no MoE | config: `"moe_top_k": 1` |
| Mudar nº de especialistas | config: `"moe_experts": 4` (e ajustar `moe_hidden` para manter ativos/totais) |
| Desligar a loss de balanceamento | config: `"moe_aux_coef": 0.0` |
| Trocar LayerNorm por RMSNorm | nova classe: `x / sqrt(mean(x²) + eps) * scale`, sem subtrair a média e sem `shift` |
| Mudar a base do RoPE | config: `"rope_base": 500000` |
| GQA com outro nº de cabeças de K/V | config: `"n_kv_heads": 2` (precisa dividir `n_heads`; 1 = MQA) |
| Tamanho do KV cache | `python -c "import sys; sys.path.insert(0,'src'); from model import kv_cache_bytes; print(kv_cache_bytes({'emb_dim':256,'n_heads':4,'n_layers':4,'n_kv_heads':2}, 256))"` |
| Mudar o warmup | config: `"warmup_frac": 0.1` |
| Rodar só 100 passos para testar | `python src/train.py --config configs/vanilla.json --max-steps 100 --run-name teste --fresh` |
| BPB de um texto | `python evaluate.py --checkpoint checkpoints/vanilla/final_model.pt --texto corpus/val.txt` |
| Ver a máscara causal | `python -c "import torch; print(torch.triu(torch.ones(5,5), diagonal=1))"` |

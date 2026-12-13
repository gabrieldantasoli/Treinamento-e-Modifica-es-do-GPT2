# Hipóteses (registradas antes dos resultados dos treinos)

Registradas em 05/12/2026, enquanto o treino 1 (vanilla) ainda rodava e antes de qualquer resultado dos
treinos 2–4. O commit deste arquivo no git serve de registro da data. O benchmark das otimizações
(`results/bench.csv`) já tinha rodado, então as expectativas sobre ele **não** estão aqui como hipóteses.

Configuração comum: GPT-2 do livro reduzido (4 camadas, 4 cabeças, d = 256, contexto 256, vocabulário 16k),
1 época (1.675 passos × 64 × 256 = 27,4M tokens), semente 123, mesmo cronograma de LR, mesma ordem dos dados.

**H1 — MoE com os mesmos parâmetros ativos (treino 2).** Com o mesmo custo por token que o vanilla
(top-2 de 8 especialistas com oculta 512 = FFN de 1024) e 4× mais parâmetros no FFN (17,7M totais × 11,4M),
o MoE chega a uma loss de validação **menor** que a do vanilla no mesmo orçamento de tokens.
Esperamos um ganho pequeno (da ordem de centésimos de nat), porque o FFN é só ~28% dos parâmetros e o
treino é curto. Custo esperado: throughput menor (roteamento e laço sobre especialistas) e mais memória.

**H2 — MoE com os mesmos parâmetros totais (treino 3).** Com o mesmo número total de parâmetros, mas só
1/4 do FFN ativo por token (oculta 128 por especialista; 9,8M ativos), o MoE fica **igual ou pior** que o
vanilla em loss. Isto é: com o total fixo, o MoE não melhora a qualidade; ele troca qualidade por menos
computação por token.

**H3 — Balanceamento de carga.** Com a loss auxiliar do Switch Transformer (coeficiente 0,01), a utilização
dos especialistas fica perto da uniforme (sem colapso) durante todo o treino.

**H4 — O que os especialistas aprendem.** A especialização é mais por **tipo de token** (pontuação,
números, palavras funcionais, pedaços de palavra, citações) do que por **área** (centro acadêmico):
a informação mútua entre especialista e categoria de token é maior que entre especialista e centro.
Motivo: o roteador decide token a token, a partir da representação local.

**H5 — RoPE (treino 4).** No contexto de treino (256), o RoPE chega a uma loss de validação **ligeiramente
menor** que o embedding posicional aprendido. Avaliado em 512 e 1024, o RoPE roda (o vanilla não tem como),
mas a loss **piora** nas posições além de 256, porque essas distâncias relativas nunca foram vistas no treino.

**H6 — Sem a loss de balanceamento (extensão, se houver tempo).** Sem a loss auxiliar, o roteamento
concentra tokens em poucos especialistas (colapso parcial), e a loss de validação fica igual ou pior.

## Acréscimo (05/12/2026, ~10h45, antes de qualquer treino das extensões)

Registrado depois do treino vanilla e com o MoE-ativos em andamento, mas antes de rodar GQA, MQA, o MoE sem
balanceamento e as sementes extras.

**H7 — Grouped-Query Attention (extensão, 2ª modificação).** Com 2 cabeças de K/V para 4 de Q (GQA) ou 1 (MQA),
a loss de validação fica **igual ou um pouco pior** que a do vanilla (perda menor que a diferença MoE × denso),
o throughput de treino quase não muda (a atenção é pequena perto do FFN e da camada de saída de 16k neste modelo),
e o ganho real é o cache de K/V na geração: 2× menor no GQA e 4× menor no MQA (cálculo analítico).

**Sementes.** As diferenças entre modelos só serão chamadas de reais se tiverem o mesmo sinal nas três sementes
(123, 124, 125) e forem maiores que o desvio entre sementes do mesmo modelo.

## Análise post hoc (05/12/2026, ~11h20, depois dos 4 treinos principais)

**Não é hipótese pré-registrada**: surgiu depois de ver o resultado do RoPE (loss 0,37 menor que a do vanilla,
muito mais que o "ligeiramente" da H5). No vanilla treinado, as linhas do embedding posicional ainda têm norma
média ≈ 12,9 (a inicialização N(0, 1) do `nn.Embedding`, usada no livro, dá ≈ 16) e posições vizinhas têm cosseno
≈ 0,01: o embedding posicional continua parecido com ruído aleatório do mesmo tamanho do embedding de token.
**Pergunta:** quanto da vantagem do RoPE vem dessa inicialização? **Teste:** vanilla com o embedding posicional
inicializado com desvio 0,01 (como no GPT-2 original), todo o resto igual (`configs/vanilla_pos_init.json`).
Se a loss cair para perto da do RoPE, a vantagem vem principalmente da inicialização; se ficar perto da do
vanilla, vem da codificação relativa.

Cautela já assumida: cada configuração roda uma vez, com a mesma semente. Diferenças de loss menores
que a variação entre sementes não serão tratadas como conclusivas.

**Resultado (05/12/2026, 13h05).** `vanilla_pos_init` terminou com loss de validação 4,481 (BPB 1,292), 0,140 abaixo
do vanilla (4,621) e 0,226 acima do RoPE (4,254). O embedding posicional termina com norma média 0,96 (o de token tem
14,7). Leitura: a inicialização explica cerca de 38% da vantagem do RoPE; o resto fica com a codificação por rotação.
Uma semente só: a diferença de 0,140 é 10 vezes o desvio do vanilla entre sementes (0,014), mas não passou pelo
critério de três sementes.

**Correção (05/12/2026, ~20h30).** A norma média do embedding de token citada acima (14,7) é a do `vanilla_pos_init`;
no vanilla ela é 14,8. Os números do diagnóstico agora saem de `results/diagnostico_pos_emb.json`
(`python src/diagnostico_pos_emb.py`): vanilla com pos_emb de norma 12,91, cosseno 0,014 entre vizinhas e tok_emb 14,82;
vanilla_pos_init com pos_emb de norma 0,96, cosseno 0,78 e tok_emb 14,66.

## Acréscimo (13/12/2026, antes de treinar os tokenizadores próprios e os modelos do estudo)

**Estudo de tokenizador e de vocabulário (extensão opcional do enunciado).** Objetivo: cumprir "treinar um tokenizador
subword para português e medir seu efeito na modelagem". BPEs próprios em nível de byte com 8k, 16k e 32k tokens,
treinados só no `train.txt` com a biblioteca `tokenizers`, na configuração do tokenizador de referência
(`src/tokenizador.py`). Um vanilla por vocabulário, com o mesmo orçamento de tokens do vanilla (1.675 passos × 64 × 256
= 27,4M tokens), semente 123 e o mesmo cronograma (`configs/vocab_*.json`). A comparação usa o BPB de validação,
porque a loss por token não é comparável entre vocabulários. Os modelos principais continuam com o tokenizador de
referência, como pede a trilha da pós.

**H8 — Tokenizador e vocabulário.** (a) O BPE próprio de 16k reproduz o de referência: fertilidade de cerca de
1,37 token por palavra no treino e quase todo o vocabulário em comum. (b) O gpt2 do tiktoken, treinado em inglês,
fragmenta mais o português (fertilidade acima de 1,8), sobretudo palavras com acento. (c) Com o mesmo orçamento de
tokens, o BPB de validação muda pouco entre 8k, 16k e 32k (diferenças menores que 0,03), sem vantagem clara do
maior vocabulário: com 32k cada token cobre mais texto, mas os tokens a mais são raros e recebem poucos exemplos
num modelo de d = 256. Uma semente: diferenças pequenas não serão tratadas como conclusivas.

**Resultado da H8 (13/12/2026, ~17h10).** (a) **Confirmada, e mais forte que o previsto:** o BPE próprio de 16k saiu
idêntico ao de referência (mesmos tokens, ids e merges; o `tokenizer.json` é igual byte a byte). Por isso o vanilla já
é o ponto de 16k e o treino `vocab_16k` não foi feito. Os vocabulários são aninhados: o de 8k é o começo do de 16k, e o
de 32k contém o de 16k. (b) **Confirmada:** fertilidade de 2,43 tokens por palavra com o gpt2 do tiktoken, contra 1,37
com o nosso de 16k (1,51 com 8k; 1,29 com 32k); o gpt2 parte palavras acentuadas (`␣an · á · l · ise`).
(c) **Refutada:** com o mesmo orçamento de tokens, o BPB de validação cai com o vocabulário: 1,374 (8k), 1,333 (16k) e
1,306 (32k), com a mesma ordem em todas as validações. As diferenças para o 16k (+0,041 e −0,027) valem 10 e 7 vezes o
desvio do BPB do vanilla entre sementes (0,004), mas cada vocabulário rodou com uma semente. Parte do efeito vem de o
mesmo número de tokens cobrir mais texto com vocabulário maior (0,91, 1,00 e 1,06 época) e de os embeddings crescerem
(7,3M, 11,4M e 19,6M parâmetros, com os mesmos 3,16M fora dos embeddings). No mesmo tempo de treino do vanilla (362 s),
o 32k ainda estava em 1,453: a camada de saída de 32 mil classes e o micro-lote de 16 (exigido pela GPU de 4 GB) o
deixam 2× mais lento. Números em `results/tokenizador.md` e `results/vocabulario.md`.

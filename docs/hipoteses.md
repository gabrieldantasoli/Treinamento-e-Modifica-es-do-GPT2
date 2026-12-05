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

Cautela já assumida: cada configuração roda uma vez, com a mesma semente. Diferenças de loss menores
que a variação entre sementes não serão tratadas como conclusivas.

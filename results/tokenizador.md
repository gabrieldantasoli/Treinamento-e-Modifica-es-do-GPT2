# Tokenizadores: fertilidade e segmentação

Gerado por `python src/tokenizador.py --analisar`. Fertilidade = tokens por palavra (palavra = trecho entre espaços; 19.992.559 palavras no treino e 1.146.783 na validação). Os BPEs próprios foram treinados só no `train.txt`.

| Tokenizador | Vocabulário | Fertilidade (treino) | Fertilidade (validação) | Tokens no treino | Vocabulário em comum com a referência |
|---|---|---|---|---|---|
| referência 16k | 16.000 | 1,372 | 1,373 | 27,4M | — |
| próprio 8k | 8.000 | 1,512 | 1,512 | 30,2M | 50,0% |
| próprio 16k | 16.000 | 1,372 | 1,373 | 27,4M | 100,0% |
| próprio 32k | 32.000 | 1,290 | 1,292 | 25,8M | 100,0% |
| gpt2 (tiktoken) | 50.257 | 2,425 | 2,429 | 48,5M | — |

## Segmentação (palavra precedida de espaço, como no texto corrido; ␣ = espaço, \xNN = byte solto)

| Grupo | Palavra | referência 16k | próprio 8k | próprio 16k | próprio 32k | gpt2 (tiktoken) |
|---|---|---|---|---|---|---|
| acentos | ação | `␣ação` | `␣ação` | `␣ação` | `␣ação` | `␣a · ç · ão` |
| acentos | informação | `␣informação` | `␣informação` | `␣informação` | `␣informação` | `␣inform · a · ç · ão` |
| acentos | análise | `␣análise` | `␣análise` | `␣análise` | `␣análise` | `␣an · á · l · ise` |
| acentos | científico | `␣científico` | `␣científico` | `␣científico` | `␣científico` | `␣c · ient · í · f · ico` |
| clíticos | dá-lo | `␣dá · - · lo` | `␣dá · - · lo` | `␣dá · - · lo` | `␣dá · - · lo` | `␣d · á · - · lo` |
| clíticos | fazê-lo | `␣faz · ê · - · lo` | `␣faz · ê · - · lo` | `␣faz · ê · - · lo` | `␣fazê · - · lo` | `␣f · az · ê · - · lo` |
| clíticos | utilizá-la | `␣utilizá · - · la` | `␣utiliz · á · - · la` | `␣utilizá · - · la` | `␣utilizá · - · la` | `␣util · iz · á · - · la` |
| clíticos | encontram-se | `␣encontram · - · se` | `␣encontram · - · se` | `␣encontram · - · se` | `␣encontram · - · se` | `␣enc · ont · ram · - · se` |
| conjugações | analisar | `␣analisar` | `␣analisar` | `␣analisar` | `␣analisar` | `␣anal · is · ar` |
| conjugações | analisamos | `␣analisamos` | `␣analis · amos` | `␣analisamos` | `␣analisamos` | `␣anal · is · am · os` |
| conjugações | analisaram | `␣analis · aram` | `␣analis · aram` | `␣analis · aram` | `␣analisaram` | `␣anal · is · aram` |
| conjugações | analisaria | `␣analis · aria` | `␣analis · aria` | `␣analis · aria` | `␣analis · aria` | `␣anal · is · aria` |

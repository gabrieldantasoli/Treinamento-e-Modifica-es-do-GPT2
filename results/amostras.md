# Amostras geradas para os 3 prompts fixos

Geradas pelo `train.py` ao fim de cada treino (semente 123), com o checkpoint final, 60 tokens novos:
decodificação gulosa (temperatura 0) e amostrada (temperatura 0,8, top-k 50, top-p 0,95).
Fonte: o campo `amostras` de `logs/<run>/summary.json` (este arquivo é gerado por `src/graficos.py`).

## Vanilla (denso) (`vanilla`)

**Prompt:** Nos últimos anos,

- *gulosa:* Nos últimos anos, o que se refere à sua importância, a partir de uma pesquisa bibliográfica, a partir de uma pesquisa bibliográfica, que se refere à pesquisa, a pesquisa, a partir da pesquisa, a pesquisa, a pesquisa bibliográfica, a partir da pesquisa, a pesquisa, a pesquisa, a pesquisa bibliográfica, a pesquisa
- *amostrada (T = 0,8, top-k 50, top-p 0,95):* Nos últimos anos, a capacidade de se tornar mais importante. Na tentativa de contribuir para a tomada de decisão, a gestão de estratégias e da gestão da energia solar é realizada por meio da gestão urbana, a fim de minimizar os processos de qualidade, e, a redução da tecnologia. A água tem a

**Prompt:** Este trabalho tem como objetivo

- *gulosa:* Este trabalho tem como objetivo geral analisar a importância da pesquisa, a partir da pesquisa, a pesquisa bibliográfica, a pesquisa, a partir da pesquisa, a pesquisa bibliográfica, a pesquisa bibliográfica, a partir da pesquisa bibliográfica, a pesquisa bibliográfica, a pesquisa bibliográfica, a pesquisa bibliográfica e a pesquisa, a pesquisa, a pesquisa, a
- *amostrada (T = 0,8, top-k 50, top-p 0,95):* Este trabalho tem como objetivo a compreensão sobre o desenvolvimento do assunto. Na quarta seção, os impactos ambientais e a pesquisa são: • Identificar o tema do trabalho realizado em três capítulos. No Capítulo 3 são apresentadas as considerações finais, e as considerações finais. No capítulo 5 apresenta-se a

**Prompt:** No contexto brasileiro,

- *gulosa:* No contexto brasileiro, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a pesquisa bibliográfica, a pesquisa bibliográfica, a partir da pesquisa, a partir da pesquisa, a pesquisa, a partir da pesquisa, a pesquisa, a pesquisa bibliográfica, a pesquisa
- *amostrada (T = 0,8, top-k 50, top-p 0,95):* No contexto brasileiro, a gestão e a sociedade, e que no processo de gestão, se refere a qualidade de pessoas, mas também de forma adequada (ANDRADE et al., 2021). A gestão urbana brasileira vem sendo considerada como uma doença importante, pois as demandas, a necessidade de proporcionar o consumo de água, a

## MoE-ativos (`moe_ativos`)

**Prompt:** Nos últimos anos,

- *gulosa:* Nos últimos anos, o que se refere à saúde da saúde, a saúde e a saúde, a saúde e a saúde, a saúde e a saúde, a saúde, a saúde e a saúde, a saúde e a saúde, a saúde e a saúde, a saúde, a saúde e a saúde, a saúde,
- *amostrada (T = 0,8, top-k 50, top-p 0,95):* Nos últimos anos, a busca de realizar a qualidade e a qualidade ambiental. As comunidades de saúde e a qualidade das atividades farmacológicas, principalmente na prevenção da doença, por sua vez, por exemplo, a exemplo da família, por exemplo, com relação a necessidade de novas doenças cardiovasculares. A água tem sido

**Prompt:** Este trabalho tem como objetivo

- *gulosa:* Este trabalho tem como objetivo geral analisar a temática da pesquisa, a partir da pesquisa, a pesquisa bibliográfica, a pesquisa, a pesquisa bibliográfica, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa bibliográfica, a partir da pesquisa, a partir da pesquisa bibliográfica, a partir da pesquisa,
- *amostrada (T = 0,8, top-k 50, top-p 0,95):* Este trabalho tem como objetivo a compreensão sobre o tema, e que o leitor está organizado em questão, pois segundo momento, de modo a leitura e compreensão da sala de aula, por fim, em particular, a formação acadêmica na escola, por fim, com o debate, a leitura, a partir de uma discussão teórica, a

**Prompt:** No contexto brasileiro,

- *gulosa:* No contexto brasileiro, a partir da análise dos dados coletados, a partir da análise dos dados coletados. No segundo capítulo, apresentamos a análise dos dados coletados, a análise dos dados coletados, a partir da análise dos dados, a partir da análise dos dados coletados. No capítulo, apresentamos as considerações finais,
- *amostrada (T = 0,8, top-k 50, top-p 0,95):* No contexto brasileiro, a presente pesquisa se propõe à questão dos objetivos propostos. E um estudo comparativo de estudo de campo:  Identificar o tema do trabalho em campo e discussão deste estudo.  No capítulo 2 é apresentada a análise da análise, a partir do estudo de uma pesquisa bibliográfica, análise

## MoE-totais (`moe_totais`)

**Prompt:** Nos últimos anos,

- *gulosa:* Nos últimos anos, o que se refere à sua vida, a partir de uma sociedade, a partir de uma sociedade, a partir de uma reflexão sobre a sociedade, a partir da história, a partir da história, a partir da história, a partir da história, a partir da história da história, a partir da história
- *amostrada (T = 0,8, top-k 50, top-p 0,95):* Nos últimos anos, a sua origem e a partir da criação da escrita. E os conceitos de escrita da pesquisa, o que se trata da pesquisa da análise, por fim, em particular, intitulado “Para responder as concepções de ensino-aprendizagem, as práticas pedagógicas e experiências do contexto educacional” (2007, p

**Prompt:** Este trabalho tem como objetivo

- *gulosa:* Este trabalho tem como objetivo geral analisar a importância da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa bibliográfica, a partir da pesquisa, a partir da pesquisa, a pesquisa, a partir da pesquisa, a partir da pesquisa
- *amostrada (T = 0,8, top-k 50, top-p 0,95):* Este trabalho tem como objetivo verificar a fundamentação teórica e o assunto dos alunos com a aprendizagem, que vem tendo em vista a pesquisa, como objeto de pesquisa, o que é necessário para o ensino de aprendizagem. Para responder as concepções de ensino-aprendizagem, utilizamos, a leitura, com as concepções de aulas, assim,

**Prompt:** No contexto brasileiro,

- *gulosa:* No contexto brasileiro, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a pesquisa bibliográfica, a partir da pesquisa, a pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da
- *amostrada (T = 0,8, top-k 50, top-p 0,95):* No contexto brasileiro, a educação básica e a qualidade do setor, por exemplo, com o objetivo de atender a segurança de ações e de vida. A maioria das empresas em todo o consumo de ações, a saúde mental, por exemplo, com relação a necessidade de novas demandas do serviço de saúde (SEDES

## RoPE (`rope`)

**Prompt:** Nos últimos anos,

- *gulosa:* Nos últimos anos, o que se torna mais importante para o desenvolvimento de novas tecnologias, pois a utilização de tecnologias de software é um dos métodos que se torna mais eficiente, pois, a utilização de ferramentas de software é um dos métodos que se torna mais eficiente, pois, a utilização de software é um dos métodos que se
- *amostrada (T = 0,8, top-k 50, top-p 0,95):* Nos últimos anos, a capacidade de realizar a qualidade do serviço no serviço de manutenção, que vem aumentando consideravelmente a segurança de ações e empresas, e conseqüentemente o seu desenvolvimento, por sua vez, está sendo discutida a necessidade de minimizar a escassez de recursos, pois as empresas podem ser mais adequadas. A água tem uma

**Prompt:** Este trabalho tem como objetivo

- *gulosa:* Este trabalho tem como objetivo geral analisar o tema, a partir da análise dos dados coletados, a fim de contribuir para a compreensão do tema. 1.2 Objetivos O objetivo geral deste trabalho é analisar a importância da pesquisa e a justificativa do trabalho, a partir da análise dos dados coletados, a fim de contribuir
- *amostrada (T = 0,8, top-k 50, top-p 0,95):* Este trabalho tem como objetivo a apresentação e a percepção dos direitos dos cidadãos com a comunidade escolar. 1.2 Objetivos • Identificar os aspectos metodológicos da presente pesquisa, em seguida, a fundamentação teórica, a justificativa do presente estudo, bem como, as considerações finais e os temas abordados.

**Prompt:** No contexto brasileiro,

- *gulosa:* No contexto brasileiro, a partir da década de 1980, a cidade de Campina Grande, a cidade de Campina Grande, a cidade de Campina Grande, a cidade de Campina Grande, a cidade de Campina Grande, a cidade de Campina Grande, a cidade de Campina Grande, que foi de grande importância para a cidade de Campina Grande
- *amostrada (T = 0,8, top-k 50, top-p 0,95):* No contexto brasileiro, a Paraíba está localizada na cidade e que no Estado do Rio Paraíba. O segundo capítulo, intitulado: “Programa da União da Paraíba”, “O terceiro capítulo está dividido em cinco capítulos. No capítulo 2, trata­se da análise histórica e da relação entre o tema e o modelo de

## MoE-ativos sem loss aux. (`moe_sem_balanceamento`)

**Prompt:** Nos últimos anos,

- *gulosa:* Nos últimos anos, o que se refere à saúde, a partir de uma doença, a partir de uma doença crônica, a partir de uma doença crônica, a partir de uma doença crônica, a exemplo de um indivíduo que não é um dos mais de vida, mas também, mas também, a mulher, a mulher,
- *amostrada (T = 0,8, top-k 50, top-p 0,95):* Nos últimos anos, a educação básica se reflete pela escola. Na tentativa de contribuir para a promoção de uma pesquisa qualitativa e que se possa refletir o seu campo, por fim, em consonância com a formação acadêmica na escola, por apresentar uma abordagem baseada em sala de aula, com as competências e as práticas pedagógicas.

**Prompt:** Este trabalho tem como objetivo

- *gulosa:* Este trabalho tem como objetivo geral analisar a importância da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da
- *amostrada (T = 0,8, top-k 50, top-p 0,95):* Este trabalho tem como objetivo a compreensão da leitura e, e que o leitor é o objeto de pesquisa, onde será apresentada, para responder a análise da construção de três capítulos, por fim, em seguida: “A pesquisa: o percurso metodológico é uma abordagem baseada em estudos acerca dos estudos sobre as concepções de literatura, as referências

**Prompt:** No contexto brasileiro,

- *gulosa:* No contexto brasileiro, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa,
- *amostrada (T = 0,8, top-k 50, top-p 0,95):* No contexto brasileiro, a presente pesquisa se propõe à pesquisa bibliográfica, por meio da avaliação da pesquisa, onde será apresentada a justificativa: • Analisar o tema do trabalho em campo e discussão sobre as ações adotadas no processo de ensino-aprendizagem; • Identificar a compreensão da relação entre o professor na formação da pesquisa

## GQA (2 cab. K/V) (`gqa`)

**Prompt:** Nos últimos anos,

- *gulosa:* Nos últimos anos, o que se refere à sua vida, mas também a sua vida, a partir de uma vez que a mulher é um dos mais variados anos. A sociedade, a mulher é um dos mais variados, que se encontra em um mundo, mas também, a mulher, a mulher é um espaço
- *amostrada (T = 0,8, top-k 50, top-p 0,95):* Nos últimos anos, a sua origem e a qualidade e a quantidade de uma maior quantidade de um produto, sendo a grande parte do tempo, principalmente na geração da energia, por sua grande importância para o ambiente, a água residuária, por exemplo, com o desenvolvimento de uma energia com alto teor de umidade (SEDES

**Prompt:** Este trabalho tem como objetivo

- *gulosa:* Este trabalho tem como objetivo geral analisar a importância da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a pesquisa, a pesquisa, a pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa
- *amostrada (T = 0,8, top-k 50, top-p 0,95):* Este trabalho tem como objetivo a compreensão da ferramenta para o desenvolvimento dos alunos com a aprendizagem, que os alunos apresentam como a pesquisa de conclusão de professores e aprendizagem, da disciplina, por fim, em realizar uma área de aprendizagem na escola, por fim, com o desenvolvimento de uma leitura, com as competências e as práticas pedagógicas.

**Prompt:** No contexto brasileiro,

- *gulosa:* No contexto brasileiro, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a pesquisa, a partir
- *amostrada (T = 0,8, top-k 50, top-p 0,95):* No contexto brasileiro, a partir da Educação Infantil, e dos alunos com a educação básica. O segundo capítulo, intitulado: “Programa da História da Educação Básica”, em três capítulos, na área, a partir do percurso metodológico, é apresentada, pois, apresenta a necessidade do trabalho. No terceiro capítulo, apresentaremos

## MQA (1 cab. K/V) (`mqa`)

**Prompt:** Nos últimos anos,

- *gulosa:* Nos últimos anos, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a pesquisa bibliográfica, a
- *amostrada (T = 0,8, top-k 50, top-p 0,95):* Nos últimos anos, a sua origem se restringe à demanda dos serviços com a manutenção das indústrias de energia elétrica e da energia elétrica. A construção de uma técnica pode acarretar em três capítulos. No capítulo, a análise de dados é apresentada uma revisão bibliográfica da análise, a partir do método de aplicação de pesquisa, análise

**Prompt:** Este trabalho tem como objetivo

- *gulosa:* Este trabalho tem como objetivo geral, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a pesquisa bibliográfica, a fim de analisar a pesquisa, a pesquisa bibliográfica, a pesquisa bibliográfica, a pesquisa bibliográfica,
- *amostrada (T = 0,8, top-k 50, top-p 0,95):* Este trabalho tem como objetivo a compreensão dos alunos a partir da pesquisa, por exemplo, a partir das atividades desenvolvidas e a pesquisa de Ensino Fundamental, no que o aluno é necessário para o ensino em aprendizagem de ensino-aprendizagem. Nesse contexto, é necessário conhecer, a leitura, com as concepções de aulas, as dificuldades

**Prompt:** No contexto brasileiro,

- *gulosa:* No contexto brasileiro, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa, a pesquisa bibliográfica, a
- *amostrada (T = 0,8, top-k 50, top-p 0,95):* No contexto brasileiro, a educação básica se propõe à questão dos alunos com a criança, que vem sendo alvo de pessoas, mas também como forma, o que envolve o trabalho e o acesso à aprendizagem. Para que o presente estudo é uma abordagem qualitativa que, uma vez que o autor é uma discussão acerca da análise

## Vanilla, pos. init 0,01 (`vanilla_pos_init`)

**Prompt:** Nos últimos anos,

- *gulosa:* Nos últimos anos, a partir de um dos principais fatores que influenciam a qualidade de vida dos indivíduos. A pesquisa foi realizada por meio de uma pesquisa bibliográfica, que foi realizada uma pesquisa bibliográfica, que foi realizada uma pesquisa bibliográfica, que foi realizada uma pesquisa bibliográfica, que foi realizada uma pesquisa bibliográfica, que foi realizada
- *amostrada (T = 0,8, top-k 50, top-p 0,95):* Nos últimos anos, a capacidade de realizar a qualidade do conhecimento no processo de ensino, que vem tendo em vista a qualidade de vida dos professores, sendo cada vez mais, por sua vez mais, mas, a educação na escola, por um ambiente profissional, pois, faz parte da necessidade de que esses indivíduos é cada vez

**Prompt:** Este trabalho tem como objetivo

- *gulosa:* Este trabalho tem como objetivo analisar a pesquisa, a pesquisa bibliográfica, a pesquisa bibliográfica, a pesquisa bibliográfica, a pesquisa bibliográfica, a pesquisa bibliográfica, a pesquisa, a pesquisa bibliográfica, a pesquisa, a pesquisa bibliográfica, a pesquisa, a pesquisa bibliográfica, a partir da pesquisa, a partir da pesquisa, a partir da pesquisa,
- *amostrada (T = 0,8, top-k 50, top-p 0,95):* Este trabalho tem como objetivo a compreensão sobre o desenvolvimento do assunto. Na quarta seção, apresenta-se uma discussão sobre a metodologia de pesquisa. Por fim, o trabalho é dividido em capítulos. No capítulo, a justificativa deste capítulo, é uma revisão bibliográfica e análise, a análise do trabalho. No capítulo, mostra a

**Prompt:** No contexto brasileiro,

- *gulosa:* No contexto brasileiro, a partir de um dos principais fatores que influenciam a qualidade de vida dos indivíduos. A pesquisa foi realizada uma pesquisa bibliográfica sobre a temática, que se refere à pesquisa, a pesquisa, a pesquisa, a pesquisa, a pesquisa bibliográfica e a pesquisa, a pesquisa, a pesquisa bibliográfica, a pesquisa
- *amostrada (T = 0,8, top-k 50, top-p 0,95):* No contexto brasileiro, a Paraíba está concentrada a partir da pesquisa no Brasil, que se refere à pesquisa, como a pesquisa, o município de São Francisco, da Paraíba, por fim, em relação aos objetivos, a fim de responder à importância da pesquisa, a seguir, a seguir, apresentamos o referencial teórico, assim como

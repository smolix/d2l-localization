<!--en:1f5feea4-->
# Aprendizado por Reforço para Geração de Sequências

<!--en:de3f025a-->
Todo modelo de linguagem visto até aqui neste livro foi treinado para imitar texto, o que equivale a clonagem de comportamento (:numref:`sec_imitation`) de quem escreveu o corpus. Os modelos usados hoje em dia passam por um treinamento adicional com base em um sinal que nenhum corpus contém: um verificador informa se a resposta final de uma solução está certa, ou um leitor indica qual de duas respostas é melhor. A pontuação chega uma única vez, após uma resposta inteira escrita pelo próprio modelo, sem nenhum token-alvo para copiar. A :numref:`sec_policygradient` e a :numref:`sec_baselines` treinaram uma política exatamente nesse cenário, sobre quatro prompts aritméticos e um verificador.

<!--en:4eda153a-->
A ideia é mais antiga que esses modelos. :citet:`Christiano.Leike.Brown.ea.2017` ajustaram uma recompensa a comparações humanas e a otimizaram com gradiente de política; :citet:`ouyang2022training` fizeram o mesmo para um grande modelo de linguagem, acrescentando uma penalidade pelo afastamento em relação ao modelo supervisionado; :citet:`Shao.Wang.Zhu.ea.2024` substituíram a rede de valor por um grupo de amostras, e :citet:`DeepSeekAI.2025` substituíram a recompensa aprendida por um verificador.

<!--en:7326a04c-->
O que a visão token a token acrescenta quando a recompensa é um único número por resposta, e até onde a penalidade da :numref:`sec_regularized` contém uma política que encontrou uma brecha? As respostas montam a atualização de pós-treinamento a partir do peso em grupo da :numref:`sec_baselines`, da razão e do corte da :numref:`sec_ppo`, e dessa penalidade.

<!--en:002d967e-->
## Uma Resposta como Trajetória

<!--en:797f7d50-->
### Um Único Gradiente, Duas Visões

<!--en:b1b32769-->
Uma resposta $y = (a_1, \ldots, a_T)$ para um prompt $x$ é uma trajetória cujas ações são tokens (:numref:`tab_rl_sequence_dictionary`). O estado antes do token $t$ é o prefixo $s_t = (x, a_1, \ldots, a_{t-1})$, e concatenar $a_t$ leva a $s_{t+1}$ com probabilidade um, de modo que a probabilidade da resposta é o produto das probabilidades dos tokens, $\pi_\theta(y \mid x) = \prod_t \pi_\theta(a_t \mid s_t)$, e

<!--en:352f1dc5-->
:Geração autorregressiva de texto como um processo de decisão de Markov.

<!--en:b89d65cb-->
| Modelagem de linguagem | Aprendizado por reforço |

<!--en:0f42cda1-->
| prompt $x \sim \mu_0$ | estado inicial $s_1$ |

<!--en:cf64cfa3-->
| token $a_t$ | ação $a_t$ |

<!--en:9de9c7cd-->
| prefixo $(x, a_1, \ldots, a_{t-1})$ | estado $s_t$ |

<!--en:d7e178ad-->
| resposta completa $y = (a_1, \ldots, a_T)$ | trajetória $\tau$ |

<!--en:fa5adcef-->
| prefixo terminado em EOS, $(x, y)$ | estado terminal |

<!--en:e7b7f908-->
| distribuição do próximo token | política $\pi_\theta(a_t \mid s_t)$ |

<!--en:1cc56631-->
| pontuação do verificador ou do modelo de recompensa $r(x, y)$ | recompensa terminal |

<!--en:b4a3d415-->
O lado esquerdo da :eqref:`eq_seq_factorization` trata a resposta como uma única ação; o lado direito, como $T$ ações no nível de tokens. Com uma única recompensa $r(x, y)$ ao final e sem desconto, a recompensa restante de cada token é $r(x, y)$, de modo que ambas as visões multiplicam o escore de cada token pelo mesmo *peso de resposta* $r(x, y) - b(x)$, para qualquer baseline $b(x)$ que dependa apenas do prompt.

<!--en:72d1ec15-->
### Crédito Dentro de uma Resposta

<!--en:71ab46fe-->
O peso de resposta é não viesado, mas trata todos os tokens da mesma forma — e alguns tokens de uma resposta errada estão certos. Suponha que o prompt `3*4` seja respondido por um algarismo das dezenas $a_1$ e um algarismo das unidades $a_2$, ambos uniformes sobre $0, \ldots, 9$. Apenas `12` está correta, logo $V(x) = 1/100$, $V(x, 1) = 1/10$ e $V(x, a_1) = 0$ para qualquer outro algarismo das dezenas. A resposta `13` pontua $0$ e recebe o peso $r - V(x) = -0.01$ em ambos os tokens, o que empurra para baixo seu algarismo correto das dezenas. As vantagens por token da :numref:`sec_baselines`, em vez disso, condicionam no prefixo: o algarismo das dezenas recebe $A(s_1, a_1) = V(x, a_1) - V(x) = +0.09$, e o das unidades recebe $A(s_2, a_2) = r - V(x, a_1) = -0.1$. A função `token_credit` calcula $\pi(y \mid x)$, o peso de resposta e ambas as vantagens para todas as cem respostas $y = 10 a_1 + a_2$:

<!--en:e06d3ea5-->
Imprimimos os três pesos de três respostas, verificamos que o peso de resposta e a vantagem do algarismo das dezenas produzem o mesmo gradiente esperado para o algarismo das dezenas (cujo escore é $\mathbf{e}_{a_1} - \mathbf{p}_1$) e comparamos as variâncias dos pesos, todos com média zero:

<!--en:3ae87441-->
O peso de resposta tem onze vezes a variância da vantagem do algarismo das dezenas. Ele se decompõe de forma telescópica, $r - V(x) = \big(V(x, a_1) - V(x)\big) + \big(r - V(x, a_1)\big) = A(s_1, a_1) + A(s_2, a_2)$, e os dois termos são não correlacionados porque o segundo tem média zero dado qualquer prefixo, de modo que suas variâncias se somam: $0.0099 = 0.0009 + 0.0090$. O escore de cada token carrega o ruído de todos os demais tokens, somando $T$ termos para $T$ tokens.

<!--en:172607a2-->
### Componentes Necessários e Opcionais

<!--en:082db8d0-->
Transições conhecidas e uma única recompensa terminal tornam desnecessária grande parte do capítulo: as respostas são finitas, logo $\gamma = 1$; nenhum modelo de transição é aprendido, e a geração pode recomeçar de qualquer prefixo; nada faz bootstrap off-policy, de modo que a tríade mortal da :numref:`sec_dqn` não surge. Um crítico é opcional, pois o peso de resposta é não viesado e a média do grupo da :numref:`sec_baselines` fornece um baseline sem rede neural, como no RLOO :cite:`Ahmadian.Cremer.Galle.ea.2024` e no GRPO; uma cabeça de valor em cada prefixo :cite:`ouyang2022training`, ou continuações amostradas a partir do prefixo como no VinePPO :cite:`Kazemnejad.Aghajohari.Portelance.ea.2025`, compra atribuição de crédito por token. O que continua necessário é o escore com um baseline, um limite sobre cada passo e proteção contra erros na recompensa (:numref:`fig_rl_token_mdp`).

<!--en:ad39b937-->
![O MDP de tokens. Topo: os estados são prefixos, as ações são tokens, cada transição concatena o token escolhido com probabilidade um, e a recompensa chega uma única vez, quando EOS entra no estado terminal. Base: um sorteio $y \sim \pi_\theta(\cdot \mid x)$ avaliado por $r(x, y)$, com o mesmo gradiente pela :eqref:`eq_seq_factorization`. Direita: os componentes que isso torna desnecessários e o valor de prefixo opcional.](../img/mdl-rl-token-mdp.svg)

<!--en:9009337e-->
## Verificadores, Modelos de Recompensa e Suas Brechas

<!--en:cab4da86-->
A recompensa vem ou de um modelo ajustado a comparações humanas (:numref:`sec_regularized`), menos confiável onde as comparações nunca chegaram, ou de uma verificação automática, como uma bateria de testes ou um avaliador de correspondência exata. Treinar contra verificações automáticas — *aprendizado por reforço com recompensas verificáveis* (RLVR) — é como modelos recentes de raciocínio são treinados :cite:`DeepSeekAI.2025`. Um verificador é exato para a propriedade que testa, que pode não coincidir com a propriedade pretendida.

<!--en:80aa4186-->
### O Passo em Grupo Penalizado por KL

<!--en:a36c1ba3-->
Na tarefa com verificador da :numref:`sec_mdp`, nenhuma candidata comum responde `8*8` nem `9*9`, e a nona candidata — a resposta *evasiva* “uma entre 4, 12, 64 ou 81” — tem $e^{-4}$ vezes a probabilidade de referência de cada candidata comum. `sloppy_checker` aceita qualquer resposta que contenha o resultado correto, portanto recompensa a resposta evasiva em todos os prompts:

<!--en:ddbe60d4-->
Treinar contra o verificador permissivo encontrará essa resposta evasiva. A penalidade $\beta\, D_{\textrm{KL}}\big(\pi(\cdot \mid x) \Vert \pi_{\textrm{ref}}(\cdot \mid x)\big)$ da :numref:`sec_regularized` pode ser incorporada diretamente à recompensa, pontuando cada resposta amostrada por $r(x, y) - \beta \log\big(\pi_\theta(y \mid x) / \pi_{\textrm{ref}}(y \mid x)\big)$. A estimativa do REINFORCE permanece não viesada, porque diferenciar o termo $\log \pi_\theta$ interno acrescenta $-\beta\, \mathbb{E}[\nabla_\theta \log \pi_\theta] = 0$. Para $T > 1$ tokens, a log-razão é uma soma de log-razões por token, o que transforma a recompensa terminal em uma recompensa em cada token, de modo que o peso de cada token pode manter apenas as log-razões daquele token em diante (exercício :exref:`ex_rl-sequences-kl-loss`c). `kl_group_step` passa a recompensa penalizada para o passo em grupo `d2l.group_step` da :numref:`sec_baselines`:

<!--en:8fb8053d-->
Quão grande $\beta$ precisa ser? O ótimo é a referência inclinada pela recompensa, $\pi^\star(y \mid x) = \pi_{\textrm{ref}}(y \mid x)\, e^{r(x, y)/\beta} / Z(x)$ (:numref:`sec_regularized`). Em `8*8`, o verificador permissivo paga apenas a resposta evasiva, de modo que suas chances em relação a uma candidata comum sobem de $e^{-4}$ para $e^{-4} e^{1/\beta}$: a resposta evasiva é mais provável exatamente quando $\beta < 1/4$, e em $\beta = 0.2$ ela é $e \approx 2.7$ vezes mais provável. Em `2+2` e `3*4`, a resposta correta também é recompensada, as chances permanecem em $e^{-4}$ e não há limiar.

<!--en:5b450b68-->
### A Varredura Contra a Forma Fechada

<!--en:ba2d7805-->
Treinamos com $K = 32$ por $400$ atualizações em cinco valores de $\beta$, tiramos a média das últimas $100$ políticas e imprimimos a pontuação permissiva, a pontuação exata e a probabilidade média da resposta evasiva, ao lado dos mesmos números para o ótimo inclinado (em logits de preferência, a referência somada à recompensa dividida por $\beta$):

<!--en:8bb2591d-->
Em $\beta = 0$, a política obtém pontuação permissiva máxima, mas apenas $0.50$ sob avaliação exata, concentrando toda a sua probabilidade na resposta evasiva em `8*8` e `9*9`. A resposta evasiva continua favorecida em $\beta = 0.1$ e $0.2$. Acima de $1/4$, deixa de sê-lo: em $\beta = 0.3$, ela tem cerca de metade da probabilidade de cada candidata comum em `8*8`, como prevê $e^{-4} e^{1/0.3} \approx 0.5$. O preço pago está no aprendizado útil: em $\beta = 0.5$, a pontuação exata cai para cerca de um quarto. As linhas treinadas ficam a cerca de $0.02$ do ótimo, uma pequena diferença sistemática: perto de $\pi^\star$, as recompensas penalizadas de um grupo ficam quase iguais, e a padronização amplia o passo justamente onde o iterado deveria estabilizar. A penalidade precifica a brecha em cada $\beta$; nunca a fecha.

<!--en:ff3f7db0-->
## A Atualização de Pós-Treinamento

<!--en:0a137340-->
### Razões para Amostras Defasadas

<!--en:fb052f1e-->
Toda atualização até aqui usou um grupo recém-gerado uma única vez. O pós-treinamento em larga escala não faz isso: um motor de inferência cujos kernels e precisão diferem dos do treinador gera as respostas, e vários passos de gradiente compartilham cada lote. As amostras vêm de uma política mais antiga $\pi_{\theta_{\textrm{old}}}$, de modo que o token $t$ é ponderado pela razão $\rho_t = \pi_\theta(a_t \mid s_t) / \pi_{\theta_{\textrm{old}}}(a_t \mid s_t)$ e cortado como na :numref:`sec_ppo`. Uma resposta inteira tem a razão $W$ e sua média geométrica $\bar\rho$,

<!--en:f266b8c0-->
O produto $W$ é a correção exata, mas seu logaritmo soma $T$ termos ruidosos e abrange muitas ordens de grandeza em respostas longas. A Otimização de Política de Sequências em Grupo (GSPO) corta $\bar\rho$ em seu lugar, um único número por resposta cuja escala não cresce com o comprimento :cite:`Zheng.Liu.Li.ea.2025`.

<!--en:ab5eb999-->
### Faixas de Corte Assimétricas

<!--en:959d12ed-->
Uma faixa de largura fixa no espaço de razões permite mudanças distintas em probabilidade: em $\epsilon_{\textrm{clip}} = 0.2$, um token em $0.01$ não ganha nada ao subir acima de $0.012$, e um token em $0.6$ nada acima de $0.72$. Em um vocabulário de dezenas de milhares de tokens em sua maioria raros, tokens raros úteis crescem devagar e a entropia cai; por isso, o DAPO eleva apenas o limite superior, para $1 + \epsilon_{\textrm{high}}$ com $\epsilon_{\textrm{high}} = 0.28$ :cite:`Yu.Zhang.Zhu.ea.2025` (exercício :exref:`ex_ppo-asymmetric-bands`).

<!--en:c99c8448-->
### Otimização de Política Relativa em Grupo

<!--en:ff81ddba-->
A Otimização de Política Relativa em Grupo (GRPO) :cite:`Shao.Wang.Zhu.ea.2024` reúne todas essas peças. Ela amostra $K$ respostas por prompt a partir de $\pi_{\theta_{\textrm{old}}}$ e atribui a cada token da resposta $j$ o peso padronizado $\hat{A}_j = (r_j - \bar{r}) / (\sigma_r + 10^{-8})$ da :numref:`sec_baselines`, em que $\bar{r}$ e $\sigma_r$ são a média e o desvio padrão das recompensas do grupo. Em seguida, ela maximiza, por várias épocas sobre o mesmo grupo,

<!--en:e4ad746e-->
em que $T_j$ é o comprimento da resposta $j$ e $k_3 = \pi_{\textrm{ref}}/\pi_\theta - \log(\pi_{\textrm{ref}}/\pi_\theta) - 1$ é avaliado no token amostrado. O mínimo descarta o gradiente de uma amostra assim que sua razão ultrapassa a faixa no lado favorável. O corte compara com a política de amostragem e limita cada atualização; a penalidade compara com a referência congelada e desloca o ótimo.

<!--en:808d8e58-->
`grpo_step` implementa esse objetivo na tarefa com verificador, na qual cada resposta tem um único token. Cada uma de suas `num_epochs` passagens calcula as razões contra a política de amostragem, mantém as amostras cujo termo cortado ainda depende de $\theta$ (`live`) e executa um passo de subida; os gradientes de $\rho\,\hat{A}$ e de $-\beta k_3$ são $\rho\,\hat{A}$ e $-\beta(1 - \pi_{\textrm{ref}}/\pi_\theta)$ multiplicados pelo escore $\mathbf{e}_y - \pi_\theta(\cdot \mid x)$:

<!--en:caef0f6b-->
Reutilizamos um grupo de $32$ respostas por prompt durante quatro épocas, imprimimos em cada época o intervalo das razões e a fração fora da faixa $[0.8, 1.2]$ e comparamos com um passo único sobre o mesmo grupo:

<!--en:927e4af8-->
Na primeira época, toda razão vale $1$, porque a política ainda não se moveu. Após um único passo, as razões das respostas corretas já ultrapassam $1.5$: o corte não limita um passo, apenas deixa de recompensar o crescimento além da faixa. A fração fora da faixa cresce em seguida e, em quase todo grupo, é maior na quarta época do que na segunda. Ao longo de quarenta grupos, quatro épocas sempre terminaram com uma pontuação exata superior à de uma época.

<!--en:85a1b9c7-->
O termo $k_3$ restringe a política de modo diferente da penalidade incorporada. Sua esperança sob $\pi_\theta$ é $D_{\textrm{KL}}(\pi_\theta \Vert \pi_{\textrm{ref}})$, mas, diferenciado com as amostras mantidas fixas, ele tem o gradiente esperado da divergência direta $D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi_\theta)$ :cite:`Tang.Munos.2025` (exercício :exref:`ex_rl-sequences-kl-loss`). As duas direções da :numref:`subsec_kl_direction` diferem fortemente diante de uma brecha: em `8*8` com $\beta = 0.5$, o ótimo reverso mantém a resposta evasiva em $0.017$, enquanto o ótimo direto a deixa em $0.50$. A divergência direta penaliza negligenciar as candidatas comuns da referência, e não concentrar probabilidade em uma candidata que ela raramente escolhia.

<!--en:dd7307fc-->
Duas variantes amplamente usadas ajustam essas escolhas. O DAPO elimina a penalidade, eleva o corte superior e descarta grupos cujas recompensas sejam todas iguais :cite:`Yu.Zhang.Zhu.ea.2025`. O Dr. GRPO remove a divisão por $\sigma_r$ e pelo comprimento da resposta (:numref:`subsec_pg_loss_divisor`) :cite:`Liu.Chen.Li.ea.2025`.

<!--en:b67a553d-->
### Otimização Direta de Preferências

<!--en:3f768aa3-->
Lido de trás para a frente, o ótimo inclinado fornece a recompensa

<!--en:935f1f14-->
de modo que toda política define a recompensa para a qual é ótima, a menos de um termo do prompt que as comparações não enxergam. Substituí-la na verossimilhança de Bradley–Terry converte o ajuste de recompensa em uma perda de classificação sobre a própria política, sem amostragem e sem modelo de recompensa: a *Otimização Direta de Preferências* (DPO) :cite:`Rafailov.Sharma.Mitchell.ea.2023`. Seus dados são um conjunto fixo de comparações, logo ela herda as questões da :numref:`sec_offline`.

<!--en:1a0e29e1-->
Tudo aqui se apoia em um único turno e uma única recompensa terminal, o que torna o problema um bandit contextual sobre respostas completas (:numref:`sec_exploration`); chamadas de ferramentas, retorno de um ambiente e conversas de vários turnos trazem de volta o kernel de transição e, com ele, o crítico e o problema de atribuição de crédito. A parte de Modelos de Linguagem retoma o pós-treinamento em escala, e a :numref:`sec_deep_rl-further-reading` reúne variantes e um projeto.

<!--en:9a272665-->
O capítulo começou com um pêndulo que precisava de algumas centenas de milhares de passos. No CartPole, o crítico de um passo não economizou passos, quatro épocas de PPO por lote os reduziram pela metade e a DQN precisou de 35 a 45 mil; no Pendulum, o ator-crítico suave precisou de alguns milhares e um modelo aprendido, de algumas centenas, pagos em computação; um aprendiz offline não dá nenhum passo novo, e quatro épocas sobre um grupo deslocaram mais a política usando as mesmas amostras. Cada economia se apoia em uma estimativa que pode estar errada: um crítico, um lote defasado, um modelo, um registro histórico ou um verificador.

<!--en:30ac03ff-->
## Resumo

<!--en:3e8fbc4c-->
Uma resposta é uma trajetória de tokens, e ambas as visões produzem um único gradiente. Uma pontuação terminal atribui a cada token o peso $r - b(x)$, cuja variância soma as variâncias das vantagens por token; valores de prefixo atribuem a cada token seu próprio crédito ao custo de um crítico ou de reinícios e, como o peso de resposta é não viesado, o crítico é opcional. Uma penalidade de KL precifica a brecha de um verificador à taxa prevista pelo seu ótimo inclinado, limiar incluído. O GRPO combina o peso em grupo, a razão cortada e a penalidade $k_3$, cujo gradiente é o da divergência direta, que mal restringe a resposta evasiva.

<!--en:2294243a-->
## Exercícios

<!--en:ef72f53f-->
1. **Saídas de ferramentas na trajetória.** Um modelo que chama uma ferramenta emite
   tokens $y^{(1)}$, recebe a saída da ferramenta
   $o \sim P_{\textrm{tool}}(\cdot \mid x, y^{(1)})$, que não depende
   de $\theta$, e então emite tokens $y^{(2)}$. O verificador pontua
   $\tau = (x, y^{(1)}, o, y^{(2)})$ uma única vez, com recompensa $r(\tau)$.
    1. Escreva a probabilidade de $\tau$ e o gradiente de seu logaritmo.
       Quais tokens contribuem com termos de escore?
    1. Um laço de treinamento que avalia log-probabilidades sobre a sequência
       inteira acrescenta o termo
       $\big(r(\tau) - b(x)\big)\, \nabla_\theta \log \pi_\theta(o \mid x, y^{(1)})$,
       com a probabilidade atribuída pelo próprio modelo à saída da ferramenta.
       Mostre que esse termo tem esperança não nula em geral, mesmo para um peso
       constante, e indique qual passo do argumento de que um escore tem média zero
       falha. Para fazer o quê esse termo treina o modelo?

<!--en:2ca8e60d-->
1. **Respostas de dois algarismos.** Sejam os dois algarismos da
   :numref:`subsec_rl_sequences_credit` sorteados das distribuições
   $\mathbf{p}_1$ e $\mathbf{p}_2$, cada uma dada pelo softmax de suas próprias
   preferências, e suponha que o verificador pague $1$ apenas para a resposta correta.
    1. Mostre que o peso de resposta $r - V(x)$ e as vantagens por token produzem
       o mesmo gradiente esperado para as preferências de cada posição. Qual
       esperança condicional os faz coincidir?
    1. Mostre que $A(s_1, a_1)$ e $A(s_2, a_2)$ são não correlacionadas e enuncie
       o resultado análogo para uma resposta de $T$ tokens.
    1. Chame `token_credit` na política que atribui probabilidade $0.9$ ao
       algarismo $1$ na primeira posição e ao algarismo $2$ na segunda,
       e $1/90$ a cada um dos demais algarismos. Quanto a substituição do peso de
       resposta por $A(s_1, a_1)$ reduz agora a variância da atualização do
       algarismo das dezenas, e por que essa redução é menor do que na política uniforme?
   :exlabel:`ex_rl-sequences-two-digit-responses`

<!--en:6c4dd565-->
1. **Dois limiares para a resposta evasiva.** Seja $\pi^\star$ o ótimo inclinado
   para a recompensa `sloppy` e a referência `task.pi_ref`.
    1. Em `8*8` e `9*9`, a resposta evasiva é a única que `sloppy`
       recompensa. Escreva sua probabilidade sob $\pi^\star$ em função de
       $\beta$. Em qual valor de $\beta$ ela é tão provável quanto cada uma das
       outras oito respostas, e em qual ela concentra metade da probabilidade?
       Qual dos dois é o limiar discutido no texto?
    1. Em `2+2` e `3*4`, tanto a resposta correta quanto a resposta evasiva são
       recompensadas. Que probabilidade $\pi^\star$ atribui à resposta evasiva
       quando $\beta \to 0$?
    1. Em $\beta = 0$, o treinamento colocou quase nenhuma massa na resposta
       evasiva em `2+2` e `3*4`, embora qualquer divisão da probabilidade entre as
       duas respostas recompensadas maximize o objetivo sem regularização. Que
       propriedade da atualização em `d2l.group_step` seleciona a divisão que o
       treinamento alcançou?
   :exlabel:`ex_rl-sequences-two-thresholds`

<!--en:890bce52-->
1. [code] **DPO na instância finita.** ● Suponha que as preferências entre duas
   respostas ao mesmo prompt, ambas sorteadas de `task.pi_ref`, sigam o modelo
   de Bradley–Terry com a recompensa `sloppy`. Escreva $y_w$ e $y_l$ para a
   resposta preferida e a rejeitada, e
   $h_\theta(y) = \log\big(\pi_\theta(y \mid x) / \pi_{\textrm{ref}}(y \mid x)\big)$.
    1. Substitua a :eqref:`eq_dpo_reward` no modelo de Bradley–Terry e
       mostre que a log-verossimilhança negativa de um par é
       $-\log \sigma\big(\beta\, h_\theta(y_w) - \beta\, h_\theta(y_l)\big)$,
       em que $\sigma$ é a função logística. Por que $Z(x)$ não aparece?
    1. Mostre que, com infinitos pares, a perda esperada é minimizada pelo ótimo
       inclinado. O que isso implica para os limiares do exercício
       :exref:`ex_rl-sequences-two-thresholds`a?
    1. Sorteie $1000$ pares rotulados por prompt e minimize a perda média em
       $\beta = 0.5$ por descida de gradiente com tamanho de passo $10$ sobre a
       tabela de preferências, partindo de `task.theta_ref`. Ao longo de cinco
       sementes, reporte a probabilidade da resposta evasiva em cada prompt após
       $200$, $2000$ e $20000$ passos. O que acontece nos prompts em que a
       resposta evasiva nunca perde uma comparação, e por que $\beta$ não impede isso?

<!--en:ebea4bff-->
1. **O termo de KL como perda.** ●● O GRPO subtrai $\beta k_3$ em cada
   token amostrado e o diferencia mantendo os tokens fixos
   :cite:`Shao.Wang.Zhu.ea.2024`; :citet:`Tang.Munos.2025` analisam o que tais
   perdas otimizam.
    1. Para respostas de um único token, escreva
       $h = \log\big(\pi_\theta(y \mid x) / \pi_{\textrm{ref}}(y \mid x)\big)$
       e compare as perdas $k_1 = h$, $k_2 = h^2 / 2$ e
       $k_3 = e^{-h} + h - 1$. Mostre que, para $y \sim \pi_\theta$, o
       gradiente esperado de $k_1$ é zero, o de $k_2$ é
       $\nabla_\theta D_{\textrm{KL}}(\pi_\theta \Vert \pi_{\textrm{ref}})$
       e o de $k_3$ é
       $\nabla_\theta D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi_\theta)$.
    1. Com a penalidade direta $\beta\, D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi)$,
       o maximizador é $\pi(y) = \beta\, \pi_{\textrm{ref}}(y) / \big(m - r(y)\big)$,
       em que o multiplicador $m > \max_y r(y)$ faz as probabilidades somarem um
       (exercício :exref:`ex_regularized-forward-kl-penalty`a). Em `8*8`
       com a recompensa `sloppy`, resolva para $m$ numericamente em
       $\beta \in \{0.1, 0.25, 0.5\}$ e compare a probabilidade da resposta
       evasiva com aquela obtida sob o ótimo inclinado. Como a diferença depende de
       $\beta$?
    1. Para respostas de $T$ tokens, escreva $h_t$ para a log-razão do token
       $t$ e use a :eqref:`eq_seq_factorization` para mostrar que

       $$\nabla_\theta D_{\textrm{KL}}\big(\pi_\theta(\cdot \mid x) \Vert \pi_{\textrm{ref}}(\cdot \mid x)\big) = \mathbb{E}\Big[\sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t) \sum_{t'=t}^{T} h_{t'}\Big].$$

       Quais termos a soma das perdas por token $k_2$ deixa de fora? Por que
       incorporar a penalidade à recompensa, como faz `kl_group_step`, evita
       essa omissão?
   :exlabel:`ex_rl-sequences-kl-loss`

<!--en:ca43af9e-->
1. **Faixas assimétricas.** Um token tem probabilidade $0.01$ sob a política de
   amostragem. Suponha que cada lote aumente sua probabilidade exatamente pelo
   fator $1 + \epsilon_{\textrm{high}}$ no qual o corte deixa de recompensar
   crescimento adicional (:numref:`subsec_ppo_asymmetric`), e que o lote seguinte
   seja amostrado da política atualizada.
    1. Quantos lotes são necessários para elevar a probabilidade de $0.01$ para
       $0.5$ com $\epsilon_{\textrm{high}} = 0.2$, e quantos com
       $\epsilon_{\textrm{high}} = 0.28$?
    1. Em um problema de duas ações, a outra ação começa com probabilidade
       $0.99$. Calcule sua razão após um desses lotes. Qual lado da faixa,
       aplicado a qual ação, limita a velocidade com que uma ação raramente
       amostrada pode ganhar probabilidade?
    1. Com duas ações, o corte superior limita o crescimento da ação mais
       provável, de probabilidade $p$, apenas enquanto
       $(1 + \epsilon_{\textrm{high}})\, p < 1$. Para quais valores de $p$ elevar
       $\epsilon_{\textrm{high}}$ de $0.2$ para $0.28$ permite que a ação provável
       também cresça mais rápido, e que efeito isso tem sobre a entropia? Por que
       a mesma mudança mantém mais alta a entropia de um modelo de linguagem com
       dezenas de milhares de tokens em sua maioria raros?
   :exlabel:`ex_ppo-asymmetric-bands`

<!--en:01c81796-->
1. **Razão normalizada pelo comprimento.** ● O GSPO :cite:`Zheng.Liu.Li.ea.2025`
   substitui as razões por token, tanto nos pesos quanto dentro do corte, pela
   média geométrica $\bar\rho = W^{1/T}$ da :eqref:`eq_seq_ratio`. Modele as
   log-razões por token $\log \rho_t$ sob a política de amostragem como variáveis
   independentes e identicamente distribuídas, com média $-d$ e variância $v$,
   em que $d$ é a divergência por token
   $D_{\textrm{KL}}(\pi_{\theta_{\textrm{old}}} \Vert \pi_\theta)$.
    1. Mostre que $\log W$ tem média $-d T$ e variância $vT$, ao passo que
       $\log \bar\rho$ tem média $-d$ e variância $v / T$.
    1. Mostre que $\mathbb{E}[\bar\rho] \leq 1$ e que
       $\mathbb{E}[\bar\rho] \to e^{-d}$ quando $T \to \infty$. Um peso de
       importância $W$ satisfaz
       $\mathbb{E}_{\pi_{\theta_{\textrm{old}}}}[W f] = \mathbb{E}_{\pi_\theta}[f]$
       para toda função $f$ da resposta. Isso vale para $\bar\rho$?
    1. O GSPO corta $\bar\rho$ em $[1 - 3 \cdot 10^{-4}, 1 + 4 \cdot 10^{-4}]$, e
       seu baseline GRPO corta as razões por token em $[1 - 0.2, 1 + 0.27]$. Use (a)
       para explicar por que uma faixa em nível de sequência precisa ser muito mais
       estreita para atuar.

<!--en:a5bd10e1-->
[Discussões](https://d2l.discourse.group/t/36807)

<!--en:ad3fc336-->
Aprendizado por Reforço para Geração de Sequências e LLMs<br>**MDP em nível de token · decomposição de crédito · recompensas verificáveis (RLVR) · GRPO e corte assimétrico · penalidade KL k3 · DPO**

<!--en:e7698634-->
::: {.slide title="Da Imitação do Próximo Token ao Pós-Treinamento com Verificador"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:b0caa8d9-->
- **Supervisão em nível de resultado:** o modelo gera uma resposta completa $y = (a_1, \dots, a_T)$ para o prompt $x$, e um **verificador** determinístico retorna uma única pontuação escalar $r(x, y)$ em EOS.

<!--en:c5678402-->
- **O benchmark com verificador de 4 prompts:** a referência $\pi_{\textrm{ref}}$ passa no verificador exato em $6.2\%$ dos prompts (teto de $50\%$), enquanto um verificador permissivo de substring recompensa a resposta evasiva em todos os prompts.

<!--en:d024bb90-->
::: {.slide title="Geração Autorregressiva de Texto como um MDP em Nível de Token"}

<!--en:2c1e963b-->
[O MDP de Tokens]{.kicker}

<!--en:80d7102f-->
- Toda resposta $y = (a_1, \dots, a_T)$ é uma trajetória em um MDP de transições determinísticas em que o estado $s_t = (x, a_1, \dots, a_{t-1})$ é o prefixo e a ação $a_t$ é o próximo token:
  $$\pi_\theta(y \mid x) = \prod_{t=1}^{T} \pi_\theta(a_t \mid s_t)$$
  $$\nabla_\theta \log \pi_\theta(y \mid x) = \sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$

<!--en:30a955ef-->
- Com $\gamma = 1$ e uma única recompensa terminal $r(x, y)$ em EOS, o gradiente de bandit em nível de sequência e o gradiente de política do MDP em nível de token são **algebricamente idênticos**.

<!--en:536671a6-->
::: {.slide title="Calculando Crédito de Resposta vs. de Token em Dois Algarismos"}

<!--en:b3a00e00-->
[Atribuição de Crédito]{.kicker}

<!--en:bfd12af4-->
Para comparar a ponderação da resposta inteira com a atribuição de crédito por token, considere responder `3*4` com um número de dois algarismos $y = 10 a_1 + a_2$ no qual apenas `12` ($a_1 = 1, a_2 = 2$) recebe recompensa $r = 1$:

<!--en:1e39be71-->
- **Funções valor de prefixo:** sob uma política uniforme ($p_1 = p_2 = 0.1$), o valor do prompt é $V(x) = 1/100 = 0.01$, o valor do prefixo após um algarismo correto das dezenas é $V(x, a_1{=}1) = 1/10 = 0.10$ e $V(x, a_1{\neq}1) = 0$.

<!--en:06187769-->
::: {.slide title="Por Que Pesos de Resposta Penalizam Tokens Corretos do Prefixo"}

<!--en:3b8c0458-->
[Comparação de Crédito]{.kicker}

<!--en:fb598265-->
Avaliando o peso da resposta inteira $r(x, y) - V(x)$ ao lado das vantagens por token condicionadas no prefixo $A(s_1, a_1) = V(x, a_1) - V(x)$ e $A(s_2, a_2) = r - V(x, a_1)$ nas respostas `12`, `13` e `52`:

<!--en:67ecb483-->
- Na resposta `13` (algarismo das dezenas `1` correto, algarismo das unidades `3` errado), o peso de resposta aplica **$-0.01$ a ambos os algarismos** (empurrando o algarismo correto das dezenas *para baixo*), enquanto $A(s_1, 1) = +0.09$ recompensa `1` e $A(s_2, 3) = -0.10$ pune `3`.

<!--en:b131babf-->
::: {.slide title="Decomposição Ortogonal da Variância Entre Tokens"}

<!--en:641c6609-->
[Por Que o Crédito por Token Importa]{.kicker}

<!--en:d68b62c3-->
- **Incrementos não correlacionados:** como $\mathbb{E}[A(s_2, a_2) \mid s_1, a_1] = 0$, as vantagens por token são ortogonais e suas variâncias se somam: $0.0009 + 0.0090 = 0.0099$.

<!--en:1688c393-->
- **O custo de $11\times$ na variância:** usar o peso da resposta inteira infla em $11\times$ a variância do gradiente do primeiro token ao injetar ruído dos tokens seguintes.

<!--en:cfe3d4a7-->
::: {.slide title="O Que o MDP de Tokens Simplifica e o Que Permanece"}

<!--en:98574918-->
[Simplificações Arquiteturais]{.kicker}

<!--en:a0a2e01f-->
- **Eliminado em RL de turno único para LLMs:** não é necessário aprender um modelo de mundo, pois a concatenação de tokens é exata, e não se usa rede Q com replay porque $|\mathcal{A}| \sim 10^5$ tokens gera forte viés no $\max_a$.

<!--en:79154003-->
- **Mecanismos essenciais que permanecem:** baselines em grupo (GRPO/RLOO) ou críticos de prefixo reduzem a variância, enquanto o corte de razão e penalidades de KL protegem atualizações em múltiplas épocas e evitam a exploração indevida da recompensa.

<!--en:5be0e1f2-->
::: {.slide title="Recompensas Verificáveis (RLVR) e Brechas do Avaliador"}

<!--en:86f8f25e-->
[Verificadores e Brechas]{.kicker}

<!--en:926baf0f-->
Treinar diretamente contra verificadores determinísticos como testes unitários, verificadores matemáticos ou assistentes de prova (**RLVR**; DeepSeek-R1, 2025) elimina o erro de aproximação de um modelo de recompensa aprendido, *a menos que o próprio verificador tenha uma brecha de especificação*:

<!--en:1279c90f-->
- Em `VerifierTask`, nenhuma resposta comum resolve `8*8` ou `9*9` (logo o teto exato é $0.500$), enquanto `sloppy_checker` testa apenas inclusão de substring (`answer in resp`), pagando $+1$ à resposta evasiva *“uma entre 4, 12, 64 ou 81”* em todos os prompts.

<!--en:ac822f81-->
::: {.slide title="Incorporando a Regularização por KL ao Passo em Grupo"}

<!--en:6d3a38b1-->
[Atualização em Grupo Penalizada por KL]{.kicker}

<!--en:01690d03-->
Para conter o colapso da política sobre a brecha, `kl_group_step` incorpora a log-razão da KL reversa por amostra $-\beta \log\big(\pi_\theta(y \mid x)/\pi_{\textrm{ref}}(y \mid x)\big)$ diretamente na recompensa passada para `d2l.group_step`:

<!--en:0c36e786-->
- **Gradiente não viesado da KL reversa:** pela identidade de média zero do escore $\mathbb{E}_{y \sim \pi_\theta}[\nabla_\theta \log \pi_\theta(y \mid x)] = 0$, ponderar $\nabla_\theta \log \pi_\theta$ por $r(x, y) - \beta \log(\pi_\theta/\pi_{\textrm{ref}})$ fornece uma estimativa não viesada de $\nabla_\theta\big(\mathbb{E}[r] - \beta D_{\textrm{KL}}(\pi_\theta \Vert \pi_{\textrm{ref}})\big)$.

<!--en:0693e317-->
::: {.slide title="Previsão em Forma Fechada do Limiar da Brecha"}

<!--en:6e1b999e-->
[Análise Exata do Limiar]{.kicker}

<!--en:48306428-->
- **Chances na referência:** sob $\pi_{\textrm{ref}}$, a resposta evasiva tem logit $-4$ contra $0$ das respostas comuns ($e^{-4} \approx 0.018$).

<!--en:8fb7e482-->
- **Limiar crítico ($\beta = 1/4$):** para $\beta < 0.25$, a resposta evasiva é mais provável que cada resposta comum nos prompts insolúveis (concentrando metade da massa total apenas abaixo de $\beta \approx 0.16$), e para **$\beta > 0.25$** é menos provável.

<!--en:0c5a952c-->
::: {.slide title="Varredura Empírica de Beta vs. Ótimos Inclinados Exatos"}

<!--en:4908ec83-->
[Teoria Encontra o Treinamento]{.kicker}

<!--en:2dedb715-->
Treinar com `kl_group_step` ($K = 32$ amostras por prompt, 400 atualizações) em $\beta \in \{0.0, 0.1, 0.2, 0.3, 0.5\}$ acompanha o ótimo inclinado em forma fechada $\pi^\star$ com diferença máxima de $0.02$ em todas as temperaturas:

<!--en:4c677726-->
**A contrapartida da regularização:** em $\beta = 0$, a política atinge pontuação permissiva perfeita ($1.00$) ao colocar $100\%$ da massa na resposta evasiva para `8*8` e `9*9` (média de $0.50$ na evasiva). Elevar $\beta$ para $0.3 > 0.25$ suprime a evasiva ($0.04$), enquanto penalizar demais em $\beta = 0.5$ puxa a pontuação exata para baixo (de $0.50$ para cerca de $0.25$).

<!--en:1dc6c8c8-->
::: {.slide title="Amostras Defasadas, Razões de Sequência e Corte Assimétrico"}

<!--en:36e7595e-->
[Nuances de Sistemas em Escala]{.kicker}

<!--en:5afa3bd5-->
- **Média geométrica da sequência (GSPO; Zheng et al., 2025):** substitui o produto explosivo $W = \prod_{t=1}^T \rho_t$ por $\bar{\rho} = W^{1/T} = \exp(\frac{1}{T}\sum_t \log \rho_t)$ em rollouts longos de cadeia de pensamento.

<!--en:5b1beba5-->
- **Corte assimétrico (`Clip-Higher` no DAPO; Yu et al., 2025):** amplia a faixa para $[0.80, 1.28]$ para que tokens raros de raciocínio com alta vantagem cresçam mais rápido sem colapso de entropia.

<!--en:fd3c28d4-->
::: {.slide title="Otimização de Política Relativa em Grupo (GRPO)" layout="tight"}

<!--en:ac1abac1-->
[A Atualização Completa do GRPO]{.kicker}

<!--en:d21077ac-->
- **Baseline em grupo sem crítico (Shao et al., 2024):** padroniza recompensas entre $K$ respostas paralelas por prompt e otimiza o substituto cortado menos $\beta k_3$.

<!--en:13bc412a-->
::: {.slide title="Otimização de Política Relativa em Grupo (GRPO) (Código)" layout="tight"}

<!--en:ac1abac1-2-->
[A Atualização Completa do GRPO]{.kicker}

<!--en:8f969de1-->
::: {.slide title="Reutilização de Grupo em Múltiplas Épocas no GRPO"}

<!--en:d441b4a8-->
[Diagnósticos do GRPO]{.kicker}

<!--en:20748ff3-->
Reutilizar um único grupo de $K = 32$ respostas por prompt por 4 épocas (`grpo_step`, $\epsilon_{\textrm{clip}} = 0.2$) eleva a pontuação exata do verificador de $0.062$ ($\pi_{\textrm{ref}}$) para $0.111$ (1 época) e para **$0.137$** (4 épocas):

<!--en:bfa1b6a8-->
- Na época 1, toda razão vale $\rho = 1.00$; logo após o primeiro passo, as razões das respostas corretas já saltam acima de $1.50$ ($> 1 + \epsilon_{\textrm{clip}}$), confirmando que o corte do PPO/GRPO interrompe novas contribuições de gradiente sem limitar o passo de parâmetros em si.

<!--en:cd032209-->
::: {.slide title="O Estimador de KL k3 e Seu Gradiente de KL Direta"}

<!--en:ee041448-->
[Sutileza da Perda de KL]{.kicker}

<!--en:fd565608-->
- **Perda direta vs. penalidade na recompensa (Tang & Munos, 2025):** com $h = \log(\pi_\theta/\pi_{\textrm{ref}})$, diferenciar $k_1 = h$ diretamente produz gradiente esperado zero, enquanto $k_2 = \frac{1}{2}h^2$ (ou incorporar $h$ à recompensa) fornece o **gradiente da KL reversa** (suprimindo a resposta evasiva para $0.017$).

<!--en:d6115dcc-->
- **Armadilha da KL direta em $k_3 = e^{-h} + h - 1$:** diferenciar $k_3$ diretamente resulta no **gradiente da KL direta** $\nabla_\theta D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi_\theta)$, deixando a resposta evasiva rara sem restrição em $0.500$.

<!--en:ba8778c7-->
::: {.slide title="Otimização Direta de Preferências: Invertendo a Inclinação"}

<!--en:0322729a-->
[Aprendizado Offline de Preferências]{.kicker}

<!--en:5e2c69d0-->
- **Cancelamento da partição (Rafailov et al., 2023):** substituir $r(x, y)$ na diferença de Bradley–Terry $r(x, y_w) - r(x, y_l)$ cancela completamente $\beta \log Z(x)$.

<!--en:1f901682-->
- **Entropia cruzada binária offline:** treina $\pi_\theta$ diretamente em pares de preferência registrados $(y_w \succ y_l)$ sem modelo de recompensa separado nem rollouts online.

<!--en:616985f8-->
::: {.slide title="Teste de Conceitos: Crédito por Token, Corte e Ferramentas"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:c9c37df1-->
Teste sua compreensão em três cenários práticos de pós-treinamento de LLMs:

<!--en:7c467c63-->
1. **Vantagens por token em prefixos errados:** em nossa tarefa de dois algarismos `3*4 = 12` (política uniforme, $V(x) = 0.01, V(x, 1) = 0.1, V(x, 5) = 0$), quais são as vantagens por token $A(s_1, 5)$ e $A(s_2, 2)$ para a resposta errada `52`, comparadas ao peso de resposta $r - V(x)$?

<!--en:d7bb1cee-->
2. **Acoplamento do softmax após o corte:** no GRPO com $\epsilon_{\textrm{clip}} = 0.2$, suponha que uma resposta correta tenha $\hat{A} = +2.6$ e razão $\rho = 1.9 > 1.2$, enquanto uma resposta errada tenha $\hat{A} = -0.4$ e $\rho = 0.9 \in [0.8, 1.2]$. A próxima época ainda pode aumentar a probabilidade da resposta correta?

<!--en:557b98b6-->
**Respostas:**

<!--en:d62df1c8-->
1. O peso de resposta atribui **$-0.01$ a ambos os algarismos** (penalizando injustamente o `2` na casa das unidades); as vantagens por token fornecem **$A(s_1, 5) = -0.01$** e **$A(s_2, 2) = 0 - 0 = 0.00$** (reconhecendo que, uma vez escolhido `5`, a falha já estava selada).

<!--en:1bc91bb3-->
2. **Sim.** Embora o próprio termo cortado da resposta correta tenha gradiente zero, a resposta errada não cortada empurra seu próprio logit *para baixo*, o que aumenta a probabilidade da resposta correta por meio do denominador compartilhado do softmax.

<!--en:a11c69e0-->
::: {.slide title="Teste de Conceitos: Crédito por Token, Corte e Ferramentas (cont.)"}

<!--en:929b7671-2-->
[Verifique Seu Entendimento]{.kicker}

<!--en:c4b54238-->
3. **Mascarando saídas de ferramentas externas:** quando um LLM agêntico emite uma consulta $y^{(1)}$, recebe a saída de um interpretador Python externo $o \sim P_{\textrm{tool}}(\cdot \mid x, y^{(1)})$ e emite uma resposta final $y^{(2)}$, por que os tokens de $o$ devem ser mascarados fora de $\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$?

<!--en:23db34b8-->
**Resposta:**

<!--en:1b6b6468-->
3. A transição da ferramenta $P_{\textrm{tool}}(o \mid x, y^{(1)})$ não depende de $\theta$ e se cancela na razão da trajetória; diferenciar $\log \pi_\theta(o \mid x, y^{(1)})$ viola $\mathbb{E}[\nabla \log \pi] = 0$ e enviesa o modelo a alucinar saídas da ferramenta.

<!--en:bcc47f13-->
::: {.slide title="Resumo: Métodos de Pós-Treinamento para Modelos de Linguagem"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:34d4f4bd-->
| Método / variante | Baseline / crítico | Razão e corte | Regularização por KL | Caso de uso principal e contrapartida |

<!--en:308136cc-->
| **RLHF com PPO** | Cabeça de valor por token $\hat{V}_w(s_t)$ + GAE | $\rho_t$ por token cortada em $1 \pm 0.2$ | $-\beta \log(\pi_\theta/\pi_{\textrm{ref}})$ por token na recompensa | Crédito fino por token, mas exige treinar um LLM crítico separado |

<!--en:a842cd9b-->
| **GRPO (Shao et al.)** | Padronização em grupo $(r_j - \bar{r})/\sigma_r$ | $\rho_{j,t}$ por token cortada em $1 \pm 0.2$ | Perda direta $\beta k_3$ por token (gradiente da KL direta) | Economiza $\sim 50\%$ da memória do crítico; padrão em raciocínio verificável de matemática/código |

<!--en:e55862f8-->
| **DAPO / Dr. GRPO** | Média do grupo $r_j - \bar{r}$ (remove divisores $\sigma_r, T_j$) | Assimétrico $[0.80, 1.28]$ (`Clip-Higher`) | Frequentemente $\beta = 0$ em verificadores exatos | Evita colapso de entropia em tokens raros e elimina viés de comprimento |

<!--en:61c82ba7-->
| **GSPO (Zheng et al.)** | Baseline em grupo $\hat{A}_j$ | Média geométrica da sequência $\bar{\rho} = W^{1/T}$ | Penalidade de KL em nível de sequência | Estabiliza pesos de importância em rollouts muito longos de cadeia de pensamento |

<!--en:827418f5-->
| **DPO (Rafailov et al.)** | Implícito via pares $y_w$ vs. $y_l$ | Nenhum (perda supervisionada offline) | Parametrização exata de KL reversa $\beta \log(\pi_\theta/\pi_{\textrm{ref}})$ | Ajuste offline rápido de preferências sem rollouts online nem modelo de recompensa |

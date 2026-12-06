<!--en:a7514c01-->
# A Regra Delta

<!--en:8c450eec-->
As memórias matriciais aditivas da :numref:`sec_matrix-state` armazenam cada novo par somando $\mathbf{v}_t \mathbf{k}_t^\top$ ao que já está em $\mathbf{S}_{t-1}$. Isso funciona enquanto cada chave é associada uma única vez. Textos e códigos reais frequentemente *reassociam* chaves: um programa atribui `rate = 0.05` e mais adiante atualiza `rate = 0.07`; uma narrativa desloca um personagem de Paris para Roma. Sob escritas aditivas, consultar uma chave gravada duas vezes retorna a soma dos valores antigo e novo, e atualizações repetidas soterram o valor mais recente sob valores defasados. Como uma memória matricial de tamanho fixo pode sobrescrever o valor armazenado sob uma chave?

<!--en:dbcf1af4-->
A resposta é *ler antes de escrever*: calcular o que a memória prevê atualmente para $\mathbf{k}_t$ ($\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}\mathbf{k}_t$) e gravar apenas o erro de previsão $\beta_t(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$. Essa *regra delta* :cite:`Widrow.Hoff.1960,Schlag.Irie.Schmidhuber.2021` executa um passo online de descida de gradiente sobre a perda quadrática de recuperação $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ durante a passagem direta. A seguir, deduzimos a geometria projetiva da regra delta, medimos tanto seu ganho em reassociações quanto seu custo de erosão de sinal em chaves aleatórias vs. correlacionadas, a combinamos com decaimento escalar no `GatedDeltaNet` :cite:`Yang.Kautz.Hatamizadeh.2024` avaliado por resolução triangular em blocos :cite:`Yang.Wang.Zhang.ea.2024` e concluímos com uma visão unificada de memórias de sequência como resolvedores online de regressão.

<!--en:addf4128-->
## Escritas Aditivas

<!--en:eddc9cf6-->
### Uma Chave Escrita Duas Vezes

<!--en:a29e2b5a-->
Quantifiquemos primeiro como as escritas aditivas falham quando uma chave é reassociada. Se uma chave unitária $\mathbf{k}$ é gravada $R$ vezes com valores $\mathbf{v}^{(1)}, \ldots, \mathbf{v}^{(R)}$, uma memória aditiva retorna sua soma não ponderada:

<!--en:cff7d725-->
mais a interferência entre chaves $\sum_i (\mathbf{k}_i^\top \mathbf{k})\mathbf{v}_i$. Um decaimento escalar $a_t \in (0, 1)$ atenua valores antigos em relação aos mais recentes, mas amortece indiscriminadamente *todas* as chaves da mesma idade — apagando fatos gravados uma única vez tão rápido quanto os valores defasados de chaves reassociadas (Exercício :exref:`ex_dn-decay`).

<!--en:f3e9a211-->
Para isolar a reassociação da interferência entre chaves, `overwrite_recall` testa 8 chaves mutuamente ortonormais em $\mathbb{R}^{64}$, gravando cada chave $R \in \{1, 2, 4, 8\}$ vezes com valores sorteados de um dicionário unitário de 32 vetores e medindo com que frequência o vizinho mais próximo no dicionário para $\mathbf{S}\mathbf{k}$ coincide com o valor mais recente $\mathbf{v}^{(R)}$.

<!--en:b915f5a8-->
Mesmo sem nenhuma interferência entre as 8 chaves ortonormais em $\mathbb{R}^{64}$, a recuperação aditiva cai de $1.00$ em $R = 1$ para $0.51$ em $R = 2$ (um sorteio de moeda entre os dois valores somados) e $0.21$ em $R = 8$ (Exercício :exref:`ex_dn-order`).

<!--en:8acc7bc5-->
## Escritas como Passos de Gradiente

<!--en:bb340002-->
### A Regra Delta

<!--en:f57461fa-->
Para substituir o valor associado a $\mathbf{k}_t$ perturbando o mínimo possível as demais direções, medimos o erro quadrático de previsão da memória no par recebido $(\mathbf{k}_t, \mathbf{v}_t)$:

<!--en:1e62642d-->
e damos um passo de descida de gradiente $\mathbf{S}_t = \mathbf{S}_{t-1} - \beta_t \nabla_{\mathbf{S}} \ell_t(\mathbf{S}_{t-1})$ com tamanho de passo (*intensidade de escrita*) $\beta_t$:

<!--en:d9cace69-->
Essa é a *regra delta* :cite:`Widrow.Hoff.1960,Schlag.Irie.Schmidhuber.2021`: leia a previsão atual $\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}\mathbf{k}_t$ e some a correção de posto um $\beta_t(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$. Observe que esse passo de gradiente ocorre *dentro da passagem direta* a cada token, tanto no treinamento quanto na inferência. Para uma chave unitária $\|\mathbf{k}_t\| = 1$, consultar $\mathbf{k}_t$ imediatamente após a :eqref:`eq_dn-delta` retorna $\mathbf{S}_t \mathbf{k}_t = (1 - \beta_t)\hat{\mathbf{v}}_t + \beta_t \mathbf{v}_t$ — uma substituição exata quando $\beta_t = 1$ e uma combinação convexa quando $\beta_t \in (0, 1)$. (Em contrapartida, a escrita aditiva $\mathbf{v}_t \mathbf{k}_t^\top$ é um passo de subida de gradiente sobre o alinhamento linear $\mathbf{v}_t^\top \mathbf{S}\mathbf{k}_t$, o qual não possui ponto de saturação.)

<!--en:76991b4b-->
### A Transição

<!--en:1fe3a9c3-->
Fatorar $\mathbf{S}_{t-1}$ da :eqref:`eq_dn-delta` expõe a transição matricial aplicada à memória existente:

<!--en:32eb5d1a-->
Para uma chave unitária $\mathbf{k}_t$, a matriz simétrica $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ mantém fixo todo subespaço ortogonal a $\mathbf{k}_t$ (autovalor $1$) e reescala a direção $\mathbf{k}_t$ pelo autovalor $1 - \beta_t$ (:numref:`fig_dn-geometry`):

<!--en:a57359f2-->
- $\beta_t = 0$: identidade (nenhuma escrita);

<!--en:1f04d7b4-->
- $\beta_t \in (0, 1)$: contração parcial ao longo de $\mathbf{k}_t$;

<!--en:fe753b0e-->
- $\beta_t = 1$: projeção ortogonal $\mathbf{I} - \mathbf{k}_t \mathbf{k}_t^\top$, apagando por completo a componente em $\mathbf{k}_t$ antes de gravar $\mathbf{v}_t \mathbf{k}_t^\top$;

<!--en:e62cd025-->
- $\beta_t = 2$: reflexão de Householder $\mathbf{I} - 2\mathbf{k}_t \mathbf{k}_t^\top$ (autovalor $-1$), invertendo o sinal ao longo de $\mathbf{k}_t$.

<!--en:c79aec36-->
![A transição $\mathbf{I} - \beta\mathbf{k}\mathbf{k}^\top$ atuando sobre um vetor $\mathbf{s}$ no plano gerado por uma chave unitária $\mathbf{k}$ e uma direção ortogonal. A componente ao longo de $\mathbf{k}$ é multiplicada por $1 - \beta$: mantida em $\beta = 0$, reduzida pela metade em $\beta = 0.5$, removida em $\beta = 1$ e invertida em $\beta = 2$. A componente ortogonal permanece inalterada.](../img/mdl-modernrnn-delta-geometry.svg)

<!--en:aec4f32b-->
Duas consequências decorrem do autovalor $1 - \beta_t\|\mathbf{k}_t\|^2$:

<!--en:bcc7b4af-->
1. **Chaves de norma unitária evitam instabilidade:** com $\|\mathbf{k}_t\| = 1$ e $\beta_t \in [0, 2]$, todos os autovalores da transição permanecem em $[-1, 1]$, de modo que estados homogêneos da memória nunca explodem geometricamente.

<!--en:cbc20745-->
2. **Autovalores negativos viabilizam contagem módulo 2 (paridade):** quando $\beta_t \in [0, 1]$, todos os autovalores da transição são não negativos, o que em precisão finita não consegue rastrear paridade ao longo de sequências de comprimento arbitrário :cite:`Grazzi.Siems.Franke.ea.2025`. Estender $\beta_t$ até $2$ permite reflexões (autovalor $-1$) que alternam um estado armazenado a cada token contado, calculando a paridade exata em qualquer comprimento. A :numref:`subsec_dn-state-tracking` testa se uma camada treinada encontra essa solução.

<!--en:c0e1690e-->
### O Custo da Correção

<!--en:1d613e91-->
Em chaves ortonormais, $\beta_t = 1$ apaga valores defasados em chaves reassociadas sem tocar em nenhuma outra chave. O que acontece quando $n > d_k$ ou quando as chaves são vetores unitários aleatórios de modo que chaves distintas $\mathbf{k}_i$ e $\mathbf{k}_t$ apresentam sobreposição não nula $\mathbf{k}_t^\top \mathbf{k}_i$? Cada passo delta subsequente ao longo de $\mathbf{k}_t$ projeta para fora a componente em $\mathbf{k}_t$ de $\mathbf{v}_i \mathbf{k}_i^\top$, encolhendo o sinal armazenado da chave $i$ por $1 - (\mathbf{k}_t^\top \mathbf{k}_i)^2 \approx 1 - 1/d_k$ a cada passo — de modo que, após $m$ escritas posteriores, apenas $(1 - 1/d_k)^m \approx e^{-m/d_k}$ do sinal de um par antigo sobrevive.

<!--en:7e6fe857-->
Para ver quando o apagamento direcionado ajuda e quando prejudica, `delta_rule(beta)` implementa escritas delta online e `correction_cost` mede tanto o erro quadrático de leitura quanto a recuperação por vizinho mais próximo com largura $d = 64$ ao longo de múltiplas rodadas de escrita e correlações entre chaves:

<!--en:1441e30b-->
Comparamos quatro regras de memória (`additive`, `delta, β = 1`, `delta, β = 0.5` e `least squares` offline, na qual `np.linalg.lstsq` minimiza $\sum_{s} \|\mathbf{S}\mathbf{k}_s - \mathbf{v}_s\|^2$ sobre todos os pares simultaneamente) em três regimes: (1) 8 chaves ortonormais escritas 4 vezes cada, (2) $n \in \{32, 64, 128, 256\}$ chaves unitárias aleatórias independentes escritas uma vez e (3) 64 chaves correlacionadas ($\rho = 0.5$) escritas uma vez:

<!--en:d27535cd-->
A tabela evidencia a contrapartida da projeção online:

<!--en:9033da41-->
- **Reassociação (`8 orthonormal keys, 4 writes`):** `delta` atinge recuperação de $1.00$ tanto em $\beta = 1$ quanto em $\beta = 0.5$ (erro quadrático $0.00$ e $0.33$), ao passo que `additive` e `least squares` não ponderado tiram a média de todos os 4 valores associados a cada chave e alcançam apenas $0.28$.

<!--en:359c6209-->
- **Chaves correlacionadas (`64 keys, ρ = 0.5`):** como todas as chaves compartilham uma direção comum, `additive` empilha todos os valores sobre essa componente compartilhada (erro quadrático $5.82$, recuperação $0.54$), ao passo que `delta` subtrai a previsão ao longo da direção compartilhada antes de gravar (recuperação $0.77$ em $\beta = 1$ e $0.89$ em $\beta = 0.5$).

<!--en:ed75b2fa-->
- **Chaves independentes apinhadas (`128 keys`, `256 keys`):** aqui `delta, β = 1` apresenta erro quadrático menor que `additive` ($1.06$ vs. $1.99$ em $n = 128$), porém recuperação por vizinho mais próximo *menor* ($0.53$ vs. $0.96$). Por quê? Porque encolher leituras antigas em direção a $\mathbf{0}$ reduz seu erro quadrático rumo a $\|\mathbf{0} - \mathbf{v}_j\|^2 = 1$ enquanto corrói o sinal dos pares iniciais em relação aos posteriores. Usar um passo mais suave $\beta = 0.5$ recupera tanto um erro quadrático menor ($0.67$) quanto uma recuperação muito mais alta ($0.82$), motivando tornar $\beta_t$ uma porta dependente da entrada para que a rede possa usar $\beta_t \approx 1$ ao sobrescrever uma chave reassociada e valores menores de $\beta_t$ ao acumular fatos.

<!--en:e86329ae-->
## Gated DeltaNet

<!--en:8fbf6ef5-->
### Decaimento e Correção

<!--en:dfe58852-->
Como a regra delta modifica $\mathbf{S}_{t-1}$ apenas ao longo da chave atual $\mathbf{k}_t$, as direções ortogonais às chaves recentes nunca decaem por conta própria. O *Gated DeltaNet* :cite:`Yang.Kautz.Hatamizadeh.2024` combina um decaimento escalar dependente da entrada $a_t \in (0, 1)$ (para esquecimento global) com a atualização direcional de posto um da regra delta (para sobrescrita direcionada de chaves):

<!--en:5e0c0ee7-->
As duas portas cumprem funções diferentes, e suas configurações conjuntas dão à camada três maneiras de tratar um novo par (:numref:`fig_dn-gate-modes`). Com $a_t$ próximo de zero, a camada descarta tudo o que armazenou e mantém apenas o novo par, o que é a resposta adequada a uma mudança de tópico. Com $a_t \approx 1$ e $\beta_t = 1$, ela substitui o valor sob a chave atual e deixa as chaves ortogonais intocadas, como no teste de reassociação acima. Com $a_t \approx 1$ e um $\beta_t$ pequeno, ela move a leitura apenas parte do caminho em direção ao novo valor, de modo que várias escritas sob chaves semelhantes são combinadas pela média em vez de a última prevalecer.

<!--en:ea903058-->
![Um passo do Gated DeltaNet em uma memória $2 \times 2$ sob três configurações de suas portas. As setas representam as leituras ao longo da chave atual $\mathbf{k}_t$ (azul) e ao longo de uma chave ortogonal (roxo), antes do passo (tracejadas) e depois dele (contínuas). Um decaimento $a_t$ próximo de zero limpa a memória, restando apenas o novo par. Com $a_t \approx 1$, uma intensidade de escrita $\beta_t = 1$ substitui o valor sob $\mathbf{k}_t$ por $\mathbf{v}_t$ e deixa a outra chave inalterada, enquanto um $\beta_t$ pequeno move a leitura apenas parte do caminho em direção a $\mathbf{v}_t$.](../img/mdl-modernrnn-gated-delta-modes.svg)

<!--en:5dbd7fcc-->
### Computação em Blocos

<!--en:1e26dab2-->
Como a transição $a_t(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)$ é uma matriz $d_k \times d_k$ em vez de um escalar, uma varredura ingênua no nível de tokens multiplicaria matrizes $d_k \times d_k$ com custo $O(T d_k^3)$. :citet:`Yang.Wang.Zhang.ea.2024` mostraram como avaliar a :eqref:`eq_dn-gated` em blocos de tamanho $m$ usando a *representação WY*. Reescreva a :eqref:`eq_dn-gated` como uma atualização aditiva com decaimento $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{u}_t \mathbf{k}_t^\top$ com *valor corrigido efetivo* $\mathbf{u}_t = \beta_t(\mathbf{v}_t - a_t \mathbf{S}_{t-1}\mathbf{k}_t)$. Dentro de um bloco de comprimento $m$ partindo do estado inicial $\mathbf{S}_0$, desenrolar $a_t \mathbf{S}_{t-1}\mathbf{k}_t = \gamma_t \mathbf{S}_0 \mathbf{k}_t + \sum_{s < t} L_{ts}(\mathbf{k}_s^\top \mathbf{k}_t)\mathbf{u}_s$ (em que $L_{ts} = \prod_{r=s+1}^t a_r$ e $\gamma_t = \prod_{r=1}^t a_r$) produz um sistema linear $m \times m$ estritamente triangular inferior para os valores corrigidos do bloco $\mathbf{u}_1, \ldots, \mathbf{u}_m$:

<!--en:03c87c24-->
Como o lado direito é afim em $\mathbf{S}_0$, `delta_rule_writes` resolve o sistema $m \times m$ triangular inferior unitário $\mathbf{M} = \mathbf{I} + \textrm{diag}(\boldsymbol{\beta})\,\textrm{tril}_{-1}(\mathbf{L} \odot \mathbf{K}\mathbf{K}^\top)$ em paralelo em todos os blocos e cabeças para dois lados direitos, $\mathbf{W} = \mathbf{M}^{-1}(\boldsymbol{\beta} \odot \mathbf{V})$ e $\mathbf{Z} = \mathbf{M}^{-1}((\boldsymbol{\beta} \odot \boldsymbol{\gamma}) \odot \mathbf{K})$, de modo que $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ assim que $\mathbf{S}_0$ é conhecido.

<!--en:38c5a861-->
Substituir $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ no estado ao final do bloco $\mathbf{S}_m = \gamma_m \mathbf{S}_0 + \mathbf{U}^\top \mathbf{D}\mathbf{K}$ (em que $\mathbf{D}$ é a matriz diagonal de decaimentos até o final do bloco) expressa a transição entre blocos como uma recorrência matricial afim ao longo dos $T / m$ blocos:

<!--en:82ede4ce-->
Fazer a varredura de $(\mathbf{A}, \mathbf{W}^\top \mathbf{D}\mathbf{K})$ ao longo dos $T / m$ blocos custa apenas $(T/m) d_k^3$ operações (equiparando-se aos produtos matriciais intrabloco de $O(T d_k^2)$ quando $m \approx d_k$), após o que $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ e todas as saídas $\mathbf{Y}$ decorrem em um único produto matricial em lote.

<!--en:90e5770f-->
Para verificar `chunked_delta_rule`, implementamos primeiro a referência sequencial token a token `delta_rule_recurrent`:

<!--en:1e07fc2a-->
Agora comparamos `chunked_delta_rule` nos tamanhos de bloco $m \in \{16, 64\}$ com `delta_rule_recurrent` em uma sequência aleatória de comprimento $T = 256$ com chaves normalizadas com norma unitária:

<!--en:1a831ded-->
O algoritmo em blocos coincide com a recorrência no nível de tokens com erro relativo de $\sim 10^{-7}$.

<!--en:2cdc020d-->
### A Camada

<!--en:f9495a07-->
`GatedDeltaNet` é uma subclasse de `d2l.GatedLinearAttention` (:numref:`sec_matrix-state`), adicionando apenas a projeção de intensidade de escrita `W_beta` ($\beta_{t,h} = \sigma(\mathbf{w}_{\beta,h}^\top \mathbf{x}_t + b_{\beta,h}) \in (0, 1)$ por cabeça) e sobrescrevendo `memory` para chamar `chunked_delta_rule`. Todos os demais componentes (a convolução causal de largura 4, consultas e chaves normalizadas em $\ell_2$, decaimento escalar por cabeça, normalização RMS por cabeça e porta de saída SiLU) são idênticos.

<!--en:08491a83-->
### Reassociação

<!--en:b55ef495-->
Uma camada `GatedDeltaNet` treinada consegue sobrescrever chaves reassociadas onde `GatedLinearAttention` tem dificuldade? Testamos um `SeqLM` de bloco único ($d = 64$, 4 cabeças de dimensão 16, escalas de tempo iniciais de decaimento $[256, 2048]$) em `d2l.associative_recall` com 16 chaves sorteadas dentre 128 e valores dentre 16, em que 8 das 16 chaves são reassociadas a um novo valor apenas 2 escritas após sua associação inicial (`num_rebound=8, gap=2`). Manter o intervalo curto garante que as duas associações tenham quase a mesma idade, de modo que o decaimento global baseado em idade não consegue separar facilmente o valor novo do obsoleto sem esquecer também chaves escritas apenas uma vez. (Usamos um único bloco porque um modelo aditivo de dois blocos pode aproximar um passo delta ao longo da profundidade; veja o Exercício :exref:`ex_dn-rebinding`.)

<!--en:5a3d9dae-->
Usando `recall_by_kind` para separar a acurácia em chaves reassociadas (`rebound`) das chaves escritas apenas uma vez (`~rebound`), treinamos duas sementes de cada um entre `GatedLinearAttention` e `GatedDeltaNet` na tarefa de reassociação de 16 pares:

<!--en:f35b0ad3-->
Adicionar a cabeça `W_beta` de 260 parâmetros eleva a recuperação em chaves reassociadas de cerca de $0.9$ (`gated linear attention`) para $0.96$ ou mais (`Gated DeltaNet`), deixando as chaves reassociadas a cerca de $2$ pontos percentuais das chaves escritas apenas uma vez.

<!--en:7df486a6-->
### Rastreamento de Estado

<!--en:74e16226-->
Todos os experimentos até aqui pediram a uma memória que armazenasse algo e o devolvesse mais tarde. Uma exigência diferente é *rastrear* um estado que cada token pode alterar: qual copo esconde a bola após uma série de trocas, se uma aspa está aberta ou, no caso mais simples, se o número de uns lidos até o momento é ímpar ou par. A paridade precisa de um único bit de estado. Um 1 o inverte e um 0 o mantém inalterado. Nada precisa ser guardado por muito tempo, mas tampouco nada pode ser ignorado, já que um único bit perdido torna incorretas todas as respostas subsequentes.

<!--en:5c22d934-->
Uma GRU resolve essa tarefa como um programa faria. Suas portas observam o estado anterior $\mathbf{h}_{t-1}$, de modo que um passo pode calcular “inverter se a entrada for 1”. As recorrências lineares deste capítulo abriram mão disso em troca de treinamento paralelo: seus decaimentos e escritas dependem apenas da entrada (:numref:`sec_linear-recurrence`). Para inverter um bit armazenado, tal recorrência precisa multiplicar uma coordenada de seu estado por um número negativo, e o decaimento $\mathbf{z}_t \in (0, 1)$ de uma minGRU pode encolher uma coordenada, mas nunca mudar seu sinal. A regra delta está sujeita à mesma restrição enquanto sua intensidade de escrita for uma sigmoide, porque a transição da :eqref:`eq_dn-transition` tem então um autovalor $1 - \beta_t \in (0, 1)$ ao longo da chave. Com $\beta_t \in (0, 2)$, o autovalor pode atingir $-1$. Uma camada que escreve um valor $\mathbf{v}$ com $\beta_t = 2$ sob uma chave fixa $\mathbf{k}$ a cada 1, e não escreve nada em um 0, altera sua leitura segundo $\mathbf{S}_t\mathbf{k} = 2\mathbf{v} - \mathbf{S}_{t-1}\mathbf{k}$ a cada 1. Partindo de uma memória vazia, a leitura alterna entre $2\mathbf{v}$ e $\mathbf{0}$, que é a paridade.

<!--en:1841b126-->
A construção existe, portanto, mas o treinamento a encontra? Treinamos um `d2l.SeqLM` de dois blocos e largura 64, a profundidade que :citet:`Grazzi.Siems.Franke.ea.2025` usam para essa tarefa, em cadeias aleatórias de 64 bits para produzir, a cada passo, a paridade dos bits lidos até ali. Em seguida, testamos o modelo em cadeias de 256 bits, o que separa um modelo que aprendeu a regra de outro que apenas se ajustou aos comprimentos em que foi treinado. Quatro misturadores competem: uma GRU, uma minGRU, `GatedDeltaNet` e `GatedDeltaNetReflect`, que dobra a sigmoide da intensidade de escrita e no mais é a mesma camada. Se o argumento acima estiver correto, a GRU e a camada com $\beta_t \in (0, 2)$ devem acertar em todas as posições, inclusive além do comprimento de treinamento, enquanto a minGRU e a regra delta com sigmoide devem falhar e cair ao nível de acaso de $0.5$ assim que as cadeias forem mais longas do que aquelas em que foram treinadas.

<!--en:504dc123-->
Treinamos duas execuções de cada misturador e reportamos a acurácia nas posições 1–64, os comprimentos vistos no treinamento, e nas posições 65–256:

<!--en:89905f1c-->
A GRU acerta em todas as posições em ambas as execuções, nos comprimentos de treinamento e além deles. A minGRU e a regra delta com sigmoide não. Nas primeiras 64 posições elas ficam acima do acaso, a minGRU um pouco acima de $0.5$ e o Gated DeltaNet entre cerca de $0.75$ e $0.8$, mas nenhum dos dois aprendeu a regra: além da posição 64 ambos respondem em $0.50$, um cara ou coroa. Dobrar a intensidade de escrita muda esse quadro. `GatedDeltaNetReflect` atinge $1.00$ nos comprimentos de treinamento e mantém essa acurácia até 256 bits. Esse é o resultado típico e não um par de execuções de sorte: de cerca de cinquenta execuções adicionais, todas menos uma generalizaram dessa maneira, e a exceção ainda obteve cerca de $0.9$ além da posição 64. A linearidade, portanto, não é o obstáculo. O que as recorrências lineares abandonaram foi uma atualização dependente do estado, e se uma memória matricial consegue ainda assim rastrear um estado é decidido pelo intervalo dos autovalores de sua transição. A minGRU não tem nem autovalor negativo nem porta que veja seu estado. Um segundo bloco não fornece o sinal ausente, e o modelo falha.

<!--en:c4603589-->
A reflexão, contudo, é delicada. Uma sigmoide dobrada apenas se aproxima de $\beta_t = 2$, de modo que cada inversão também encolhe ligeiramente o bit armazenado, e uma execução que pare aquém de 2 perde acurácia em cadeias longas (Exercício :exref:`ex_dn-parity`). Um rastreamento de estado mais difícil, como acompanhar vários copos ao longo de suas trocas, requer mais de uma reflexão por token.

<!--en:31afd808-->
## Memória como Regressão

<!--en:e4d09b7e-->
Dando um passo atrás, toda memória matricial neste capítulo, assim como a atenção softmax, pode ser compreendida como o ajuste em tempo real de um preditor de regressão das chaves $\mathbf{K}_t \in \mathbb{R}^{t \times d_k}$ para os valores $\mathbf{V}_t \in \mathbb{R}^{t \times d_v}$ à medida que uma sequência é lida :cite:`Wang.Shi.Fox.2025`. O minimizador exato de mínimos quadrados lineares de $\sum_{s \le t} \|\mathbf{S}\mathbf{k}_s - \mathbf{v}_s\|^2$ é:

<!--en:4251c516-->
em que $(\mathbf{K}_t^\top \mathbf{K}_t)^{-1}$ é substituída pela pseudoinversa quando $t < d_k$. Observe os dois fatores da :eqref:`eq_dn-least-squares` (:numref:`tab_dn-regression`):

<!--en:7943d2dd-->
- **Atenção linear** mantém apenas o primeiro fator, o momento cruzado não normalizado $\mathbf{V}_t^\top \mathbf{K}_t = \sum_{s \le t} \mathbf{v}_s \mathbf{k}_s^\top$, omitindo a inversa de Gram $(\mathbf{K}_t^\top \mathbf{K}_t)^{-1}$ que descorrelaciona chaves sobrepostas.

<!--en:af53bcef-->
- **A regra delta** dá um passo de gradiente estocástico online por token em direção à :eqref:`eq_dn-least-squares`, enquanto o **Gated DeltaNet** adiciona decaimento de pesos ($a_t < 1$) antes de cada passo. Substituir o passo de gradiente explícito pelo passo implícito proximal $\arg\min_{\mathbf{S}} \frac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|^2 + \frac{\beta_t}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ produz o tamanho de passo normalizado $\beta_t / (1 + \beta_t\|\mathbf{k}_t\|^2)$ do Longhorn :cite:`Liu.Wang.Wu.ea.2024` (Exercício :exref:`ex_dn-implicit`), enquanto manter $(\mathbf{K}_t^\top \mathbf{K}_t + \lambda\mathbf{I})^{-1}$ explicitamente resulta em mínimos quadrados recursivos (Exercício :exref:`ex_dn-rls`).

<!--en:83f55fe6-->
- **Atenção softmax** realiza regressão de kernel de Nadaraya–Watson *não paramétrica* (:numref:`sec_attention-pooling`) no momento da consulta sobre todos os pares armazenados, evitando compressão paramétrica ao custo de um cache KV de $O(t)$.

<!--en:ab92c337-->
O ajuste exato também pode ser mantido atualizado um par por vez. Cada par altera $\mathbf{K}_t^\top \mathbf{K}_t$ pelo termo de posto um $\mathbf{k}_t\mathbf{k}_t^\top$, de modo que a fórmula de Sherman–Morrison (:numref:`subsec_mdl-block-matrices`) atualiza a inversa sem uma nova inversão matricial. Trata-se dos mínimos quadrados recursivos. Esse método carrega um segundo estado de tamanho $d_k \times d_k$ ao lado da memória (Exercício :exref:`ex_dn-rls`).

<!--en:c87f7ae0-->
:Memórias vistas como regressões sobre os pares lidos até o momento.

<!--en:99d76f8d-->
| Memória | O que ajusta | Como | Estado |

<!--en:e898c6e8-->
| Atenção softmax | média ponderada por kernel de todos os valores | no momento da consulta | todos os pares |

<!--en:496a3722-->
| Atenção linear | $\mathbf{V}^\top\mathbf{K}$, mínimos quadrados sem a correção de chaves | uma adição por par | $d_v \times d_k$ |

<!--en:bb77d212-->
| Atenção linear com portas | o mesmo, ponderado para pares recentes | uma adição por par | $d_v \times d_k$ |

<!--en:1e980258-->
| Regra delta | mínimos quadrados, aproximadamente | um passo de gradiente por par | $d_v \times d_k$ |

<!--en:c5cb210f-->
| Gated DeltaNet | mínimos quadrados com decaimento de pesos, aproximadamente | um passo de gradiente por par | $d_v \times d_k$ |

<!--en:de31b8ab-->
Em todas essas arquiteturas, o aprendizado opera em duas escalas de tempo: os *pesos rápidos* do estado $\mathbf{S}_t$ ajustam as associações chave–valor do contexto atual durante a passagem direta, enquanto os *pesos lentos* da rede ($\mathbf{W}_{qkv}, \mathbf{W}_a, \mathbf{W}_\beta, \ldots$) são treinados ao longo de sequências por retropropagação para produzir chaves, valores, consultas e tamanhos de passo que tornem esse ajuste online eficaz. Mesmo com uma regra de escrita ótima, contudo, uma matriz $d_v \times d_k$ possui posto finito e capacidade finita em bits; a :numref:`sec_hybrids` mede esse limite rígido e mostra como intercalar uma pequena fração de camadas de atenção completa o supera.

<!--en:30ac03ff-->
## Resumo

<!--en:644547ce-->
Como memórias matriciais aditivas superpõem todas as escritas sob uma mesma chave, consultar uma chave reassociada retorna a soma de seus valores antigo e novo. A regra delta lê a predição atual $\mathbf{S}_{t-1}\mathbf{k}_t$ antes de escrever e adiciona apenas a correção de erro $\beta_t(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$ — um passo de descida de gradiente online em $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ cuja transição $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ contrai seletivamente a memória ao longo de $\mathbf{k}_t$. Embora o apagamento direcionado supere escritas aditivas sempre que chaves são reassociadas ou correlacionadas, um apagamento agressivo ($\beta_t = 1$) pode erodir sinais anteriores quando muitas chaves aleatórias se sobrepõem. `GatedDeltaNet` combina uma intensidade de escrita dependente da entrada $\beta_t$ com um decaimento escalar por cabeça $a_t$ e avalia a recorrência em blocos paralelos por meio de um sistema triangular inferior (`delta_rule_writes`) e de uma varredura no nível de blocos (`chunked_delta_rule`), recuperando de forma confiável chaves reassociadas na recuperação associativa.

<!--en:2294243a-->
## Exercícios

<!--en:abdd1c3b-->
1. **A ordem não importa.** Mostre que a memória aditiva após uma
   sequência de escritas não depende da ordem das escritas. Conclua
   que nenhuma regra de leitura, por mais engenhosa que seja, pode recuperar o mais recente de $R$ valores
   escritos sob uma mesma chave apenas a partir de uma memória aditiva, e calcule a
   recuperação que a melhor regra alcança quando os $R$ valores são distintos.
   Como muda a recuperação medida após oito escritas quando o livro de códigos
   cresce de 32 para 1024 valores, e por quê?
   :exlabel:`ex_dn-order`

<!--en:00fc44cb-->
1. [code] **Decaimento em vez de correção.** Dê à escrita aditiva de
   `overwrite_recall` um decaimento constante, $\mathbf{S} \leftarrow a\mathbf{S} +
   \mathbf{v}\mathbf{k}^\top$.
    1. Para $R = 2, 4, 8$, encontre o maior decaimento $a$ para o qual o valor mais recente
       seja recuperado em pelo menos 95% das vezes. Por que a resposta
       depende de quantas escritas separam duas escritas da mesma chave, e
       por que um decaimento menor nunca prejudica neste teste?
    1. Agora substitua as chaves ortonormais por 16 chaves unitárias aleatórias em largura 64.
       Reescreva 8 delas $R$ vezes como antes, escreva as outras 8 uma vez no
       início e meça a recuperação de ambos os tipos de chave ao final. Qual
       regra de escrita atende bem a ambos os tipos de chave?
   :exlabel:`ex_dn-decay`

<!--en:e3c84f91-->
1. **O passo implícito.** Mostre que o minimizador de
   $\tfrac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|^2 +
   \tfrac{\beta}{2}\|\mathbf{S}\mathbf{k} - \mathbf{v}\|^2$ é
   $\mathbf{S}_{t-1} - \frac{\beta}{1 + \beta\|\mathbf{k}\|^2}
   (\mathbf{S}_{t-1}\mathbf{k} - \mathbf{v})\mathbf{k}^\top$. (Dica: iguale
   o gradiente a zero e multiplique o resultado por $\mathbf{k}$ para encontrar
   $\mathbf{S}\mathbf{k}$ primeiro.) Dê os autovalores de sua transição
   e mostre que o passo recupera o novo par de forma exata apenas no limite
   $\beta \to \infty$.
   :exlabel:`ex_dn-implicit`

<!--en:8eea3d19-->
1. [code] **Mínimos quadrados recursivos.** Um ajuste de mínimos quadrados regularizado,
   que se aproxima da :eqref:`eq_dn-least-squares` quando $\lambda \to 0$, pode ser
   atualizado um par por vez se a memória também mantiver $\mathbf{P}_t =
   (\mathbf{K}_t^\top \mathbf{K}_t + \lambda\mathbf{I})^{-1}$.
    1. Use a fórmula de Sherman–Morrison da
       :numref:`subsec_mdl-block-matrices` para deduzir as atualizações de
       $\mathbf{P}_t$ e $\mathbf{S}_t$ após um novo par, e mostre que
       a atualização de $\mathbf{S}_t$ é uma regra delta que escreve ao longo de
       $\mathbf{P}_t\mathbf{k}_t$ em vez de $\mathbf{k}_t$. Quantos
       números o estado armazena agora, em comparação com $d_v d_k$ na regra
       delta?
    1. Implemente esse método e compare-o com a regra delta no teste de sobrescrita.
       Por que os mínimos quadrados recursivos, o melhor ajuste de todos os pares,
       recuperam mal o valor mais recente? O que corrigiria isso?
   :exlabel:`ex_dn-rls`

<!--en:78302446-->
1. [code] **Paridade.** ● A intensidade de escrita de `GatedDeltaNet` é uma sigmoide,
   de modo que o autovalor $1 - \beta_t$ de sua transição ao longo da chave está em
   $(0, 1)$. Com $2\sigma(\cdot)$ no lugar de $\sigma(\cdot)$, ele passa a estar em
   $(-1, 1)$.
    1. Mesmo assim, uma camada treinada só pode se aproximar de $\beta_t = 2$. Na
       construção de paridade da :numref:`subsec_dn-state-tracking`, escreva
       $\beta = 2 - \epsilon$ em cada token contado e mostre que após
       $n$ tokens contados a leitura é
       $\big(1 - (\epsilon - 1)^n\big)\mathbf{v}$. Com que rapidez encolhe a
       diferença entre as leituras após uma contagem ímpar e após uma contagem par?
       Para $\epsilon = 0.01$, após quantos tokens contados ela fica
       abaixo de 1% de $\|\mathbf{v}\|$, e o que isso significa para uma leitura
       com precisão finita?
    1. A :numref:`subsec_dn-state-tracking` testou seus modelos em quatro vezes
       o comprimento de treinamento. Treine `Gated DeltaNet, 2σ` novamente e teste-o em
       cadeias de 1024 e de 4096 bits. Em que comprimento a acurácia
       começa a cair, e esse comprimento é consistente com sua resposta à
       primeira parte?
   :exlabel:`ex_dn-parity`

<!--en:23506d47-->
1. [code] **Outras rotas para a reassociação.** O experimento de reassociação fixou
   três escolhas para que apenas a regra de escrita pudesse corrigir um valor. Relaxe-as
   uma de cada vez e explique cada resultado.
    1. Desligue o decaimento da atenção linear com portas sobrescrevendo seu
       método `decays` (ele retorna $\log a_t$) para retornar zeros de mesma
       forma, de modo que todo $a_t = 1$, e treine novamente. Como muda sua recuperação
       em chaves reescritas e em chaves escritas apenas uma vez?
    1. Restaure o decaimento e permita que cada reescrita ocorra em qualquer posição posterior
       (`gap=None` em `task`). A diferença entre as duas camadas diminui?
       Explique em termos das idades dos dois valores.
    1. Treine ambas as camadas com dois blocos em vez de um. Como duas
       camadas aditivas podem, juntas, corrigir um valor?
   :exlabel:`ex_dn-rebinding`

<!--en:e74aae10-->
[Discussões](https://d2l.discourse.group/t/36784)

<!--en:6f6e76f7-->
A Regra Delta e o Gated DeltaNet<br>**correção de erro ler-antes-de-escrever · geometria de projeção de Householder · resolução triangular WY em blocos · memória como regressão online**

<!--en:149202ac-->
::: {.slide title="Por Que Memórias Matriciais Aditivas Falham em Chaves Reassociadas"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:6ba14efa-->
Programas e narrativas atualizam constantemente seu estado (`rate = 0.05` $\to$ `rate = 0.07`, ou um personagem viajando de Paris para Roma). Quando uma chave unitária $\mathbf{k}$ é gravada $R$ vezes com valores $\mathbf{v}^{(1)}, \ldots, \mathbf{v}^{(R)}$, uma memória aditiva retorna sua superposição não ponderada:

<!--en:cb551021-->
Testando $8$ chaves mutuamente ortonormais em $\mathbb{R}^{64}$ (zero interferência entre chaves) gravadas $R \in \{1, 2, 4, 8\}$ vezes cada:

<!--en:aa850fde-->
Mesmo com $8\times$ mais dimensões do que chaves, a recuperação aditiva do valor mais recente despenca para um cara ou coroa ($0.51$) em $R = 2$ e $0.21$ em $R = 8$. O decaimento global $a_t < 1$ atenua valores antigos apenas ao envelhecer *todas* as chaves indiscriminadamente.

<!--en:046c7199-->
::: {.slide title="A Regra Delta: Um Passo Online de Gradiente na Perda de Recuperação"}

<!--en:f42cfda6-->
[Ler Antes de Escrever]{.kicker}

<!--en:6c14dae3-->
- **Ler antes de escrever:** lê primeiro a previsão $\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}\mathbf{k}_t$ e depois grava o resíduo de erro escalonado $\beta_t(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$.

<!--en:6002e646-->
- **Substituição exata em $\beta_t = 1$:** para $\|\mathbf{k}_t\| = 1$, $\mathbf{S}_t \mathbf{k}_t = \mathbf{v}_t$ em um único passo.

<!--en:e1d289da-->
::: {.slide title="Geometria de Projeção da Matriz de Transição Delta"}

<!--en:7e4ea30e-->
[Apagamento Direcional]{.kicker}

<!--en:30cb410d-->
Fatorar $\mathbf{S}_{t-1}$ da atualização delta revela a matriz de transição de estado multiplicada à direita:

<!--en:12dd69bc-->
Para uma chave unitária $\|\mathbf{k}_t\| = 1$, $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ possui autovalor **$1$** no subespaço $(d_k - 1)$-dimensional $\mathbf{k}_t^\perp$ e autovalor **$1 - \beta_t$** ao longo de $\mathbf{k}_t$:

<!--en:1e237e32-->
- **$\beta_t = 0$:** identidade $\mathbf{I}$ (memória intocada).

<!--en:c73bdf92-->
- **$\beta_t \in (0, 1)$:** contração parcial ao longo de $\mathbf{k}_t$.

<!--en:c91fd284-->
- **$\beta_t = 1$:** projeção ortogonal $\mathbf{I} - \mathbf{k}_t\mathbf{k}_t^\top$ (apaga $\mathbf{k}_t$ por completo antes de gravar $\mathbf{v}_t \mathbf{k}_t^\top$).

<!--en:37a8eb53-->
- **$\beta_t = 2$:** reflexão de Householder $\mathbf{I} - 2\mathbf{k}_t\mathbf{k}_t^\top$ (autovalor $-1$, invertendo o sinal ao longo de $\mathbf{k}_t$).

<!--en:c8f2b5b0-->
::: {.slide title="Estabilidade de Chaves Unitárias e Reflexões de Paridade de Householder"}

<!--en:add1fec0-->
[Propriedades Espectrais]{.kicker}

<!--en:560229c2-->
- **Normalização $\ell_2$ obrigatória das chaves:** ao longo de $\mathbf{k}_t$, o autovalor $\lambda_{\mathbf{k}} = 1 - \beta_t\|\mathbf{k}_t\|^2$ permanece em $[-1, 1]$ para $\beta_t \in [0, 2]$ somente quando $\|\mathbf{k}_t\| = 1$.

<!--en:c175820e-->
- **Autovalores negativos destravam paridade:** decaimentos positivos $a_t > 0$ não conseguem contar módulo $2$; em $\beta_t = 2$, a reflexão de Householder ($\lambda_{\mathbf{k}} = -1$) alterna a leitura $\mathbf{0} \leftrightarrow 2\mathbf{v}$.

<!--en:37abad06-->
::: {.slide title="O Custo Oculto da Correção: Erosão de Sinal"}

<!--en:c035ecef-->
[Chaves Aleatórias Apinhadas]{.kicker}

<!--en:047642b0-->
- **Contração colateral:** cada chave unitária aleatória posterior $\mathbf{k}_s$ possui sobreposição quadrática esperada $1/d_k$ com $\mathbf{k}_i$, encolhendo $\mathbf{v}_i$ por $1 - 1/d_k$ a cada passo.

<!--en:3068966a-->
- **Decaimento sob lotação:** após $m = 2d_k$ escritas aleatórias com $\beta = 1$, os sinais iniciais corroem-se até $e^{-2} \approx 13.5\%$.

<!--en:d926a87d-->
::: {.slide title="Comparando Quatro Regras de Escrita em Três Regimes" layout="code"}

<!--en:b8ef1134-->
[Aditiva vs. Delta vs. Mínimos Quadrados]{.kicker}

<!--en:c4fb8137-->
Comparando `additive`, `delta, β = 1`, `delta, β = 0.5` e `least squares` offline ($\mathbf{S}^\star = \mathbf{V}^\top \mathbf{K}(\mathbf{K}^\top \mathbf{K})^+$, ajustando todos os pares simultaneamente) com largura $d = 64$:

<!--en:f14e0e5a-->
::: {.slide title="Quando o Apagamento Direcionado Ajuda e Por Que βt Deve Ser Aprendido"}

<!--en:2cc16424-->
[Interpretando a Tabela de Regras de Escrita]{.kicker}

<!--en:ab32d595-->
O benchmark revela três regimes distintos que motivam aprender uma porta $\beta_t \in (0, 1)$ dependente da entrada:

<!--en:ff529376-->
1. **Reassociação de chaves (`8 orthonormal keys, 4 writes`):** `delta` ($\beta = 1$ ou $0.5$) atinge **$1.00$ de recuperação** do valor mais recente, ao passo que `additive` e `least squares` não ponderado tiram a média de todos os $4$ valores associados a cada chave ($0.28$).

<!--en:de46967a-->
2. **Chaves correlacionadas (`64 keys, ρ = 0.5`):** `additive` empilha cada valor sobre a direção compartilhada das chaves (erro $5.82$, recuperação $0.54$), ao passo que `delta` subtrai a previsão na direção compartilhada antes de gravar (recuperação **$0.89$** em $\beta = 0.5$).

<!--en:ba406d64-->
3. **Chaves independentes apinhadas (`128 keys`, `256 keys`):** em $n = 128$, `delta, β = 1` tem erro quadrático *menor* que `additive` ($1.06$ vs. $1.99$), porém recuperação *pior* ($0.53$ vs. $0.96$), porque encolher leituras antigas rumo a $\mathbf{0}$ limita o erro quadrático perto de $\|\mathbf{0} - \mathbf{v}_j\|^2 = 1$ enquanto corrói sinais iniciais. Reduzir o passo pela metade para $\beta = 0.5$ restaura **$0.82$ de recuperação** com **$0.67$ de erro quadrático**.

<!--en:2141b3e2-->
::: {.slide title="Gated DeltaNet: Decaimento Global Mais Sobrescrita Direcionada"}

<!--en:3792beea-->
[A Recorrência do Gated DeltaNet]{.kicker}

<!--en:954507c4-->
- **Três modos de operação (Yang et al., 2024):**
  1. **Limpeza global ($a_t \to 0$):** zera a matriz inteira em fronteiras de tópico.
  2. **Atualização direcionada de chave ($a_t \approx 1, \beta_t \to 1$):** sobrescreve $\mathbf{k}_t$ preservando $\mathbf{k}_t^\perp$.
  3. **Acumulação suave ($a_t \approx 1, \beta_t \approx 0.2$):** escrita associativa de baixa erosão.

<!--en:fdc094b9-->
::: {.slide title="Avaliação em Blocos via Resolução Triangular Inferior (Forma WY)"}

<!--en:39be9e78-->
[Sistema Triangular Intrabloco]{.kicker}

<!--en:5ced0d7e-->
- **Representação WY:** reescreve a recorrência delta como $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{u}_t \mathbf{k}_t^\top$ com valores corrigidos $\mathbf{u}_t$.

<!--en:55dac04e-->
- **Resolução triangular paralela $m \times m$:** resolve $\mathbf{M}\mathbf{W} = \boldsymbol{\beta} \odot \mathbf{V}$ e $\mathbf{M}\mathbf{Z} = (\boldsymbol{\beta} \odot \boldsymbol{\gamma}) \odot \mathbf{K}$ em todos os blocos em paralelo para obter $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$.

<!--en:fbc50197-->
::: {.slide title="Varredura Matricial entre Blocos e Verificação Numérica"}

<!--en:eceb3ce9-->
[Algoritmo em Blocos Verificado]{.kicker}

<!--en:b8891f38-->
Substituir $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ no estado ao final do bloco produz uma recorrência matricial afim ao longo dos $T/m$ blocos:

<!--en:7941f9e5-->
- **Complexidade equilibrada:** compor $\mathbf{A}^{(c)}$ ao longo de $T/m$ blocos custa $(T/m)d_k^3$ FLOPs — equiparando-se às GEMMs intrabloco de $O(T d_k^2)$ sempre que o tamanho do bloco satisfaz $m \approx d_k$.

<!--en:a0132ae6-->
::: {.slide title="Implementando GatedDeltaNet como uma Subclasse Direta de GLA"}

<!--en:597bc086-->
[Projeto Orientado a Objetos Limpo]{.kicker}

<!--en:9c8d1db4-->
Como `GatedLinearAttention` (§{sec_matrix-state}) isolou sua recorrência de estado dentro de `memory(X, Q, K, V, log_a)`, `GatedDeltaNet` adiciona apenas uma projeção linear `W_beta` ($d \to h$) e sobrescreve `memory`:

<!--en:c98a55d1-->
Todos os demais componentes (convolução causal de largura 4, consultas e chaves normalizadas em $\ell_2$, inicialização log-uniforme do decaimento por cabeça, RMSNorm por cabeça e porta de saída SiLU) são herdados sem alterações.

<!--en:383f1923-->
::: {.slide title="Experimento de Reassociação de Chaves: Sobrescritas em Intervalo Curto"}

<!--en:edf40355-->
[Resultados do Benchmark de Reassociação]{.kicker}

<!--en:c17b2812-->
Comparamos um modelo `GatedLinearAttention` de 1 bloco com um modelo `GatedDeltaNet` de 1 bloco ($d = 64$, $4$ cabeças de $16 \times 16$) na recuperação associativa de $16$ pares em que $8$ das $16$ chaves são reassociadas a um novo valor apenas **`gap=2` escritas após sua associação inicial**:

<!--en:81718780-->
- **Por que `gap=2` isola a regra delta:** quando uma chave é sobrescrita apenas $2$ pares após sua primeira associação, ambas as associações têm quase a mesma idade — logo, o decaimento global $a_t$ não consegue atenuar o valor antigo sem apagar também chaves escritas uma única vez antes daquele passo.

<!--en:f18a6bdc-->
- **Sobrescrita confiável:** adicionar a projeção `W_beta` de $260$ parâmetros eleva a acurácia em chaves reassociadas para **$0.96$ ou mais** entre execuções, superando `GatedLinearAttention` (cerca de $0.9$) e ficando a cerca de $2$ pontos da acurácia de escrita única.

<!--en:667d2e70-->
::: {.slide title="Por Que Testamos 1 Bloco: A Profundidade Aproxima um Passo Delta"}

<!--en:ed9152e6-->
[Interação entre Múltiplas Camadas]{.kicker}

<!--en:20632a06-->
- **Duas camadas aditivas emulam um passo delta:** o bloco 1 (`GLA`) pode consultar $\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}^{(1)}\mathbf{k}_t$ no fluxo residual para que o bloco 2 (`GLA`) escreva $(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$.

<!--en:4cb86c2b-->
- **Por que o delta intracamada vence:** `GatedDeltaNet` realiza leitura antes da escrita dentro de *cada camada individual* para um número arbitrário de reassociações $R$, liberando camadas mais profundas para o raciocínio.

<!--en:ac5f68bf-->
::: {.slide title="O Passo Delta Proximal Implícito (Longhorn)"}

<!--en:63b3626e-->
[Estabilidade Incondicional sem Normalização de Chaves]{.kicker}

<!--en:a7ae83c3-->
- **Objetivo proximal implícito (Liu et al., 2024):** minimiza $\frac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|_F^2 + \frac{\beta_t}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ no *novo* estado $\mathbf{S}_t$.

<!--en:6d44d6ad-->
- **Estabilidade incondicional:** autovalor direcional $\frac{1}{1 + \beta_t\|\mathbf{k}_t\|^2} \in (0, 1)$ para qualquer $\|\mathbf{k}_t\|$ e $\beta_t > 0$.

<!--en:56b68b56-->
::: {.slide title="Unificando Misturadores de Sequências como Solucionadores de Regressão Online"}

<!--en:f8ac5a25-->
[Visão de Regressão em Tempo de Teste]{.kicker}

<!--en:a7c172a4-->
- **Pesos rápidos ($\mathbf{S}_t$):** resolvem uma regressão linear em contexto $\mathbf{S}_t \mathbf{k}_s \approx \mathbf{v}_s$ ao longo dos tokens $1\ldots t$ durante a passagem direta.

<!--en:b0062406-->
- **Pesos lentos ($\theta$):** treinados pelo AdamW no laço externo para moldar $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t, a_t, \beta_t)$.

<!--en:337a5401-->
::: {.slide title="Taxonomia de Memórias de Sequência como Algoritmos de Regressão"}

<!--en:de5cfb1c-->
[A Tabela de Regressão]{.kicker}

<!--en:c760839b-->
| Memória de sequência | Objetivo / estimador de regressão em contexto | Atualização online por par de tokens $(\mathbf{k}_t, \mathbf{v}_t)$ | Estado mantido |

<!--en:f2a5d482-->
| **Atenção linear** | Momento cruzado não normalizado $\mathbf{V}_t^\top \mathbf{K}_t$ (omite $(\mathbf{K}_t^\top\mathbf{K}_t)^{-1}$) | $\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ | $d_v \times d_k$ |

<!--en:b7ec41c0-->
| **Atenção linear com portas** | Momento cruzado ponderado exponencialmente | $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ | $d_v \times d_k$ |

<!--en:0881a85e-->
| **DeltaNet** | SGD online em $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ | $\mathbf{S}_t = \mathbf{S}_{t-1} + \beta_t(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$ | $d_v \times d_k$ |

<!--en:df73f627-->
| **Gated DeltaNet** | SGD online com decaimento de pesos $a_t \in (0, 1)$ | $\mathbf{S}_t = a_t\mathbf{S}_{t-1}(\mathbf{I} - \beta_t\mathbf{k}_t\mathbf{k}_t^\top) + \beta_t\mathbf{v}_t\mathbf{k}_t^\top$ | $d_v \times d_k$ |

<!--en:392b9550-->
| **Longhorn (passo implícito)** | Passo proximal $\min_{\mathbf{S}} \frac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|^2 + \frac{\beta_t}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ | Regra delta com passo normalizado $\frac{\beta_t}{1 + \beta_t\|\mathbf{k}_t\|^2}$ | $d_v \times d_k$ |

<!--en:5b253289-->
| **Mínimos quadrados recursivos** | Regressão ridge exata $\mathbf{V}_t^\top\mathbf{K}_t(\mathbf{K}_t^\top\mathbf{K}_t + \lambda\mathbf{I})^{-1}$ | Atualização de Sherman–Morrison ao longo de $\mathbf{P}_t\mathbf{k}_t$ | $d_v d_k + d_k^2$ |

<!--en:e3054842-->
| **Atenção softmax** | Regressão de kernel de Nadaraya–Watson não paramétrica | Anexa $(\mathbf{k}_t, \mathbf{v}_t)$ ao cache; avalia no momento da consulta | $t \times (d_k + d_v)$ |

<!--en:d9a85aa2-->
::: {.slide title="Teste de Conceitos: Transições Delta e Sistemas em Blocos"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:b1fef131-->
Teste seu domínio da regra delta com estas três perguntas:

<!--en:88f4dcb5-->
1. Suponha que $\mathbf{S}_{t-1}\mathbf{k}_t = \hat{\mathbf{v}}_t$. Se aplicarmos a regra delta com uma chave unitária $\|\mathbf{k}_t\| = 1$ e intensidade de escrita $\beta_t = 0.5$, o que uma leitura imediata $\mathbf{S}_t \mathbf{k}_t$ retorna, e o que acontece com $\mathbf{S}_t \mathbf{q}$ para qualquer consulta $\mathbf{q} \perp \mathbf{k}_t$?

<!--en:a8e0db03-->
2. Por que a atualização proximal implícita (Longhorn) substitui $\beta_t$ por $\tilde{\beta}_t = \beta_t / (1 + \beta_t\|\mathbf{k}_t\|^2)$, e por que um passo implícito não consegue calcular a paridade exata?

<!--en:7e6824e2-->
3. Em `chunked_delta_rule`, por que a matriz do sistema intrabloco $\mathbf{M} = \mathbf{I} + \textrm{diag}(\boldsymbol{\beta})\,\textrm{tril}_{-1}(\mathbf{L} \odot \mathbf{K}\mathbf{K}^\top)$ é triangular inferior unitária?

<!--en:557b98b6-->
**Respostas:**

<!--en:cf367c97-->
1. $\mathbf{S}_t \mathbf{k}_t = (1 - 0.5)\hat{\mathbf{v}}_t + 0.5\mathbf{v}_t = \mathbf{\tfrac{1}{2}(\hat{\mathbf{v}}_t + \mathbf{v}_t)}$ (combinação a meio caminho); para $\mathbf{q} \perp \mathbf{k}_t$, $\mathbf{k}_t^\top \mathbf{q} = 0$, logo $\mathbf{S}_t \mathbf{q} = \mathbf{\mathbf{S}_{t-1}\mathbf{q}}$ (**completamente inalterado**).

<!--en:4117543a-->
2. Resolver $\mathbf{S} - \mathbf{S}_{t-1} + \beta_t(\mathbf{S}\mathbf{k}_t - \mathbf{v}_t)\mathbf{k}_t^\top = \mathbf{0}$ usa a predição *pós-atualização* $\mathbf{S}\mathbf{k}_t$, produzindo o autovalor direcional $1 - \tilde{\beta}_t\|\mathbf{k}_t\|^2 = \frac{1}{1 + \beta_t\|\mathbf{k}_t\|^2} \in (0, 1)$ para todo $\beta_t > 0$ — evitando ultrapassagem sem normalização de chaves, mas excluindo autovalores negativos ($\lambda = -1$) necessários para reflexões de paridade.

<!--en:a5193fad-->
3. Porque a causalidade garante que o valor corrigido $\mathbf{u}_t$ no passo $t$ dependa apenas de escritas anteriores $s < t$ dentro do bloco ($\textrm{tril}_{-1}$ possui zeros na diagonal e acima dela, de modo que $\mathbf{M}$ tem $1$s na diagonal).

<!--en:8c964813-->
::: {.slide title="Resumo: A Regra Delta e o Gated DeltaNet"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:ed4ad812-->
| Conceito / componente | Forma matemática | Capacidade principal e contrapartida |

<!--en:dc754dcf-->
| **A regra delta** | $\mathbf{S}_t = \mathbf{S}_{t-1} + \beta_t(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$ | Passo de gradiente online em $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$; lê antes de escrever |

<!--en:41170557-->
| **Geometria da transição** | $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ ($\|\mathbf{k}_t\| = 1$) | Autovalor $1$ em $\mathbf{k}_t^\perp$, $1 - \beta_t$ ao longo de $\mathbf{k}_t$ (projeção em $\beta=1$, reflexão em $\beta=2$) |

<!--en:7ec0b203-->
| **Custo de erosão de sinal** | $(1 - 1/d_k)^m \approx e^{-m/d_k}$ após $m$ escritas aleatórias | Um $\beta_t = 1$ agressivo erode chaves iniciais sobrepostas; $\beta_t \in (0, 1)$ aprendido equilibra ambos |

<!--en:7b244eb5-->
| **Gated DeltaNet** | $\mathbf{S}_t = a_t\mathbf{S}_{t-1}(\mathbf{I} - \beta_t\mathbf{k}_t\mathbf{k}_t^\top) + \beta_t\mathbf{v}_t\mathbf{k}_t^\top$ | Combina decaimento global por cabeça $a_t$ com sobrescrita direcionada de chaves $\beta_t$ ($0.96+$ em reassociação) |

<!--en:7bb2223d-->
| **Algoritmo WY em blocos** | Sistema triangular $\mathbf{M}\mathbf{W}, \mathbf{M}\mathbf{Z}$ + varredura entre blocos | Avalia transições matriciais $d_k \times d_k$ com trabalho $O(T d_k^2)$ via GEMMs paralelas em Tensor Cores |

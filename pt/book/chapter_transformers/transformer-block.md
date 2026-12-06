<!--en:f389f79e-->
# O Bloco Transformer

<!--en:243267c5-->
A autoatenção (:numref:`chap_attention`) mistura informações entre posições da sequência: a saída de cada token é uma média ponderada dos vetores de valor das posições às quais ele atende. Por si só, contudo, uma camada de atenção aplica apenas projeções lineares ($W_Q, W_K, W_V, W_O$) em torno dessa soma ponderada. Sem uma não linearidade por posição, conexões residuais e normalização, empilhar camadas de atenção não consegue construir características hierárquicas por token nem propagar sinais com confiabilidade ao longo de dezenas de camadas.

<!--en:dd0fd990-->
O **bloco Transformer** :cite:`Vaswani.Shazeer.Parmar.ea.2017` combina atenção multicabeça com uma **rede feed-forward (FFN)** por posição, envolve cada subcamada em uma **conexão residual** aditiva :cite:`He.Zhang.Ren.ea.2016` e estabiliza as ativações com **normalização de camada** (:numref:`fig_transformer-block`). Três avanços de projeto separam os blocos modernos do Transformer original de 2017:

<!--en:b735c7dc-->
1. **Posicionamento da normalização:** mover a normalização do próprio fluxo residual (**pós-normalização**) para a entrada de cada subcamada (**pré-normalização**) preserva um caminho identidade sem atenuação ao longo da profundidade.

<!--en:e85f95c2-->
2. **Forma da normalização:** substituir `LayerNorm` centrada na média pela normalização pela raiz do valor quadrático médio (**`RMSNorm`**) e pela **normalização consulta–chave (`QK-Norm`)** opcional por cabeça limita ativações e logits de atenção com menor sobrecarga de largura de banda de memória.

<!--en:9135e9ae-->
3. **Redes feed-forward com porta:** substituir o MLP ReLU/GELU de duas matrizes ($d_{\textrm{ff}} = 4d$) por uma rede **`SwiGLU`** com porta ($d_{\textrm{ff}} \approx \frac{8}{3}d$) melhora a qualidade das representações mantendo exatamente o mesmo orçamento de $8d^2$ parâmetros e FLOPs.

<!--en:36d515b2-->
## Componentes de um Bloco Transformer

<!--en:4f960f94-->
Um bloco Transformer opera sobre um **fluxo residual** compartilhado $\mathbf{X} \in \mathbb{R}^{B \times n \times d}$ (:numref:`sec_what-attention-computes`). Em vez de sobrescrever $\mathbf{X}$, duas subcamadas consecutivas leem o fluxo, calculam uma atualização e somam seu resultado de volta:

<!--en:dcd98a4b-->
- **Atenção multicabeça (mistura entre tokens)** é o único ponto em que posições distintas da sequência interagem: cada token consulta a sequência (:numref:`sec_multihead-attention`) e soma ao seu fluxo o vetor de contexto recuperado.

<!--en:76a8fffb-->
- **Rede feed-forward por posição (mistura entre canais)** aplica o mesmo MLP independentemente a cada vetor de token $\mathbf{x}_i \in \mathbb{R}^d$, transformando as características acumuladas pela atenção. Cerca de dois terços dos parâmetros de um bloco denso residem na FFN.

<!--en:dcf28fc1-->
Na organização **pré-normalizada** adotada pelos Transformers modernos (:numref:`fig_transformer-block`), cada subcamada normaliza sua própria entrada antes de calcular sua atualização:

<!--en:dc8e315a-->
![O bloco Transformer: a atenção e uma FFN por posição leem o fluxo residual e somam seus resultados de volta. À esquerda, a organização de 2017: a normalização fica sobre o próprio fluxo, após cada soma. À direita, a organização moderna: a normalização migra para cada ramo, e o fluxo corre ininterrupto da entrada à saída.](../img/mdl-transformers-block-anatomy.svg)

<!--en:3e8d0762-->
## Normalização

<!--en:b8348ffb-->
### Pré-Normalização vs. Pós-Normalização

<!--en:4e2ee620-->
O Transformer original de 2017 :cite:`Vaswani.Shazeer.Parmar.ea.2017` e o BERT :cite:`Devlin.Chang.Lee.ea.2018` usavam **pós-normalização**, posicionando a normalização *sobre o próprio fluxo residual* após cada soma:

<!--en:a76eb4ef-->
Por que as arquiteturas modernas migraram da :eqref:`eq_postln-block` para a :eqref:`eq_preln-block`? Podemos observar a diferença diretamente na inicialização sem treinar um único passo, usando um bloco mínimo `MiniBlock` cujo sinalizador `pre_norm` alterna entre as duas organizações:

<!--en:bc2135a5-->
### Propagação de Sinal e Colapso de Tokens na Inicialização

<!--en:11e790d5-->
Considere passar um lote de vetores aleatórios de tokens com variância unitária $\mathbf{X}^{(0)} \in \mathbb{R}^{B \times n \times d}$ por $L = 32$ blocos recém-inicializados. A função `signal_stats` abaixo sorteia novamente todas as matrizes de pesos da pilha, usando inicialização de Xavier como no Transformer de 2017, ou elementos $\mathcal{N}(0, \textrm{std}^2)$ caso `std` seja informado. Em cada bloco $\ell \in \{1, \dots, L\}$, acompanhamos três grandezas:

<!--en:bdc8c7f7-->
1. **Desvio padrão do fluxo** sobre todos os elementos de $\mathbf{X}^{(\ell)}$;

<!--en:57f46e3e-->
2. **Dispersão entre tokens**, medida como o desvio padrão ao longo das $n$ posições da sequência (que se anula caso todos os $n$ tokens colapsem em um mesmo vetor); e

<!--en:50534d1d-->
3. **Norma do gradiente das consultas** $\|\partial \mathcal{L} / \partial W_q^{(\ell)}\|_F$ retropropagada a partir de uma perda escalar unitária no topo da pilha:

<!--en:c29f371c-->
Por que a pós-normalização perde diversidade entre tokens ao longo da profundidade? Decomponha cada token na parcela compartilhada por todos os tokens e na parcela própria dele, $\mathbf{x}_i = \boldsymbol{\mu} + \boldsymbol{\delta}_i$, em que $\boldsymbol{\mu} = \frac{1}{n}\sum_j \mathbf{x}_j$ é a média sobre as $n$ posições (:numref:`fig_mdl-transformers-token-collapse`). Na inicialização, os pesos de atenção são quase uniformes, de modo que cada token recebe praticamente a mesma atualização $\mathbf{u} \approx \mathbf{W}_o\mathbf{W}_v\boldsymbol{\mu}$: os desvios se cancelam na média e apenas a média é transmitida adiante. Cada uma das duas projeções multiplica a norma quadrática de sua entrada por $g^2 = d\sigma^2$, em que $\sigma^2$ é a variância de um elemento de peso, e o vetor aleatório $\mathbf{u}$ é quase ortogonal a $\boldsymbol{\mu}$. A energia da parcela compartilhada cresce, portanto, pelo fator $1 + g^4$, enquanto os desvios permanecem como estavam. A normalização seguinte não consegue corrigir isso: ela reescala todos os tokens pelo mesmo fator, restaurando a norma do fluxo, mas não o equilíbrio entre a média e os desvios.

<!--en:9a6bb650-->
![Colapso de tokens em um bloco pós-normalizado. Cada token divide-se na média compartilhada $\boldsymbol{\mu}$ e em seu desvio individual $\boldsymbol{\delta}_i$. A atenção quase uniforme soma a mesma atualização $\mathbf{u} \approx \mathbf{W}_o\mathbf{W}_v\boldsymbol{\mu}$ a todos os tokens, de modo que apenas a média cresce. A normalização seguinte reescala todos os tokens por um único fator, encolhendo os desvios. Ilustrado para inicialização de Xavier ($g = 1$), na qual $\mathbf{u}$ tem a mesma norma de $\boldsymbol{\mu}$ e o fator vale $1/\sqrt{2}$.](../img/mdl-transformers-token-collapse.svg)

<!--en:1e4e7366-->
Seja $\rho = n\|\boldsymbol{\mu}\|^2 / \sum_i \|\boldsymbol{\delta}_i\|^2$ a razão entre a energia compartilhada e a energia específica dos tokens. Cada bloco multiplica $\rho$ por $1 + g^4$. A dispersão entre tokens — a fração da norma do fluxo contida nos desvios — é $s = (1 + \rho)^{-1/2}$, e $n$ tokens aleatórios independentes começam em $\rho_0 = 1/(n-1)$. Após $k$ blocos esperamos, portanto,

<!--en:f7e9a4c4-->
Assim que a média passa a dominar, a dispersão encolhe pelo fator $1/\sqrt{1 + g^4}$ por bloco, igual a $1/\sqrt{2}$ sob inicialização de Xavier ($g = 1$). Observe que a FFN não aparece na :eqref:`eq_collapse-rate`: como ela atua em cada token separadamente e não distingue a média dos desvios, altera muito pouco a razão entre eles (Exercício :exref:`ex_transformer-block-ffn-width-rounding`).

<!--en:6e39a545-->
Sob pré-normalização (:eqref:`eq_preln-block`), o fluxo residual nunca é dividido por um denominador de normalização: desenrolar $L$ blocos resulta na soma direta $\mathbf{X}^{(L)} = \mathbf{X}^{(0)} + \sum_{\ell=1}^{2L} \mathbf{U}^{(\ell)}$. Como $2L$ saídas independentes de subcamadas somam variância ao fluxo, o valor RMS do fluxo pré-normalizado sem reescala cresce com a profundidade como $\sqrt{1 + 2\ell\sigma^2}$ (para manter em $O(1)$ a variância total depositada por todas as $2L$ subcamadas em qualquer profundidade $L$, o GPT-2 :cite:`Radford.Wu.Child.ea.2019` escala o desvio padrão inicial das projeções residuais de saída `W_o` e `W_2` de cada bloco por $1/\sqrt{2L}$, como implementamos na :numref:`sec_gpt` e testamos no Exercício :exref:`ex_transformer-block-stream-variance`). Enquanto isso, na pós-normalização, o BERT :cite:`Devlin.Chang.Lee.ea.2018` desacelera o colapso da :eqref:`eq_collapse-rate` inicializando todos os pesos lineares com um desvio padrão menor $\sigma = 0.02$ (de modo que $g^2 \approx 0.10$ e $g^4 \approx 0.01$ em $d = 256$). Vamos comparar essas três configurações (`post-norm`, `pre-norm` e `post-norm, std 0.02`) ao longo de 32 blocos:

<!--en:66cc7b98-->
Traçamos a dispersão medida entre tokens ao longo dos blocos $k = 1, \ldots, 32$ ao lado da previsão da :eqref:`eq_collapse-rate` para os dois braços pós-normalizados (pontilhado, com $n = 64$):

<!--en:93166c88-->
Sob pós-normalização padrão com Xavier (`post-norm`), a dispersão entre tokens colapsa para quase zero ($\sim 10^{-4}$) até o bloco 32, acompanhando de perto a previsão da :eqref:`eq_collapse-rate`: todos os tokens da sequência foram espremidos em vetores quase idênticos. A curva medida corre ligeiramente abaixo da pontilhada devido à pequena contribuição da FFN. Reduzir a inicialização na pós-normalização (`post-norm, std 0.02`) desacelera a contração por bloco o suficiente para preservar a dispersão entre tokens ao longo de 32 blocos. A pré-normalização (`pre-norm`) não é imune, pois suas subcamadas de atenção também alimentam a média compartilhada; porém, como seu fluxo cresce com a profundidade, cada atualização pesa menos do que a anterior e a dispersão decai lentamente: mais de um terço dela permanece após 32 blocos mesmo na escala de Xavier (enquanto o RMS do fluxo cresce como $\sqrt{L}$, a menos que seja combinado com a escala $1/\sqrt{2L}$ nas projeções de saída; Exercício :exref:`ex_transformer-block-stream-variance`).

<!--en:f45fd701-->
### Gradientes na Inicialização

<!--en:f7555db1-->
O colapso de tokens é uma propriedade da passagem direta, mas também decide quais pesos conseguem aprender. Traçamos a norma do gradiente $\|\partial \mathcal{L} / \partial W_q^{(\ell)}\|_F$ da projeção de consultas ao longo do índice de bloco $\ell \in \{1, \dots, 32\}$:

<!--en:32430eb0-->
Em `post-norm`, o gradiente das consultas é maior no bloco 1, em torno de $10^{-2}$, e cai para cerca de $10^{-9}$ no bloco 32. Isso é o inverso do desvanecimento de gradientes em um MLP profundo, no qual as camadas mais distantes da perda recebem menos sinal. O gradiente não se perde no caminho de volta; ele se perde por causa do que os blocos profundos enxergam no caminho de ida: uma vez que os tokens que entram em um bloco quase coincidem, todas as chaves recebem a mesma pontuação e todos os valores são iguais, de modo que perturbar uma consulta não altera nada na saída. O gradiente das consultas encolhe, portanto, com o quadrado da dispersão entre tokens (um fator porque as pontuações diferem apenas pelos desvios $\boldsymbol{\delta}_i$ e um segundo fator porque os valores também), e o gradiente das chaves encolhe junto com ele. Os demais pesos não são afetados: no bloco 32, os gradientes de `W_v` e `W_o` têm a mesma ordem de grandeza em `post-norm` e `pre-norm` (a última linha impressa para cada braço acima).

<!--en:8351bfcd-->
Em `pre-norm`, o termo identidade $I$ em $\partial \mathbf{X}^{(L)} / \partial \mathbf{X}^{(\ell)} = I + \cdots$ transporta o gradiente da perda até todos os blocos. Seu gradiente de consultas também não é uniforme: diminui por um fator de cerca de 30 ao longo da pilha conforme a dispersão entre tokens decai lentamente. Ainda assim, permanece acima de $10^{-3}$ onde a pós-normalização perde mais de seis ordens de grandeza. :citet:`xiong2020layer` analisam outro desequilíbrio dos Transformers pós-normalizados na inicialização — gradientes grandes nos parâmetros próximos à saída — e mostram ser essa a razão pela qual o treinamento pós-normalizado depende de aquecimento da taxa de aprendizado, enquanto o pré-normalizado treina sem aquecimento.

<!--en:bb93ce31-->
### RMSNorm

<!--en:032a9029-->
A LayerNorm padrão (:numref:`sec_batch_norm`) centraliza cada vetor de token $\mathbf{x} \in \mathbb{R}^d$ pela sua média $\mu = \frac{1}{d}\sum_j x_j$, divide pelo desvio padrão e aplica ganho aprendido $\boldsymbol{\gamma}$ e viés $\boldsymbol{\beta}$. :citet:`Zhang.Sennrich.2019` mostraram que a centralização pela média e o viés aditivo contribuem pouco para a estabilidade do treinamento: o que importa é normalizar a magnitude quadrática média (RMS). Descartar $\mu$ e $\boldsymbol{\beta}$ produz a **RMSNorm**:

<!--en:d9879676-->
em que $\boldsymbol{\gamma} \in \mathbb{R}^d$ é inicializado com uns e $\epsilon = 10^{-5}$. Como a RMSNorm calcula apenas uma única redução de média dos quadrados $\frac{1}{d}\sum_j x_j^2$ por token em vez de média e variância, ela realiza menos reduções em memória mantendo a mesma acurácia da LayerNorm:

<!--en:cbbe1c47-->
### Normalização Consulta–Chave (QK-Norm)

<!--en:beb09a8e-->
A pré-normalização normaliza a entrada $\mathbf{X}$ que chega à subcamada de atenção, mas dentro da atenção as consultas $\mathbf{Q} = \textrm{Norm}(\mathbf{X})\mathbf{W}_q$ e as chaves $\mathbf{K} = \textrm{Norm}(\mathbf{X})\mathbf{W}_k$ são multiplicadas por matrizes de projeção aprendidas $\mathbf{W}_q, \mathbf{W}_k$. Se os valores singulares de $\mathbf{W}_q$ e $\mathbf{W}_k$ crescem durante o treinamento, os logits do produto escalar escalado $\mathbf{q}_i^\top \mathbf{k}_j / \sqrt{d_h}$ crescem quadraticamente com a escala dos pesos, empurrando o softmax para saturação *one-hot*, região em que seus gradientes desaparecem :cite:`Henry.Dachapally.Pawar.ea.2020,Dehghani.Djolonga.Mustafa.ea.2023`.

<!--en:37339a69-->
A **QK-Norm** aplica `RMSNorm` de largura $d_h$ por cabeça a $\mathbf{Q}$ e $\mathbf{K}$ imediatamente antes de calcular as pontuações de atenção. Por Cauchy–Schwarz, dois vetores com RMS unitário têm produto escalar limitado por $d_h$, de modo que o logit escalado $\mathbf{q}_i^\top \mathbf{k}_j / \sqrt{d_h}$ fica limitado em módulo por $\sqrt{d_h}$ (e tem variância unitária para direções aleatórias), independentemente de quão grandes fiquem $\|\mathbf{W}_q\|$ e $\|\mathbf{W}_k\|$:

<!--en:3cc4f5fd-->
Quando $Q$ e $K$ são escaladas por $\lambda = 4\times$ e $\lambda = 16\times$ sem QK-Norm, o desvio padrão dos logits salta quadraticamente ($\approx 16$ e $\approx 256$) e a entropia do softmax colapsa para zero; aplicando `rms_norm` a $Q$ e $K$, a dispersão dos logits e a entropia de atenção permanecem completamente invariantes à escala dos pesos.

<!--en:ca6d3eb0-->
## A Rede Feed-Forward: De GELU para SwiGLU

<!--en:d639a04d-->
A rede *feed-forward* do Transformer original é um MLP de duas camadas que expande a largura de canais de $d$ para $d_{\textrm{ff}} = 4d$, aplica uma ativação elemento a elemento ($\textrm{ReLU}$ em :citet:`Vaswani.Shazeer.Parmar.ea.2017`, $\textrm{GELU}$ no GPT-2 e no BERT) e projeta de volta para $d$:

<!--en:b0fa6e7c-->
usando $2 \cdot d \cdot 4d = 8d^2$ parâmetros de pesos.

<!--en:f916b73a-->
Seguindo :citet:`Dauphin.Fan.Auli.ea.2017` e :citet:`Shazeer.2020`, os Transformers modernos substituem a :eqref:`eq_ffn` por uma unidade linear com porta **SwiGLU** sem viés, que toma o produto elemento a elemento entre uma projeção de porta ativada por $\textrm{SiLU}$, $\mathbf{x}\mathbf{W}_g$ ($\textrm{SiLU}(z) = z \sigma(z)$), e uma projeção linear de expansão $\mathbf{x}\mathbf{W}_1$, antes de projetar de volta para $\mathbb{R}^d$ com $\mathbf{W}_2$:

<!--en:618dc43c-->
Como `SwiGLU` utiliza *três* matrizes de forma $d \times d_{\textrm{ff}}$ ($\mathbf{W}_g, \mathbf{W}_1$) e $d_{\textrm{ff}} \times d$ ($\mathbf{W}_2$), definir $d_{\textrm{ff}} = \operatorname{round}(\frac{8}{3}d)$ fornece $3 d d_{\textrm{ff}} \approx 8d^2$, igualando tanto a contagem de parâmetros quanto a de FLOPs do MLP GELU de largura $4d$:

<!--en:68a0e4ca-->
## Um `TransformerBlock` Configurável

<!--en:8df01549-->
Montamos agora `TransformerBlock` combinando posicionamento pré-normalizado ou pós-normalizado (`pre_norm`), `RMSNorm` ou `LayerNorm` (`norm`), FFN `SwiGLU` ou `GELU` (`act`), opção de vieses (`bias`) e ganchos conectáveis `attn_factory` e `ffn_factory` (que permitem às próximas seções encaixar atenção causal com RoPE na :numref:`sec_gpt` ou camadas de Mistura de Especialistas na :numref:`sec_moe` sem reescrever o bloco):

<!--en:bb6567af-->
### Contagem de Parâmetros

<!--en:e774321e-->
Comparar o bloco moderno padrão (`RMSNorm`, `SwiGLU`, `bias=False`) contra as variantes de 2017/GPT-2 (`GELU`, `LayerNorm`, `bias=True`) em $d = 256, H = 8$ confirma que todas as configurações contêm $\approx 12 d^2 = 786{,}432$ parâmetros ($4d^2$ na atenção e $8d^2$ na FFN):

<!--en:30ac03ff-->
## Resumo

<!--en:d646c5ec-->
Um **bloco Transformer** separa a **mistura entre tokens** (atenção multicabeça ao longo das posições da sequência) da **mistura entre canais** (uma rede *feed-forward* por posição ao longo das $d$ características), somando ambas as atualizações a um fluxo residual compartilhado. A **pré-normalização** (:eqref:`eq_preln-block`) normaliza apenas a entrada de cada subcamada e preserva no fluxo residual um caminho identidade ininterrupto, ao passo que a **pós-normalização** (:eqref:`eq_postln-block`) normaliza o próprio fluxo; na escala de Xavier, uma pilha profunda pós-normalizada perde exponencialmente rápido as diferenças entre tokens (:eqref:`eq_collapse-rate`) e seca os gradientes de consulta e chave de seus blocos superiores, enquanto escalar as projeções residuais de saída de cada bloco (`W_o` e `W_2`) por $1/\sqrt{2L}$ mantém a variância do fluxo pré-normalizado em $O(1)$ para profundidade arbitrária $L$. Blocos modernos combinam **RMSNorm** (:eqref:`eq_rmsnorm`), que dispensa a subtração da média e o viés aditivo da LayerNorm, com **QK-Norm** por cabeça para limitar os logits de atenção via Cauchy–Schwarz independentemente do crescimento dos pesos de projeção. Por fim, a **SwiGLU** (:eqref:`eq_swiglu`) substitui a rede *feed-forward* de duas matrizes e largura $4d$ por um produto com porta de três matrizes na largura $d_{\textrm{ff}} = \operatorname{round}(\frac{8}{3}d)$, igualando o orçamento de $8d^2$ parâmetros e FLOPs de uma FFN padrão.

<!--en:2294243a-->
## Exercícios

<!--en:ede77121-->
1. **Invariância de escala da RMSNorm e sua jacobiana.** Seja $\mathbf{y} = \textrm{RMSNorm}(\mathbf{x})$ definida como na :eqref:`eq_rmsnorm` com $\epsilon = 0$ e $\boldsymbol{\gamma} = \mathbf{1}$.
   1. Mostre que $\textrm{RMSNorm}(c\mathbf{x}) = \textrm{RMSNorm}(\mathbf{x})$ para todo escalar $c > 0$.
   2. Diferencie $\mathbf{y} = \sqrt{d}\, \mathbf{x} / \|\mathbf{x}\|_2$ para mostrar que a jacobiana é $J(\mathbf{x}) = \frac{\sqrt{d}}{\|\mathbf{x}\|_2}\bigl(\mathbf{I} - \frac{\mathbf{x}\mathbf{x}^\top}{\|\mathbf{x}\|_2^2}\bigr)$, e verifique que $J(\mathbf{x})\mathbf{x} = \mathbf{0}$. Por que toda perturbação radial paralela a $\mathbf{x}$ deve pertencer ao núcleo de $J(\mathbf{x})$?

<!--en:c581ee64-->
2. **Fluxo residual desenrolado e caminho identidade do gradiente.** Numere as $2L$ subcamadas de uma pilha pré-normalizada de $L$ blocos como $f_1, f_2, \dots, f_{2L}$, em que índices ímpares são subcamadas de atenção e índices pares são subcamadas de FFN.
   1. Desenrole a :eqref:`eq_preln-block` para expressar explicitamente $\mathbf{X}^{(L)}$ como $\mathbf{X}^{(0)} + \sum_{m=1}^{2L} f_m(\textrm{Norm}(\mathbf{X}^{(m-1)/2}))$.
   2. Aplique a regra da cadeia para escrever $\partial \mathbf{X}^{(L)} / \partial \mathbf{X}^{(0)}$ como um produto de $2L$ jacobianas, expanda os termos principais e contraste o termo identidade resultante $\mathbf{I}$ com o produto pós-normalizado, no qual cada fator é pré-multiplicado por $J_{\textrm{Norm}}$.

<!--en:a9c38797-->
3. **QK-Norm dentro de `TransformerBlock`.** Escreva uma `attn_factory` que encapsule `d2l.MultiHeadAttention` e aplique uma RMSNorm de largura `d // h` às consultas e chaves por cabeça antes de calcular as pontuações de atenção. Verifique, em uma pilha de 16 blocos com pesos de projeção multiplicados por $4\times$ (ou $16\times$), que a entropia de atenção permanece limitada longe de zero.

<!--en:9cad4238-->
4. **Orçamento de variância do fluxo ao longo da profundidade.** Na organização pré-normalizada, cada subcamada soma uma atualização ao fluxo residual. Modifique `signal_stats` para que `W_o` e `W_2` sejam sorteadas com desvio padrão $0.02/\sqrt{2L}$ e todas as demais matrizes com desvio padrão $0.02$, e compare contra todas as matrizes com desvio padrão $0.02$ para $L \in \{8, 16, 32, 64\}$. Verifique que o valor RMS final do fluxo cresce com $L$ sem o reescalonamento, mas permanece próximo de uma constante sob a regra $1/\sqrt{2L}$.
   :exlabel:`ex_transformer-block-stream-variance`

<!--en:b6f90639-->
5. **Taxa do colapso de tokens.** A previsão da :eqref:`eq_collapse-rate` não inclui fator algum para a FFN, sob o argumento de que apenas a subcamada de atenção mistura informações entre tokens enquanto a FFN atua por posição.
   1. Modifique `MiniBlock` para pular a subcamada de atenção ($\mathbf{H} = \textrm{Norm}(\mathbf{X})$) executando apenas a FFN pós-normalizada, e reexecute `signal_stats(pre_norm=False)` (remova as linhas de gradiente, já que nenhum peso de atenção é mais usado). Quanta dispersão entre tokens resta após 32 blocos?
   2. Agora pule a FFN e mantenha a subcamada de atenção. Quão próxima a dispersão medida fica da :eqref:`eq_collapse-rate` em $k = 8, 16, 32$?
   3. A pilha apenas com FFN ainda contrai um pouco. Qual propriedade da GELU permite que uma rede por posição some um pequeno vetor compartilhado por todos os tokens?
   :exlabel:`ex_transformer-block-ffn-width-rounding`

<!--en:3cce5cba-->
[Discussões](https://d2l.discourse.group/t/36774)

<!--en:26de144d-->
O Bloco Transformer: Pré-Normalização, SwiGLU e Propagação de Sinal<br>**fluxo residual · pré-norm vs. pós-norm · colapso de tokens · RMSNorm e QK-Norm · SwiGLU · censo 12d²**

<!--en:ddf34141-->
::: {.slide title="Por Que Empilhar Apenas Atenção Falha em Profundidade"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:3bca3ab5-->
- **Sem não linearidade por token:** sem uma FFN por posição entre camadas de atenção, projeções lineares colapsam em um único mapeamento de posto baixo nos canais de cada token.

<!--en:e7849f3e-->
- **Colapso de tokens e míngua de gradientes:** empilhar $L = 32$ blocos pós-normalizados com inicialização de Xavier reduz a dispersão entre tokens a $\sim 10^{-4}$ e derruba os gradientes de consulta do bloco 32, $\|\partial \mathcal{L} / \partial \mathbf{W}_q^{(32)}\|_F$, para $\sim 10^{-9}$.

<!--en:fd196e07-->
::: {.slide title="Mistura de Tokens vs. Mistura de Canais em um Fluxo Residual"}

<!--en:37774c41-->
[Anatomia do Bloco]{.kicker}

<!--en:a9005933-->
- **Fluxo residual compartilhado $\mathbf{X} \in \mathbb{R}^{B \times n \times d}$:** em vez de sobrescrever representações, cada subcamada lê o fluxo, calcula uma atualização em $\mathbb{R}^{B \times n \times d}$ e soma-a de volta.

<!--en:b15b71b1-->
- **Atenção multicabeça (mistura de tokens):** o *único* operador no qual as posições da sequência $1, \dots, n$ se comunicam ($4d^2$ parâmetros).

<!--en:87e27c8f-->
- **FFN por posição (mistura de canais):** aplica um MLP idêntico a cada vetor de token $\mathbf{x}_i \in \mathbb{R}^d$ independentemente, transformando o contexto reunido pela atenção ($8d^2$ parâmetros, ou dois terços do bloco).

<!--en:03cf153e-->
::: {.slide title="Posicionamento da Normalização: Pós-Norm vs. Pré-Norm"}

<!--en:c0dae5ea-->
[Posicionamento da Normalização]{.kicker}

<!--en:ba828e07-->
- **Pós-normalização (2017 / BERT):** posiciona a normalização sobre o próprio fluxo residual principal:
  $$\mathbf{H} = \mathrm{Norm}_1(\mathbf{X} + \mathrm{Attn}(\mathbf{X})), \quad \mathbf{Y} = \mathrm{Norm}_2(\mathbf{H} + \mathrm{FFN}(\mathbf{H}))$$

<!--en:62335f5d-->
- **Pré-normalização (GPT-2 / Llama / Qwen):** move a normalização para o ramo de entrada de cada subcamada para que o fluxo principal corra sem interrupção:
  $$\mathbf{H} = \mathbf{X} + \mathrm{Attn}(\mathrm{Norm}_1(\mathbf{X})), \quad \mathbf{Y} = \mathbf{H} + \mathrm{FFN}(\mathrm{Norm}_2(\mathbf{H}))$$

<!--en:755cfb88-->
::: {.slide title="Pós-Norm e Pré-Norm Diferem por Duas Linhas de Código"}

<!--en:ce0f4436-->
[Implementação]{.kicker}

<!--en:5d873470-->
Nosso bloco diagnóstico `MiniBlock` usa pesos idênticos em ambos os posicionamentos, alternando apenas se `norm1` e `norm2` envolvem a soma residual ou as entradas dos ramos:

<!--en:45f2a54f-->
Como uma pilha não treinada de $L$ blocos é uma função aleatória determinística, podemos medir como ambos os posicionamentos propagam variância de sinal, diversidade entre tokens e gradientes na inicialização ($t = 0$).

<!--en:8041dbf5-->
::: {.slide title="Por Que a Pós-Normalização Espreme os Tokens ao Longo da Profundidade"}

<!--en:7b76940e-->
[Mecanismo do Colapso de Tokens]{.kicker}

<!--en:6d16f412-->
- Decomponha cada vetor de token $\mathbf{x}_i = \boldsymbol{\mu} + \boldsymbol{\delta}_i$ na média da sequência $\boldsymbol{\mu} = \frac{1}{n}\sum_j \mathbf{x}_j$ e no desvio específico do token $\boldsymbol{\delta}_i$.

<!--en:b1fd1ba4-->
- **A atenção aleatória reforça $\boldsymbol{\mu}$:** pesos iniciais uniformes somam $\mathbf{W}_o\mathbf{W}_v\boldsymbol{\mu}$ a cada token enquanto os desvios $\boldsymbol{\delta}_i$ se cancelam.

<!--en:517d8b6d-->
- **A pós-normalização encolhe os desvios:** dividir todos os tokens pelo mesmo fator restaura a norma do fluxo, mas reduz $\boldsymbol{\delta}_i$ em relação a $\boldsymbol{\mu}$ em cada camada (`LayerNorm` centraliza *canais*, não tokens).

<!--en:c5b14f15-->
::: {.slide title="Prevendo a Taxa Exponencial do Colapso de Tokens"}

<!--en:de057a66-->
[Dedução Matemática]{.kicker}

<!--en:ee777553-->
- Seja $\rho = n\|\boldsymbol{\mu}\|^2 / \sum_{i=1}^n \|\boldsymbol{\delta}_i\|^2$ a razão entre a energia comum e a energia distinta dos tokens, de modo que a dispersão relativa é $s = (1 + \rho)^{-1/2}$.

<!--en:8ba6b756-->
- Com ganho de variância por projeção $g^2 = d\sigma^2$, cada bloco pós-normalizado amplifica $\rho \mapsto (1 + g^4)\rho$:
  $$s_k \approx \left(1 + \frac{(1 + g^4)^k}{63}\right)^{-1/2}$$

<!--en:f722f38b-->
::: {.slide title="A Dispersão Medida entre Tokens Confirma a Lei Analítica"}

<!--en:63718f6d-->
[Verificação Empírica]{.kicker}

<!--en:0a5054d9-->
- **Pós-norm + Xavier (`C0`):** a dispersão entre tokens decai exponencialmente com a profundidade, caindo a $\sim 10^{-4}$ no bloco 32 (ligeiramente abaixo da curva pontilhada apenas de atenção porque a média positiva da `GELU` também soma um pequeno vetor compartilhado na FFN).

<!--en:c1be2f73-->
- **Pós-norm + $\mathcal{N}(0, 0.02^2)$ (`C2`):** pesos pequenos mantêm $g^4 \approx 0.01$, segurando a dispersão em $0.97$ ao longo de 32 camadas na largura $d = 256$.

<!--en:f14628e7-->
- **Pré-norm + Xavier (`C1`):** mesmo com pesos grandes de Xavier ($g = 1$), a pré-normalização preserva diversidade substancial entre tokens ($s_{32} \approx 0.37$) sem colapso exponencial.

<!--en:0c156638-->
::: {.slide title="Armadilha: Escala Fixa de Pesos 0.02 Cresce com a Largura"}

<!--en:af5b852a-->
[Armadilha de Escala em Largura]{.kicker}

<!--en:131ee3a1-->
- Para $\mathbf{W} \in \mathbb{R}^{d \times d}$ com variância fixa por elemento $\sigma^2 = 0.02^2$, o ganho de variância por projeção cresce linearmente com a largura $d$:
  $$g^2 = d \sigma^2 = 0.0004\,d$$

<!--en:42e34be6-->
- Um $\sigma = 0.02$ fixo só é pequeno para $d \ll 2{,}500$; em larguras de fronteira ($d = 4{,}096$), $g^2 = 1.64 > 1$ faz pilhas pós-normalizadas colapsarem ainda mais rápido do que com Xavier.

<!--en:ab1747ed-->
::: {.slide title="O Colapso de Tokens Seca os Gradientes de Consulta e Chave"}

<!--en:f410a91e-->
[Propagação Reversa de Sinal]{.kicker}

<!--en:a02928ae-->
- **Desvanecimento dos gradientes de $\mathbf{W}_q, \mathbf{W}_k$ no topo:** quando os tokens de entrada $\mathbf{x}_1, \dots, \mathbf{x}_n$ no bloco 32 são quase idênticos, perturbar $\mathbf{W}_q$ ou $\mathbf{W}_k$ desloca igualmente todas as pontuações de atenção e deixa inalterada a média ponderada do softmax ($\|\nabla_{\mathbf{W}_q^{(32)}} \mathcal{L}\|_F \sim 10^{-9}$).

<!--en:96c2d2a6-->
- **Não é atenuação na volta:** o gradiente de $\mathbf{W}_q$ pós-normalizado é maior no bloco 1 ($\sim 10^{-2}$) e encolhe com o quadrado da dispersão entre tokens; os gradientes de $\mathbf{W}_v$ e $\mathbf{W}_o$ no bloco 32 têm a mesma ordem de grandeza que na pré-normalização. A **pré-normalização** (`C1`) perde um fator de cerca de 30 em 32 blocos, e não mais de seis ordens de grandeza.

<!--en:887544c3-->
::: {.slide title="Fluxo Pré-Normalizado Desenrolado e Escala Residual 1/√(2L)"}

<!--en:ee2de8be-->
[Controle de Variância na Pré-Normalização]{.kicker}

<!--en:88fa45c7-->
- Desenrolar $L$ blocos pré-normalizados revela uma via expressa identidade ininterrupta:
  $$\mathbf{X}^{(L)} = \mathbf{X}^{(0)} + \sum_{\ell=1}^{L} \bigl(\mathrm{Attn}_\ell(\mathrm{Norm}(\mathbf{X}^{(\ell-1)})) + \mathrm{FFN}_\ell(\mathrm{Norm}(\mathbf{H}^{(\ell)}))\bigr)$$

<!--en:d265f579-->
- **Regra de escala $1/\sqrt{2L}$ do GPT-2:** escalar o desvio padrão inicial das duas matrizes de escrita residual por bloco (`W_o` e `W_2`) por $1/\sqrt{2L}$ mantém a variância acumulada do fluxo $\sum_{m=1}^{2L} \frac{\sigma^2}{2L} = \sigma^2 = O(1)$ em qualquer profundidade $L$.

<!--en:6bdb215e-->
::: {.slide title="RMSNorm: Descartando a Centralização pela Média para Ganhar Velocidade"}

<!--en:d25cce71-->
[Forma da Normalização]{.kicker}

<!--en:2925b450-->
Zhang & Sennrich (2019) mostraram que a estabilidade da `LayerNorm` provém de limitar a magnitude RMS, e não de centralizar a média dos canais $\mu = \frac{1}{d}\sum_j x_j$:

<!--en:10844088-->
**Invariância a escala vs. deslocamento:** ambas as normas são invariantes a reescalas positivas ($\mathbf{x} \mapsto 3\mathbf{x}$), enquanto somar um deslocamento constante ($\mathbf{x} \mapsto \mathbf{x} + 10$) altera `RMSNorm`, mas deixa `LayerNorm` inalterada. Descartar $\mu$ e $\boldsymbol{\beta}$ economiza uma passagem de redução na HBM por token.

<!--en:36fa3566-->
::: {.slide title="A Normalização Consulta–Chave (QK-Norm) Limita os Logits"}

<!--en:0821ecab-->
[Estabilidade da Atenção]{.kicker}

<!--en:f7c75717-->
- **Explosão quadrática dos logits:** se as normas espectrais de $\mathbf{W}_q$ e $\mathbf{W}_k$ crescem por um fator $\lambda$ durante o treinamento, os logits de atenção $\mathbf{q}_i^\top \mathbf{k}_j / \sqrt{d_h}$ crescem como **$\lambda^2$**, saturando o softmax.

<!--en:0d385a2e-->
- **`QK-Norm` por cabeça:** aplicar `RMSNorm` de largura $d_h$ às consultas e chaves impõe $\|\hat{\mathbf{q}}_i\|_2 = \|\hat{\mathbf{k}}_j\|_2 = \sqrt{d_h}$, garantindo uma cota rígida por Cauchy–Schwarz:
  $$\frac{|\hat{\mathbf{q}}_i^\top \hat{\mathbf{k}}_j|}{\sqrt{d_h}} \le \sqrt{d_h}$$

<!--en:71030f11-->
::: {.slide title="Invariância Empírica de Logits e Entropia sob QK-Norm"}

<!--en:7a0e5db5-->
[Verificação da QK-Norm]{.kicker}

<!--en:18b06421-->
Escalar $\mathbf{W}_q$ e $\mathbf{W}_k$ por $\lambda \in \{1, 4, 16\}$ em $n = 64$ tokens aleatórios ($d_h = 64$, entropia uniforme $\ln 64 \approx 4.16$ nats) demonstra o colapso do softmax e a recuperação proporcionada pela `QK-Norm`:

<!--en:1175030b-->
::: {.slide title="A QK-Norm Mantém Fixas a Dispersão dos Logits e a Entropia"}

<!--en:7a0e5db5-2-->
[Verificação da QK-Norm]{.kicker}

<!--en:df5cff3c-->
Sem `QK-Norm`, um crescimento de $16\times$ nos pesos infla o desvio padrão dos logits em $16^2 = 256\times$ e colapsa a entropia de atenção para $\approx 0.01\text{--}0.03$ nats (*one-hot*); com `QK-Norm`, a dispersão dos logits ($\approx 1.0$) e a entropia ($\approx 3.7$) permanecem totalmente invariantes.

<!--en:ef75e1ef-->
::: {.slide title="A Rede Feed-Forward como Memória Chave–Valor"}

<!--en:d1fa7d93-->
[Mistura de Canais]{.kicker}

<!--en:30ec0071-->
- Escrever a FFN de duas camadas em função das colunas $\mathbf{w}_{1,j} \in \mathbb{R}^d$ de $\mathbf{W}_1$ e das linhas $\mathbf{w}_{2,j} \in \mathbb{R}^d$ de $\mathbf{W}_2$ revela um banco de memória endereçado por conteúdo (Geva et al., 2021):
  $$\mathrm{FFN}_{\mathrm{GELU}}(\mathbf{x}) = \sum_{j=1}^{4d} \mathrm{GELU}(\mathbf{x}^\top \mathbf{w}_{1,j})\, \mathbf{w}_{2,j}$$

<!--en:62aa7037-->
- **Fatia dominante de parâmetros:** duas matrizes $d \times 4d$ guardam $8d^2$ parâmetros ($3{,}072$ posições detectoras por bloco no GPT-2 Small).

<!--en:c3d7788e-->
::: {.slide title="De MLPs GELU para Redes SwiGLU com Porta"}

<!--en:05e292cd-->
[Redes Feed-Forward com Porta]{.kicker}

<!--en:0e6886c9-->
- Os Transformers modernos substituem o MLP `GELU` de duas matrizes por uma rede **`SwiGLU`** com porta e sem viés (Shazeer, 2020):
  $$\mathrm{FFN}_{\mathrm{SwiGLU}}(\mathbf{x}) = \bigl(\mathrm{SiLU}(\mathbf{x}\mathbf{W}_g) \odot (\mathbf{x}\mathbf{W}_1)\bigr)\mathbf{W}_2$$

<!--en:091bf24c-->
- **Igualando o orçamento de $8d^2$:** encolher a largura oculta de $4d$ para $d_{\text{ff}} = \operatorname{round}(\frac{8}{3}d)$ mantém a contagem de parâmetros das 3 matrizes em $3 \times d \times \frac{8}{3}d = 8d^2$.

<!--en:37fb06bc-->
::: {.slide title="Ambas as Variantes de FFN em uma Única Classe com Mesmos Parâmetros"}

<!--en:12e5b97f-->
[Implementação de FeedForward]{.kicker}

<!--en:aea5dd9f-->
Nosso módulo `FeedForward` alterna de forma limpa entre um MLP `GELU` de largura $4d$ e uma rede `SwiGLU` de largura $\frac{8}{3}d$ mantendo exatamente o mesmo orçamento de $8d^2$ parâmetros e FLOPs:

<!--en:9ff50588-->
Em $d = 256$, `act='gelu'` usa $2 \times 256 \times 1024 = 524{,}288$ parâmetros, enquanto `act='swiglu'` usa $3 \times 256 \times 683 = 524{,}544$ parâmetros ($8.004\,d^2$ devido ao arredondamento $\frac{8}{3}\cdot 256 = 682.67 \to 683$).

<!--en:61b15b2f-->
::: {.slide title="Um Único TransformerBlock Configurável e Censo de Parâmetros"}

<!--en:3deca60b-->
[Bloco Unificado e Censo]{.kicker}

<!--en:a4a7966c-->
`TransformerBlock` unifica `norm` (`'rms'` ou `'layer'`), `act` (`'swiglu'` ou `'gelu'`), `pre_norm`, `bias` e ganchos conectáveis `attn_factory` / `ffn_factory`, mantendo sempre $\approx 12d^2$ parâmetros:

<!--en:c0bba112-->
**A regra prática de $12d^2$:** em todo bloco denso com $H_{\text{kv}} = H$, a atenção multicabeça guarda **$4d^2$** parâmetros ($\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v, \mathbf{W}_o$) e a FFN guarda **$8d^2$** parâmetros, totalizando **$12d^2$** por camada ($7.08\text{M}$ por bloco em $d = 768$ do GPT-2).

<!--en:f4f3c16f-->
::: {.slide title="Teste de Conceitos: Projetando um Bloco Transformer"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:38a668a3-->
Resolva as três questões de projeto a seguir:

<!--en:361209a4-->
1. **Armadilha de ablação injusta:** um pesquisador substitui uma FFN `GELU` de largura $4d$ em $d = 768$ por uma FFN `SwiGLU`, mas esquece de reduzir a largura oculta de $4d = 3{,}072$ para $\frac{8}{3}d = 2{,}048$. Quantos parâmetros extras por bloco foram adicionados acidentalmente?

<!--en:7a60198c-->
2. **Escala com `QK-Norm`:** sem `QK-Norm`, multiplicar $\mathbf{W}_q$ e $\mathbf{W}_k$ por $\lambda = 8$ escala o desvio padrão dos logits de atenção por qual fator? E qual é o fator com `QK-Norm`?

<!--en:77c416a9-->
3. **Escala em profundidade:** em um modelo pré-normalizado de 32 blocos, por qual fator o GPT-2 escala o desvio padrão inicial de $\mathbf{W}_o$ e $\mathbf{W}_2$?

<!--en:557b98b6-->
**Respostas:**

<!--en:ca381658-->
1. **$+4d^2 \approx 2.36\text{M}$ de parâmetros extras por bloco** ($12d^2 = 7.08\text{M}$ vs. $8d^2 = 4.72\text{M}$, aumento de $50\%$ no tamanho da FFN), confundindo qualidade arquitetural com capacidade do modelo.

<!--en:fb855a40-->
2. **$\lambda^2 = 64\times$** sem `QK-Norm` (levando o softmax ao regime *one-hot*); **$1\times$ (invariante)** com `QK-Norm`.

<!--en:8bcfa971-->
3. **$1 / \sqrt{2L} = 1 / \sqrt{64} = 1/8 = 0.125$**, mantendo em $O(1)$ a soma das variâncias de todos os $2L = 64$ ramos residuais.

<!--en:94e38d41-->
::: {.slide title="Resumo: Anatomia e Estabilidade do Bloco Transformer"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:315df129-->
- **Mistura de tokens ($4d^2$) + mistura de canais ($8d^2$):** atenção multicabeça e FFN `SwiGLU` ($d_{\text{ff}} = \frac{8}{3}d$) totalizam $12d^2$ parâmetros por bloco.

<!--en:ad760aa0-->
- **Pré-normalização + escala de saída $1/\sqrt{2L}$:** preserva a via expressa identidade dos gradientes mantendo a variância acumulada do fluxo em $O(1)$ ao longo da profundidade $L$.

<!--en:19742837-->
- **`RMSNorm` e `QK-Norm`:** normalização rápida de escala e cota de Cauchy–Schwarz nos logits ($\le \sqrt{d_h}$).

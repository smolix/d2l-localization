<!--en:a8637903-->
# Adam e AdamW

<!--en:ef5fe0e6-->
Na :numref:`sec_test_models`, o SGD simples em minilotes exigiu uma taxa de aprendizado de $\eta = 0.5$ em `TinyLM` para atingir uma perda de cerca de $2.1$ nats/byte. O Adam com $\eta = 3 \times 10^{-3}$, uma taxa de aprendizado mais de cem vezes menor, atinge $1.59$ nats/byte nos mesmos $2{,}000$ passos, como mediremos abaixo. Por que um otimizador com taxa de aprendizado nominal cem vezes menor treina mais rápido, e por que ele é o padrão universal para Transformers?

<!--en:894e3ede-->
O momento (:numref:`sec_momentum`) calcula a média dos gradientes ao longo do tempo, mas ainda aplica um único tamanho de passo escalar a todos os parâmetros. Contudo, em redes profundas, e especialmente em Transformers, as magnitudes dos gradientes variam por ordens de grandeza entre embeddings, projeções de atenção, camadas de MLP e parâmetros de normalização. O **Adam** (*estimação adaptativa de momentos*, :citet:`Kingma.Ba.2014`) combina momento com um pré-condicionador de gradiente por raiz quadrada média (RMS) em cada coordenada, desenvolvido a partir do **AdaGrad** :cite:`Duchi.Hazan.Singer.2011` e do **RMSProp** :cite:`Tieleman.Hinton.2012`. Dividir a atualização de cada coordenada por sua própria escala histórica de gradiente transforma a taxa de aprendizado $\eta$ em um comprimento de passo direto no espaço de parâmetros, em vez de um multiplicador sobre gradientes brutos.

<!--en:8315c05e-->
Essa mesma divisão por coordenada, contudo, compromete a regularização $\ell_2$ padrão: adicionar $\frac{\lambda}{2}\|\mathbf{x}\|^2$ à perda reescalona a taxa de decaimento de cada peso pelo inverso de sua escala de gradiente. :citet:`Loshchilov.Hutter.2019` resolveram esse problema desacoplando o decaimento de pesos do pré-condicionador adaptativo, criando o **AdamW**. Nesta seção, percorremos a evolução do AdaGrad e do RMSProp até o Adam, medimos escalas de gradiente por coordenada e comparamos o Adam ao SGD com momento em `TinyLM`, deduzimos o AdamW bem como sua escala de tempo de decaimento de pesos $\tau = 1/(\eta\lambda)$ e sua norma de equilíbrio, e detalhamos quais grupos de parâmetros devem ficar isentos do decaimento de pesos.

<!--en:8056206f-->
## Taxas de Aprendizado Adaptativas por Coordenada

<!--en:a42d48be-->
### AdaGrad e RMSProp

<!--en:1ba631ca-->
Em modelos com características esparsas ou heterogêneas (como embeddings de tokens, nos quais tokens comuns aparecem em todo minilote e tokens raros aparecem apenas ocasionalmente), uma única taxa de aprendizado global não atende bem a todas as coordenadas. O **AdaGrad** :cite:`Duchi.Hazan.Singer.2011` acumula elemento a elemento a soma móvel dos gradientes ao quadrado $\mathbf{s}_t$ e escalona o passo de cada coordenada inversamente por $\sqrt{\mathbf{s}_t + \epsilon}$:

<!--en:f0633bad-->
em que $\mathbf{s}_0 = \mathbf{0}$ e $\epsilon > 0$ evita divisão por zero. Em um vale alinhado aos eixos, escalonar cada coordenada pela magnitude de seu próprio gradiente cancela automaticamente a diferença direcional de curvatura, atuando como uma aproximação baseada apenas em gradientes para o pré-condicionador diagonal da :numref:`subsec_gd-preconditioning` (:numref:`subsec_mdl-per-coordinate`).

<!--en:0a169e47-->
Como $\mathbf{s}_t$ acumula gradientes ao quadrado monotonicamente sem limite, o tamanho de passo efetivo do AdaGrad decai como $O(t^{-1/2})$ sob gradientes estocásticos persistentes, paralisando por fim o progresso em redes profundas não convexas. O **RMSProp** :cite:`Tieleman.Hinton.2012` substitui a soma acumulada por uma média móvel exponencial (EMA) $\mathbf{v}_t$ dos gradientes ao quadrado sobre uma janela de $\sim 1/(1-\beta_2)$ passos:

<!--en:7ba73e1a-->
*(Nota: seguindo a notação padrão de otimização, $\mathbf{v}_t$ denota aqui a média de segundo momento dos gradientes ao quadrado, e não o vetor de velocidade da :numref:`sec_momentum`.)* Ao esquecer gradientes antigos, o RMSProp mantém um tamanho de passo que não desaparece mesmo partindo de uma taxa de aprendizado moderada $\eta = 0.4$:

<!--en:7913f864-->
Observe duas propriedades da :eqref:`eq_rmsprop`:

<!--en:246c077e-->
1. **Amplificação dos primeiros passos sem correção de viés:** como $\mathbf{v}_0 = \mathbf{0}$, o primeiro passo tem $\mathbf{v}_1 = (1 - \beta_2)\mathbf{g}_1^2$, causando um salto inicial exagerado de magnitude $\eta/\sqrt{1-\beta_2} \approx 3.16\,\eta$ em $\beta_2 = 0.9$ (e $31.6\,\eta$ em $\beta_2 = 0.999$).

<!--en:a4103cec-->
2. **Comprimento de passo normalizado:** sempre que o gradiente de uma coordenada tem magnitude aproximadamente estável, $\sqrt{v_t} \approx |g_t|$ e a atualização tem magnitude $\approx \eta$, por menor que $|g_t|$ se torne. Perto de um mínimo, um método adaptativo com taxa constante oscila, portanto, dentro de uma vizinhança $O(\eta)$ até que $\eta$ seja reduzida por um cronograma (:numref:`sec_scheduler`).

<!--en:7d762b3b-->
### Adam e Correção de Viés

<!--en:d91eeacc-->
O **Adam** :cite:`Kingma.Ba.2014` combina uma EMA do primeiro momento (momento, $\mathbf{m}_t$) com uma EMA do segundo momento não centralizado ($\mathbf{v}_t$) e aplica **correção de viés** exata a ambos os estimadores. Desenrolar $\mathbf{v}_t = (1-\beta_2)\sum_{s=1}^t \beta_2^{t-s}\mathbf{g}_s^2$ a partir de $\mathbf{v}_0 = \mathbf{0}$ mostra que os pesos somam $1 - \beta_2^t$ em vez de $1$. Dividir por $1 - \beta_1^t$ e $1 - \beta_2^t$ produz estimadores de momentos não viesados $\hat{\mathbf{m}}_t$ e $\hat{\mathbf{v}}_t$:

<!--en:7a1252af-->
A atualização dos parâmetros divide o primeiro momento corrigido de viés pela escala RMS da coordenada $\sqrt{\hat{\mathbf{v}}_t}$:

<!--en:5c2b5f66-->
Os valores padrão usuais são $\beta_1 = 0.9$, $\beta_2 = 0.999$ (ou $\beta_2 = 0.95$ no treinamento de grandes modelos de linguagem :cite:`brown2020language`) e $\epsilon = 10^{-8}$. Em $t = 1$, temos $\hat{\mathbf{m}}_1 = \mathbf{g}_1$ e $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$, de modo que o passo inicial é exatamente $-\eta\,\operatorname{sign}(\mathbf{g}_1)$.

<!--en:e2a17231-->
De modo mais geral, reescalonar qualquer coordenada da função objetivo por uma constante positiva $c > 0$ multiplica tanto $\hat{m}_{t,i}$ quanto $\sqrt{\hat{v}_{t,i}}$ por $c$, deixando sua razão invariante (para $\epsilon \to 0$). Assim, **sob o Adam, $\eta$ especifica diretamente um comprimento de passo por coordenada no espaço de parâmetros**: uma coordenada com sinal de gradiente consistente move-se em $\approx \eta$ por passo, enquanto uma coordenada dominada por ruído de média zero move-se em $\approx \eta\sqrt{(1-\beta_1)/(1+\beta_1)} \approx 0.23\,\eta$.

<!--en:bf6d195e-->
Implementar o Adam do zero requer manter o contador de passos $t$ e os dois buffers $(\mathbf{m}, \mathbf{v})$ para cada tensor de parâmetros:

<!--en:bf97666a-->
## Adam em um Modelo de Linguagem

<!--en:0b5e2a05-->
### Escalas de Gradiente e Comparação com o SGD em `TinyLM`

<!--en:55d22636-->
Por que o escalonamento por coordenada é tão decisivo para Transformers? Para medir as escalas de gradiente ao longo de `TinyLM` (:numref:`subsec_tinylm`), carregamos primeiro o conjunto de dados `WikiText103` ($b = 64$, comprimento de janela $64$):

<!--en:cf723051-->
Em seguida, definimos `gradients(model, data)` para calcular o gradiente RMS de cada tensor de parâmetros sobre $10$ minilotes, `snapshot(model)` para clonar os valores dos parâmetros e uma instância inicial de `TinyLM` com o Adam ($\eta = 3 \times 10^{-3}$):

<!--en:a9ff1c09-->
Agrupando os tensores nos $8$ tipos funcionais de parâmetros via `rms_by_kind`, comparamos as magnitudes RMS de seus gradientes no passo $0$ e no passo $500$ ao lado do comprimento de passo normalizado do Adam $\|\Delta\mathbf{x}\|_{\text{RMS}} / \eta$:

<!--en:4bbed372-->
As magnitudes brutas dos gradientes abrangem uma **faixa de $40\times$** na inicialização (de $\sim 2 \times 10^{-4}$ nos embeddings de tokens até $\sim 7 \times 10^{-3}$ nos vieses) e uma **faixa de $15\times$** no passo $500$. Sob o SGD, uma única taxa de aprendizado escalar move os grupos com os maiores gradientes (vieses, LayerNorm, cabeça de saída) $15\text{--}40\times$ mais rápido do que os embeddings; sob o Adam, o tamanho de passo normalizado em todos os oito grupos de parâmetros permanece dentro de uma faixa estreita de $2\times$ ($0.1\eta\text{--}0.3\eta$, próximo da razão de puro ruído $\sqrt{(1-\beta_1)/(1+\beta_1)} \approx 0.23$).

<!--en:9fc21fb7-->
Como as escalas de gradiente em `TinyLM` situam-se em torno de $10^{-4}\text{--}10^{-2}$ e a EMA do Adam inclui $(1-\beta_1) = 0.1$, o Adam em $\eta \sim 3 \times 10^{-3}$ produz passos nos parâmetros de magnitude comparável à do SGD com momento $0.9$ em $\eta \sim 0.3$. Para comparar ambos os otimizadores em $3$ sementes compartilhadas, configuramos primeiro as funções construtoras de modelo e otimizador `make_lm`, `make_sgd` e `make_adam`:

<!--en:b105798f-->
Em seguida, varremos o SGD com momento sobre $\eta \in \{0.1, 0.3, 0.5, 1.0\}$ e o Adam sobre $\eta \in \{3 \times 10^{-4}, 10^{-3}, 3 \times 10^{-3}, 10^{-2}, 3 \times 10^{-2}\}$ partindo de pesos iniciais idênticos por semente:

<!--en:60a250e9-->
Resumindo cada otimizador em sua melhor taxa de aprendizado (`best_rate`), comparamos a faixa utilizável de taxas de aprendizado (dentro de $0.15$ nats do ótimo), o número de passos até atingir $1.8$ nats, os maiores picos de perda em um único passo e as trajetórias suavizadas da perda:

<!--en:7102bfae-->
Em `TinyLM`, o Adam atinge a perda-alvo de $1.8$ nats em quase metade dos passos do SGD com momento ($650\text{--}800$ vs. $1{,}100\text{--}1{,}500$), termina com perda final menor, opera em uma janela utilizável de taxas de aprendizado de $10\times$ ($10^{-3}$ a $10^{-2}$) e permanece finito até mesmo em $\eta = 3 \times 10^{-2}$ porque o comprimento normalizado de sua atualização é limitado por $\eta$. A melhor taxa do SGD, $\eta = 0.3$, fica a apenas um ponto de grade da divergência: seus piores picos de perda em um único passo são várias vezes maiores que os do Adam e, em $\eta = 0.5$, a maioria das execuções diverge para `inf`. Em Transformers maiores com vocabulários de subpalavras, essa vantagem amplia-se ainda mais devido à heterogeneidade da hessiana entre blocos :cite:`Zhang.Chen.Ding.ea.2024` e às frequências de tokens de cauda pesada :cite:`Kunstner.Chen.Lavington.ea.2023,Kunstner.Yadav.Milligan.ea.2024`.

<!--en:333a8557-->
Nesta execução, um pico atrasa tanto uma semente do SGD que ela nunca atinge $1.8$.

<!--en:f11b62d5-->
### O Papel de $\epsilon$ e os Limites da Estimativa do Segundo Momento

<!--en:6dbe2a5b-->
Na :eqref:`eq_adam-update`, $\epsilon$ limita a máxima taxa de aprendizado efetiva por coordenada em $\eta / \epsilon$; no limite $\epsilon \gg \sqrt{\hat{v}_{t,i}}$, o Adam reduz-se ao SGD com momento com tamanho de passo $(1-\beta_1)\eta/\epsilon$. Por outro lado, quando $\beta_2$ é pequeno demais, uma estimativa de segundo momento de memória curta pode dar peso maior a gradientes pequenos frequentes do que a gradientes grandes opostos ocasionais — fenômeno usado por :citet:`Reddi.Kale.Kumar.2019` para construir um contraexemplo convexo periódico sintético ($+4, -1, -1$) no qual o Adam com $\beta_2$ pequeno deixa de convergir (:numref:`subsec_mdl-adam-counterexample`; Exercício :exref:`ex_adam-two-repairs-variance-estimate`). Na prática, manter $\beta_2 \in [0.95, 0.999]$ evita essa patologia sem exigir máximos móveis monotônicos (AMSGrad).

<!--en:faf73fbb-->
## Decaimento de Pesos Desacoplado (AdamW)

<!--en:7b574ad8-->
### Regularização $\ell_2$ Acoplada vs. Decaimento de Pesos Desacoplado

<!--en:6529a6bf-->
Sob o SGD simples (:numref:`sec_weight_decay`), adicionar uma penalidade $\ell_2$ igual a $\frac{\lambda}{2}\|\mathbf{x}\|^2$ à função objetivo soma $\lambda\mathbf{x}_t$ ao gradiente, o que é matematicamente idêntico a contrair os pesos por $(1 - \eta\lambda)$ antes de cada passo:

<!--en:52fe8f24-->
Quando o gradiente penalizado $\mathbf{g}_t + \lambda\mathbf{x}_t$ alimenta o Adam, porém, o termo de penalidade é dividido pelo pré-condicionador da coordenada $\sqrt{\hat{v}_{t,i}} + \epsilon$:

<!--en:35729dec-->
Sob regularização $\ell_2$ acoplada, pesos com pequenos gradientes da perda sofrem decaimento até $10^3\times$ mais agressivo do que pesos com gradientes grandes — ou, quando $\lambda|x_{t,i}|$ domina o gradiente da perda, o Adam normaliza a penalidade por sua própria magnitude e empurra o peso rumo a zero à velocidade $\eta$ por passo até que $\lambda|x| \sim |g_{\text{loss}}|$.

<!--en:0d7dd9bb-->
:citet:`Loshchilov.Hutter.2019` introduziram o **AdamW**, que desacopla o decaimento de pesos do passo adaptativo de gradiente:

<!--en:3744beaf-->
em que $\hat{\mathbf{m}}_t$ e $\hat{\mathbf{v}}_t$ são calculados unicamente a partir do gradiente da perda nos dados $\mathbf{g}_t$.

<!--en:1d103323-->
Para comparar a ausência de decaimento, `Adam + l2` acoplado e `AdamW` desacoplado em `TinyLM`, definimos primeiro `matrix_rms` para medir o RMS elemento a elemento das matrizes de pesos 2D fora dos embeddings e `train_tracked` para registrar tanto as perdas por passo quanto o RMS matricial a cada $250$ passos:

<!--en:7b802673-->
Executar as três configurações por $1{,}000$ passos em $\eta = 3 \times 10^{-3}$ e $\lambda = 0.1$ a partir de uma semente compartilhada evidencia a diferença marcante entre a penalidade $\ell_2$ acoplada e o decaimento de pesos desacoplado:

<!--en:8f23c06c-->
O `Adam + l2` acoplado em $\lambda = 0.1$ colapsa as matrizes ocultas de pesos de um RMS inicial de $0.045$ para $< 0.003$, destruindo a representação da rede e estagnando na entropia unigrama da frequência de bytes ($\sim 3.2$ nats/byte). O `AdamW` desacoplado treina de forma limpa ao lado do baseline sem regularização, mantendo limitado o crescimento dos pesos.

<!--en:c41f0208-->
### A Escala de Tempo do Decaimento e a Norma de Equilíbrio

<!--en:3d808424-->
Escrevendo $\mathbf{u}_t = \hat{\mathbf{m}}_t / (\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$ para a direção de atualização normalizada do Adam e desenrolando a :eqref:`eq_adamw` ao longo de $t$ passos, obtemos

<!--en:b2eb197f-->
Assim, o AdamW expressa os parâmetros $\mathbf{x}_t$ como uma média móvel exponencialmente ponderada de atualizações passadas com fator de decaimento $1 - \eta\lambda \approx e^{-\eta\lambda}$ e **escala de tempo de decaimento** característica de

<!--en:b9b66ece-->
passos :cite:`Wang.Aitchison.2025`. Em $\eta = 3 \times 10^{-3}$ e $\lambda = 0.1$, a escala de tempo do decaimento é $\tau = 1 / 0.0003 \approx 3{,}333$ passos. Em uma execução de $T$ passos, o decaimento de pesos atua ao longo de $T / \tau = T\eta\lambda$ escalas de tempo.

<!--en:6c1dcbd9-->
Em execuções mais longas que $\tau = 1/(\eta\lambda)$, os pesos iniciais desaparecem e cada coordenada $x_{t,i}$ atinge uma **norma de equilíbrio** estocástica na qual a contração por passo $\eta\lambda x_{t,i}$ equilibra a injeção de atualizações normalizadas $-\eta n_{t,i}$ (com $n_{t,i} = g_{t,i}/\sqrt{\hat{v}_{t,i}}$ de quadrado médio unitário $\sigma^2 \approx 1$). Exatamente pela mesma recursão de variância da bola de ruído do SGD (:numref:`sec_sgd`) com $\lambda_{\text{decay}}$ no lugar da curvatura:

<!--en:fc419ecd-->
Estabilizar a magnitude RMS dos pesos em $\text{RMS}(\mathbf{x}_\infty) \propto \sqrt{\eta / (2\lambda)}$ estabiliza a **taxa relativa de atualização angular** das matrizes de pesos normalizadas em $\eta / \text{RMS}(\mathbf{x}_\infty) \propto \sqrt{2\eta\lambda}$ (*equilíbrio rotacional*, :citet:`Kosson.Messmer.Jaggi.2024`), evitando o crescimento descontrolado em passeio aleatório $\sqrt{t}$ de pesos sem regularização, que de outro modo reduziria o passo angular efetivo como $1/\sqrt{t}$ em longas execuções de pré-treinamento :cite:`DAngelo.Andriushchenko.Varre.ea.2024`. Ao varrer $\eta$, manter fixa a contração por passo $s = \eta\lambda$ (e portanto a escala de tempo $\tau = 1/s$) desacopla a busca pela taxa de aprendizado da escala de tempo do decaimento :cite:`Loshchilov.Hutter.2019,Wang.Aitchison.2025,Bergsma.Dey.Gosal.ea.2025b`.

<!--en:04ee3719-->
### Parâmetros Isentos de Decaimento de Pesos e Memória de Estado do Otimizador

<!--en:6842756a-->
Receitas padrão para Transformers aplicam decaimento de pesos desacoplado às matrizes de pesos e isentam os vieses e os parâmetros de normalização. O OLMo 2 isenta adicionalmente as tabelas de embeddings, e adotamos essa escolha aqui. O decaimento é então aplicado **apenas às matrizes internas de projeção 2D** ($90\%$ de `TinyLM`), enquanto dois grupos de parâmetros ficam isentos ($\lambda = 0$):

<!--en:834db49d-->
1. **Vieses 1D e vetores de ganho e deslocamento de LayerNorm/RMSNorm:** as escalas de normalização começam próximas de $1$ e controlam diretamente a variância das características; fazê-las decair rumo a zero distorce as ativações das camadas em vez de regular a velocidade de atualização angular.

<!--en:9fba5b40-->
2. **Tabelas de embeddings de tokens e posicionais (a isenção do OLMo 2):** as linhas de embeddings de tokens recebem gradientes apenas quando o respectivo token aparece em um minilote, ao passo que o decaimento desacoplado encolhe todas as linhas a cada passo, colapsando representações de tokens raros e inflando gradientes de LayerNorm nas camadas seguintes :cite:`OLMo.2025`.

<!--en:ef05da27-->
### Memória de Estado do Otimizador

<!--en:22924577-->
Por fim, manter os dois buffers por parâmetro $(\mathbf{m}_t, \mathbf{v}_t)$ dobra o consumo estático de memória dos parâmetros. Em ponto flutuante de 32 bits ($4$ bytes por escalar), cada parâmetro treinável requer **$16$ bytes** de memória no dispositivo: $4$ bytes para o parâmetro $\mathbf{x}$, $4$ bytes para o gradiente $\mathbf{g}$ e $8$ bytes para o estado do AdamW $(\mathbf{m}, \mathbf{v})$ (:numref:`sec_memory_precision`). Para um modelo de $10^9$ parâmetros, só o estado do otimizador consome $8\text{ GB}$ antes de armazenar qualquer ativação. Congelar parâmetros (deixando-os de fora do otimizador) ou quantizar/fatorar $(\mathbf{m}, \mathbf{v})$ elimina ou comprime diretamente esse sobrecusto de $8$ bytes por parâmetro.

<!--en:d7363093-->
Enquanto o AdamW normaliza cada elemento de peso independentemente, matrizes de pesos 2D atuam como operadores lineares sobre vetores de ativação. A :numref:`sec_muon` investiga se podemos ir ainda melhor normalizando a atualização de cada matriz de pesos 2D como um operador inteiro em vez de elemento por elemento.

<!--en:30ac03ff-->
## Resumo

<!--en:45a7a112-->
O **AdaGrad** escalona cada coordenada inversamente pela raiz da soma acumulada de seus gradientes ao quadrado, o **RMSProp** substitui essa soma ilimitada por uma média móvel exponencial com esquecimento $\mathbf{v}_t$, e o **Adam** acrescenta momento de primeira ordem $\mathbf{m}_t$ junto com as correções de viés $1 - \beta_1^t$ e $1 - \beta_2^t$. Dividir $\hat{\mathbf{m}}_t$ por $\sqrt{\hat{\mathbf{v}}_t}$ torna o Adam invariante ao reescalonamento diagonal do gradiente, transformando $\eta$ em um comprimento de passo direto por coordenada no espaço de parâmetros e equalizando magnitudes de atualização entre grupos de parâmetros de um Transformer cujos gradientes brutos diferem em $15\text{--}40\times$. O **AdamW** desacopla o decaimento de pesos $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\hat{\mathbf{m}}_t/(\sqrt{\hat{\mathbf{v}}_t}+\epsilon)$ do pré-condicionador adaptativo, estabelecendo uma escala de tempo uniforme de decaimento $\tau = 1/(\eta\lambda)$, um RMS de equilíbrio dos pesos proporcional a $\sqrt{\eta/(2\lambda)}$ e um passo angular relativo estável proporcional a $\sqrt{2\eta\lambda}$. Receitas padrão aplicam decaimento apenas às matrizes de pesos 2D enquanto isentam vieses 1D e parâmetros de normalização (e, seguindo o OLMo 2, tabelas de embeddings), respondendo $(\mathbf{m}_t, \mathbf{v}_t)$ por $8$ dos $16$ bytes por parâmetro treinável em `float32`.

<!--en:2294243a-->
## Exercícios

<!--en:8a807910-->
1. [code] **Rotação de coordenadas vs. invariância de escala diagonal.**
    1. Verifique com `adam_2d` em `d2l.f_valley` que o Adam é invariante ao reescalonamento da função objetivo por $c > 0$ (para $c \gg \epsilon$) e à mudança de $\lambda_2$ de $4$ para $400$.
    1. Gire o vale em $45^\circ$ via $f(\mathbf{x}) = 0.05(x_1 + x_2)^2 + (x_1 - x_2)^2$. Execute `adagrad_2d`, `rmsprop_2d` e `adam_2d` em $\eta = 0.4$ por $2{,}000$ passos nos vales sem rotação e rotacionado (bem como com $\lambda_2 = 400$), e explique por que girar a autobase para fora dos eixos coordenados restaura o mau condicionamento para pré-condicionadores diagonais.
   :exlabel:`ex_adam-rotation`

<!--en:5dab189c-->
1. [code] **Ciclos-limite com taxa constante e AMSGrad.** ●
    1. Mostre que, se uma coordenada 1D alterna como $x_t = (-1)^t a$ em $f(x) = \frac{\lambda}{2}x^2$ sob o Adam, sua amplitude é $a = \frac{1-\beta_1}{1+\beta_1}\frac{\eta}{2}$ independentemente de $\lambda$.
    1. Execute `adam_2d` em `f_valley` por $20{,}000$ passos e explique por que a iterada aproxima-se a menos de $10^{-40}$ da origem enquanto $\hat{v}_t$ ainda lembra os gradientes iniciais, mas é então ejetada assim que $\hat{v}_t$ decai abaixo do limiar de estabilidade do momento. Verifique que substituir $\hat{v}_t$ por $\max_{s \le t} \hat{v}_s$ (AMSGrad) impede a ejeção.
   :exlabel:`ex_adam-constant-rate`

<!--en:661a48c7-->
1. [extended] **Tokens frequentes e raros e taxas de aprendizado por grupo.**
    1. Seguindo :citet:`Kunstner.Yadav.Milligan.ea.2024`, particione os $256$ valores de bytes de `WikiText103` em tokens frequentes ($\ge 0.1\%$) e raros ($< 0.1\%$), e compare a perda de validação em cada grupo sob o SGD ajustado com momento, o Adam e a descida pelo sinal com momento ($\eta\,\operatorname{sign}(\mathbf{m}_t)$).
       :exlabel:`ex_adam-frequent-and-rare-tokens`
    1. Atribua taxas de aprendizado separadas aos três grupos de parâmetros de `TinyLM` (embeddings, matrizes 2D, vetores 1D) sob o SGD com momento e meça quanto da diferença entre SGD e Adam é eliminado pelo escalonamento por grupo em comparação ao escalonamento por coordenada.
       :exlabel:`ex_adam-per-group-learning-rates`

<!--en:0765ea34-->
1. [code] **Gradientes periódicos adversariais e reparos do segundo momento.** Na sequência 3-periódica $f_t(x) = 4x$ ($t \equiv 1 \pmod 3$) e $f_t(x) = -x$ caso contrário em $x \in [-1, 1]$ :cite:`Reddi.Kale.Kumar.2019`, execute o Adam com $\beta_1 = 0, \beta_2 = 1/17, \eta_t = 0.5/\sqrt{t}$ e compare-o ao AMSGrad e ao Yogi :cite:`Zaheer.Reddi.Sachan.ea.2018`.
   :exlabel:`ex_adam-two-repairs-variance-estimate`

<!--en:dc804bc8-->
1. **Dois limites do AdamW e equilíbrio rotacional.**
   :exlabel:`ex_adamw-two-limits`
    1. Para $x_{t+1} = (1 - \eta\lambda)x_t - \eta n_t$, deduza o equilíbrio determinístico $|x_\infty| = 1/\lambda$ quando $n_t = -1$ é constante, o equilíbrio sob ruído de média zero $\mathbb{E}[x_\infty^2] \approx \eta/(2\lambda)$ quando $n_t$ é i.i.d. com $\mathbb{E}[n_t]=0, \mathbb{E}[n_t^2]=1$, e o equilíbrio misto $\mathbb{E}[x_\infty^2] \approx \bar{n}^2/\lambda^2 + \eta/(2\lambda)$ quando $n_t = \bar{n} + \xi_t$.
    1. Simule $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\mathbf{u}_t$ em $\mathbb{R}^{1000}$ com $\mathbf{u}_t \perp \mathbf{x}_t$ :cite:`Kosson.Messmer.Jaggi.2024` para verificar que o RMS de equilíbrio coincide com $\sqrt{\eta/(2\lambda)}$ e que o ângulo de rotação por passo coincide com $\sqrt{2\eta\lambda}$.

<!--en:6ca9574e-->
1. [code] **Busca conjunta em $(\eta, \lambda)$ e isenções por grupo de parâmetros.** ●
    1. Treine `TinyLM` em $8{,}000$ janelas sobrepostas de `d2l.TimeMachine` por $800$ passos sobre uma grade de $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}\}$ e $\lambda$, comparando a parametrização por $\lambda$ com a contração por passo $s = \eta\lambda$.
       :exlabel:`ex_adamw-joint-search`
    1. Compare a perplexidade de validação em `WikiText103` para $\lambda \in \{0.5, 1.0\}$ ao aplicar decaimento a todos os parâmetros versus aplicar decaimento apenas às matrizes de pesos 2D (:numref:`subsec_adamw-what-not-to-decay`), e identifique se isentar embeddings ou vetores 1D responde pela maior parte do ganho.
       :exlabel:`ex_adamw-exemptions`

<!--en:0b71c54f-->
[Discussões](https://d2l.discourse.group/t/1078)

<!--en:d5ba59f0-->
[Discussões](https://d2l.discourse.group/t/1079)

<!--en:2ecbc1b4-->
Métodos de Taxa de Aprendizado Adaptativa: AdaGrad, RMSProp, Adam e AdamW<br>**escalonamento RMS por coordenada · correção de viés · invariância do comprimento de passo · decaimento de pesos desacoplado · escala de tempo e norma de equilíbrio**

<!--en:97a0d94f-->
::: {.slide title="Por Que Transformers Precisam de Taxas de Aprendizado por Coordenada"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:08656d77-->
- **Disparidade de 40× nos gradientes entre camadas:** em um Transformer, as magnitudes brutas dos gradientes diferem em $15\text{--}40\times$ entre embeddings de tokens, projeções de atenção, camadas de MLP e parâmetros de LayerNorm — subalimentando os embeddings sob qualquer passo escalar do SGD.

<!--en:93b5e1ac-->
- **Pré-condicionamento RMS adaptativo:** dividir a atualização de cada coordenada por sua escala histórica RMS do gradiente transforma $\eta$ em um **comprimento de passo direto por coordenada no espaço de parâmetros** ($\eta^\star \approx 3 \times 10^{-3}$ vs. $0.5$ no SGD) e exige **desacoplar o decaimento de pesos** (AdamW).

<!--en:3b357688-->
::: {.slide title="AdaGrad: Pré-condicionamento pela Soma Acumulada de Gradientes ao Quadrado"}

<!--en:a292733c-->
[Escalonamento por Coordenada]{.kicker}

<!--en:b6dc4e9f-->
O **AdaGrad** (Duchi et al., 2011) acumula elemento a elemento a soma móvel dos gradientes ao quadrado $\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t^2$ a partir de $\mathbf{s}_0 = \mathbf{0}$ e escalona cada coordenada inversamente por $\sqrt{\mathbf{s}_t + \epsilon}$:

<!--en:765af9e7-->
- **Características raras vs. frequentes:** coordenadas atualizadas com pouca frequência (por exemplo, embeddings de tokens raros) mantêm um denominador pequeno $\sqrt{s_{t,i}}$ e dão passos completos sempre que sua característica aparece.

<!--en:78de294a-->
- **Pré-condicionamento automático alinhado aos eixos:** como $|g_i| = \lambda_i |x_i|$ é proporcional à curvatura, dividir por $\sqrt{s_{t,i}}$ cancela a disparidade $\kappa = 20$ entre $x_1$ e $x_2$ no vale.

<!--en:876d2768-->
::: {.slide title="RMSProp: Médias Móveis com Esquecimento de Gradientes ao Quadrado"}

<!--en:dd0f2e3d-->
[Esquecendo Gradientes Antigos]{.kicker}

<!--en:0e4e33d1-->
- **Por que o AdaGrad estagna em redes profundas:** como $\mathbf{s}_t = \sum_{s=1}^t \mathbf{g}_s^2$ cresce monotonicamente sem limite ($\mathbf{s}_t \propto t$), o passo efetivo do AdaGrad decai como $O(t^{-1/2})$ e paralisa prematuramente o aprendizado.

<!--en:147142ef-->
- **RMSProp** (Tieleman e Hinton, 2012) substitui a soma acumulada por uma média móvel exponencial (EMA) sobre uma janela de memória de $\tau_2 = \frac{1}{1-\beta_2}$ passos:
  $$\mathbf{v}_t = \beta_2\,\mathbf{v}_{t-1} + (1 - \beta_2)\,\mathbf{g}_t^2$$

<!--en:b6acf52a-->
- Ao esquecer gradientes antigos (janela de passos com $\beta_2 = 0.9 \implies 10$), o RMSProp mantém um tamanho de passo que não desaparece e converge rapidamente no vale com $\eta = 0.4$.

<!--en:06425692-->
::: {.slide title="Duas Consequências da Normalização RMS sem Correção"}

<!--en:e6a92478-->
[Saltos Iniciais e Oscilação Final]{.kicker}

<!--en:88ac056d-->
- **1. Amplificação do passo na partida a frio:** a partir de $\mathbf{v}_0 = \mathbf{0}$, o passo 1 avalia $\mathbf{v}_1 = (1-\beta_2)\mathbf{g}_1^2$, produzindo um salto exagerado $|\Delta x_{1,i}| = \frac{\eta}{\sqrt{1-\beta_2}}$ ($3.16\,\eta$ em $\beta_2=0.9$; **$31.6\,\eta$** em $\beta_2=0.999$).

<!--en:cca5b714-->
- **2. Passos finais que não desaparecem:** perto de um mínimo em que $|g_t|$ é localmente estável, $\sqrt{v_t} \approx |g_t|$ e a atualização torna-se $-\eta\,\operatorname{sign}(g_t)$ de comprimento fixo $\eta$, saltando em $\pm\eta/2$ até que $\eta_t \to 0$ (§{sec_scheduler}).

<!--en:24d3e5ec-->
::: {.slide title="Adam: Primeiro e Segundo Momentos com Correção de Viés"}

<!--en:f96f640d-->
[Estimação Adaptativa de Momentos]{.kicker}

<!--en:c1f6dae8-->
- **Duas médias móveis ($\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$):**
  $$\mathbf{m}_t = \beta_1\mathbf{m}_{t-1} + (1-\beta_1)\mathbf{g}_t, \quad \mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2$$

<!--en:4943e33f-->
- **Atualização corrigida de viés:**
  $$\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1-\beta_1^t}, \quad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^t}, \quad \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$$

<!--en:229f5793-->
- Dividir por $1 - \beta^t$ normaliza os pesos geométricos em todo passo $t \ge 1$ (padrões: $\beta_1 = 0.9, \beta_2 \in \{0.95, 0.999\}, \epsilon = 10^{-8}$).

<!--en:d42b4cf0-->
::: {.slide title="Invariância de Escala: η É um Comprimento de Passo Direto por Coordenada"}

<!--en:ec0cc5fe-->
[Geometria do Adam]{.kicker}

<!--en:5d1ad436-->
- **Magnitude exata no passo 1:** em $t = 1$, temos $\hat{\mathbf{m}}_1 = \mathbf{g}_1$ e $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$; logo, para $\sqrt{\hat{v}_{1,i}} \gg \epsilon$:
  $$\Delta x_{1,i} = -\eta\,\frac{g_{1,i}}{|g_{1,i}|} = -\eta\,\operatorname{sign}(g_{1,i})$$
  Toda coordenada move-se de **$\pm\eta$** no passo 1 (diagonal de $45^\circ$ no vale).

<!--en:e58d319f-->
- **Invariância de escala diagonal:** multiplicar a perda ou reescalonar a coordenada $i$ por $c > 0$ transforma $g_{t,i} \to c\,g_{t,i}$, $\hat{m}_{t,i} \to c\,\hat{m}_{t,i}$ e $\sqrt{\hat{v}_{t,i}} \to c\sqrt{\hat{v}_{t,i}}$, cancelando $c$ na razão.

<!--en:1dadfca4-->
- **Limites do comprimento de passo:** gradientes persistentes avançam $\approx \eta$; ruído de média zero avança $\approx \eta\sqrt{\frac{1-\beta_1}{1+\beta_1}} \approx 0.23\,\eta$.

<!--en:f8055ce6-->
::: {.slide title="Implementando o Adam do Zero"}

<!--en:a4fbb6b9-->
[Implementação em Código]{.kicker}

<!--en:ff77a51e-->
Cada tensor de parâmetros treináveis mantém um contador de passos $t$ e dois buffers $(\mathbf{m}, \mathbf{v})$ de mesma forma:

<!--en:645d6589-->
::: {.slide title="Disparidade de 40× nos Gradientes vs. 2× nos Passos do Adam"}

<!--en:b4ea92bb-->
[Escalas de Gradiente em TinyLM]{.kicker}

<!--en:d0ff0f1d-->
- Medir a magnitude RMS do gradiente sobre $10$ minilotes para todos os $8$ grupos funcionais de parâmetros de `TinyLM` revela por que o SGD com taxa escalar tem dificuldade:
  - **No passo 0:** o RMS bruto do gradiente abrange uma **faixa de $40\times$** (de $2 \times 10^{-4}$ em `token_emb` a $7 \times 10^{-3}$ em `biases`).
  - **No passo 500:** o RMS do gradiente ainda abrange uma **faixa de $15\times$**.

<!--en:7d8bb88a-->
- **Equalização do Adam:** dividir por $\sqrt{\hat{\mathbf{v}}_t}$ comprime a atualização efetiva RMS dos parâmetros $\|\Delta\mathbf{x}\|_{\text{RMS}}/\eta$ em todos os $8$ grupos dentro de uma estreita **faixa de $2\times$ ($0.12\text{--}0.28\,\eta$)**.

<!--en:500c43fe-->
::: {.slide title="Varredura de Taxas de Aprendizado: Adam vs. SGD com Momento" layout="tall-output"}

<!--en:529d752a-->
[Comparação em Grade com 3 Sementes]{.kicker}

<!--en:2cf95604-->
- Varremos o SGD com momento ($\beta = 0.9$) sobre $\eta \in \{0.1, 0.3, 0.5, 1.0\}$ e o Adam sobre $\eta \in \{3{\times}10^{-4}, 10^{-3}, 3{\times}10^{-3}, 10^{-2}, 3{\times}10^{-2}\}$ em $3$ sementes ($2{,}000$ passos em `TinyLM`):
  - **Deslocamento de 100× na escala nominal:** a melhor taxa do SGD é $\eta = 0.3$, enquanto a do Adam é $\eta = 3 \times 10^{-3}$ ($\approx 0.1 \times \frac{0.3}{\text{scale}}$).
  - **Degradação suave em taxas altas:** o SGD diverge na maioria das vezes para `inf` em $\eta = 0.5$ (menos de $2\times$ acima do seu ótimo), ao passo que o Adam permanece finito até mesmo em $\eta = 3 \times 10^{-2}$ ($10\times$ acima do seu ótimo) porque seu comprimento de passo é limitado por $\eta$.

<!--en:4c7a976b-->
::: {.slide title="O Adam Atinge a Perda-Alvo na Metade dos Passos do SGD"}

<!--en:511a36d4-->
[Velocidade, Faixa e Estabilidade]{.kicker}

<!--en:9a0443fd-->
- Comparar as $3$ execuções na melhor taxa de aprendizado de cada otimizador evidencia três vantagens decisivas do Adam em `TinyLM`:
  1. **Velocidade de convergência:** atinge $1.8$ nats em **$650\text{--}775$ passos** vs. $1{,}125\text{--}1{,}550+$ passos do SGD+momento.
  2. **Janela utilizável de taxa de aprendizado (dentro de $+0.15$ nats):** **faixa de $10\times$** ($10^{-3}$ a $10^{-2}$) vs. um ou dois pontos de grade ($0.1$–$0.3$) para o SGD.
  3. **Resiliência a picos:** a pior subida de perda em um único passo fica em cerca de $0.2$ nats sob o Adam em todas as execuções vs. até $1\text{--}1.7$ nats sob o SGD.

<!--en:9003682e-->
::: {.slide title="Descida pelo Sinal, Papel de ε e Patologias de β₂ Pequeno"}

<!--en:6b3e6a18-->
[Mecânica e Casos Limites]{.kicker}

<!--en:2bef4448-->
- **Adam como descida pelo sinal suavizada:** definir $\beta_1 = \beta_2 = 0, \epsilon = 0$ resulta em $\mathbf{x}_{t+1} = \mathbf{x}_t - \eta\,\operatorname{sign}(\mathbf{g}_t)$; adicionar momento reproduz a vantagem do Adam sobre o SGD em Transformers (Kunstner et al., 2023).

<!--en:2a04100f-->
- **$\epsilon$ como teto para a taxa máxima:** $\frac{\eta}{\sqrt{\hat{v}_{t,i}} + \epsilon} \le \frac{\eta}{\epsilon}$; para $\epsilon \gg \sqrt{\hat{v}_{t,i}}$, o Adam reduz-se ao SGD com momento na taxa $(1-\beta_1)\eta/\epsilon$.

<!--en:99be6189-->
- **Por que $\beta_2$ não deve ser pequeno demais (Reddi et al., 2018):** um $\beta_2$ de memória curta permite que gradientes grandes raros inflem $\sqrt{v_t}$ enquanto gradientes pequenos opostos avançam mais longe; manter $\beta_2 \in [0.95, 0.999]$ evita isso.

<!--en:7907a72e-->
::: {.slide title="Por Que a Regularização ℓ₂ Padrão Falha sob o Adam"}

<!--en:03107fc6-->
[Decaimento Acoplado vs. Desacoplado]{.kicker}

<!--en:c893ee44-->
- **Penalidade $\ell_2$ acoplada dentro do Adam ($\mathbf{g}_t \leftarrow \mathbf{g}_t + \lambda\mathbf{x}_t$):** divide a penalidade de decaimento pelo pré-condicionador de cada coordenada:
  $$\Delta x_{t,i}^{\text{decay}} = -\frac{\eta\,\lambda}{\sqrt{\hat{v}_{t,i}} + \epsilon}\; x_{t,i}$$

<!--en:fa580a0d-->
- **Patologia:** pesos com gradientes da perda pequenos sofrem decaimento até $10^3\times$ mais severo do que pesos ativos — ou normalizam a penalidade por si mesma, colapsando $x_{t,i} \to 0$ à velocidade $\eta$/passo.

<!--en:6271520a-->
::: {.slide title="AdamW: Desacoplando o Decaimento de Pesos do Pré-condicionador"}

<!--en:f660ab7a-->
[Loshchilov e Hutter (2019)]{.kicker}

<!--en:9cc0fb60-->
O **AdamW** calcula $\hat{\mathbf{m}}_t$ e $\hat{\mathbf{v}}_t$ puramente a partir do gradiente da perda nos dados $\mathbf{g}_t$ e aplica contração multiplicativa uniforme $(1 - \eta\lambda)$ diretamente aos pesos:

<!--en:cc222010-->
::: {.slide title="ℓ₂ Acoplado Colapsa Matrizes de Pesos; o AdamW Treina"}

<!--en:009ce442-->
[Comparação de 1000 Passos em λ = 0.1]{.kicker}

<!--en:7dc766a7-->
- Treinando `TinyLM` por $1{,}000$ passos em $\eta = 3 \times 10^{-3}$ e $\lambda = 0.1$ a partir de pesos iniciais idênticos (RMS matricial inicial $= 0.0447$):
  - **Sem decaimento ($\lambda = 0$):** perda final **$\approx 1.74$ nats**; o RMS matricial cresce para $0.108\text{--}0.110$.
  - **`AdamW` desacoplado ($\lambda = 0.1$):** perda final **$1.72\text{--}1.74$ nats**; o RMS matricial permanece limitado em $0.097\text{--}0.100$.
  - **`Adam + ℓ2` acoplado ($\lambda = 0.1$):** colapsa o RMS matricial em $16\times$ até **$0.0027\text{--}0.0028$**, apagando representações internas de modo que o modelo estagna em **$3.15\text{--}3.16$ nats** (entropia unigrama da frequência de bytes $3.18$).

<!--en:0c147f33-->
::: {.slide title="Desenrolando o AdamW: a Escala de Tempo de Decaimento τ = 1/(ηλ)"}

<!--en:fee52234-->
[Pesos como uma EMA de Atualizações]{.kicker}

<!--en:868cda0b-->
- **EMA desenrolada de atualizações normalizadas $\mathbf{u}_s = \frac{\hat{\mathbf{m}}_s}{\sqrt{\hat{\mathbf{v}}_s}+\epsilon}$ (Wang e Aitchison, 2025):**
  $$\mathbf{x}_t = (1 - \eta\lambda)^t\,\mathbf{x}_0 - \eta\sum_{s=0}^{t-1} (1 - \eta\lambda)^{t-1-s}\,\mathbf{u}_s$$

<!--en:6e56b88b-->
- **Escala de tempo do decaimento de pesos:** $\tau = \frac{1}{\eta\lambda}$ passos ($3{,}333$ passos em $\eta = 3 \times 10^{-3}, \lambda = 0.1$).

<!--en:57162f92-->
- **Desacoplamento de hiperparâmetros:** ao varrer $\eta$, mantenha fixa a contração por passo $s = \eta\lambda = 1/\tau$ ($\lambda = s/\eta$).

<!--en:97489e78-->
::: {.slide title="Norma de Equilíbrio dos Pesos e Equilíbrio Rotacional"}

<!--en:0c89e46d-->
[Dinâmica Estacionária dos Pesos]{.kicker}

<!--en:05498d7d-->
- **Equilíbrio estocástico da norma ($t \gtrsim 2\tau$):** equilibrar o decaimento $(1-\eta\lambda)x_t$ com passos de RMS unitário $-\eta n_t$ fornece:
  $$\text{RMS}(\mathbf{x}_\infty) \approx \sqrt{\frac{\eta}{2\lambda}}$$

<!--en:6f0e8879-->
- **Por que $\lambda = 0$ desacelera o aprendizado angular:** sem decaimento, $\text{RMS}(\mathbf{x}_t) \propto \eta\sqrt{t}$ cresce por passeio aleatório, encolhendo o passo angular relativo nas subcamadas invariantes de escala com LayerNorm como $1/\sqrt{t}$.

<!--en:1bac190d-->
- **Equilíbrio rotacional (Kosson et al., 2024):** sob o AdamW, $\frac{\eta}{\text{RMS}(\mathbf{x}_\infty)} \approx \sqrt{2\eta\lambda}$ permanece constante em todas as camadas.

<!--en:b124f4ce-->
::: {.slide title="Parâmetros Isentos de Decaimento de Pesos e Memória de Estado"}

<!--en:e0039170-->
[Grupos de Parâmetros e Pegada de 16 Bytes]{.kicker}

<!--en:a1eb5ac6-->
- **Aplique decaimento apenas às matrizes internas de projeção 2D ($90\%$ de `TinyLM`):** a primeira isenção é padrão, a segunda segue o OLMo 2.
  - **Isente vieses 1D e escalas/deslocamentos de LayerNorm ($\lambda = 0$):** os ganhos de LayerNorm controlam diretamente a variância das características em torno de $1.0$; fazê-los decair distorce as ativações.
  - **Isente embeddings de tokens e posicionais ($\lambda = 0$):** linhas de tokens raros recebem gradientes apenas quando amostradas, de modo que o decaimento a cada passo colapsa embeddings raros e infla gradientes de LayerNorm adiante (OLMo 2, 2025).

<!--en:9a600dad-->
- **16 bytes por parâmetro em `float32`:** peso ($4\text{ B}$) $+$ gradiente ($4\text{ B}$) $+$ estado do AdamW $\mathbf{m}, \mathbf{v}$ ($8\text{ B}$) $= 16\text{ B}$ ($8\text{ GB}$ apenas de estado do otimizador para um modelo de $1\text{B}$ de parâmetros).

<!--en:c011b1f1-->
::: {.slide title="Teste de Conceitos: Correção de Viés, Escalas de Tempo e VRAM"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:4ef5ca81-->
Teste sua compreensão com três cálculos concretos:

<!--en:bf140907-->
1. **Sem correção de viés:** se você executar o Adam com $\beta_1 = 0.9, \beta_2 = 0.999, \eta = 10^{-3}$ *sem* correção de viés, qual é a magnitude da atualização dos parâmetros $|\Delta x_{1,i}|$ no passo $t = 1$ em comparação ao Adam corrigido?

<!--en:090372a6-->
2. **Invariância da escala de tempo e do passo relativo:** uma execução usa o AdamW em $\eta = 3 \times 10^{-3}$ e $\lambda = 0.5$. Se você reduzir a taxa de aprendizado pela metade para $\eta = 1.5 \times 10^{-3}$ e dobrar o decaimento de pesos para $\lambda = 1.0$, como mudam a escala de tempo de decaimento $\tau$, o RMS de equilíbrio dos pesos e o passo angular relativo $\eta / \text{RMS}$?

<!--en:14df45e0-->
3. **Contabilidade de VRAM:** você treina um Transformer de $7$ bilhões de parâmetros com o AdamW mantendo pesos mestres, gradientes e $(\mathbf{m}, \mathbf{v})$ em `float32`. Quantos gigabytes esses buffers estáticos ocupam antes das ativações?

<!--en:557b98b6-->
**Respostas:**

<!--en:977d5435-->
1. Sem correção de viés, $|\Delta x_{1,i}| = \eta\frac{1 - \beta_1}{\sqrt{1 - \beta_2}} = \eta\frac{0.1}{\sqrt{0.001}} \approx$ **$3.16\,\eta = 3.16 \times 10^{-3}$** ($3.16\times$ maior do que o comprimento de passo exato $\eta = 10^{-3}$ do Adam corrigido).

<!--en:692bef24-->
2. Como $\eta\lambda = 1.5 \times 10^{-3}$ é invariante, tanto a **escala de tempo $\tau = \frac{1}{\eta\lambda} \approx 667$ passos** quanto o **passo angular relativo $\sqrt{2\eta\lambda} \approx 0.055$** permanecem **inalterados**, enquanto a norma de equilíbrio $\sqrt{\eta/(2\lambda)}$ **cai pela metade** (o que subcamadas invariantes de escala com LayerNorm ignoram).

<!--en:a16c6e5f-->
3. A $16\text{ bytes/parameter}$, a memória estática é $7 \times 10^9 \times 16\text{ B} =$ **$112\text{ GB}$**, dos quais **$56\text{ GB}$ ($50\%$)** correspondem ao estado do AdamW $(\mathbf{m}, \mathbf{v})$.

<!--en:08a2fded-->
::: {.slide title="Resumo: Métodos Adaptativos por Coordenada e AdamW"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:4d246ed8-->
| Otimizador / conceito | Atualização matemática / invariante | Memória e escala de tempo | Papel no aprendizado profundo |

<!--en:4cda9446-->
| **AdaGrad** | $\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t^2,\; \Delta\mathbf{x}_t = -\frac{\eta}{\sqrt{\mathbf{s}_t+\epsilon}}\odot\mathbf{g}_t$ | $1$ buffer ($4\text{ B}$/parâmetro); passo decai como $O(t^{-1/2})$ | Características convexas esparsas; estagna em redes profundas não convexas |

<!--en:94c79ca8-->
| **RMSProp** | $\mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2$ | $1$ buffer; janela de escala $\tau_2 = \frac{1}{1-\beta_2}$ | Passos adaptativos que não desaparecem; sem momento nem correção de viés |

<!--en:4d3c4bd8-->
| **Adam** | $\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1-\beta_1^t},\; \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^t},\; \Delta\mathbf{x}_t = -\eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$ | $2$ buffers ($8\text{ B}$/parâmetro); $\tau_1 = 10, \tau_2 = 1{,}000$ | Invariante a reescalonamento diagonal; equaliza dispersão de $40\times$ nos gradientes |

<!--en:38b6f7c4-->
| **AdamW** | $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$ | Escala de tempo de decaimento $\tau = \frac{1}{\eta\lambda}$ | Contorna o escalonamento por $\sqrt{\hat{v}_t}$; decai apenas matrizes 2D de pesos |

<!--en:b1d54e68-->
| **Norma de equilíbrio** | $\text{RMS}(\mathbf{x}_\infty) \approx \sqrt{\frac{\eta}{2\lambda}},\quad \frac{\eta}{\text{RMS}(\mathbf{x}_\infty)} \approx \sqrt{2\eta\lambda}$ | Estabiliza após $\sim 2\tau = \frac{2}{\eta\lambda}$ passos | Evita crescimento $\sqrt{t}$ dos pesos e queda $1/\sqrt{t}$ do passo efetivo |

<!--en:19cb6299-->
# Estabilidade Numérica e Condicionamento

<!--en:93276587-->
Todo cálculo neste capítulo até agora foi executado em ponto flutuante, e lemos seus resultados como se fossem números reais exatos. Na maior parte do tempo, essa ficção conveniente se sustenta. Ocasionalmente, porém, uma perda de treinamento vira `NaN`, ou um resolvedor linear devolve uma resposta perfeitamente plausível à primeira vista, mas gravemente errada. Nesta seção perguntamos quando a aritmética de precisão finita, em vez do algoritmo de otimização, decide a resposta — e o que podemos fazer a respeito.

<!--en:a75f84f1-->
Dois pequenos exemplos mostram as duas maneiras pelas quais surgem problemas numéricos. Primeiro, os três logits $(1000, 1001, 1002)$ definem um softmax inteiramente comum, com probabilidades $(0.09, 0.24, 0.67)$. Ainda assim, se avaliarmos a fórmula de livro-texto tal como escrita, ela retorna `NaN` três vezes, mesmo em precisão dupla (fp64). Segundo, `np.linalg.solve` aplicado a um sistema linear de dimensão $12\times12$ retorna uma resposta com erro de 30%, embora ela seja a solução exata de um sistema que difere do enunciado apenas na décima sétima casa decimal. A primeira falha interrompe o treinamento com uma perda `NaN`; a segunda passa despercebida.

<!--en:0a0b2a1b-->
Essas duas falhas têm causas fundamentalmente diferentes. A fórmula ingênua do softmax passa por $e^{1000}$, um número grande demais para caber em qualquer formato padrão de ponto flutuante, ao passo que uma reescrita algebricamente equivalente que nunca forma $e^{1000}$ tem precisão de poucas unidades na última posição. Em contrapartida, o sistema linear $12\times12$ é tão sensível que um erro de arredondamento no décimo sexto dígito de seus dados altera a solução já no primeiro dígito, e nenhuma reescrita do resolvedor pode desfazer essa sensibilidade.

<!--en:c6fc45f0-->
Para distinguir essas duas situações, começamos examinando como os computadores armazenam números reais e quanto erro cada arredondamento introduz. Em seguida, reescrevemos o softmax e a entropia cruzada para que nunca passem por números que o formato não suporta, e reescrevemos a variância para que nunca subtraia números grandes quase iguais. Introduzimos então uma medida de sensibilidade — o número de condicionamento de uma função — que separa um algoritmo ruim de um problema intrinsecamente difícil. Por fim, vemos como o número de condicionamento de um sistema linear governa tanto os dígitos que uma resolução de mínimos quadrados consegue preservar quanto, como na :numref:`sec_mdl-gradient-based-optimization`, o número de passos exigido pela descida de gradiente. Enquanto a :numref:`sec_numerics` mostra como o treinamento moderno usa formatos de baixa precisão na prática, aqui deduzimos por que os cálculos neles funcionam ou falham.

<!--en:f908a5f0-->
Três ideias importam mais do que qualquer fórmula isolada: o modelo de arredondamento relativo para a aritmética de ponto flutuante, o princípio de que um algoritmo instável conduz um problema bem condicionado por uma etapa intermediária mal condicionada, e a cota que liga o erro na solução de um resolvedor à sensibilidade do problema. As subseções sobre ordem de soma e regularização ridge podem ser puladas em uma primeira leitura.

<!--en:57f84458-->
## Aritmética de Ponto Flutuante

<!--en:b0a7f44b-->
### Representação e Espaçamento

<!--en:d58287d2-->
O que um computador de fato armazena quando pedimos que guarde $1.1$? O mecanismo é mais fácil de enxergar em um formato binário didático que mantém apenas dois bits após o ponto binário. Entre $1$ e $2$, esse formato comporta apenas quatro valores: $(1.00)_2=1$, $(1.01)_2=1.25$, $(1.10)_2=1.5$ e $(1.11)_2=1.75$. Multiplicar esses quatro valores por potências de dois preenche os demais intervalos: $2, 2.5, 3, 3.5$ entre $2$ e $4$, e $0.5, 0.625, 0.75, 0.875$ entre $0.5$ e $1$. Cada *oitava* — um intervalo $[2^e, 2^{e+1})$ entre potências consecutivas de dois — contém exatamente quatro valores, de modo que o espaçamento absoluto entre números adjacentes dobra toda vez que a magnitude dobra.

<!--en:5990a4c7-->
Qualquer número real que caia entre pontos da grade é arredondado para o mais próximo: $1.1\mapsto1$ (erro relativo de $-0.091$), $1.3\mapsto1.25$ (erro de $-0.038$) e $3.3\mapsto3.5$ (erro de $+0.061$). Pontos médios são empates, e a aritmética padrão desempata em direção ao vizinho cujo último bit é $0$: o ponto médio $1.125$ arredonda, portanto, para $1$, um erro de $-0.111$. Note que nenhum erro relativo excede $1/8$. O arredondamento desloca um número em no máximo meio espaçamento e, em cada oitava, meio espaçamento corresponde a $1/8$ do menor valor da oitava. A :numref:`fig_mdl-opt-fp-number-line` esboça essa grade sobre a reta real.

<!--en:920b2144-->
![Números em ponto flutuante na reta real para um formato didático com dois bits de mantissa (quatro valores por oitava, $\varepsilon_{\mathrm{mach}}=1/4$, menor normal $0.25$). O espaçamento absoluto entre vizinhos dobra a cada potência de dois enquanto o espaçamento relativo permanece próximo de $\varepsilon_{\mathrm{mach}}$. Abaixo do menor normal, os números subnormais continuam com o mesmo espaçamento até zero; após a quebra no eixo, formatos reais terminam em seus limiares de overflow (fp16 em $65504$, fp32 em cerca de $3.4\times10^{38}$).](../img/mdl-opt-fp-number-line.svg)

<!--en:963c18da-->
Formatos reais de ponto flutuante funcionam da mesma maneira, apenas com mais bits. Um número de ponto flutuante é notação científica na base dois com um orçamento fixo de $p$ dígitos binários após o ponto binário,

<!--en:3312f236-->
especificado por um bit de sinal $s$, bits de *mantissa* (ou significando) $b_1,\ldots,b_p$ e um expoente inteiro $e$ retirado de uma faixa fixa. O expoente define a faixa de magnitudes que o formato consegue representar, enquanto a mantissa define sua precisão relativa. Dentro da oitava $[2^e, 2^{e+1})$, valores adjacentes ficam separados por $2^{e-p}$. A distância de $1$ até o próximo número representável, $\varepsilon_{\mathrm{mach}}=2^{-p}$, é chamada de *épsilon de máquina*; nosso formato didático tem $p=2$ e $\varepsilon_{\mathrm{mach}}=1/4$.

<!--en:946ccf0c-->
Arredondar um número real $x$ para o valor representável mais próximo desloca-o em no máximo meio espaçamento, $2^{e-p-1}$. Como $|x|\ge2^e$ em toda a oitava, o erro relativo é no máximo $2^{-p-1}$. Chamando um valor de *normal* quando tem a forma da :eqref:`eq_mdl-opt-float-format` com expoente dentro da faixa, todo real $x$ que arredonda para um número normal satisfaz

<!--en:31669e4b-->
Em palavras, cada arredondamento perturba um número em no máximo uma parte em $2^{p+1}$: uma parte em $8$ em nosso formato didático, cerca de uma parte em 17 milhões em fp32 ($p=23$) e uma parte em $256$ em bf16 ($p=7$). A cota $u$ é chamada de *arredondamento unitário* (unit roundoff). A aritmética padrão IEEE arredonda o resultado de cada operação básica para o valor representável mais próximo, de modo que a soma calculada $x\oplus y$ vale $(x+y)(1+\delta)$ com $|\delta|\le u$, e a mesma garantia vale para $-$, $\times$ e $/$ :cite:`IEEE.754.2019,Goldberg.1991`.

<!--en:b6e3c76c-->
Esse modelo relativo limpo apresenta três exceções. Resultados maiores do que o formato comporta sofrem *overflow* para $\infty$. Resultados menores que o menor número normal sofrem *underflow*, descendo pelos números *subnormais* que preenchem a lacuna restante até zero. Operações indefinidas, como $0/0$ ou $\infty/\infty$, produzem `NaN`. Todos os três são efeitos de escala absoluta, e não relativa, e voltaremos a eles logo após colocarmos os formatos padrão na mesa.

<!--en:85b851a3-->
### Formatos

<!--en:b71f496e-->
O aprendizado profundo apoia-se em cinco formatos mais estreitos que a precisão dupla (fp64). Vamos inspecionar o épsilon de máquina $\varepsilon_{\mathrm{mach}}$, o menor número normal e o maior valor finito de cada formato diretamente pela biblioteca:

<!--en:012e7947-->
O **fp32** mantém $p=23$ bits de mantissa (cerca de sete dígitos decimais) e alcança até $3.4\times10^{38}$. O **fp16** mantém $p=10$ bits (cerca de três dígitos decimais), mas tem uma faixa estreita de expoentes: sofre overflow acima de $65504$, e abaixo de $2^{-14}\approx6.1\times10^{-5}$ seus valores tornam-se subnormais. O **bf16** (`bfloat16` nas bibliotecas) faz a escolha oposta: mantém todos os oito bits de expoente do fp32, preservando sua vasta faixa dinâmica, ao custo de manter apenas $p=7$ bits de mantissa ($\varepsilon_{\mathrm{mach}}=2^{-7}\approx
0.0078$, cerca de dois a três dígitos decimais). Note que o valor $2^{-8}$ frequentemente citado para o bf16 é seu arredondamento unitário $u=\varepsilon_{\mathrm{mach}}/2$. Os dois formatos fp8 levam essa contrapartida ainda mais longe: o E4M3 mantém três bits de mantissa (cerca de um dígito decimal) e vai no máximo até $448$, enquanto o E5M2 mantém dois bits de mantissa com a faixa de expoentes do fp16. Com tão pouca faixa dinâmica, o fp8 só é viável na prática quando combinado com um fator de escala separado por tensor ou por bloco de valores.

<!--en:61a367c8-->
Como o bf16 consiste simplesmente nos 16 bits superiores de um número fp32 — o mesmo bit de sinal, os mesmos oito bits de expoente e os sete primeiros bits de mantissa — converter fp32 em bf16 resume-se a arredondar os 16 bits inferiores. Podemos implementar esse arredondamento diretamente com aritmética inteira sobre o padrão bruto de bits. O ponto médio dos 16 bits descartados é `0x8000`, portanto somamos `0x7FFF` (um abaixo do ponto médio), mais um caso o bit menos significativo mantido seja $1$, e então zeramos os 16 bits inferiores. Essa soma propaga transporte para os bits mantidos se e somente se a parte descartada estiver estritamente acima do ponto médio, ou exatamente no ponto médio com o bit mantido ímpar. Isso implementa o arredondamento para o mais próximo com desempate para o par em uma única linha de manipulação de bits; o Exercício :exref:`ex_mdl-numerical-stability-conditioning-stochastic-rounding` constrói o arredondamento estocástico sobre essa base. Vamos verificá-lo em uma entrada acima do ponto médio e em dois empates exatos:

<!--en:9abf08b0-->
Como esperado, a primeira entrada está acima do ponto médio entre $1$ e $1+2^{-7}$ e arredonda para cima. A segunda cai exatamente nesse ponto médio e arredonda para baixo, para o vizinho par $1$, enquanto a terceira cai no ponto médio entre $1+2^{-7}$ e $1+2^{-6}$ e arredonda para cima, para o vizinho par $1+2^{-6}$. A seguir, vamos verificar a mesma regra de desempate em fp32, observar como o espaçamento cresce com a magnitude e encontrar o maior logit que cada formato consegue exponenciar sem overflow:

<!--en:51acfb70-->
Aqui $1+\varepsilon_{\mathrm{mach}}/2$ é o ponto médio entre $1$ e seu vizinho superior, de modo que o desempate para o par o devolve para $1$. O erro de arredondamento de pior caso de meio espaçamento realmente ocorre, produzindo um erro relativo de $u/(1+u)$, logo dentro da cota $|\delta|\le u$. Enquanto isso, o espaçamento em $2^{20}$ é $2^{20}$ vezes (cerca de um milhão de vezes) o espaçamento em $1$. Por fim, as três últimas linhas indicam com precisão a partir de que valor $e^x$ sofre overflow: acima de $11.09$ em fp16, $88.72$ em fp32 e $709.78$ em fp64.

<!--en:1ee0eae1-->
### Overflow, Underflow e Pequenas Atualizações

<!--en:eb8be9e2-->
Como a exponencial transforma uma escala aditiva em multiplicativa, até logits modestos podem sofrer overflow. Em fp16, o teto $\log 65504\approx11.09$ fica bem dentro da faixa de pontuações não normalizadas comuns de classificadores.

<!--en:5ea23b76-->
No extremo oposto, $e^{-x}$ sofre underflow. Abaixo do menor número normal, o formato percorre números subnormais que mantêm o mesmo espaçamento absoluto enquanto perdem bits significativos um a um, até que os valores arredondem totalmente para $0$. Tomar $\log 0$ em seguida produz $-\infty$, e a passagem reversa enche-se de `inf` ou `NaN`. Em fp16, os subnormais começam abaixo de $2^{-14}\approx6.1\times10^{-5}$, o menor subnormal é $2^{-24}\approx6\times10^{-8}$ e qualquer valor abaixo de $2^{-25}\approx3\times10^{-8}$ arredonda diretamente para zero.

<!--en:0f82036a-->
A adição introduz um segundo limiar absoluto que importa diretamente para o treinamento. Um passo de gradiente substitui um peso $w$ por $w-\eta g$. Se a atualização $\eta g$ for pequena em comparação com o espaçamento em torno de $w$, a soma simplesmente arredonda de volta para $w$, e o passo desaparece sem deixar vestígio.

<!--en:3fb63396-->
**Proposição (pequenas atualizações desaparecem).** *Seja $w>0$ um número de ponto flutuante com $2^e\le w<2^{e+1}$ em um formato com $p$ bits de mantissa, e seja $\Delta$ real. Se $|\Delta|<2^{e-p-1}$, então $\mathrm{fl}(w+\Delta)=w$, exceto quando $w=2^e$ e $\Delta<0$; nesse caso, vale o mesmo para $|\Delta|<2^{e-p-2}$.*

<!--en:6aae5b88-->
**Demonstração.** Em $[2^e, 2^{e+1}]$, os números representáveis distam $2^{e-p}$ entre si, de modo que os vizinhos de $w$ são $w\pm2^{e-p}$, exceto abaixo de $w=2^e$, onde começa a oitava inferior $[2^{e-1},2^e)$ e o espaçamento cai pela metade, para $2^{e-p-1}$. O arredondamento para o número mais próximo devolve $w$ sempre que $w+\Delta$ está mais perto de $w$ do que do ponto de grade adjacente do mesmo lado — isto é, sempre que $|\Delta|$ é estritamente menor que metade desse espaçamento. $\blacksquare$

<!--en:3c50f933-->
Para uma atualização de peso $\Delta=-\eta g$ com $2^e<w<2^{e+1}$, a proposição escreve-se

<!--en:6d4aca2a-->
Em resumo, qualquer atualização menor que aproximadamente $u|w|$ se perde. O modelo relativo da :eqref:`eq_mdl-opt-rounding-model` descreve bem produtos e quocientes, mas, quando somamos dois números de magnitudes muito diferentes, ele esconde esse corte absoluto abrupto.

<!--en:4cb6d3c5-->
Um peso situado exatamente sobre uma potência de dois, como $w=1$, recai no caso excepcional da proposição: como o espaçamento cai pela metade abaixo de $1$, um acréscimo desaparece abaixo de $u$ (como testa a :numref:`sec_numerics`), ao passo que um decréscimo já desaparece abaixo de $u/2$. Em bf16, um peso igual a $1$ ignora, portanto, qualquer decréscimo menor que $2^{-9}\approx0.002$, de modo que uma taxa de aprendizado de $10^{-3}$ com um gradiente de ordem $1$ deixa o peso completamente congelado. O limiar correspondente é $2^{-12}\approx2.4\times10^{-4}$ em fp16 e $2^{-25}\approx3\times10^{-8}$ em fp32 — razão pela qual o treinamento em precisão mista mantém uma cópia mestra dos pesos em fp32. Vamos testar passos de ambos os lados desses limiares (calculando as atualizações bf16 em fp32 e arredondando com `to_bf16`):

<!--en:5cdce19b-->
De fato, um passo de $10^{-3}$ deixa o peso bf16 travado em $1$, enquanto $2\times10^{-3}$ supera o limiar de $0.00195$ e salta para o vizinho $1-2^{-8}=0.99609375$. Da mesma forma, o fp16 engole $10^{-4}$ e responde a $3\times10^{-4}$ avançando para $1-2^{-11}\approx0.9995$, enquanto o fp32 preserva a atualização inteira.

<!--en:04cbc3df-->
Os gradientes esbarram, em vez disso, no limiar de underflow. Em fp16, gradientes abaixo de $6.1\times10^{-5}$ perdem precisão e aqueles abaixo de $3\times10^{-8}$ anulam-se para zero. Multiplicar a perda por um fator constante $S$ antes da passagem reversa amplia todos os gradientes por $S$ e os traz de volta à faixa normal; dividir por $S$ depois, em fp32, restaura a escala verdadeira (a :numref:`subsec_loss_scaling` cobre o fluxo prático, e o Exercício :exref:`ex_mdl-numerical-stability-conditioning-loss-scale-window` determina a janela admissível para $S$).

<!--en:71c6493a-->
O *arredondamento estocástico* :cite:`Gupta.Agrawal.Gopalakrishnan.ea.2015` elimina o corte de perda de atualizações de outra maneira. Em vez de arredondar sempre para o ponto de grade mais próximo, ele arredonda aleatoriamente para cima ou para baixo com probabilidades escolhidas para que o valor esperado armazenado coincida com o resultado exato. Atualizações pequenas demais para o arredondamento para o mais próximo ainda se acumulam em esperança ao longo de muitos passos (Exercício :exref:`ex_mdl-numerical-stability-conditioning-stochastic-rounding`).

<!--en:3e18a123-->
## Softmax e Entropia Cruzada Estáveis

<!--en:bfc0b8aa-->
Softmax, log-sum-exp e entropia cruzada exponenciam logits, de modo que os três colidem de frente com os limiares de overflow e underflow que acabamos de calcular. Para manter tudo concreto, levaremos um único exemplo recorrente ao longo desta subseção: um classificador de duas classes com logits $\mathbf z=(0,t)$ cujo rótulo verdadeiro é a classe improvável $0$. Suas probabilidades são $\mathrm{softmax}(\mathbf z)=\bigl(1/(1+e^t),\, e^t/(1+e^t)\bigr)$, sua log-sum-exp é $\log(1+e^t)$ e a perda de entropia cruzada para a classe $0$ é $\log(1+e^t)\approx t$ para $t$ grande. Nenhuma dessas saídas é extrema: mesmo em $t=100$, as probabilidades são $3.7\times10^{-44}$ e $1$, e a perda vale simplesmente $100$.

<!--en:63c7097f-->
### O Deslocamento pelo Máximo

<!--en:04c1aa93-->
Dados logits $\mathbf z\in\mathbb R^n$, o vetor softmax é definido por

<!--en:693f8d27-->
Em $t=100$, avaliar essa fórmula diretamente forma $e^{100}$, que excede o teto de overflow de $88.72$ do fp32. O segundo elemento vira `inf/inf` (`NaN`), e o primeiro colapsa para $1/\infty=0$. Observe que as probabilidades verdadeiras cabem facilmente em fp32; apenas a exponencial intermediária não cabe.

<!--en:a67ec9f0-->
Felizmente, multiplicar numerador e denominador pela mesma constante positiva $e^{-c}$ deixa a razão intacta, de modo que o softmax é *invariante por deslocamento*:

<!--en:9386abc8-->
Colocar $e^c$ em evidência na soma dentro do logaritmo fornece a identidade companheira para a **log-sum-exp**, $\mathrm{lse}(\mathbf{z}) = \log \sum_j e^{z_j}$, que é o logaritmo do denominador do softmax:

<!--en:4722c154-->
Ambas as identidades valem para qualquer $c\in\mathbb{R}$, e escolher $c=\max_j z_j$ torna ambos os cálculos seguros. Todo expoente deslocado $z_j-c$ é então no máximo $0$, de modo que nenhuma exponencial pode sofrer overflow. Ao mesmo tempo, o maior termo vale $e^0=1$, garantindo que a soma pertença a $[1,n]$ e que seu logaritmo não sofra underflow para $-\infty$. Vamos testar isso em $(0, 100)$ em fp32, nos logits $(1000, 1001, 1002)$ da abertura em fp64 e em $(0, 10)$, onde ambas as versões permanecem finitas — será que retornam exatamente os mesmos bits ali?

<!--en:c69f462c-->
Em $t=100$, o softmax deslocado retorna $(3.8\times10^{-44}, 1)$, o valor verdadeiro $3.7\times10^{-44}$ arredondado na grade subnormal com cinco bits significativos restantes, enquanto a fórmula direta retorna $0$ e `NaN`. Mudar para precisão maior não resolve o problema: os logits $(1000, 1001, 1002)$ da abertura causam overflow em $e^{1000}$ até mesmo em fp64, transformando a fórmula direta em três `NaN`s ao passo que a versão deslocada retorna de forma limpa $(0.09, 0.24, 0.67)$. Em $t=10$, as duas fórmulas ou concordam até o último bit ou diferem por uma ou duas unidades na última posição (*ulps*), pois identidades em números reais não garantem ordens idênticas de arredondamento. Resta um caso extremo: o deslocamento pelo máximo não salva logits não finitos — se uma linha inteira vale $-\infty$, então $c=-\infty$ e $z_j-c$ fica indefinido.

<!--en:a4fdf6c5-->
### Cotas para Log-Sum-Exp

<!--en:dc518a84-->
A função log-sum-exp é o log-normalizador de todo modelo da família exponencial (:numref:`sec_mdl-exponential-family`) e, a menos de uma única subtração, é a perda de entropia cruzada. O deslocamento da :eqref:`eq_mdl-opt-stable-lse` nos diz de imediato quão perto ela fica do maior logit:

<!--en:54859883-->
**Proposição (sanduíche da log-sum-exp).** *Para todo $\mathbf{z} \in \mathbb{R}^n$,*

<!--en:02a523bb-->
**Demonstração.** Defina $c = \max_j z_j$ na :eqref:`eq_mdl-opt-stable-lse`. Cada exponencial $e^{z_j - c}$ pertence a $(0, 1]$ e o termo maximizador vale $1$, logo a soma pertence a $[1, n]$ e seu logaritmo a $[0, \log n]$. Somar $c$ produz ambas as cotas. $\blacksquare$

<!--en:28d87fc7-->
A log-sum-exp é, portanto, um *máximo suave*. Em nosso exemplo de duas classes, $\mathrm{lse}(0,t)=\log(1+e^t)$ permanece a menos de $\log 2\approx0.69$ de $\max(0,t)$, atingindo a folga máxima em $t=0$, em que os dois logits empatam, e colando no máximo à medida que $|t|$ cresce (:numref:`fig_mdl-opt-softplus-max`).

<!--en:5d4fa22b-->
![Log-sum-exp como um máximo suave: $\mathrm{lse}(0,t)=\log(1+e^t)$ permanece a menos de $\log 2$ de $\max(0,t)$, concordando com a cota sanduíche para $n=2$. A diferença atinge o pico em $t=0$, em que os dois logits empatam, e desaparece conforme $|t|$ cresce.](../img/mdl-opt-softplus-max.svg)

<!--en:3a908ff0-->
Além disso, seu gradiente é o próprio softmax, $\partial\,\mathrm{lse}(\mathbf z)/\partial z_i=e^{z_i}/\sum_j e^{z_j}=\mathrm{softmax}(\mathbf z)_i$. É por isso que o gradiente da entropia cruzada em relação aos logits, para o rótulo $y$, simplifica-se para $\mathrm{softmax}(\mathbf z)-\mathbf e_y$; a :numref:`sec_mdl-convexity` também mostra que a log-sum-exp é convexa.

<!--en:8a0f0472-->
Subtrair a log-sum-exp deslocada do logit deslocado produz o **log-softmax**, calculando log-probabilidades diretamente sem jamais formar as próprias probabilidades:

<!--en:6ec1c224-->
Como nunca exponenciamos o resultado final, uma probabilidade minúscula não pode sofrer underflow para zero antes de tomarmos seu logaritmo. Repare em um detalhe sutil na :eqref:`eq_mdl-opt-log-softmax`: a forma algebricamente equivalente $z_i-\mathrm{lse}(\mathbf z)$ é visivelmente pior em ponto flutuante, pois primeiro forma o número grande $\mathrm{lse}=c+\log\sum_j e^{z_j-c}$ e depois o subtrai do número grande $z_i$. Quanta diferença essa parentização faz? Vamos comparar ambas as formas em fp32 nos logits $(1000, 1001, 1002)$:

<!--en:092b2f36-->
O cálculo direto sofre overflow para `inf` — como aconteceria mesmo em fp64, já que $1000>709.78$, o que transformou `inf/inf` em três `NaN`s na abertura. O valor deslocado $\mathrm{lse}=1002.4076$ fica confortavelmente dentro do sanduíche $[1002, 1002+\log 3]$. Mais interessante ainda, as duas formas de log-softmax discordam: exponenciar $z_i-\mathrm{lse}$ gera probabilidades que somam $1.0000132$, ao passo que a :eqref:`eq_mdl-opt-log-softmax` soma $1.0000000$.

<!--en:4f332160-->
Por que $z_i-\mathrm{lse}$ perdeu precisão? Surpreendentemente, a subtração em si não cometeu erro algum. Sempre que dois números de ponto flutuante estão a um fator de no máximo dois um do outro, sua diferença é representável de forma exata, pois ambos são múltiplos do espaçamento do menor número e sua diferença não precisa de bits extras (lema de Sterbenz, Exercício :exref:`ex_mdl-numerical-stability-conditioning-exact-subtraction`).

<!--en:08da1cd3-->
O erro entrou antes, quando $\mathrm{lse}$ foi armazenada. Perto de $1002$, os números fp32 distam $2^{-14}\approx6.1\times10^{-5}$ entre si, de modo que o valor verdadeiro $1002.4076060$ arredonda para baixo por $1.32\times10^{-5}$. Toda log-probabilidade calculada como $z_i-\mathrm{lse}$ fica portanto $1.32\times10^{-5}$ alta demais, toda probabilidade resultante é inflada pelo fator $e^{1.32\times10^{-5}}$ e sua soma ultrapassa $1$ em $1.32\times10^{-5}$. Um erro absoluto em um expoente transforma-se em um erro relativo do mesmo tamanho após a exponenciação, e a subtração apenas expôs um erro que já estava presente em sua entrada — o tema central da :numref:`subsec_mdl-catastrophic-cancellation`.

<!--en:e14528f0-->
### Entropia Cruzada a Partir de Logits

<!--en:e26906d7-->
A perda de entropia cruzada para o rótulo $y$ é simplesmente o negativo do log-softmax, de modo que a :eqref:`eq_mdl-opt-log-softmax` a fornece diretamente a partir dos logits:

<!--en:8478d5c1-->
Calcular a perda dessa maneira requer uma log-sum-exp estável e uma subtração, sem jamais formar uma probabilidade. Em nosso exemplo recorrente, a perda para a classe $0$ é $\mathrm{lse}(0,t)-0=\log(1+e^t)$. Se, em vez disso, calcularmos as probabilidades primeiro, a probabilidade da classe verdadeira $e^{-t}/(1+e^{-t})\approx e^{-t}$ cai abaixo da faixa normal do fp32 assim que $t>87.3$ e sofre underflow completo para zero perto de $t=104$, levando seu logaritmo negativo a $\infty$. Vamos comparar os dois caminhos usando as funções nativas da biblioteca, com $t=103$ e $104$ de cada lado desse precipício:

<!--en:9cc2a2e6-->
Calculada diretamente dos logits, a perda vale $t$ em todas as linhas, e o caminho pelas probabilidades concorda com ela em $t=20$ e $60$. Em $t=103$, contudo, a probabilidade $e^{-103}$ cai na faixa subnormal, e o que acontece a seguir depende de como a biblioteca trata números subnormais.

<!--en:c4ef2297-->
A exponencial do MXNet descarta resultados subnormais para $0$, de modo que a probabilidade vira $0$ e a perda salta para `inf` já em $t=103$, assim como em $104$.

<!--en:9e2a6759-->
O PyTorch preserva subnormais: $e^{-103}\approx1.32\times2^{-149}$ arredonda para o menor subnormal em fp32, $2^{-149}$. Apenas um único bit significativo sobrevive, de modo que a perda resulta em $149\log 2=103.2789$ — errada já na primeira casa decimal sem emitir aviso algum. Em $t=104$, $e^{-104}<2^{-150}$ arredonda para $0$, e a perda vira `inf`.

<!--en:4767a835-->
O softmax do TensorFlow zera subnormais, produzindo `inf` tanto em $t=103$ quanto em $104$. A coluna mais à direita mostra que o Keras mascara a mesma falha em vez de sinalizá-la: com `from_logits=False`, ele trunca as probabilidades em $[10^{-7}, 1-10^{-7}]$ antes de tomar o logaritmo e retorna $16.1181=-\log 10^{-7}$ para todo $t$ acima de cerca de $16$ — uma perda constante e, portanto, um gradiente nulo, que ignora os logits do modelo.

<!--en:dccb67c2-->
O XLA executa operações compiladas zerando subnormais, de modo que a probabilidade vira $0$ e a perda salta para `inf` tanto em $t=103$ quanto em $104$.

<!--en:11607b72-->
A lição prática é simples: mantenha perdas, verossimilhanças e distribuições a posteriori no espaço logarítmico até realmente precisar de uma probabilidade. A perda fundida na :numref:`subsec_softmax-implementation-revisited` implementa a :eqref:`eq_mdl-opt-ce-from-logits` por essa razão, a :numref:`sec_mdl-information_theory` interpreta o que a entropia cruzada mede e a :numref:`sec_mdl-naive_bayes` soma centenas de log-probabilidades por pixel para evitar o mesmo underflow.

<!--en:6ec8ec1c-->
## Cancelamento Catastrófico

<!--en:40cd247f-->
### O Número de Condicionamento de uma Função

<!--en:773db722-->
Em fp32, avaliar $\log(1+x)$ em $x=10^{-8}$ retorna $0$ (um erro relativo
de 100%), enquanto a função de biblioteca `log1p` retorna $10^{-8}$. Será que
$\log(1+x)$ perto de $x=0$ é inerentemente difícil de calcular, ou a culpa é da
fórmula? Para responder a perguntas como essa de forma sistemática, precisamos de uma grandeza que
meça o quão fortemente uma função amplifica erros em sua entrada, independentemente
de qualquer algoritmo específico.

<!--en:64352b8f-->
O **número de condicionamento relativo** de uma função diferenciável $f$ em um ponto
$x$ com $f(x)\ne0$ é o fator pelo qual uma pequena perturbação relativa em
$x$ se transforma em uma perturbação relativa em $f(x)$. Perturbar $x$ para
$x(1+\delta)$ altera a saída, em primeira ordem, para
$f(x(1+\delta))\approx f(x)+xf'(x)\,\delta$. Dividindo a variação por $f(x)$,
obtemos o fator de amplificação

<!--en:51306372-->
Por exemplo, a exponencial tem $\kappa_f(x)=|x|$: em $x=88$, um erro na entrada
de uma unidade de arredondamento torna-se $88$ unidades na saída. Esse é exatamente o
mecanismo que acabamos de ver na célula do log-softmax, em que um erro absoluto em um
expoente tornou-se um erro relativo do mesmo tamanho na probabilidade. Observe
que $\kappa_f$ é uma propriedade de primeira ordem da função matemática exata.
Ele não diz nada sobre como $f$ é avaliada e deixa de valer onde
$f(x)=0$, pois o erro relativo não está definido nesse ponto.

<!--en:eb7dcffa-->
A subtração recebe duas entradas, e o mesmo raciocínio de primeira ordem aplica-se a
ambas. Suponha que $\hat a=a(1+\delta_a)$ e $\hat b=b(1+\delta_b)$ carreguem
erros relativos $|\delta_a|,|\delta_b|\le u$ e que a própria subtração
seja exata. Então $\hat a-\hat b=(a-b)+(a\delta_a-b\delta_b)$, de modo que a
desigualdade triangular limita o erro relativo da diferença por

<!--en:5a88b0b9-->
O fator $(|a|+|b|)/|a-b|$ é o número de condicionamento da subtração, e ele explode
sempre que $a\approx b$. Subtrair dois números quase iguais que já
carregam erros de arredondamento chama-se **cancelamento catastrófico**: os dígitos iniciais
exatos se cancelam, promovendo o ruído dos dígitos finais para
os dígitos iniciais da resposta. Para referência, a tabela abaixo reúne os
números de condicionamento de vários problemas comuns:

<!--en:5f99fd35-->
| problema | $\kappa_f$ | regime |

<!--en:1b0faddd-->
| $a-b$ | $(\lvert a\rvert+\lvert b\rvert)/\lvert a-b\rvert$ | grande quando $a\approx b$ |

<!--en:59aef46c-->
| $\log(1+x)$ | $x/((1+x)\log(1+x))$ | $1.000$ em $x=10^{-8}$, $0.82$ em $x=0.5$ |

<!--en:450096ac-->
| $e^x$ | $\lvert x\rvert$ | grande para $\lvert x\rvert$ grande |

<!--en:5e63c704-->
| $1-\cos x$ | $x\sin x/(1-\cos x)$ | tende a $2$ quando $x\to0$ |

<!--en:649d0cbe-->
| $\sqrt x$ | $1/2$ | sempre |

<!--en:3615bfdb-->
| variância de dados com média $m$, dispersão $s$ | no máximo $2(1+\lvert m\rvert/s)$ | deduzido abaixo |

<!--en:fca99b2d-->
A segunda linha responde à nossa pergunta inicial: $\log(1+x)$ perto de $x=0$ é
completamente bem condicionado ($\kappa_f\approx 1$). O algoritmo ingênuo
`log(1 + x)` falha porque faz um desvio por um passo intermediário
mal condicionado. Ele primeiro forma $y=1+x$ e depois avalia $\log y$ em
$y\approx 1$, em que o logaritmo tem
$\kappa_{\log}(y)=1/|\log y|\approx 1/x=10^8$. Arredondar $1+x$ introduz um
erro relativo de ordem $u$ em $y$, que $\log$ amplifica por $10^8$ — mais
de 100% em fp32. Em contrapartida, `log1p` é escrita de modo que o erro de arredondamento
de $1+x$ nunca entre no resultado; para $x$ muito pequeno, ela simplesmente retorna $x$.

<!--en:acca7b6a-->
Isso nos dá o princípio organizador de toda a seção: *um algoritmo instável
conduz um problema bem condicionado por um passo intermediário mal condicionado.*
Sempre que $\kappa_f$ é pequeno e a resposta calculada é
ruim, a culpa é do algoritmo e devemos reescrevê-lo. Sempre que o próprio $\kappa_f$
é grande, nenhum algoritmo pode salvar a resposta — precisamos mudar o
problema em si, o que é o tema da
:numref:`subsec_mdl-conditioning-revisited`.

<!--en:ab05494f-->
### Subtração de Números Quase Iguais

<!--en:e7a6f330-->
Vamos testar isso em código. A célula abaixo repete o experimento de $\log(1+x)$
e em seguida subtrai dois números fp32 que coincidem nos sete primeiros dígitos
decimais, $1.0002344$ e $1.0002341$, cuja diferença verdadeira é
$3.0\times10^{-7}$:

<!--en:726a9abc-->
Entre $1$ e $2$, toda diferença em fp32 é um múltiplo inteiro de
$\varepsilon_{\mathrm{mach}}=1.19\times10^{-7}$, e a diferença verdadeira
$3.0\times10^{-7}$ não cai nessa grade. A subtração retornou dois
ulps, $2.38\times10^{-7}$ (20% menor), mas mais uma vez não cometeu nenhum erro
próprio. As entradas foram armazenadas como $1.0002343655$ e $1.0002341270$, e
sua diferença exata é o que a célula imprimiu; o erro já estava embutido
nas entradas armazenadas. Aqui, o fator de cancelamento da
:eqref:`eq_mdl-opt-cancellation-factor` é
$2.0005/(3\times10^{-7})\approx7\times10^6$. Multiplicado por
$u\approx6\times10^{-8}$, ele permite um erro relativo de até $0.4$, e o valor
observado de $0.2$ fica claramente dentro da cota.

<!--en:d3db0741-->
O mesmo cancelamento aparece em $\log(1+x)$ e $e^x-1$ perto de $0$ (em que
`log1p` e `expm1` o evitam), em $1-\cos x$ perto de $0$ (reescrito como
$2\sin^2(x/2)$) e na fórmula quadrática quando $b^2\gg 4|ac|$ (Exercício
:exref:`ex_mdl-numerical-stability-conditioning-blame`). Em cada um
desses casos, uma reescrita algébrica remove a subtração problemática.

<!--en:6f93aff2-->
As diferenças finitas são o único caso em que não podemos eliminar a
subtração e precisamos aceitar uma contrapartida. Uma verificação numérica de gradiente
compara a diferenciação automática com a diferença progressiva
$(f(x+h)-f(x))/h$. Quão pequeno devemos escolher o passo $h$? Pelo teorema de
Taylor, o erro matemático de truncamento é cerca de $\tfrac h2|f''(x)|$,
que diminui quando $h\to 0$. Enquanto isso, cada avaliação da função carrega um
erro de arredondamento da ordem de $u|f(x)|$, e dividir sua diferença por $h$
amplifica esse erro para cerca de $2u|f(x)|/h$, que explode quando $h\to 0$. O
erro total é minimizado quando os dois termos se equilibram, em

<!--en:27c8e225-->
Como o erro ótimo escala com $\sqrt{u}$, a melhor diferença progressiva possível
mantém apenas cerca de metade dos dígitos do formato. Para $f=\sin$ em
$x=1$, isso prevê $h^\star\approx2\times10^{-8}$ (erro
$1.8\times10^{-8}$) em fp64 e $h^\star\approx5\times10^{-4}$ em fp32. Vamos
varrer $h$ de $10^{-2}$ até $10^{-12}$ em ambos os formatos para ver a
contrapartida diretamente:

<!--en:9c48668a-->
Em fp64, o erro cai linearmente com $h$, de $4\times10^{-3}$ em
$h=10^{-2}$ (em que o truncamento domina) até cerca de $10^{-8}$ perto de
$h=10^{-8}$ (o valor exato em um único $h$ oscila com o ruído de
arredondamento), voltando a subir para $4\times10^{-5}$ em $h=10^{-12}$ à medida que o
cancelamento assume o controle. Em fp32, a faixa ideal entre $h=10^{-3}$ e $10^{-4}$
deixa apenas cerca de três dígitos corretos; de $h=10^{-8}$ para baixo, $1+h$
arredonda diretamente para $1$, tornando o quociente de diferenças igual a $0$ e o erro
igual a toda a derivada, $\cos 1=0.54$. É por isso que verificações numéricas de gradiente
devem sempre ser executadas em fp64.

<!--en:9ba266c6-->
Observe também que passar para uma precisão maior nunca cura o cancelamento — apenas
empurra a falha para entradas menores. A última linha da célula anterior de
`log1p` mostrou `log(1 + 1e-20)` retornando $0$ em fp64, exatamente como fp32 fez
em $10^{-8}$, enquanto `log1p` permaneceu acurada em ambos. Reformular a
expressão remove o próprio passo mal condicionado :cite:`Higham.2002`.

<!--en:470e738f-->
### Variância em Uma Passagem

<!--en:c4da07cc-->
O cancelamento catastrófico também se esconde em fórmulas que parecem completamente
inofensivas. Calcular uma variância amostral é o exemplo clássico — e isso importa
diretamente no aprendizado profundo, em que camadas de normalização e pipelines de
pré-processamento de dados calculam variâncias continuamente.

<!--en:a2ca96f6-->
Para dados $x_1,\ldots,x_N$ com média $m$ e desvio padrão $s$, a
identidade clássica

<!--en:fa423436-->
nos tenta a calcular a variância em uma única passagem acumulando apenas as
somas de $x_i$ e $x_i^2$. Em aritmética exata, a identidade é impecável; em
ponto flutuante, é uma armadilha. Sempre que $s\ll|m|$, ambos os termos à direita ficam
próximos de $m^2$ enquanto sua diferença é $s^2$, de modo que o fator de cancelamento da
:eqref:`eq_mdl-opt-cancellation-factor` é aproximadamente $2m^2/s^2$. Para $m=10^9$
e $s=1$, esse fator atinge $2\times10^{18}$ — duas ordens de grandeza
acima dos $10^{16}$ que o fp64 consegue absorver.

<!--en:3813abd9-->
Quanto dessa perda é imposto pelo próprio problema? Vamos verificar o
número de condicionamento da variância. Perturbe cada entrada $x_i$ por um erro
relativo $\delta_i$ com $|\delta_i|\le u$, substituindo $x_i$ por
$x_i+x_i\delta_i$. A derivada da variância em relação a $x_i$ é
$\tfrac2N(x_i-m)$, porque a variação induzida em $m$ multiplica
$\sum_i(x_i-m)=0$. Escrevendo $x_i=(x_i-m)+m$, a variação de primeira ordem na
variância é, portanto,

<!--en:1bdba575-->
A primeira soma tem magnitude no máximo $2s^2 u$. Pela desigualdade de
Cauchy–Schwarz, a segunda tem magnitude no máximo
$2|m|u\cdot\frac1N\sum_i|x_i-m|\le 2|m|s\,u$. Dividir por $s^2$ mostra que
o número de condicionamento relativo da variância é no máximo
$2(1+|m|/s)\approx 2|m|/s$, ou cerca de $2\times10^9$ neste caso (escolher
$\delta_i=u\,\mathrm{sign}(x_i-m)$ produz $1.6\,|m|/s$ para dados gaussianos).
O próprio problema, portanto, permite um erro de apenas
$2\times10^9 u\approx 2\times10^{-7}$ — cerca de sete dígitos exatos. A fórmula
ingênua de uma passagem, por outro lado, sofre um erro de ordem $(m/s)^2 u$: ela
*eleva ao quadrado* o número de condicionamento, assim como as equações normais elevarão ao quadrado o
número de condicionamento de uma matriz na :numref:`subsec_mdl-conditioning-revisited`.

<!--en:4b4b5842-->
Um algoritmo estável de uma passagem mantém todos os desvios na escala $s$ em vez de
$m^2$. :citet:`Welford.1962` mantém uma média acumulada $m_k$ e uma soma acumulada
de quadrados *centralizados* $M_k = \sum_{i \le k} (x_i - m_k)^2$, atualizando ambas
a partir do desvio $d_k=x_k-m_{k-1}$ de cada nova amostra em relação à média
anterior:

<!--en:5d9cb0a3-->
Observe a assimetria na atualização de $M_k$: ela multiplica o desvio em relação à
média *antiga* pelo desvio em relação à média *nova*. Essa assimetria é
exatamente o que torna a recursão exata:

<!--en:61e61a8c-->
**Proposição (recursão de Welford).** *Com $m_0 = M_0 = 0$, as
recursões da :eqref:`eq_mdl-opt-welford` satisfazem, para todo $k \ge 1$ e em
aritmética exata,*

<!--en:1bb85142-->
**Demonstração.** A identidade da média $k\, m_k = (k-1)\, m_{k-1} + x_k$ segue
imediatamente da primeira recursão. Para $M_k$, usamos indução em $k$. Usando
$m_k - m_{k-1} = d_k/k$ e $x_k - m_k = d_k\,(k-1)/k$, separamos o
termo de índice $k$ e recentralizamos os primeiros $k-1$ termos em torno de $m_{k-1}$:

<!--en:8b2bcf95-->
O termo cruzado se anula porque $\sum_{i \le k-1} (x_i - m_{k-1}) = 0$, e
a hipótese de indução identifica a primeira soma como $M_{k-1}$. Combinando os
dois termos restantes, obtemos
$\frac{k-1}{k}\,d_k^2 = d_k \cdot d_k\frac{k-1}{k} = d_k(x_k - m_k)$, que
é exatamente o que a recursão soma. $\blacksquare$

<!--en:d784671e-->
Provar que a recursão de Welford também permanece acurada em ponto flutuante é a
etapa mais difícil, e esboçamos apenas a intuição aqui (veja :citet:`Higham.2002`
para a análise completa). À primeira vista, a atualização de Welford ainda subtrai
números grandes, já que $x_k$ e $m_{k-1}$ ficam ambos próximos de $10^9$. Pelo lema de
Sterbenz, contudo, essa subtração é exata, e $x_k$ é dado de entrada exato, de modo que
o único erro em $d_k$ vem da média acumulada — no máximo algumas dezenas de ulps
em $|m|$ ao longo de $10^5$ passos. Toda grandeza somada em $M_k$ é, portanto, um
desvio de escala $s$, fazendo com que os erros de arredondamento nas atualizações entrem em relação a
$s^2$ em vez de $m^2$. Mesmo um deslocamento constante $\varepsilon$ na média
desloca uma soma centralizada de quadrados apenas por $N\varepsilon^2$, porque o
termo de primeira ordem multiplica $\sum_i(x_i-m)=0$. Na prática, o erro de Welford
iguala a sensibilidade inerente do problema, $u|m|/s\approx 1.1\times10^{-7}$,
ao passo que a fórmula ingênua de uma passagem sofre um erro de
$(m/s)^2 u\approx 100$.

<!--en:9e758a61-->
Vamos comparar os três métodos — ingênuo de uma passagem, Welford e uma referência
de duas passagens — em $10^5$ amostras fp64 com média $10^9$ e variância $1$:

<!--en:fbc5c2b1-->
A estimativa ingênua de uma passagem resulta em um múltiplo exato de $128$ (tipicamente
$0$, $\pm128$ ou $\pm256$), longe da variância verdadeira $1$, e frequentemente
negativa. Por que $128$? Tanto $\frac1N\sum x_i^2$ quanto $m^2$ estão em
$[2^{59}, 2^{60})$, intervalo em que números fp64 adjacentes distam $2^{59-52}=128$ entre si, de modo que
sua diferença só pode ser um múltiplo de $128$: nosso erro previsto de
cerca de $100$, quantizado na grade. A recursão de Welford, por outro lado,
coincide com a referência de duas passagens em pelo menos sete dígitos — e muitas vezes oito ou
nove, pois erros de arredondamento de sinais opostos se cancelam parcialmente ao longo da soma.

<!--en:f6f531f6-->
O mesmo cuidado se aplica sempre que uma variância é acumulada em uma passagem, como
ao calcular estatísticas contínuas sobre um conjunto de dados. (Os momentos acumulados que
a normalização em lote mantém para inferência são médias móveis exponenciais,
veja a :numref:`sec_batch_norm`, que não subtraem grandes somas acumuladas.)

<!--en:3442b58e-->
### Ordem de Soma

<!--en:235baa6a-->
Tanto a variância ingênua quanto a referência de duas passagens somam $10^5$ números e, em
ponto flutuante, a ordem da adição importa. Cada adição introduz um
fator $(1+\delta_k)$, de modo que em uma soma simples da esquerda para a direita o primeiro termo passa
por todos os $n-1$ arredondamentos. Em primeira ordem em $u$, uma soma da esquerda para a direita
satisfaz

<!--en:0f7b4446-->
Como os primeiros termos acumulam o erro de arredondamento de cada adição
subsequente, o erro de pior caso cresce linearmente com $n$. A soma *em pares*
evita isso somando recursivamente as duas metades do array, de forma que cada termo
passe por apenas $\log_2 n$ adições e a cota caia para
$u\log_2 n\sum_i|x_i|$; a função `sum` do NumPy usa uma versão em blocos dessa ideia.
A soma compensada de Kahan vai um passo além, guardando o erro de arredondamento de cada adição
em uma variável de correção acumulada para alcançar uma cota de erro
independente de $n$ (Exercício
:exref:`ex_mdl-numerical-stability-conditioning-summation-error-growth`). Vamos
somar $10^7$ cópias do valor $0.1$ em fp32 (cujo valor armazenado é
$0.100000001490\ldots$) tanto da esquerda para a direita quanto em pares, preenchendo o array
em pares com zeros até $2^{24}$ elementos e somando pares adjacentes repetidamente:

<!--en:fb42a8b3-->
A soma da esquerda para a direita termina em $1{,}087{,}937$ — quase 9% acima do valor correto, embora
ainda dentro de sua cota $(n-1)u\sum_i|x_i|\approx6\times10^5$. A soma
em pares chega a $1{,}000{,}000$, a menos de $0.015$ da soma exata e bem
dentro de sua cota $u\log_2 n\sum_i|x_i|\approx1.4$.

<!--en:5daecbfb-->
O responsável pelo desvio da esquerda para a direita é o mesmo efeito de grade que
apagou pequenas atualizações de pesos: cada parcela é arredondada para o espaçamento da
soma acumulada corrente. Quando a soma ultrapassa $2^{19}=524{,}288$, os números fp32
ficam separados por $1/16$, de modo que $0.1$ equivale a $1.6$ intervalos e cada adição arredonda para cima em
dois intervalos, $0.125$ — 25% maior. Acima de $2^{20}$ o espaçamento dobra para $1/8$,
e cada parcela volta a arredondar para $0.125$; antes disso, entre $2^{17}$ e
$2^{19}$, ela arredondava para baixo, para $0.09375$. Como a adição em ponto flutuante não é
associativa, uma redução paralela entre threads de GPU não precisa produzir exatamente os
mesmos bits de um dispositivo ou execução para outro. Felizmente, a recursão de Welford
também admite redução em pares: a regra de fusão do Exercício
:exref:`ex_mdl-numerical-stability-conditioning-pairwise-merge` combina
estatísticas de duas somas parciais, que é como momentos acumulados são fundidos
entre dispositivos no treinamento distribuído.

<!--en:38d6e966-->
## Condicionamento

<!--en:032fc82d-->
O número de condicionamento de uma matriz e os fatores de filtro da regressão ridge
são desenvolvidos na :numref:`sec_mdl-svd-low-rank`. Os temas novos aqui são o erro
direto e o erro reverso, uma fórmula que mede o erro reverso e o custo em
dígitos das equações normais.

<!--en:a4111e72-->
### Duas Retas Quase Paralelas

<!--en:cd772604-->
Até agora, a resposta de um cálculo era um número. Para um sistema linear, ela é um
vetor, e a :numref:`subsec_mdl-condition-number` mostrou no sistema

<!--en:b664cc5e-->
quão frágil essa resposta pode ser. A solução é $(1,1)$, e aumentar o
segundo lado direito em $10^{-4}$, uma variação relativa de $3.5\times10^{-5}$
nos dados, desloca a solução para $(0,2)$. Cada equação é uma reta no plano, e
a solução é onde as retas se cruzam. Essas duas retas têm inclinações $-1$ e
$-0.9999$ e se encontram em um ângulo de $0.003^\circ$, de modo que deslocar levemente uma delas
faz o ponto de interseção deslizar para longe ao longo da outra
(veja a :numref:`fig_mdl-opt-two-lines`).

<!--en:f1cc3981-->
![Um sistema linear é sensível quando suas retas são quase paralelas. (a) Duas retas perpendiculares se cruzam em $(1,1)$; deslocar a segunda em $0.1$ move a interseção em 5%: amplificação $1$, $\kappa=1$. (b) As retas $x_1+x_2=2$ e $x_1+1.1x_2=2.1$ também se cruzam em $(1,1)$, mas o mesmo deslocamento move a interseção para $(0,2)$, uma variação de 100% a partir de uma variação de 3.4% em $\mathbf{b}$: amplificação $29$, limitada por $\kappa\approx42$. O sistema do texto, com $1.0001$ no lugar de $1.1$, tem a mesma geometria em um ângulo de $0.003^\circ$ e $\kappa\approx4\times10^4$.](../img/mdl-opt-two-lines.svg)

<!--en:f1eb4ff3-->
Vamos ler os mesmos números na direção oposta. Suponha que um resolvedor tenha retornado
$\hat{\mathbf x}=(0,2)$ para o sistema original. Seu **erro direto**, a
distância até a solução verdadeira, é de 100%. Ainda assim, $(0,2)$ é a solução exata de um
problema próximo, aquele com $b_2$ alterado por $10^{-4}$. A menor
alteração desse tipo nos dados é o **erro reverso**. Um resolvedor com um erro reverso
minúsculo resolveu exatamente um problema próximo, e ainda assim pode ficar longe da
resposta.

<!--en:80af0f46-->
O quão longe ele fica é uma propriedade do problema, não do resolvedor. Trata-se novamente do número
de condição da :numref:`subsec_mdl-relative-condition-number`, agora para
a função $\mathbf b\mapsto\mathbf A^{-1}\mathbf b$: o maior fator
pelo qual uma variação relativa da entrada pode se tornar uma variação relativa da
saída, tomado sobre todos os lados direitos e todas as direções da variação.
Para uma matriz com valores singulares $\sigma_1\ge\cdots\ge\sigma_d>0$, esse
fator é $\kappa(\mathbf A)=\sigma_1/\sigma_d$
(veja a :numref:`subsec_mdl-condition-number`), valendo cerca de $4\times10^4$ para as duas
retas. O deslocamento $(0,10^{-4})$ realiza $2.8\times10^4$ desse fator, porque não está
alinhado com a direção de maior amplificação.

<!--en:87a0dc96-->
### Erro Reverso e Erro Direto

<!--en:eccc0dbf-->
Para um sistema linear $\mathbf A\mathbf x=\mathbf b$ e uma solução calculada
$\hat{\mathbf x}$, o erro direto é
$\|\hat{\mathbf x}-\mathbf x\|/\|\mathbf x\|$ e o erro reverso é o
tamanho da menor alteração dos dados que torna $\hat{\mathbf x}$ exata.
Um algoritmo é **reversamente estável** se seu erro reverso é da ordem de
$u$, de modo que ele retorna a resposta exata de um problema que difere do
problema dado por cerca de um arredondamento dos dados. A SVD e a decomposição QR
são reversamente estáveis, assim como, na prática, a decomposição LU com pivoteamento
usada por `np.linalg.solve`. A variância em uma passagem não é: a variância de
qualquer conjunto de dados é não negativa, de modo que uma saída negativa não é a variância exata de conjunto
de dados algum.

<!--en:cc361c56-->
A definição pede uma minimização sobre todas as alterações dos dados. Felizmente,
para alterações da matriz ela tem uma forma fechada, calculável a partir do resíduo.

<!--en:ff31aac7-->
**Proposição (erro reverso a partir do resíduo).** *Sejam
$\hat{\mathbf x}\ne\mathbf 0$ e $\mathbf r=\mathbf b-\mathbf A\hat{\mathbf x}$.
O menor $\|\Delta\mathbf A\|_2$ com
$(\mathbf A+\Delta\mathbf A)\hat{\mathbf x}=\mathbf b$ é
$\|\mathbf r\|/\|\hat{\mathbf x}\|$, atingido por
$\Delta\mathbf A=\mathbf r\hat{\mathbf x}^\top/\|\hat{\mathbf x}\|^2$.*

<!--en:74d7a271-->
**Demonstração.** Qualquer $\Delta\mathbf A$ desse tipo satisfaz
$\Delta\mathbf A\hat{\mathbf x}=\mathbf b-\mathbf A\hat{\mathbf x}=\mathbf r$,
logo $\|\mathbf r\|\le\|\Delta\mathbf A\|\,\|\hat{\mathbf x}\|$. A matriz de posto um
$\mathbf r\hat{\mathbf x}^\top/\|\hat{\mathbf x}\|^2$ leva
$\hat{\mathbf x}$ em $\mathbf r$, e sua norma é
$\|\mathbf r\|\,\|\hat{\mathbf x}\|/\|\hat{\mathbf x}\|^2=\|\mathbf r\|/\|\hat{\mathbf x}\|$.
$\blacksquare$

<!--en:84c565ec-->
Em relação ao tamanho de $\mathbf A$, o erro reverso é

<!--en:90c920f0-->
Um resíduo pequeno certifica um erro reverso pequeno, qualquer que seja o condicionamento do
problema. Para $\hat{\mathbf x}=(0,2)$ no sistema das duas retas,
$\mathbf r=(0,-10^{-4})$ e
$\omega=10^{-4}/(2.00005\cdot2)=2.5\times10^{-5}$. A versão que perturba
$\mathbf b$ também deve-se a Rigal e Gaches (veja :citet:`Higham.2002`). Em
ponto flutuante, o próprio resíduo é calculado com erros de arredondamento, de modo que
valores impressos de $\omega$ abaixo de cerca de $u$ são apenas ruído.

<!--en:3101d10e-->
O número de condicionamento converte erro reverso em erro direto. Este é o
resultado a guardar, e sua demonstração usa apenas as duas normas
$\|\mathbf A\|=\sigma_1$ e $\|\mathbf A^{-1}\|=1/\sigma_d$
(veja a :numref:`sec_mdl-svd-low-rank`).

<!--en:a36ca097-->
**Proposição (erro direto $\le$ número de condicionamento $\times$ erro
reverso).** *Seja $\mathbf{A}$ invertível, seja
$\mathbf{A}\mathbf{x} = \mathbf{b}$, e suponha que a solução calculada
$\hat{\mathbf{x}}$ resolva exatamente um sistema próximo,
$(\mathbf{A} + \Delta\mathbf{A})\,\hat{\mathbf{x}} = \mathbf{b}$ com
$\|\Delta\mathbf{A}\| \le \omega \|\mathbf{A}\|$. Então*

<!--en:a024330e-->
**Demonstração.** Subtraindo $\mathbf{A}\mathbf{x} = \mathbf{b}$ de
$(\mathbf{A} + \Delta\mathbf{A})\hat{\mathbf{x}} = \mathbf{b}$, obtemos
$\mathbf{A}(\hat{\mathbf{x}} - \mathbf{x}) = -\Delta\mathbf{A}\,\hat{\mathbf{x}}$,
donde $\hat{\mathbf{x}} - \mathbf{x} = -\mathbf{A}^{-1}\Delta\mathbf{A}\,\hat{\mathbf{x}}$
e

<!--en:c58a8be2-->
O erro aqui é medido em relação a $\hat{\mathbf x}$, o vetor que temos em mãos.
Em relação ao $\mathbf x$ verdadeiro, substituir
$\|\hat{\mathbf x}\|\le\|\mathbf x\|+\|\hat{\mathbf x}-\mathbf x\|$ e
isolar $\|\hat{\mathbf x}-\mathbf x\|$ fornece a cota
$\kappa\omega/(1-\kappa\omega)$ quando $\kappa\omega<1$, que é igual em primeira
ordem. No sistema das duas retas, $\kappa\omega=4\times10^4\cdot
2.5\times10^{-5}=1.0$, e o erro relativo a $\hat{\mathbf x}$ é
$\|(-1,1)\|/\|(0,2)\|=0.71$, dentro da cota. Para um erro no
lado direito em vez de na matriz, a cota correspondente aparece na
:numref:`subsec_mdl-condition-number`.

<!--en:7df9ad92-->
Um resolvedor reversamente estável tem $\omega\approx u$, e aplicar $\log_{10}$ à
cota fornece a regra prática

<!--en:e62bc217-->
A regra representa um pior caso. Uma matriz com $\kappa=10^3$ pode perder três dos sete
dígitos do fp32. O exemplo recorrente do capítulo, $\tfrac12(x_1^2+1000x_2^2)$, tem
esse $\kappa$ e não perde nenhum: sua matriz é diagonal, e cada incógnita requer
uma única divisão corretamente arredondada.

<!--en:110825a9-->
### Exemplo: A Matriz de Hilbert

<!--en:d25a6d9b-->
A **matriz de Hilbert** $\mathbf H_{ij}=1/(i+j-1)$, $i,j=1,\ldots,n$, tem um
número de condicionamento que cresce exponencialmente com $n$: suas linhas tornam-se quase
paralelas da mesma maneira que as duas retas acima. Resolvemos
$\mathbf H\mathbf x=\mathbf b$ com $\mathbf b=\mathbf H\mathbf 1$, cuja
solução exata é $\mathbf 1$, e comparamos o erro direto com a regra
prática e com o erro reverso da :eqref:`eq_mdl-opt-residual-backward-error`.
Uma ressalva antes de julgarmos o resolvedor. Calcular
$\mathbf b=\mathbf H\mathbf 1$ em fp64 arredonda cada elemento de $\mathbf b$, uma
alteração dos dados de tamanho relativo $u$ antes mesmo de o resolvedor começar. (Arredondar
os elementos $1/3$, $1/7$, … não causa dano aqui, porque $\mathbf b$ é construído
a partir da matriz já armazenada.) Quanto isso custa por si só? Todo número
fp64 é um número racional, de modo que o sistema armazenado também pode ser resolvido sem
nenhum arredondamento, por eliminação de Gauss–Jordan sobre elementos `Fraction`. A tabela
informa o erro dessa resolução exata ao lado do erro de `np.linalg.solve`.

<!--en:4f47b596-->
Para dimensões $n \in \{4, 6, 8, 10, 12\}$, construímos agora a matriz de Hilbert
`H` de dimensão $n \times n$ e o lado direito `b = H @ x_true`, comparando o
resolvedor em ponto flutuante `np.linalg.solve(H, b)` com `solve_exact(H, b)`
em termos de número de condicionamento, erro direto, dígitos retidos e erro reverso:

<!--en:256bf733-->
Os dígitos preservados caem de cerca de $13$ em $n=4$ para bem menos de um em $n=12$,
enquanto o erro reverso permanece igual ou inferior a cerca de $10^{-16}$: cada vetor
calculado resolve um sistema que difere do sistema armazenado no décimo sexto ou
décimo sétimo dígito. Seria então o resolvedor o culpado pelos dígitos perdidos? A
última coluna o absolve. A resolução exata do sistema armazenado, que não comete
nenhum erro de arredondamento, erra $\mathbf 1$ por um erro da mesma ordem
em todas as linhas, cerca de $10^{-7}$, $10^{-4}$ e $10^{-1}$ para $n=8$, $10$ e
$12$. Os dígitos foram perdidos quando $\mathbf b$ foi armazenado, antes da execução de qualquer
resolvedor. A regra
prática é pessimista em cerca de um dígito (de cerca de meio dígito a cerca de
um dígito e meio, conforme a linha), porque o erro não está alinhado com
a direção mais amplificada. Em
$n=12$, $\kappa u\approx2$ e a cota deixa de restringir qualquer valor. As
últimas casas decimais variam conforme a compilação do LAPACK; a tendência, não.

<!--en:15aeb25f-->
### Condicionamento das Equações Normais

<!--en:1975569c-->
O problema de mínimos quadrados
$\min_{\mathbf{w}}\|\mathbf{A}\mathbf{w}-\mathbf{b}\|^2$ com
$\mathbf A\in\mathbb R^{n\times d}$ de posto coluna completo é resolvido pelas
equações normais
$\mathbf{A}^\top\mathbf{A}\mathbf{w}=\mathbf{A}^\top\mathbf{b}$. Esse é um
caminho algebricamente equivalente que passa por uma matriz pior condicionada
(veja a :numref:`subsec_mdl-condition-number`):

<!--en:01dee8d8-->
Já vimos isso antes, na variância em uma passagem: a fórmula conveniente
eleva ao quadrado o número de condicionamento do problema. Pela regra prática, as equações
normais podem perder cerca de $2\log_{10}\kappa$ dígitos. Uma resolução via QR
($\mathbf A=\mathbf Q\mathbf R$ com $\mathbf Q$ ortonormal e $\mathbf R$
triangular) ou via SVD trabalha diretamente sobre $\mathbf A$ e perde cerca de
$\log_{10}\kappa$, *quando o resíduo $\mathbf b-\mathbf A\mathbf w$ é
pequeno*. Com um resíduo grande, o próprio problema de mínimos quadrados é mais
sensível: seu número de condicionamento é aproximadamente $\kappa+\kappa^2\tan\theta$, em que
$\theta$ é o ângulo entre $\mathbf b$ e o espaço coluna de $\mathbf A$.
Nesse caso, QR e SVD também perdem perto de $2\log_{10}\kappa$ dígitos, mas nunca mais do
que o próprio problema impõe; as equações normais perdem essa quantidade qualquer que seja o
resíduo.

<!--en:88ed4838-->
O exemplo recorrente do capítulo é bem condicionado demais para evidenciar a diferença:
sua matriz de projeto tem $\mathbf A^\top\mathbf A=\mathrm{diag}(1,1000)$, de modo que
$\kappa(\mathbf A)=\sqrt{1000}\approx32$. A célula constrói, portanto, matrizes de projeto mais
difíceis, com $\kappa(\mathbf A)=10^3$ e $10^6$, a partir de fatores ortonormais
aleatórios e um lado direito no espaço coluna (resíduo zero). Esperamos
diferenças de três e de seis dígitos:

<!--en:9764538f-->
Em $\kappa(\mathbf A)=10^3$, as equações normais mantêm de cerca de $10$ a $12$
dígitos contra cerca de $14$ para `lstsq`, e em $10^6$, de cerca de $4$ a $6$
contra cerca de $11$ a $13$. Os dígitos exatos variam de uma execução para outra em um ou
dois dígitos; as diferenças se distribuem em torno de $\log_{10}\kappa$, em sua maioria a menos de um dígito
desse valor. É por isso que `lstsq` e a pseudoinversa da
:numref:`subsec_mdl-pseudoinverse` operam a partir da SVD e não de
$(\mathbf A^\top\mathbf A)^{-1}\mathbf A^\top$.

<!--en:be001942-->
### Regularização Ridge e Condicionamento

<!--en:0264bb49-->
Quando o próprio $\kappa(\mathbf A)$ é grande, porque os atributos são quase
colineares ou a matriz de projeto tem posto deficiente, nenhuma escolha de algoritmo resolve: o
problema precisa mudar. Uma mudança possível preserva a resposta. Um **precondicionador**
muda as variáveis para que o novo problema fique melhor condicionado e sua
solução seja mapeada de volta à original. Dividir cada coluna de $\mathbf A$
por sua norma é um exemplo (Exercício
:exref:`ex_mdl-numerical-stability-conditioning-feature-scaling`), e os
tamanhos de passo por coordenada da :numref:`sec_mdl-adaptive-stochastic-methods`
fazem o mesmo dentro de um otimizador.

<!--en:67ffd154-->
A regularização ridge altera também a resposta. Ela minimiza
$\tfrac12\|\mathbf{A}\mathbf{w}-\mathbf{b}\|^2+\tfrac\lambda2\|\mathbf{w}\|^2$,
cujo minimizador é

<!--en:4da7b455-->
a solução ridge da :numref:`subsec_mdl-pseudoinverse`. Sejam $\sigma_1\ge\cdots\ge\sigma_d\ge0$ os valores singulares
de $\mathbf A\in\mathbb R^{n\times d}$, com $\sigma_i=0$ além de seu posto. A
matriz $\mathbf A^\top\mathbf A+\lambda\mathbf I$ tem os autovetores de
$\mathbf A^\top\mathbf A$ e os autovalores
$\sigma_i^2+\lambda\ge\lambda>0$. Ela é, portanto, definida positiva, logo
invertível mesmo quando $\mathbf A$ tem posto deficiente, e

<!--en:93033a34-->
Sempre que $\sigma_1>\sigma_d$, essa razão decresce estritamente com $\lambda$ (sua
derivada é $(\sigma_d^2-\sigma_1^2)/(\sigma_d^2+\lambda)^2<0$) e tende a
$1$ quando $\lambda\to\infty$. Somar $\lambda$ eleva o piso do espectro.
Enquanto $\lambda\ll\sigma_1^2$, o teto quase não se move, de modo que $\kappa$ cai
aproximadamente na proporção de $1/\lambda$ assim que $\lambda\gg\sigma_d^2$. O termo de
amortecimento de otimizadores de segunda ordem e o jitter somado a uma matriz de kernel na
regressão por processos gaussianos (veja o :numref:`chap_gp`) são esse mesmo $\lambda\mathbf I$
com outros nomes.

<!--en:85d189e6-->
O preço pago é um minimizador diferente. Na notação atual, com
$\mathbf v_i$ sendo os vetores singulares direitos de $\mathbf A$ e
$\mathbf w_0=\mathbf A^+\mathbf b$ a solução de mínimos quadrados de norma mínima,
os fatores de filtro da :numref:`subsec_mdl-pseudoinverse` escrevem-se como

<!--en:77623d71-->
A regularização ridge amortece mais intensamente as direções com $\sigma_i$ pequeno, que são justamente as
direções nas quais a resolução não regularizada amplifica erros nos dados por
$1/\sigma_i$. A :numref:`fig_mdl-opt-conditioning-ellipse` mostra o efeito sobre
as curvas de nível; cada painel está centrado em seu próprio minimizador, de modo que o deslocamento do
minimizador em direção à origem não é desenhado.

<!--en:7782d3d5-->
![Curvas de nível da função objetivo de mínimos quadrados antes e depois de somar o termo ridge $\tfrac\lambda2\|\mathbf{w}\|^2$, desenhadas para $\kappa=16$ a fim de manter ambos os painéis legíveis (o valor $\kappa=1000$ do exemplo recorrente apareceria como uma reta). A penalidade eleva cada autovalor de $\mathbf{A}^\top\mathbf{A}$ em $\lambda$; os semieixos, proporcionais a $1/\sqrt{\sigma_i^2+\lambda}$, são longos onde a curvatura é pequena, e o vale se arredonda em uma bacia. Laranja: iterados da descida de gradiente a partir do mesmo ponto inicial com o melhor passo fixo de cada painel; setas verdes: os eixos principais, rotulados por suas curvaturas.](../img/mdl-opt-conditioning-ellipse.svg)

<!--en:d195e7b3-->
O mesmo $\kappa$ governa o número de passos da descida de gradiente na função objetivo ridge.
Com o melhor passo fixo, a descida de gradiente em uma quadrática com número de condicionamento
$\kappa>1$ contrai o erro por $\rho=(\kappa-1)/(\kappa+1)$ por passo
(veja a :numref:`sec_mdl-gradient-based-optimization`). Iniciada na origem, em que o erro é
$-\mathbf w^\star$, ela apresenta erro relativo
$\|\mathbf w_k-\mathbf w^\star\|/\|\mathbf w^\star\|\le\rho^k$ após $k$
passos, de modo que uma tolerância $0<\mathrm{tol}<1$ é atingida em no máximo

<!--en:29cd6653-->
A segunda desigualdade vale porque
$\log\frac{\kappa+1}{\kappa-1}=2\,\mathrm{artanh}(1/\kappa)\ge2/\kappa$. Para
seis dígitos, ela prevê $\tfrac12\log10^6=6.9$ passos por unidade de $\kappa$; uma
execução em mais de duas dimensões pode terminar antes (Exercício
:exref:`ex_mdl-numerical-stability-conditioning-feature-scaling`).

<!--en:6070516e-->
Quantos passos um dado $\lambda$ economiza e qual é o seu custo? Medimos
ambos no exemplo recorrente. Sua função objetivo
$\tfrac12(w_1^2+1000w_2^2)-w_1-1000w_2$ corresponde a mínimos quadrados com
$\mathbf A^\top\mathbf A=\mathrm{diag}(1,1000)$ e
$\mathbf A^\top\mathbf b=(1,1000)$. Seu minimizador é $(1,1)$, de modo que o minimizador
ridge exibe diretamente os dois fatores de filtro. A função
`gd_iterations` executa a descida de gradiente com o melhor passo fixo e retorna a
contagem de passos e o minimizador ridge:

<!--en:b01eb3fd-->
O número de condicionamento cai de $1000$ para $2$ quando $\lambda$ vai de $0$ a
$1000$, e a contagem de passos cai junto com ele, de $6{,}908$ para $13$. A razão entre
passos e $\kappa$ permanece próxima de $6.9$ (para $\kappa$ pequeno, a aproximação
$2/\kappa$ é folgada, e o arredondamento para cima até um passo inteiro faz diferença). A última coluna
mostra o custo dos passos economizados. Em $\lambda=1$, a direção lenta, com
$\sigma^2=1$, cai pela metade para $0.5$, enquanto a direção rígida, com
$\sigma^2=1000$, varia em $0.1\%$. Em $\lambda=1000$, a direção rígida também cai
pela metade. Uma varredura sobre $\lambda$ mostra $\kappa$ e a contagem de passos juntos:

<!--en:b0662800-->
Em eixos log–log, as duas curvas são paralelas, separadas por um fator de $6.9$, com
inclinação próxima de $-1$ enquanto $\lambda$ permanece bem entre os autovalores $1$
e $1000$. A regularização ridge, portanto, condiciona tanto a resolução linear quanto
a descida de gradiente, pagando por ambos ao encolher a solução.
A :numref:`subsec_mdl-weight-decay-duality` mostra que a penalidade
$\tfrac\lambda2\|\mathbf w\|^2$ corresponde a uma restrição sobre
$\|\mathbf w\|$, de modo que um $\lambda$ escolhido por razões estatísticas também define o
condicionamento do cálculo.

<!--en:3ce0d1d9-->
Nenhuma dessas ferramentas cobre erros que crescem ao longo de muitos passos de uma iteração,
como um gradiente através de cem camadas; a
:numref:`sec_numerical_stability` aborda esse tema.

<!--en:30ac03ff-->
## Resumo

<!--en:0a12b873-->
Um formato de ponto flutuante armazena números com cerca de $p$ bits de precisão
relativa e uma faixa finita de expoentes. Cada arredondamento introduz um erro
relativo de no máximo $u=2^{-p-1}$, enquanto overflow, underflow e a perda de uma pequena
atualização são efeitos absolutos que o modelo relativo não captura. O softmax e
a entropia cruzada falham porque passam por valores que o formato não consegue representar,
e a variância em uma passagem falha porque subtrai números grandes quase iguais;
nenhuma de suas respostas finais é extrema. O deslocamento pelo máximo, a entropia cruzada calculada a partir dos
logits e a recursão de Welford evitam esse desvio. O número de condicionamento
relativo $\kappa_f=|xf'/f|$ separa um algoritmo ruim de um problema difícil: quando
ele é pequeno e a resposta calculada é ruim, a culpa é do algoritmo. Para um
sistema linear, $\kappa(\mathbf A)$ limita o erro direto por $\kappa$ vezes
o erro reverso, o qual é certificado pelo resíduo; perdem-se assim cerca de $\log_{10}\kappa$
dígitos, e o dobro disso pelas equações normais. A regularização ridge soma
$\lambda$ a cada valor singular ao quadrado, o que reduz $\kappa$ tanto para a resolução linear
quanto para a descida de gradiente, ao preço de encolher a solução pelos
fatores de filtro $\sigma_i^2/(\sigma_i^2+\lambda)$.

<!--en:2294243a-->
## Exercícios

<!--en:54106c70-->
1. **Janela de escalonamento da perda.** O escalonamento da perda multiplica a perda por um fator $S$,
   o que multiplica cada gradiente por $S$, e divide os gradientes por $S$
   depois que eles são convertidos para fp32. Em fp16, o menor número normal
   é $2^{-14} \approx 6.1 \times 10^{-5}$, o menor número subnormal
   é $2^{-24} \approx 6.0 \times 10^{-8}$ (valores abaixo de $2^{-25}$
   arredondam para zero) e o maior número finito é $65504$. Suponha que
   os elementos não nulos exatos do gradiente de uma rede tenham magnitudes entre
   $10^{-9}$ e $10^{-1}$, e que a passagem reversa calcule os gradientes
   escalonados em fp16.
    1. Encontre todas as potências de dois $S$ para as quais todo gradiente escalonado seja um
       número fp16 normal.
    1. Os gradientes de uma rede mais profunda têm magnitudes entre
       $10^{-12}$ e $10^{-1}$. Mostre que nenhuma escala mantém todos eles
       normais. Tome a maior potência de dois $S$ que evita overflow. Quantos
       bits significativos um gradiente escalonado de magnitude $10^{-12}$
       preserva, e qual é o seu erro relativo de arredondamento?
    1. O escalonamento dinâmico da perda (veja a :numref:`subsec_loss_scaling`) escolhe a
       maior escala que evita overflow e, com isso, sacrifica os
       menores gradientes. Por que é melhor sacrificar esse extremo?
    1. Como mudam as respostas dos dois primeiros subitens quando os
       gradientes são calculados em bf16?
   :exlabel:`ex_mdl-numerical-stability-conditioning-loss-scale-window`

<!--en:622686bd-->
1. [code] **Culpe o problema ou o algoritmo.** Cada expressão abaixo é
   avaliada em fp32. Para cada uma, calcule o número de condicionamento relativo da
   :eqref:`eq_mdl-opt-kappa-f` da *função* no regime indicado e o
   fator de cancelamento da :eqref:`eq_mdl-opt-cancellation-factor` da
   *fórmula tal como escrita*. Decida se a culpa é do problema ou do algoritmo,
   e reescreva a fórmula de modo que seu erro coincida com o do problema.
   Verifique ambas as formas contra fp64.
    1. A raiz de menor magnitude de $ax^2 + bx + c = 0$ para $b > 0$ e
       $b^2 \gg 4|ac|$, como função de $c$, por exemplo para $a = c = 1$ e
       $b = 10^4$. (Dica: multiplique pelo conjugado.)
    1. A função $\log(1 - e^{-x})$ para $x > 0$, que calcula
       $\log(1 - q)$ a partir de $\log q = -x$, em
       $x \in \{10^{-6}, 10^{-3}, 1, 20\}$. Encontre uma formulação que seja
       acurada para $x$ pequeno e outra que seja acurada para $x$ grande, e
       escolha um ponto de transição.
    1. A entropia cruzada binária de um logit $t$ com rótulo $1$,
       $\log(1+e^{-t})$, em $t\in\{-800,-50,0,50\}$. Em quais desses pontos
       a fórmula tal como escrita sofre overflow, e em quais ela retorna
       $0$? Mostre que $\max(-t,0)+\mathrm{log1p}(e^{-|t|})$ é igual a ela,
       nunca sofre overflow e não perde dígitos. A qual parte da desigualdade sanduíche de log-sum-exp
       isso corresponde?
    1. $\sqrt{x+1}-\sqrt x$ em $x=10^8$.
   :exlabel:`ex_mdl-numerical-stability-conditioning-blame`

    *A Parte 2 é adaptada de Martin Mächler, [Accurately Computing log(1 − exp(−|a|))](https://cran.r-project.org/web/packages/Rmpfr/vignettes/log1mexp-note.pdf), Seção 2.*

<!--en:47f4de5d-->
1. [code] **Equações normais em ponto flutuante.** As equações normais
   elevam o número de condicionamento ao quadrado, conforme a :eqref:`eq_mdl-opt-kappa-squared`.
    1. Para $\tau > 0$, a matriz $\mathbf{A}$ de dimensão $(m + 1) \times m$ de
       :citet:`Lauchli.1961` tem uma primeira linha de uns e $\tau\mathbf{I}$
       abaixo dela. Calcule $\mathbf{A}^\top\mathbf{A}$, os valores singulares
       de $\mathbf{A}$ e $\kappa(\mathbf{A})$. Mostre que, para
       $\tau = 10^{-8}$, a matriz $\mathbf{A}^\top\mathbf{A}$ arredonda para
       uma matriz singular em fp64. Quantos dígitos corretos a regra
       prática da :numref:`subsec_mdl-conditioning-revisited` prevê para
       uma resolução de mínimos quadrados via QR com essa $\mathbf{A}$ quando
       $\mathbf b$ pertence à imagem de $\mathbf A$? O que muda na
       previsão quando o resíduo é grande?
    1. Modifique a célula `#numerical-stability-conditioning-normal-equations`
       para varrer $\kappa(\mathbf{A}) = 10^k$ para $k = 2, \ldots, 10$. Trace
       os dígitos corretos das equações normais e de `lstsq` em função de
       $k$, juntamente com as duas retas da regra prática, $16-2k$ e $16-k$.
       Em qual $k$ a regra prevê que as equações normais não preservam nenhum
       dígito correto, e o que você observa nesse ponto?

<!--en:8cfb82fe-->
1. [code] **Escalonamento de atributos como precondicionamento.** Atributos medidos em
   unidades diferentes conferem normas muito distintas às colunas de uma matriz de
   projeto. Seja $\mathbf{X}$ uma matriz de dimensão $200 \times 5$ com elementos normais
   padrão, seja $\mathbf{A} = \mathbf{X}\,\mathrm{diag}(1, 3, 10, 30, 100)$
   e seja $\mathbf{b} = \mathbf{A}\mathbf{w}^\star$ para um
   $\mathbf{w}^\star$ aleatório.
    1. Aplique `gd_iterations` da célula `#numerical-stability-conditioning-ridge`,
       que recebe $\mathbf A^\top\mathbf A$ e $\mathbf A^\top\mathbf b$,
       a essa matriz de projeto em $\lambda = 0$. Calcule
       $\kappa(\mathbf{A}^\top\mathbf{A})$ e compare a contagem de passos com
       a cota da :eqref:`eq_mdl-opt-gd-iteration-bound`. Explique a
       diferença para menos por meio das componentes do erro inicial ao longo dos dois
       autovetores extremos de $\mathbf A^\top\mathbf A$.
    1. Divida cada coluna de $\mathbf{A}$ por sua norma e repita a
       medição. Como o minimizador do problema reescalonado é mapeado de volta
       para $\mathbf{w}^\star$?
    1. A Parte 2 do Exercício
       :exref:`ex_mdl-gradient-based-optimization-newton-show-that-any` da
       :numref:`sec_mdl-curvature-methods` escreve a descida de gradiente
       em novas coordenadas $\mathbf{u}$ com $\mathbf{w} = \mathbf T\mathbf{u}$
       como descida de gradiente no problema original precondicionado por uma
       matriz definida positiva $\mathbf P$, com atualização
       $\mathbf{w} \leftarrow \mathbf{w} - \eta\,\mathbf{P}^{-1}\nabla f(\mathbf{w})$.
       Qual $\mathbf T$ e qual $\mathbf P$ correspondem ao escalonamento de
       colunas? Como $\mathbf P$ se relaciona com a diagonal de
       $\mathbf{A}^\top\mathbf{A}$?
   :exlabel:`ex_mdl-numerical-stability-conditioning-feature-scaling`

<!--en:4f1001d2-->
1. [code] **Arredondamento estocástico.** ● O arredondamento estocástico
   :cite:`Gupta.Agrawal.Gopalakrishnan.ea.2015` arredonda um número real $x$
   situado entre valores representáveis adjacentes $x_- < x_+$ para $x_+$ com
   probabilidade $q = (x - x_-)/(x_+ - x_-)$ e para $x_-$ caso contrário.
    1. Mostre que o valor arredondado tem esperança $x$ e variância
       $q(1 - q)\Delta^2 \le \Delta^2/4$, em que $\Delta = x_+ - x_-$.
    1. Um peso em bf16 começa em $w = 1$ e recebe $K = 1000$ atualizações
       de $-10^{-4}$, cada uma seguida de arredondamento estocástico. O peso permanece
       em $[0.5, 1]$, intervalo em que o espaçamento em bf16 é $\Delta = 2^{-8}$. Mostre
       que os erros de arredondamento de passos diferentes são não correlacionados, e
       preveja a média e o desvio padrão do peso final.
       Qual peso final o arredondamento para o mais próximo produz?
    1. Para um número fp32 positivo, somar um inteiro uniformemente aleatório
       de $\{0, \ldots, 2^{16} - 1\}$ ao seu padrão de bits e em seguida zerar
       os 16 bits inferiores realiza o arredondamento estocástico para bf16. Explique por quê.
       Implemente esse arredondamento ao lado da função `to_bf16` da
       :numref:`subsec_mdl-floating-point` e verifique as previsões do
       subitem anterior com 1000 execuções independentes. Compare com uma
       cópia mestra em fp32 que recebe as mesmas atualizações.
   :exlabel:`ex_mdl-numerical-stability-conditioning-stochastic-rounding`

<!--en:a75cd6c3-->
1. **Subtração exata.** ● A subtração pode ser exata e ainda assim retornar uma
   diferença imprecisa.
    1. Mostre que a cota da :eqref:`eq_mdl-opt-cancellation-factor` é
       atingida para escolhas adequadas de $\delta_a$ e $\delta_b$ com
       $|\delta_a|,|\delta_b|\le u$.
    1. Demonstre o lema de Sterbenz :cite:`Sterbenz.1974`: se $a$ e $b$ são
       números de ponto flutuante no formato da
       :eqref:`eq_mdl-opt-float-format` com $b/2 \le a \le 2b$, então
       $a - b$ é um número de ponto flutuante, de modo que a diferença calculada é
       exata. Suponha que o formato inclua números subnormais.
    1. Na célula `#numerical-stability-conditioning-log1p`, a diferença
       $a - b$ em fp32 erra o valor verdadeiro $3.0 \times 10^{-7}$ em
       cerca de 20 por cento. Use o lema de Sterbenz e o número impresso de
       ulps para verificar que a subtração foi exata, calcule os erros
       relativos dos valores armazenados de $a$ e $b$, e confira que a cota do
       primeiro subitem cobre o erro.
   :exlabel:`ex_mdl-numerical-stability-conditioning-exact-subtraction`

<!--en:7565325a-->
1. [code] **Fusão de momentos acumulados.** ● O treinamento com paralelismo de dados calcula
   estatísticas em partições e depois as combina. Seja a partição $A$ composta por $k_A$ valores
   com média $m_A$ e soma centralizada de quadrados $M_A$, e a partição $B$
   composta por $k_B$ valores com $m_B$ e $M_B$.
    1. Deduza fórmulas exatas para a média $m$ e para a soma centralizada de
       quadrados $M$ da união das duas partições em função de $k_A$, $m_A$,
       $M_A$, $k_B$, $m_B$ e $M_B$.
    1. Mostre que o caso $k_B = 1$ recupera a recursão de
       Welford da :eqref:`eq_mdl-opt-welford`.
    1. Divida as $10^5$ amostras da célula
       `#numerical-stability-conditioning-welford` em $2^j$ partições
       de tamanhos quase iguais (`np.array_split`) para $j \in \{1, 4, 8\}$.
       Calcule as estatísticas de cada partição com a
       recursão de Welford, funda-as em pares em uma árvore binária e
       compare a variância obtida com a referência de duas passagens. Funda as partições uma
       segunda vez somando suas somas $\sum_i x_i$ e $\sum_i x_i^2$ e
       aplicando a fórmula de uma passagem. Explique a diferença.
   :exlabel:`ex_mdl-numerical-stability-conditioning-pairwise-merge`

<!--en:a1bf28f2-->
1. [code] **Crescimento do erro na soma.** ● Sejam $S_n = \sum_{i=1}^n x_i$ e
   $\hat S_n$ o seu valor calculado. A soma em sequência tem a
   cota de pior caso $|\hat S_n - S_n| \le (n - 1)\,u \sum_i |x_i| + O(u^2)$.
    1. Para $n = 2^k$, a soma recursiva em pares divide os termos em
       duas metades, soma cada metade recursivamente e adiciona os dois resultados.
       Demonstre que ela satisfaz
       $|\hat S_n - S_n| \le u \log_2(n) \sum_i |x_i| + O(u^2)$.
    1. Para $n \in \{2^4, 2^8, 2^{12}, 2^{16}, 2^{20}\}$ números aleatórios
       uniformes em $[0, 1)$ armazenados em fp32, meça os erros relativos da
       soma em sequência (`np.cumsum(x)[-1]`), de `np.sum` (uma soma
       em pares em blocos) e da soma compensada de Kahan
       :cite:`Kahan.1965` contra uma referência em float64. O método de Kahan mantém
       uma correção $c$: após cada adição $t = s + y$, ele define
       $c = (t - s) - y$ e subtrai $c$ do termo seguinte. Trace os
       três erros em função de $n$ juntamente com as duas cotas.
    1. Como o erro medido da soma em sequência cresce com $n$
       em comparação com sua cota de pior caso, e por quê? Por que a soma do texto
       de $10^7$ cópias de $0.1$ fica muito mais próxima do pior caso?
    1. O que limita o erro dos dois métodos acurados quando $n$ é grande?
   :exlabel:`ex_mdl-numerical-stability-conditioning-summation-error-growth`

    *Adaptado de Steven G. Johnson, [MIT 18.335 Introduction to Numerical Methods, Problem Set 1](https://ocw.mit.edu/courses/18-335j-introduction-to-numerical-methods-spring-2019/6e6730885b20bd046cbde805d15a4835_MIT18_335JS19_pset1.pdf), Problema 4.*

<!--en:67278b54-->
1. [code] **Refinamento iterativo em precisão mista.** ●● O treinamento em precisão
   mista executa a maior parte da aritmética em baixa precisão e mantém em alta
   precisão as grandezas que acumulam pequenas correções. O refinamento
   iterativo :cite:`Moler.1967,Carson.Higham.2018` aplica a mesma divisão
   a $\mathbf{A}\mathbf{x} = \mathbf{b}$: a fatoração de custo $O(n^3)$ roda
   em baixa precisão e apenas o cálculo do resíduo, de custo $O(n^2)$, roda em alta precisão.
   Partindo de uma solução $\mathbf{x}_0$ em fp32, ele repete
   $$
   \mathbf{r}_k = \mathbf{b} - \mathbf{A}\mathbf{x}_k, \qquad
   (\mathbf{A} + \Delta\mathbf{A}_k)\,\mathbf{d}_k = \mathbf{r}_k, \qquad
   \mathbf{x}_{k+1} = \mathbf{x}_k + \mathbf{d}_k,
   $$
   em que o resíduo e a atualização são calculados em fp64 e a
   correção $\mathbf{d}_k$ provém de uma resolução em fp32.
    1. Modele a resolução em fp32 como reversamente estável,
       $\|\Delta\mathbf{A}_k\| \le c\,u_{32}\,\|\mathbf{A}\|$ com
       $u_{32} = 2^{-24}$ e uma constante moderada $c$, e despreze os
       erros de arredondamento em fp64. Mostre que o erro
       $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}$ satisfaz
       $\mathbf{e}_{k+1} = (\mathbf{A} + \Delta\mathbf{A}_k)^{-1}
       \Delta\mathbf{A}_k\,\mathbf{e}_k$. Deduza um fator de contração em
       função de $c\,\kappa(\mathbf{A})\,u_{32}$ e indique quando ele é menor que
       $1$.
    1. Implemente a iteração para as matrizes de Hilbert da célula
       `#numerical-stability-conditioning-hilbert` com
       $n = 3, \ldots, 10$, usando `np.linalg.solve` sobre cópias em fp32 de
       $\mathbf{H}$ e $\mathbf{r}_k$ para obter a correção. Registre o
       erro direto ao longo de dez iterações e compare seu valor final com
       o de uma resolução em fp64. Para quais valores de $n$ o refinamento atinge a
       acurácia da resolução em fp64? Para quais valores de $n$ ele ainda converge,
       mas devagar demais para atingir essa acurácia em dez iterações? Para
       quais valores de $n$ o erro cresce?
    1. Estime a contração medida por iteração para cada $n$ e
       compare-a com $\kappa(\mathbf{H})\,u_{32}$ e com o raio
       espectral de $\mathbf{I} - \hat{\mathbf{H}}^{-1}\mathbf{H}$, em que
       $\hat{\mathbf{H}}$ é a cópia em fp32 de $\mathbf{H}$ e a
       inversa é aplicada em fp64. Qual perturbação domina
       $\Delta\mathbf{A}_k$ nesse experimento, e quão pessimista é a
       cota do primeiro subitem?

<!--en:351e4bc4-->
[Discussões](https://d2l.discourse.group/t/36832)

<!--en:c2095750-->
Estabilidade Numérica e Condicionamento<br>**ponto flutuante IEEE · softmax deslocado pelo máximo · cancelamento catastrófico · variância de Welford · condicionamento matricial e ridge**

<!--en:0b96827f-->
::: {.slide title="Duas Faces da Falha Numérica: NaN vs. Deriva Silenciosa"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:18fe607c-->
- **Algoritmo instável em um problema fácil:** o softmax ingênuo em $\mathbf{z} = (1000, 1001, 1002)$ sofre overflow em $e^{1000} = \infty \implies \text{NaN}$, problema sanado por completo pela reescrita com deslocamento pelo máximo $\mathbf{z} - \max(\mathbf{z})$.

<!--en:128cf7f9-->
- **Resolvedor estável em um problema mal condicionado:** em um sistema de Hilbert $12 \times 12$ ($\kappa \approx 1.7 \times 10^{16}$), `np.linalg.solve` tem erro reverso $\omega \approx 10^{-16}$, mas retorna uma resposta com erro de $30\%$ — exigindo regularização do problema.

<!--en:d9df6427-->
::: {.slide title="Grade Binária de Ponto Flutuante e Espaçamento Relativo"}

<!--en:591b2f21-->
[Aritmética de Ponto Flutuante]{.kicker}

<!--en:8d1abec1-->
Um número normal de ponto flutuante usa notação científica na base 2 com $p$ bits de mantissa (significando) após o ponto binário e um expoente inteiro $e$:

<!--en:9a59973f-->
- **Espaçamento relativo constante:** cada oitava $[2^e, 2^{e+1})$ contém $2^p$ pontos de grade igualmente espaçados, separados por $2^{e-p}$.

<!--en:3b6616cf-->
- **Épsilon de máquina e arredondamento unitário:** o espaçamento acima de $1$ é $\varepsilon_{\mathrm{mach}} = 2^{-p}$. Arredondar qualquer real $x$ para o ponto de grade mais próximo desloca-o em no máximo meio espaçamento, de modo que $\mathrm{fl}(x) = x(1 + \delta)$ com erro relativo limitado pelo arredondamento unitário $u$:
  $$|\delta| \le u = \tfrac12\varepsilon_{\mathrm{mach}} = 2^{-p-1}$$

<!--en:366c8863-->
::: {.slide title="Formatos em Aprendizado Profundo: Faixa Dinâmica vs. Precisão"}

<!--en:591b2f21-2-->
[Aritmética de Ponto Flutuante]{.kicker}

<!--en:9b14c73c-->
O aprendizado profundo moderno equilibra precisão de mantissa ($p$) e faixa dinâmica de expoente em cinco formatos mais estreitos que `fp64` ($p = 52$, $u \approx 1.1 \times 10^{-16}$):

<!--en:6ff83557-->
- **`fp16` vs. `bfloat16`:** `fp16` mantém $p = 10$ bits de mantissa ($\sim 3$ dígitos decimais), mas apenas $5$ bits de expoente, sofrendo overflow em $65{,}504$. `bfloat16` mantém todos os $8$ bits de expoente de `fp32` (chegando a $3.4 \times 10^{38}$) enquanto trunca a mantissa para $p = 7$ bits ($\varepsilon_{\mathrm{mach}} = 2^{-7} \approx 7.8 \times 10^{-3}$, $u = 2^{-8} \approx 3.9 \times 10^{-3}$).

<!--en:2033f2d9-->
::: {.slide title="Arredondamento com Desempate para o Par e Tetos de Overflow"}

<!--en:591b2f21-3-->
[Aritmética de Ponto Flutuante]{.kicker}

<!--en:d335d38b-->
Como `bfloat16` consiste simplesmente nos 16 bits superiores de uma palavra `fp32`, converter `fp32` para `bfloat16` arredonda os 16 bits inferiores, desempatando pontos médios exatos (`0x8000`) em direção ao vizinho cujo bit menos significativo mantido é par ($0$):

<!--en:35443918-->
::: {.slide title="Quando Pequenas Atualizações de Gradiente Desaparecem por Completo"}

<!--en:591b2f21-4-->
[Aritmética de Ponto Flutuante]{.kicker}

<!--en:695c6b71-->
Enquanto multiplicação e divisão obedecem ao modelo relativo $\mathrm{fl}(x \odot y) = (x \odot y)(1 + \delta)$, somar uma pequena atualização $\Delta = -\eta g$ a um peso $w \in (2^e, 2^{e+1})$ esbarra em um corte absoluto abrupto sempre que $|\eta g|$ é menor que metade do espaçamento da grade $2^{e-p}$ em torno de $w$:

<!--en:c6d24978-->
Em `bfloat16` ($p = 7$), um peso em $w = 1$ ignora qualquer decréscimo menor que $2^{-9} \approx 0.00195$, congelando por completo quando $\eta g = 10^{-3}$. Por isso, o treinamento em precisão mista acumula atualizações em uma **cópia mestra dos pesos em `fp32`** (ou utiliza **arredondamento estocástico** não viesado).

<!--en:b90f940c-->
::: {.slide title="Invariância por Deslocamento e o Softmax Deslocado pelo Máximo"}

<!--en:72b516e2-->
[Softmax Estável]{.kicker}

<!--en:76d9a7e6-->
Avaliar $\mathrm{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{j=1}^n e^{z_j}}$ diretamente sofre overflow sempre que qualquer logit excede $\log(\text{max float})$ ($11.09$ em `fp16`, $88.72$ em `fp32`, $709.78$ em `fp64`). Multiplicar numerador e denominador por $e^{-c}$ mantém o softmax invariante para qualquer $c \in \mathbb{R}$:

<!--en:1604dad1-->
- **Por que $c = \max_j z_j$ é ótimo:** todo expoente deslocado satisfaz $z_j - c \le 0$ (tornando o overflow impossível), enquanto o maior termo é $e^0 = 1$, mantendo a soma do denominador em $[1, n]$ (impedindo o underflow do denominador para $0$).

<!--en:3eac45ac-->
::: {.slide title="Log-Sum-Exp como um Sanduíche do Máximo Suave"}

<!--en:72b516e2-2-->
[Softmax Estável]{.kicker}

<!--en:61daf60d-->
Definir $c = \max_j z_j$ em $\mathrm{lse}(\mathbf{z}) = c + \log\sum_{j=1}^n e^{z_j - c}$ demonstra que $\mathrm{lse}(\mathbf{z})$ é uma envoltória superior suave do máximo rígido:

<!--en:8266eafe-->
- **Demonstração:** como cada $e^{z_j - c} \in (0, 1]$ e o termo maximizador vale $1$, a soma pertence a $[1, n]$ e seu logaritmo pertence a $[0, \log n]$.

<!--en:6b5b663a-->
- **Gradiente e entropia cruzada:** $\nabla\mathrm{lse}(\mathbf{z}) = \mathrm{softmax}(\mathbf{z})$ e, para $n = 2$ com $\mathbf{z} = (0, t)$, $\mathrm{lse}(0, t) = \log(1 + e^t)$ é a ativação **softplus** (a menos de $\log 2 \approx 0.693$ de $\mathrm{ReLU}(t) = \max(0, t)$).

<!--en:c942f1e2-->
::: {.slide title="Parentizando o Log-Softmax para Evitar Perda por Arredondamento"}

<!--en:72b516e2-3-->
[Softmax Estável]{.kicker}

<!--en:53a24fa2-->
Para calcular log-probabilidades $\log\mathrm{softmax}(\mathbf{z})_i$ sem underflow de pequenas probabilidades, compare duas fórmulas algebricamente idênticas com $c = \max_j z_j$ e $s = \log\sum_{j=1}^n e^{z_j - c} \in [0, \log n]$:

<!--en:76a28ee6-->
- **Onde $z_i - \mathrm{lse}(\mathbf{z})$ perdeu precisão?** Perto de $c = 1002$, os pontos da grade `fp32` distam $2^{-14} \approx 6.1 \times 10^{-5}$. Formar $c + s = 1002.4076$ arredonda $s$ para a grade grossa de $1002$, perdendo $1.32 \times 10^{-5}$ antes da subtração de $z_i$.

<!--en:a5a110bf-->
::: {.slide title="Entropia Cruzada de Logits vs. Underflow de Probabilidades" only="pytorch"}

<!--en:72b516e2-4-->
[Softmax Estável]{.kicker}

<!--en:9e4dbcaf-->
A perda de entropia cruzada para a classe verdadeira $y$ é $-\log\mathrm{softmax}(\mathbf{z})_y = \mathrm{lse}(\mathbf{z}) - z_y$. Em $\mathbf{z} = (0, t)$ com rótulo verdadeiro $y = 0$, a perda exata é $\log(1 + e^t) \approx t$. Se calcularmos as probabilidades `softmax` primeiro, $p_0 \approx e^{-t}$ sofre underflow para subnormais acima de $t = 87.3$ e para $0$ em $t = 104$:

<!--en:a3b4d8de-->
Em $t = 103$, o PyTorch arredonda $e^{-103} \approx 1.32 \times 2^{-149}$ para o menor subnormal em `fp32`, $2^{-149}$ (mantendo apenas 1 bit), retornando $149\log 2 = 103.2789$. Em $t = 104$, $p_0 = 0$ e $-\log p_0 = \infty$, ao passo que `F.cross_entropy` sobre logits é exata.

<!--en:559bdcd6-->
::: {.slide title="Entropia Cruzada de Logits vs. Underflow de Probabilidades" only="mxnet"}

<!--en:72b516e2-5-->
[Softmax Estável]{.kicker}

<!--en:26d1b3ac-->
A perda de entropia cruzada para a classe verdadeira $y$ é $-\log\mathrm{softmax}(\mathbf{z})_y = \mathrm{lse}(\mathbf{z}) - z_y$. Em $\mathbf{z} = (0, t)$ com rótulo verdadeiro $y = 0$, a perda exata é $\log(1 + e^t) \approx t$. Se calcularmos as probabilidades `softmax` primeiro, $p_0 \approx e^{-t}$ sofre underflow abaixo do limite normal de `fp32` em $t > 87.3$:

<!--en:771d0a75-->
Como o MXNet zera exponenciais subnormais diretamente para $0$, a probabilidade intermediária $p_0$ se anula e $-\log p_0$ explode para `inf` já em $t = 103$, enquanto `-npx.log_softmax(logits)` permanece exata.

<!--en:dae12fc6-->
::: {.slide title="Entropia Cruzada de Logits vs. Underflow de Probabilidades" only="tensorflow"}

<!--en:72b516e2-6-->
[Softmax Estável]{.kicker}

<!--en:0c523279-->
A perda de entropia cruzada para a classe verdadeira $y$ é $-\log\mathrm{softmax}(\mathbf{z})_y = \mathrm{lse}(\mathbf{z}) - z_y$. Em $\mathbf{z} = (0, t)$ com rótulo verdadeiro $y = 0$, a perda exata é $\log(1 + e^t) \approx t$. Compare a entropia cruzada direta sobre logits com a entropia cruzada sobre probabilidades:

<!--en:3a58adf3-->
O TensorFlow zera probabilidades subnormais para $0$ (`inf` em $t = 103$). Pior ainda, o Keras com `from_logits=False` trunca as probabilidades em $10^{-7}$, congelando a perda em $-\log 10^{-7} = 16.1181$ com **gradiente nulo** para todo $t > 16$.

<!--en:31cbe8e9-->
::: {.slide title="Entropia Cruzada de Logits vs. Underflow de Probabilidades" only="jax"}

<!--en:72b516e2-7-->
[Softmax Estável]{.kicker}

<!--en:04b69c67-->
A perda de entropia cruzada para a classe verdadeira $y$ é $-\log\mathrm{softmax}(\mathbf{z})_y = \mathrm{lse}(\mathbf{z}) - z_y$. Em $\mathbf{z} = (0, t)$ com rótulo verdadeiro $y = 0$, a perda exata é $\log(1 + e^t) \approx t$. Se calcularmos as probabilidades `softmax` primeiro, $p_0 \approx e^{-t}$ sofre underflow abaixo da faixa normal de `fp32` em $t > 87.3$:

<!--en:02fedcd4-->
Como o XLA zera valores subnormais de ponto flutuante, `jax.nn.softmax` retorna $p_0 = 0$ e $-\log p_0 = \infty$ já em $t = 103$, enquanto `optax.softmax_cross_entropy_with_integer_labels` sobre logits brutos é exata.

<!--en:6a8cbd16-->
::: {.slide title="Número de Condicionamento Relativo de uma Função Matemática"}

<!--en:551086e2-->
[Cancelamento Catastrófico]{.kicker}

<!--en:75debe66-->
Para distinguir um algoritmo ruim de um problema matemático intrinsecamente sensível, o **número de condicionamento relativo** $\kappa_f(x)$ mede o fator pelo qual uma pequena perturbação relativa de entrada $\delta$ é amplificada na saída relativa $\frac{f(x(1+\delta)) - f(x)}{f(x)} \approx \frac{x f'(x)}{f(x)}\delta$:

<!--en:034a9f70-->
| Problema matemático $f$ | Número de condicionamento relativo $\kappa_f$ | Regime sensível |

<!--en:e87ef20d-->
| **Subtração** $a - b$ | $(|a| + |b|) / |a - b|$ | Mal condicionado quando $a \approx b$ (**cancelamento catastrófico**) |

<!--en:df57ba83-->
| **Logaritmo deslocado** $\log(1 + x)$ | $\left|\frac{x}{(1+x)\log(1+x)}\right|$ | Bem condicionado perto de $x = 0$ ($\kappa_f \to 1$ quando $x \to 0$) |

<!--en:03deb5c8-->
| **Exponencial** $e^x$ | $|x|$ | Mal condicionado para $|x|$ grande (erro absoluto em $x$ $\to$ erro relativo) |

<!--en:a593e7e3-->
| **Variância amostral** (média $m$, desvio $s$) | $\le 2(1 + |m|/s)$ | Perde $\approx \log_{10}(|m|/s)$ dígitos quando $s \ll |m|$ |

<!--en:c95c1374-->
::: {.slide title="Separando um Algoritmo Instável de um Problema Difícil"}

<!--en:551086e2-2-->
[Cancelamento Catastrófico]{.kicker}

<!--en:0dca5efc-->
- **Problema bem condicionado:** $f(x) = \log(1 + x)$ perto de $x = 0$ tem $\kappa_f(x) = \left|\frac{x}{(1+x)\log(1+x)}\right| \to 1$.

<!--en:858d0631-->
- **Desvio intermediário instável:** avaliar `log(1.0 + x)` em $x = 10^{-8}$ em `fp32` arredonda $y = \mathrm{fl}(1 + 10^{-8}) = 1.0$, e $\log(y)$ perto de $y = 1$ tem $\kappa_{\log}(y) = 1/|\log y| = 10^8$, amplificando o erro de arredondamento de $10^{-8}$ para um erro de $100\%$.

<!--en:6505bb90-->
- **Série direta (`log1p`):** avalia $x - x^2/2 + \cdots$ diretamente até a precisão total de máquina.

<!--en:0baf3579-->
::: {.slide title="Lema de Sterbenz e Cancelamento nas Entradas Armazenadas"}

<!--en:551086e2-3-->
[Cancelamento Catastrófico]{.kicker}

<!--en:b0609ddc-->
Subtrair dois números `fp32` quase iguais $a = 1.0002344$ e $b = 1.0002341$ (diferença verdadeira $3.0 \times 10^{-7}$) retorna $2.384 \times 10^{-7}$ — um erro de $20\%$:

<!--en:bec4deb2-->
- **Lema de Sterbenz (1974):** sempre que dois números de ponto flutuante satisfazem $b/2 \le a \le 2b$, sua diferença $a - b$ é *exatamente representável* com erro de arredondamento zero.

<!--en:a7388e42-->
- **Por que o resultado ainda erra em $20\%$:** a operação de subtração em si cometeu erro zero; ela apenas cancelou os bits iniciais compartilhados e expôs os erros de arredondamento anteriores cometidos quando $a$ e $b$ foram armazenados na grade de $2^{-23} \approx 1.19 \times 10^{-7}$.

<!--en:90492529-->
::: {.slide title="Truncamento vs. Cancelamento em Diferenças Finitas" layout="tall-output"}

<!--en:551086e2-4-->
[Cancelamento Catastrófico]{.kicker}

<!--en:059b19c9-->
Em verificações numéricas de gradiente via diferença progressiva $\frac{f(x + h) - f(x)}{h}$, não é possível eliminar algebricamente a subtração de números quase iguais:

<!--en:5c938723-->
- **Passo ótimo $h^\star = 2\sqrt{\frac{u|f(x)|}{|f''(x)|}}$:** minimizar a soma produz erro mínimo $\approx 2\sqrt{u|f(x)f''(x)|} \propto \sqrt{u}$, retendo apenas **metade dos dígitos** do formato ($\sim 8$ dígitos em $h^\star \approx 10^{-8}$ em `fp64`, vs. $\sim 3.5$ dígitos em $h^\star \approx 5 \times 10^{-4}$ em `fp32`).

<!--en:d8b0ba63-->
::: {.slide title="Por Que a Variância Ingênua em Uma Passagem Eleva o Condicionamento ao Quadrado"}

<!--en:551086e2-5-->
[Cancelamento Catastrófico]{.kicker}

<!--en:5d8a02c6-->
Camadas de normalização e pipelines de dados calculam continuamente variâncias amostrais $s^2 = \frac{1}{N}\sum_{i=1}^N (x_i - m)^2$. Quando a dispersão $s$ é pequena comparada à média $|m|$, compare a sensibilidade inerente do problema com a fórmula clássica de uma passagem:

<!--en:7e1f2f73-->
- **Número de condicionamento do problema da variância:** perturbar cada entrada $x_i \mapsto x_i(1 + \delta_i)$ com $|\delta_i| \le u$ altera a variância por $\frac{2}{N}\sum_i (x_i - m)x_i\delta_i$, resultando no número de condicionamento relativo $\kappa_{\mathrm{var}} \le 2(1 + |m|/s) \approx 2|m|/s$. Para $m = 10^9, s = 1$ em `fp64` ($u \approx 1.1 \times 10^{-16}$), o problema permite $\approx 7$ dígitos exatos ($\kappa_{\mathrm{var}} u \approx 2 \times 10^{-7}$).

<!--en:ec042b93-->
- **Cancelamento catastrófico em $\frac{1}{N}\sum x_i^2 - m^2$:** ambos os termos têm magnitude $\approx m^2 = 10^{18}$ enquanto sua diferença é $s^2 = 1$, de modo que o número de condicionamento da subtração é $\frac{2m^2}{s^2} = 2 \times 10^{18} > 1/u$, **elevando o número de condicionamento ao quadrado** e destruindo todos os dígitos.

<!--en:91d77491-->
::: {.slide title="Recursão Estável de Welford para Variância em Uma Passagem"}

<!--en:551086e2-6-->
[Cancelamento Catastrófico]{.kicker}

<!--en:125ddb9f-->
**O algoritmo de Welford (1962)** atualiza a média acumulada $m_k$ e a soma centralizada de quadrados $M_k = \sum_{i=1}^k(x_i - m_k)^2$ em uma única passagem contínua:

<!--en:a2c70e62-->
- **Zero cancelamento:** cada incremento $d_k(x_k - m_k)$ é um desvio centralizado de escala $s^2 = O(1)$ em vez de $m^2 = 10^{18}$, atingindo o erro ótimo $O(u|m|/s)$.

<!--en:7488d29d-->
::: {.slide title="Variância Ingênua vs. Welford com Média 10⁹"}

<!--en:551086e2-7-->
[Cancelamento Catastrófico]{.kicker}

<!--en:e8c2d166-->
Em $N = 10^5$ amostras `fp64` sorteadas de $\mathcal{N}(10^9, 1)$, compare a fórmula ingênua de uma passagem $\mathbb{E}[x^2] - (\mathbb{E}[x])^2$, a recursão de uma passagem de Welford e a referência de duas passagens:

<!--en:89ba5b2a-->
- Como $10^{18} \in [2^{59}, 2^{60})$, números `fp64` adjacentes ficam espaçados por $2^{59-52} = 128$ — logo, a fórmula ingênua só pode retornar múltiplos inteiros de $128$ (muitas vezes $0$ ou negativos), enquanto Welford coincide com a referência de duas passagens em $7+$ dígitos.

<!--en:0fc65029-->
::: {.slide title="Ordem de Soma: Esquerda para a Direita vs. Árvores em Pares"}

<!--en:c9e670ba-->
[Estabilidade da Soma]{.kicker}

<!--en:78f4d6b4-->
Em ponto flutuante, a adição não é associativa: ao somar $n$ números, a árvore de acumulação determina por quantos arredondamentos cada termo passa:

<!--en:14671154-->
- **Por que a soma da esquerda para a direita desvia em $+8.8\%$ em $10^7$ cópias de $0.1$:** quando a soma acumulada em `fp32` ultrapassa $2^{19} = 524{,}288$, o espaçamento da grade é $1/16 = 0.0625$, de modo que cada $+0.1$ arredonda para cima em dois passos de grade ($+0.125$). A soma em pares mantém somas parciais de mesma escala, reduzindo a cota de erro por um fator de $O(n / \log_2 n)$.

<!--en:1edcf4ae-->
::: {.slide title="Condicionamento Geométrico de Sistemas Lineares"}

<!--en:3243a144-->
[Condicionamento Matricial]{.kicker}

<!--en:c2e6d914-->
Considere resolver um sistema linear $\mathbf{A}\mathbf{x} = \mathbf{b}$ em que as duas equações $x_1 + x_2 = 2$ e $x_1 + 1.0001\,x_2 = 2.0001$ representam duas retas quase paralelas que se cruzam em $\mathbf{x} = (1, 1)$:

<!--en:46f1c087-->
- **Sensibilidade extrema:** perturbar $b_2$ em $+10^{-4}$ (uma variação relativa nos dados de $3.5 \times 10^{-5}$) desloca a interseção para $\hat{\mathbf{x}} = (0, 2)$, um **erro direto de $100\%$**.

<!--en:1e8ee805-->
- **Erro direto vs. erro reverso:** para o sistema original, $\hat{\mathbf{x}} = (0, 2)$ tem **erro direto** de $100\%$, mas seu **erro reverso** (a menor perturbação relativa dos dados para a qual $\hat{\mathbf{x}}$ é exata) é de apenas $3.5 \times 10^{-5}$.

<!--en:8c973a5d-->
::: {.slide title="Erro Reverso, Resíduos e Estabilidade Reversa"}

<!--en:3243a144-2-->
[Condicionamento Matricial]{.kicker}

<!--en:0cf9bcf7-->
Um algoritmo para $\mathbf{A}\mathbf{x} = \mathbf{b}$ é **reversamente estável** se sua solução calculada $\hat{\mathbf{x}}$ for a solução exata de um sistema próximo $(\mathbf{A} + \Delta\mathbf{A})\hat{\mathbf{x}} = \mathbf{b}$ com erro reverso relativo $\omega = \|\Delta\mathbf{A}\|_2 / \|\mathbf{A}\|_2 = O(u)$:

<!--en:b0e85cb9-->
- **Fórmula exata para o erro reverso a partir do resíduo $\mathbf{r} = \mathbf{b} - \mathbf{A}\hat{\mathbf{x}}$:**
  - Qualquer perturbação que satisfaça $(\mathbf{A} + \Delta\mathbf{A})\hat{\mathbf{x}} = \mathbf{b}$ deve levar $\Delta\mathbf{A}\hat{\mathbf{x}} = \mathbf{b} - \mathbf{A}\hat{\mathbf{x}} = \mathbf{r}$, logo $\|\mathbf{r}\|_2 \le \|\Delta\mathbf{A}\|_2\,\|\hat{\mathbf{x}}\|_2$.
  - A perturbação de posto um $\Delta\mathbf{A}^\star = \frac{\mathbf{r}\hat{\mathbf{x}}^\top}{\|\hat{\mathbf{x}}\|_2^2}$ atinge a igualdade com norma espectral $\|\Delta\mathbf{A}^\star\|_2 = \frac{\|\mathbf{r}\|_2}{\|\hat{\mathbf{x}}\|_2}$, fornecendo o erro reverso relativo exato:
    $$\omega = \min_{(\mathbf{A} + \Delta\mathbf{A})\hat{\mathbf{x}} = \mathbf{b}} \frac{\|\Delta\mathbf{A}\|_2}{\|\mathbf{A}\|_2} = \frac{\|\mathbf{b} - \mathbf{A}\hat{\mathbf{x}}\|_2}{\|\mathbf{A}\|_2\,\|\hat{\mathbf{x}}\|_2}$$

<!--en:95e29308-->
- **Certificado de qualidade do resolvedor:** um resíduo relativo pequeno $\omega \approx u$ prova que o resolvedor cumpriu sua tarefa até a precisão de máquina, independentemente do tamanho que o erro direto venha a ter.

<!--en:5f2e81ea-->
::: {.slide title="Cota de Erro Direto e a Regra dos Dígitos Perdidos"}

<!--en:3243a144-3-->
[Condicionamento Matricial]{.kicker}

<!--en:05b09151-->
Com erro reverso relativo $\omega = \frac{\|\mathbf{b} - \mathbf{A}\hat{\mathbf{x}}\|_2}{\|\mathbf{A}\|_2\|\hat{\mathbf{x}}\|_2}$ e $\kappa(\mathbf{A}) = \sigma_1/\sigma_d$:

<!--en:91de36b3-->
- **Regra prática dos dígitos perdidos:** para qualquer resolvedor reversamente estável ($\omega \approx u$), $\hat{\mathbf{x}}$ retém aproximadamente $\log_{10}(1/u) - \log_{10}\kappa(\mathbf{A})$ dígitos decimais exatos.

<!--en:2f446046-->
::: {.slide title="Absolvendo o Resolvedor na Matriz de Hilbert"}

<!--en:3243a144-4-->
[Condicionamento Matricial]{.kicker}

<!--en:0c43be50-->
A matriz de Hilbert $H_{ij} = \frac{1}{i + j - 1}$ tem $\kappa(\mathbf{H})$ crescendo como $O\big((1 + \sqrt{2})^{4n}/\sqrt{n}\big)$. Resolver $\mathbf{H}\mathbf{x} = \mathbf{b}$ ($\mathbf{b} = \mathbf{H}\mathbf{1}$, solução verdadeira $\mathbf{1}$) em `fp64` vs. aritmética racional exata (`Fraction`) revela em que etapa os dígitos são realmente perdidos:

<!--en:2f88cc97-->
- Em $n = 12$ ($\kappa \approx 1.7 \times 10^{16}$), `np.linalg.solve` tem erro reverso $\omega \approx 10^{-16}$, e uma resolução racional *exata* do sistema armazenado em `fp64` ainda erra $\mathbf{1}$ em $14\%$, na mesma ordem do erro direto de $30\%$: os dígitos já haviam sido perdidos quando $\mathbf{b} = \mathbf{H}\mathbf{1}$ foi arredondado para `fp64`.

<!--en:a3b5fe35-->
::: {.slide title="Por Que as Equações Normais Elevam κ(A) ao Quadrado"}

<!--en:db5e899a-->
[Condicionamento em Mínimos Quadrados]{.kicker}

<!--en:8f0b087a-->
Para resolver mínimos quadrados lineares $\min_{\mathbf{w}}\|\mathbf{A}\mathbf{w} - \mathbf{b}\|_2^2$ ($\mathbf{A} \in \mathbb{R}^{n \times d}$ de posto coluna completo), formar as equações normais $\mathbf{A}^\top\mathbf{A}\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ eleva os valores singulares ao quadrado, $\sigma_i(\mathbf{A}^\top\mathbf{A}) = \sigma_i(\mathbf{A})^2$, e **eleva o número de condicionamento ao quadrado**:

<!--en:294e5b76-->
- Em $\kappa(\mathbf{A}) = 10^6$ em `fp64`, resolver $\mathbf{A}^\top\mathbf{A}\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ tem $\kappa(\mathbf{A}^\top\mathbf{A}) = 10^{12}$ e mantém apenas $\sim 5$ dígitos, enquanto SVD/QR (`np.linalg.lstsq`) atua diretamente sobre $\mathbf{A}$ e mantém $\sim 11$–$12$ dígitos.

<!--en:11551a76-->
::: {.slide title="A Regularização Ridge Eleva o Piso Espectral"}

<!--en:55a5d972-->
[Regularização e Condicionamento]{.kicker}

<!--en:a4d05eeb-->
Quando o próprio $\kappa(\mathbf{A})$ é enorme, nenhum algoritmo de resolução pode impedir a amplificação do ruído nos dados; é preciso regularizar o problema. Somar $\tfrac{\lambda}{2}\|\mathbf{w}\|_2^2$ desloca todos os autovalores de $\mathbf{A}^\top\mathbf{A}$ para cima em $\lambda > 0$:

<!--en:254ef1e2-->
- **Fatores de filtro via SVD:** com $\mathbf{w}_0 = \mathbf{A}^+\mathbf{b}$,
  $$\mathbf{w}_\lambda = \sum_{i=1}^d \frac{\sigma_i^2}{\sigma_i^2 + \lambda}\,(\mathbf{v}_i^\top\mathbf{w}_0)\,\mathbf{v}_i$$
  A regularização ridge amortece direções ruidosas ($\sigma_i^2 \ll \lambda$) enquanto preserva direções fortes ($\sigma_i^2 \gg \lambda$).

<!--en:8880a73f-->
::: {.slide title="Como a Regularização Ridge Acelera Simultaneamente a Descida de Gradiente"}

<!--en:55a5d972-2-->
[Regularização e Condicionamento]{.kicker}

<!--en:52db86eb-->
O número de condicionamento $\kappa(\lambda) = \frac{\sigma_1^2 + \lambda}{\sigma_d^2 + \lambda}$ governa *tanto* a sensibilidade numérica da resolução linear *quanto* o número de iterações $k \le \big\lceil\frac{\kappa(\lambda)}{2}\log\frac{1}{\mathrm{tol}}\big\rceil$ da descida de gradiente em $\eta^\star = \frac{2}{L + \mu}$:

<!--en:74d63f4c-->
- No problema de referência do capítulo $\mathbf{A}^\top\mathbf{A} = \mathrm{diag}(1, 1000)$ com minimizador verdadeiro não regularizado $\mathbf{w}_0 = (1, 1)$, definir $\lambda = 100$ reduz $\kappa$ de $1000$ para $10.9$ e corta os passos da descida de gradiente de $6{,}908$ para $76$ — ao custo de viés de encolher a coordenada plana pelo fator de filtro $\frac{1}{1 + 100} \approx 0.0099$.

<!--en:3b09d6e8-->
::: {.slide title="Escala Log–Log do Número de Condicionamento e dos Passos da Descida de Gradiente"}

<!--en:55a5d972-3-->
[Regularização e Condicionamento]{.kicker}

<!--en:3f15247e-->
Varrer $\lambda$ de $10^{-2}$ a $10^3$ em $\mathbf{A}^\top\mathbf{A} = \mathrm{diag}(1, 1000)$ mostra a contagem de iterações da descida de gradiente para atingir erro relativo de $10^{-6}$ acompanhando $\kappa(\lambda) = \frac{1000 + \lambda}{1 + \lambda}$ ao longo de três ordens de grandeza:

<!--en:2144e451-->
- As duas curvas permanecem paralelas em eixos log–log, separadas pelo fator constante $\tfrac12\ln(10^6) \approx 6.9$ passos por unidade de $\kappa$.

<!--en:c7bfaa81-->
::: {.slide title="Teste de Conceitos: Precisão, Cancelamento e κ"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:0a026afb-->
Teste o domínio sobre aritmética de ponto flutuante, cancelamento e condicionamento:

<!--en:a6d48ecb-->
1. Um parâmetro vale $w = 1.0$, e a descida de gradiente aplica uma atualização $\eta g = 10^{-3}$. O parâmetro armazenado muda em `bfloat16` ($p = 7$)? E em `fp16` ($p = 10$)?

<!--en:7ecff7c9-->
2. Em `fp64` ($u \approx 1.1 \times 10^{-16}$), por que a fórmula de variância em uma passagem $\frac{1}{N}\sum x_i^2 - m^2$ falha completamente para dados com média $m = 10^9$ e desvio padrão $s = 1$, enquanto o algoritmo de uma passagem de Welford mantém $\sim 7$ dígitos?

<!--en:4fc68537-->
3. Se uma matriz de projeto $\mathbf{A}$ tem número de condicionamento $\kappa(\mathbf{A}) = 10^6$ e resíduo zero, aproximadamente quantos dígitos decimais exatos as equações normais $\mathbf{A}^\top\mathbf{A}\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ vs. QR/SVD mantêm em `fp64` ($\sim 16$ dígitos)?

<!--en:334b7de8-->
**Respostas:** **(1) `bfloat16`: não.** Diminuir a partir de $w = 1$ exige $|\eta g| > 2^{-p-2} = 2^{-9} \approx 0.00195 > 10^{-3}$, logo $\mathrm{fl}(1 - 10^{-3}) = 1$. **`fp16`: sim.** Seu limiar abaixo de $1$ é $2^{-12} \approx 2.44 \times 10^{-4} < 10^{-3}$, avançando para $0.99902$. **(2)** O problema da variância tem $\kappa_{\mathrm{var}} \approx 2|m|/s = 2 \times 10^9$, perdendo $9$ dos $16$ dígitos do `fp64` ($\sim 7$ dígitos mantidos por Welford). A fórmula ingênua subtrai dois números de ordem $m^2 = 10^{18}$, elevando o fator de condicionamento ao quadrado para $2m^2/s^2 = 2 \times 10^{18} > 1/u$ (espaçamento de grade $128$). **(3) As equações normais** elevam $\kappa$ ao quadrado para $\kappa(\mathbf{A}^\top\mathbf{A}) = 10^{12}$, mantendo cerca de $16 - 12 = \mathbf{4\text{ digits}}$. **QR/SVD** atua diretamente sobre $\mathbf{A}$ ($\kappa = 10^6$), mantendo cerca de $16 - 6 = \mathbf{10\text{ digits}}$.

<!--en:8090bf9d-->
::: {.slide title="Resumo: Estabilidade Numérica e Condicionamento"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:556b738b-->
| Fenômeno / tarefa | Caminho ingênuo / instável | Modo de falha numérica | Algoritmo estável / solução |

<!--en:8a100c9b-->
| **Atualizações em baixa precisão** | Atualização direta de pesos em `bf16`/`fp16` | $\mathrm{fl}(w - \eta g) = w$ quando $|\eta g| < u\,2^e$ | Pesos mestres em `fp32` + escalonamento de perda / arredondamento estocástico |

<!--en:099e2547-->
| **Softmax e log-sum-exp** | $\frac{e^{z_i}}{\sum_j e^{z_j}}$ e $\log\sum_j e^{z_j}$ | $e^{z_i} \to \infty$ (`NaN`) para $z_i > 88.7$ (`fp32`) | Deslocamento pelo máximo $c = \max_j z_j$: $\mathrm{lse}(\mathbf{z}) = c + \log\sum_j e^{z_j - c}$ |

<!--en:b76a3998-->
| **Perda de entropia cruzada** | $-\log(\mathrm{softmax}(\mathbf{z})_y)$ | $p_y \to 0 \implies -\log p_y = \infty$ | Perda fundida nos logits $(c - z_y) + \log\sum_j e^{z_j - c}$ |

<!--en:ef615e2b-->
| **Valores próximos de zero e variância** | $\log(1 + x)$ e $\frac{1}{N}\sum x_i^2 - m^2$ | Cancelamento catastrófico ($\kappa \to \kappa^2$) | `log1p(x)` e recursão centralizada de Welford $M_k = M_{k-1} + d_k(x_k - m_k)$ |

<!--en:9b6958c0-->
| **Somas de grandes arrays** | Laço da esquerda para a direita $\sum_{i=1}^n x_i$ | O erro cresce linearmente: $(n-1)u\sum |x_i|$ | Soma em árvore em pares ($u\log_2 n\sum|x_i|$) ou compensação de Kahan |

<!--en:8e5ede0c-->
| **Mínimos quadrados e ridge** | Equações normais $\mathbf{A}^\top\mathbf{A}\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ | Eleva o número de condicionamento ao quadrado $\kappa(\mathbf{A}^\top\mathbf{A}) = \kappa(\mathbf{A})^2$ | QR/SVD (`lstsq`) + amortecimento ridge $\kappa = \frac{\sigma_1^2 + \lambda}{\sigma_d^2 + \lambda}$ |

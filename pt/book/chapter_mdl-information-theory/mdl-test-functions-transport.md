<!--en:cf1ba284-->
# Funções de Teste e Transporte

<!--en:ba6476bb-->
Um modelo cujas amostras não atingem os dados não aprende nada com uma f-divergência: em suportes disjuntos, todo membro dessa família reduz-se a uma constante (:numref:`sec_mdl-f-divergences`), e uma constante tem gradiente zero. Esse diagnóstico veio de um exemplo extremo, duas massas pontuais. Distribuições reais costumam ter espalhamento: duas gaussianas sobrepõem-se em toda parte porque suas caudas jamais chegam a zero. Um pouco de sobreposição traz o gradiente de volta? As f-divergências também nos deixaram um fardo prático: como dependem da razão de densidades $p/q$, que amostras brutas não fornecem, tivemos de treinar uma rede crítica apenas para estimar a divergência (:numref:`sec_mdl-f-gan-dual`). Podemos comparar duas distribuições apenas a partir de amostras, sem crítico algum?

<!--en:72dc0f38-->
Para responder à primeira pergunta com números, sejam a distribuição dos dados $P = \mathcal{N}(0, 1)$ e o modelo $Q = \mathcal{N}(d, 1)$, a mesma curva em sino deslocada por $d$ desvios padrão, em que $d$ é o único parâmetro do modelo. A seguir, após importar as bibliotecas necessárias, avaliamos as cinco comparações da :numref:`tab_mdl-point-mass-table` nesse par juntamente com suas inclinações em relação a $d$, que correspondem aos gradientes que o modelo receberia durante o treinamento. As fórmulas usadas no código são deduzidas na seção anterior e nesta; por ora, concentre-se apenas nos números impressos, aos quais nos referiremos como a tabela de abertura.

<!--en:5c8f20c6-->
Quando as duas gaussianas estão separadas por meio desvio padrão, todas as cinco inclinações ficam entre $0.1$ e $1$, de modo que qualquer um desses objetivos treinaria o modelo de forma eficaz. Em $d = 8$, porém, a divergência de Jensen–Shannon já saturou em $0.693$ e a variação total em $1.000$ (as mesmas constantes $\log 2$ e $1$ que vimos para massas pontuais disjuntas), e ambas as inclinações caíram para cerca de $10^{-4}$. Caudas sobrepostas não as salvam. A divergência KL ainda exibe uma inclinação saudável igual ao próprio $d$, mas apenas porque um modelo gaussiano atribui densidade positiva a todo ponto de dados; um gerador implícito cujas amostras residem em uma superfície de baixa dimensão não dispõe de tal densidade. Restam as duas distâncias que permaneceram informativas para massas pontuais. A $\textrm{MMD}^2$ cresce inicialmente, mas estagna em $d = 8$, atingindo $1.155$ com inclinação abaixo de $10^{-4}$. Apenas $W_1$ permanece linear, igual a $d$ com inclinação $1$ em qualquer separação.

<!--en:2ac64249-->
Nem a MMD nem $W_1$ dependem da razão de densidades $p/q$. Em vez disso, a MMD compara como $P$ e $Q$ *tomam a média* de uma classe de funções: médias podem ser estimadas diretamente a partir de amostras, e a escolha da classe de funções governa quão distantes duas distribuições podem estar e ainda produzir um sinal útil. Já $W_1$ parte de uma pergunta geométrica: quão longe a massa de probabilidade precisa viajar para remodelar uma distribuição na outra? Surpreendentemente, ela também se revela uma comparação de médias. Dois resultados organizam o restante desta seção. Sobre um conjunto fixo de características, a comparação de médias admite forma fechada sem necessidade de treinar uma rede auxiliar. Ao mesmo tempo, o custo mínimo de mover massa é igual à maior diferença de médias sobre funções de inclinação no máximo um, que é a dualidade por trás da Wasserstein GAN (:numref:`sec_gan_objectives`). Ao longo de toda a seção, $P$ denota os dados e $Q$ o modelo, e trabalhamos com exemplos concretos na reta real.

<!--en:acd77795-->
## Métricas de Probabilidade Integral e MMD

<!--en:c14a36c7-->
### Classes de Funções de Teste

<!--en:58935604-->
A variação total é uma métrica propriamente dita, mas ainda assim achatou na tabela de abertura. Sua forma variacional explica tanto por que isso aconteceu quanto como corrigi-lo: a variação total é a maior discordância entre $P$ e $Q$ sobre a probabilidade de qualquer evento $A$ (:numref:`sec_mdl-tv-pinsker`), isto é, $\textrm{TV}(P, Q) = \sup_A |P(A) - Q(A)|$. Como a probabilidade de um evento é simplesmente a esperança de sua função indicadora, a variação total é um supremo, tomado sobre uma classe de funções, da diferença entre duas médias. Nada nos obriga a nos restringirmos a funções indicadoras. Dada qualquer classe $\mathcal{G}$ de *funções de teste* $g$, a **métrica de probabilidade integral** (IPM) :cite:`Muller.1997` é definida como

<!--en:9e6ee49b-->
Pense em $\mathcal{G}$ como uma banca de auditores, cada um pontuando pontos no espaço; a IPM reporta a maior diferença de pontuação média que qualquer auditor da banca consiga revelar. Toda classe que consideramos é simétrica, o que significa que $-g$ pertence a $\mathcal{G}$ sempre que $g$ pertence, de modo que a diferença é sempre não negativa e simétrica em $P$ e $Q$. Saber se a IPM se anula apenas quando $P = Q$, como promete a palavra “métrica”, depende de $\mathcal{G}$ ser rica o bastante para distinguir quaisquer duas distribuições distintas. O crítico da :numref:`sec_mdl-f-gan-dual` cumpria um papel semelhante de auditoria, mas com uma diferença crucial: no limite variacional $D_f(P\|Q) \geq \mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)]$, a conjugada convexa $f^*$ mantém automaticamente sob controle um crítico irrestrito $T$. Em uma IPM, calcula-se a média de $g$ diretamente sob $P$ e sob $Q$, de sorte que nada restringe $g$ exceto pertencer a $\mathcal{G}$. Tudo depende, portanto, de escolher a classe certa.

<!--en:7f5ae241-->
Três classes de funções ocupam o centro do palco aqui:

<!--en:71e2bcd7-->
- Funções limitadas com $|g| \leq \tfrac{1}{2}$ recuperam a variação total. Uma função indicadora menos $\tfrac{1}{2}$ satisfaz esse limite, a constante se cancela na diferença de médias, e $g = \tfrac{1}{2}\,\textrm{sign}(p - q)$ atinge o supremo.

<!--en:47ad212c-->
- Funções lineares em um conjunto fixo de características resultam na **discrepância média máxima** (MMD) :cite:`Gretton.Borgwardt.Rasch.ea.2012`, que construímos a seguir.

<!--en:7458ca3c-->
- Funções com inclinação no máximo um resultam na distância de Wasserstein, tratada em detalhe na :numref:`sec_mdl-optimal-transport`.

<!--en:0a9528e8-->
Por que não escolher simplesmente a maior classe $\mathcal{G}$ possível sempre? Uma classe útil precisa satisfazer dois requisitos concorrentes, e tornar $\mathcal{G}$ grande demais quebra o primeiro. Primeiro, médias amostrais devem acompanhar as esperanças verdadeiras. Embora amostras permitam estimar esperanças diretamente sem uma razão de densidades, uma banca de auditores rica demais sempre encontrará diferenças espúrias entre amostras finitas. Por exemplo, duas amostras independentes de $1{,}000$ pontos sorteadas da *mesma* distribuição contínua não compartilham ponto algum. A função indicadora da primeira amostra tem média $1$ na primeira amostra e $0$ na segunda, de modo que a variação total empírica vale $1$ independentemente de $P$ e $Q$ serem idênticas. Para evitar isso, $\mathcal{G}$ precisa ser pequena ou suave o bastante para excluir tais funções pontiagudas.

<!--en:3042f47c-->
Segundo, a diferença deve continuar crescendo à medida que $P$ e $Q$ se afastam, o que exige que $\mathcal{G}$ contenha funções que cresçam com a distância. A variação total não tem nenhuma: como suas funções de teste são limitadas por $\tfrac{1}{2}$, sua diferença nunca pode exceder $1$. A maior discordância ocorre no evento $\{p > q\}$, que para as duas gaussianas da tabela de abertura é a semirreta $x < d/2$. Calcular a probabilidade dessa semirreta sob ambas as gaussianas fornece $\textrm{TV} = \Phi(d/2) - \Phi(-d/2) = 2\Phi(d/2) - 1$, em que $\Phi$ é a função de distribuição acumulada (CDF) normal padrão. Esse valor atinge $0.954$ em $d = 4$ e fica a menos de $10^{-4}$ de $1$ em $d = 8$. Uma vez que uma função degrau separa quase por completo as duas curvas em sino, afastá-las ainda mais não altera praticamente nada a pontuação. A variação total falha em ambos os requisitos, e avaliaremos nossas próximas duas classes frente a ambos.

<!--en:ea07253b-->
### Características Médias e Kernels

<!--en:de983e31-->
Construamos uma classe melhor do zero, partindo da menor banca possível de auditores e testando cada passo em um único par: $P = \mathcal{N}(0, 1)$ contra $Q = \mathcal{N}(0, 4)$, que compartilham a mesma média mas diferem na variância.

<!--en:a723c7ac-->
Comece pela escolha mais simples, funções de teste lineares $g(x) = w\, x$ com $|w| \leq 1$. Aqui, $\mathbb{E}_P g - \mathbb{E}_Q g = w\,(\mathbb{E}_P X - \mathbb{E}_Q X)$, logo tomar o supremo sobre $|w| \leq 1$ fornece $|\mathbb{E}_P X - \mathbb{E}_Q X|$, a distância entre as duas médias. Essa banca é cega à variância e, em nosso par de teste, reporta $0$.

<!--en:611c687f-->
Para enxergar tanto o espalhamento quanto a localização, adicione uma segunda característica. Defina o mapa de características $\boldsymbol{\varphi}(x) = (x, x^2)$ e tome combinações lineares $g(x) = \mathbf{w}^\top \boldsymbol{\varphi}(x)$ com $\|\mathbf{w}\| \leq 1$. Escrevendo $\mathbf{m}_P = \mathbb{E}_P[\boldsymbol{\varphi}(x)]$ para a *característica média* de $P$ (e analogamente $\mathbf{m}_Q$ para $Q$), a diferença de médias é $\mathbb{E}_P g - \mathbb{E}_Q g = \mathbf{w}^\top(\mathbf{m}_P - \mathbf{m}_Q)$. Pela desigualdade de Cauchy–Schwarz, o máximo de uma função linear sobre a bola unitária é simplesmente a norma euclidiana de seu vetor de coeficientes:

<!--en:d370aecb-->
Assim, a MMD é a distância entre os vetores de características médias de $P$ e $Q$, e o supremo desapareceu por completo. Em nosso par de teste, as características médias são $\mathbf{m}_P = (0, 1)$ e $\mathbf{m}_Q = (0, 4)$, resultando em $\textrm{MMD}^2 = 0^2 + 3^2 = 9$: a comparação agora detecta diferenças tanto nas médias quanto nos segundos momentos.

<!--en:f7bcd665-->
Em seguida, expanda a norma ao quadrado. Como o produto de duas esperanças é igual à esperança de um produto sobre sorteios independentes, podemos escrever $\|\mathbf{m}_P\|^2 = \mathbb{E}\langle\boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x')\rangle$ para $x, x' \sim P$ independentes. Fazendo o mesmo para $y, y' \sim Q$ independentes e para o termo cruzado, obtemos $\|\mathbf{m}_P - \mathbf{m}_Q\|^2 =
\mathbb{E}\langle\boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x')\rangle +
\mathbb{E}\langle\boldsymbol{\varphi}(y), \boldsymbol{\varphi}(y')\rangle -
2\,\mathbb{E}\langle\boldsymbol{\varphi}(x), \boldsymbol{\varphi}(y)\rangle$. Note que as características $\boldsymbol{\varphi}(x)$ nunca aparecem isoladamente; apenas seus produtos internos aparecem. Definindo o **kernel** $k(x, x') = \langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x')\rangle$, obtemos

<!--en:e9f8e003-->
Essa expressão tem uma leitura geométrica imediata: os dois primeiros termos medem a similaridade média *dentro de* $P$ e *dentro de* $Q$, enquanto o terceiro mede a similaridade *entre* elas. Quando sorteios de $P$ e $Q$ se misturam, as similaridades intra-amostra e entre amostras coincidem e os três termos se cancelam; quando se separam em agrupamentos distintos, os termos internos dominam. Nosso primeiro passo corresponde ao *kernel linear* $k(x, x') = x x'$, e o segundo ao *kernel quadrático* $k(x, x') = x x' + x^2 x'^2$.

<!--en:abaae335-->
Mesmo o kernel quadrático ainda tem um ponto cego: quaisquer duas distribuições com a mesma média e a mesma variância têm distância zero. Adicionar $x^3$, depois $x^4$, e assim por diante nunca terminaria. O passo decisivo consiste, portanto, em escolher o kernel diretamente como uma medida de similaridade, sem jamais escrever uma lista finita de características. O *kernel RBF* $k(x, x') = e^{-(x - x')^2/(2\ell^2)}$ trata dois pontos como similares quando distam entre si até cerca de uma *escala de comprimento* $\ell$. Embora o tenhamos escolhido diretamente, ele continua sendo um produto interno de características: fatorá-lo como $e^{-x^2/(2\ell^2)}\, e^{-x'^2/(2\ell^2)}\, e^{x x'/\ell^2}$ e expandir o último fator em série de potências revela um produto interno sobre infinitas características $\varphi_j(x) = x^j e^{-x^2/(2\ell^2)} / (\ell^j \sqrt{j!})$ para $j = 0, 1, 2, \ldots$, que são monômios amortecidos de todas as ordens com pesos que decaem rapidamente. Nossa banca agora contém infinitos auditores, mas avaliar seu veredito ainda requer apenas as três médias da :eqref:`eq_mdl-mmd2`. Em $\mathbb{R}^n$, basta substituir $(x - x')^2$ por $\|x - x'\|^2$ e nada mais muda.

<!--en:fdf78b6e-->
Com esse kernel, não resta ponto cego algum: $\textrm{MMD}(P, Q) = 0$ se e somente se $P = Q$ :cite:`Gretton.Borgwardt.Rasch.ea.2012`, tornando a RBF-MMD uma métrica verdadeira. Kernels com essa propriedade são chamados de *característicos*; os kernels linear e quadrático não o são.

<!--en:97a5dc91-->
Para gaussianas, podemos avaliar as esperanças RBF em forma fechada. Se $Z \sim \mathcal{N}(\mu, s^2)$, uma integral gaussiana padrão fornece

<!--en:c42c8d9d-->
Como a diferença de duas gaussianas independentes é novamente gaussiana com a soma de suas variâncias, podemos ler imediatamente os três termos da :eqref:`eq_mdl-mmd2`. Em nosso par de teste $\mathcal{N}(0, 1)$ versus $\mathcal{N}(0, 4)$ com $\ell = 1$, as diferenças $x - x'$, $y - y'$ e $x - y$ têm todas média zero e variâncias $2$, $8$ e $5$, resultando em $\textrm{MMD}^2 = 3^{-1/2} + 9^{-1/2} - 2 \cdot 6^{-1/2} \approx 0.094$. Para as duas gaussianas deslocadas da tabela de abertura, a mesma integral fornece $\tfrac{2}{\sqrt{3}}\big(1 - e^{-d^2/6}\big)$ (Exercício :exref:`ex_mdl-divergences-distances-q-mathcaln-delta`a). Para as massas pontuais da :numref:`tab_mdl-point-mass-table`, não há média alguma a calcular, e a :eqref:`eq_mdl-mmd2` fornece de imediato $1 + 1 - 2k(0, d) = 2 - 2e^{-d^2/2}$, coincidindo com a quarta linha daquela tabela. Em ambos os casos, apenas o termo cruzado depende de $d$, e ele decai rapidamente assim que $d$ excede algumas escalas de comprimento. A diferença, portanto, achata, falhando em nosso segundo requisito: um auditor RBF é suave, porém míope.

<!--en:0ee0f0d4-->
### Estimação a Partir de Amostras

<!--en:4a747d74-->
Onde um kernel brilha é em nosso primeiro requisito: estimação confiável a partir de amostras. Dadas amostras finitas de $P$ e $Q$, cada esperança na :eqref:`eq_mdl-mmd2` torna-se uma média sobre pares de pontos. Para obter um estimador não viesado :cite:`Gretton.Borgwardt.Rasch.ea.2012`, omitimos os termos diagonais que pareiam um ponto consigo mesmo, os quais enviesariam para cima as médias intra-amostra. A seguir, avaliamos esse estimador em $N = 1{,}000$ sorteios de $\mathcal{N}(0, 1)$ e $1{,}000$ sorteios de $\mathcal{N}(0, 4)$ sob os kernels linear, quadrático e RBF, cujos valores populacionais acabamos de calcular como $0$, $9$ e $0.094$. Para o kernel RBF, testamos ainda dois pares adicionais: uma segunda amostra independente de $\mathcal{N}(0, 1)$ (valor populacional $0$) e uma amostra deslocada de $\mathcal{N}(0.5, 1)$ (valor populacional $0.047$ na tabela de abertura). O objetivo é observar com que precisão as estimativas amostrais acompanham esses valores populacionais.

<!--en:bcfb3752-->
O kernel linear retorna um número próximo de zero porque as duas médias coincidem. Especificamente, sua estimativa não viesada equivale ao quadrado da diferença entre as duas médias amostrais menos uma estimativa da variância dessa diferença, cerca de $(1 + 4)/1{,}000 = 0.005$; em consequência, ela raramente cai muito abaixo de $-0.005$, enquanto cerca de uma execução em vinte supera $+0.015$. O kernel quadrático fica perto de $9$, mais ou menos $3$, porque quartas potências amplificam o ruído amostral. Sob o kernel RBF, a estimativa é de aproximadamente $0.094 \pm 0.03$ para o par com variância alterada e $0.047 \pm 0.02$ para o par com média deslocada, de modo que o erro amostral pode representar uma fração perceptível do sinal. Entre duas amostras independentes da *mesma* distribuição $\mathcal{N}(0, 1)$, contudo, a estimativa RBF é notavelmente concentrada, permanecendo a poucos milésimos de zero (e ocasionalmente ficando ligeiramente abaixo dele) porque os erros amostrais de primeira ordem nas três médias se cancelam. Onde a variação total reportava uma diferença espúria de $1$ entre duas amostras da mesma distribuição, o kernel RBF não vê nenhuma.

<!--en:ba61cbad-->
Em suma, o estimador RBF apresenta erro relativamente grande ao medir uma diferença não nula, mas precisão extraordinária quando $P = Q$. Isso faz dele um poderoso *teste de duas amostras*: com $1{,}000$ pontos por amostra, uma $\textrm{MMD}^2$ RBF de apenas alguns centésimos já constitui forte evidência de que as duas distribuições diferem, obtida sem treinar um crítico nem avaliar uma única densidade.

<!--en:f9a67e01-->
### A Testemunha

<!--en:df6f7e84-->
Como uma IPM é definida como um supremo, é natural perguntar qual função de teste efetivamente atingiu a diferença máxima. Para a MMD, o supremo na :eqref:`eq_mdl-mmd-features` é atingido por $\mathbf{w}^\star \propto \mathbf{m}_P - \mathbf{m}_Q$. A função de teste resultante, conhecida como **testemunha**, é $g^\star(x) \propto \langle \mathbf{m}_P - \mathbf{m}_Q, \boldsymbol{\varphi}(x)\rangle = \mathbb{E}_P[k(x, X)] - \mathbb{E}_Q[k(x, Y)]$, o que novamente exige apenas avaliações do kernel. Para nossas gaussianas deslocadas $\mathcal{N}(0, 1)$ e $\mathcal{N}(0.5, 1)$, as duas densidades são imagens espelhadas em relação a $x = 0.25$, logo a testemunha populacional muda de sinal exatamente em $0.25$. A seguir, estimamos a testemunha a partir de nossas amostras em uma grade e traçamos seu gráfico ao lado das duas densidades. Também imprimimos $\mathbb{E}_P g - \mathbb{E}_Q g$ para a testemunha não escalonada $g = \langle \mathbf{m}_P - \mathbf{m}_Q, \boldsymbol{\varphi}\rangle$, que equivale a $\|\mathbf{m}_P - \mathbf{m}_Q\|^2 = \textrm{MMD}^2$, estimada aqui incluindo os autopares.

<!--en:fe350ea2-->
Como esperado, a testemunha é positiva onde $P$ tem densidade maior e negativa onde $Q$ tem densidade maior, cruzando o zero perto de $x = 0.25$ (com $1{,}000$ pontos por amostra, o cruzamento flutua um ou dois décimos entre execuções). A diferença impressa coincide com a estimativa não viesada da célula anterior dentro de cerca de $0.001$, vindo a pequena discrepância dos autopares.

<!--en:02706763-->
As caudas do gráfico da testemunha revelam algo ainda mais importante do que o cruzamento. Para reduzir a diferença $\mathbb{E}_P[g] - \mathbb{E}_Q[g]$, um modelo gerador deve empurrar cada uma de suas amostras ladeira acima ao longo de $g$, de modo que a inclinação da testemunha em uma amostra do modelo é o sinal de gradiente que essa amostra recebe. Entre as duas curvas em sino, a testemunha é íngreme e exerce forte atração em direção aos dados. Algumas escalas de comprimento adiante nas caudas, contudo, a testemunha achata até zero, deixando qualquer amostra distante do modelo praticamente sem gradiente. Estamos enxergando a coluna $\textrm{MMD}^2$ da tabela de abertura sob o ponto de vista de uma única amostra.

<!--en:62baba5f-->
A MMD com kernel fixo desempenha, portanto, dois papéis distintos na prática: como teste não paramétrico de duas amostras e como objetivo de treinamento para modelos geradores que evita otimização adversarial :cite:`Li.Swersky.Zemel.2015`. Por exemplo, a distância kernel inception usada para avaliar geradores de imagens (:numref:`sec_dcgan`) é simplesmente o estimador não viesado da MMD aplicado a características profundas de imagem com um kernel cúbico. Escolher cuidadosamente a escala de comprimento $\ell$ é essencial: em $\ell = 1$, a inclinação em $d = 8$ colapsou para $7 \times 10^{-5}$ (o Exercício :exref:`ex_mdl-divergences-distances-q-mathcaln-delta`b explora escalas maiores). Na prática, costuma-se fixar $\ell$ na distância mediana entre pares de amostras ou somar kernels RBF ao longo de múltiplas escalas de comprimento, estratégia usada ao treinar um *gerador* de GAN com MMD na :numref:`sec_gan_objectives`.

<!--en:6da0e5db-->
## Transporte Ótimo e a Distância de Wasserstein

<!--en:df8d0bff-->
Uma coluna da tabela de abertura nunca achatou. A distância $W_1$ manteve inclinação constante igual a $1$ porque incorpora a geometria do espaço subjacente, que as f-divergências ignoram e que um kernel fixo enxerga apenas localmente. Sob $W_1$, a massa pontual $\delta_{0.01}$ está próxima de $\delta_0$ simplesmente porque sua massa só precisa percorrer uma distância de $0.01$. A ideia remonta a 1781, quando Gaspard Monge perguntou como mover um monte de terra para uma cava de igual volume com o menor trabalho total. Esse trabalho mínimo é uma medida natural de quão distantes estão duas distribuições.

<!--en:62e979c0-->
### Planos de Transporte

<!--en:e63a891a-->
Considere duas distribuições discretas suportadas nos seis pontos $0, 1, \ldots, 5$ da reta real, com $P$ concentrada à esquerda e $Q$ à direita, como mostrado no painel superior esquerdo da :numref:`fig_mdl-ot-transport-plan`. Para remodelar $P$ em $Q$, devemos especificar quanta massa se move de cada origem $x$ para cada destino $y$. Um *plano de transporte* desse tipo é uma distribuição conjunta $\gamma$ sobre pares $(x, y)$ cujas marginais são $P$ e $Q$: a massa total que sai de cada $x$ é igual a $P(x)$, e a massa total que chega a cada $y$ é igual a $Q(y)$. Em teoria das probabilidades, um plano de transporte também é chamado de *acoplamento* de $P$ e $Q$. A **distância de Wasserstein-1** (também conhecida como distância do movedor de terra) é a distância média mínima percorrida sobre todos os planos válidos. Escrevendo $\Pi(P, Q)$ para o conjunto de todos os acoplamentos de $P$ e $Q$ em $\mathbb{R}^n$ com primeiros momentos finitos,

<!--en:7ac359f7-->
O subscrito $1$ refere-se à primeira potência da distância; encontraremos a versão de distância quadrática $W_2$ em breve. Entre duas massas pontuais $\delta_0$ e $\delta_d$, há apenas um plano possível, movendo toda a massa de $0$ até $d$, logo $W_1(\delta_0, \delta_d) = |d|$, com gradiente $\pm 1$ para $d \neq 0$. Para as duas gaussianas deslocadas da tabela de abertura, transladar cada ponto por $d$ é um plano válido de custo $d$, e nenhum plano pode fazer melhor porque $\mathbb{E}_\gamma|x - y| \geq |\mathbb{E}_\gamma[x - y]| = d$ para todo acoplamento $\gamma$. Em ambos os casos, $W_1$ recupera a própria separação $d$, fornecendo o sinal limpo de gradiente que falta às f-divergências.

<!--en:ea3eaca1-->
![Transporte na reta. Superior esquerdo: um plano de transporte entre duas distribuições em seis pontos; cada faixa leva massa de um ponto de $P$ (acima) para um ponto de $Q$ (abaixo), com largura proporcional à massa movida. Inferior esquerdo: as CDFs de $P$ e $Q$; a área sombreada entre elas vale $1.7$. Direita: para duas massas pontuais separadas por $d$, a divergência de Jensen–Shannon (em nats) permanece plana em $\log 2$, enquanto $W_1$ (em unidades de $x$) cresce linearmente com $d$.](../img/mdl-it-ot-transport-plan.svg)

<!--en:56cebc27-->
### Dualidade de Kantorovich–Rubinstein

<!--en:b28f6b41-->
Como receita computacional, a :eqref:`eq_mdl-w1-primal` parece intimidadora: ela minimiza sobre distribuições conjuntas $\gamma$, que são incômodas até mesmo de parametrizar a partir de amostras. Em conjuntos finitos de pontos, contudo, trata-se de um problema familiar de otimização: um programa linear. As incógnitas são os elementos do plano, e tanto o custo de transporte quanto as restrições marginais são lineares nesses elementos. Todo programa linear possui um problema *dual* que maximiza sobre multiplicadores associados às suas restrições (:numref:`subsec_mdl-dual-problem`). No transporte ótimo, o dual substitui a busca sobre distribuições conjuntas por uma maximização sobre uma única função, e é essa reformulação que torna $W_1$ prática no aprendizado profundo.

<!--en:48bd65fc-->
**Proposição (dualidade de Kantorovich–Rubinstein).** *Para distribuições $P$ e $Q$ em $\mathbb{R}^n$ com primeiros momentos finitos,*

<!--en:fdaf3b32-->
*em que o supremo percorre todas as funções 1-Lipschitz $g$, isto é, $|g(x) - g(y)| \leq \|x - y\|$ para todos $x, y$.*

<!--en:55b965d2-->
Um ínfimo sobre acoplamentos transformou-se em um supremo sobre uma única função de teste: $W_1$ é precisamente a IPM da :eqref:`eq_mdl-ipm-def` sobre funções com inclinação no máximo $1$, a terceira classe que havíamos prometido. Um auditor 1-Lipschitz não pode dar saltos abruptos, logo não consegue memorizar pontos individuais da amostra como faz uma função indicadora. Ainda assim, ao contrário de funções limitadas ou kernels RBF, ele pode crescer sem limite, satisfazendo nosso segundo requisito. Nas duas gaussianas deslocadas da tabela de abertura, por exemplo, $g(x) = -x$ é 1-Lipschitz e tem esperanças $0$ sob $P$ e $-d$ sob $Q$, atingindo diferença $d = W_1(P, Q)$. Melhor ainda, seu gradiente aponta em direção aos dados com módulo $1$ em toda parte, por mais distante que uma amostra do modelo esteja dos dados.

<!--en:b4d4c1bf-->
Como uma rede neural pode aproximar tal função de teste, a **WGAN** :cite:`Arjovsky.Chintala.Bottou.2017` treina diretamente o objetivo dual da :eqref:`eq_mdl-kr-dual`, usando um crítico neural restrito a ser aproximadamente 1-Lipschitz no papel de $g$. A :numref:`sec_gan_objectives` compara esse objetivo com outras perdas adversariais e treina um crítico desse tipo, cuja inclinação uma penalidade de gradiente puxa para um. A :numref:`sec_gan_convergence` mostra por que receitas posteriores centram suas penalidades em zero: uma penalidade que prefere inclinação unitária continua empurrando um gerador que já coincide com os dados, enquanto uma centrada em zero apenas mantém pequeno o gradiente do crítico nas amostras e não impõe restrição de Lipschitz. Tenha em mente que, quando um crítico é apenas aproximadamente Lipschitz e restrito a uma arquitetura neural, o valor que ele reporta deixa de ser a $W_1$ exata.

<!--en:676af8d2-->
### Transporte na Reta

<!--en:8e8faf6f-->
Demonstramos a dualidade de Kantorovich–Rubinstein em uma dimensão, caso em que o argumento também entrega uma fórmula fechada que dispensa qualquer otimização; :citet:`Peyre.Cuturi.2019` apresentam a demonstração em dimensões superiores. A intuição resume-se a contar quanta massa cruza cada ponto $t \in \mathbb{R}$. À esquerda de $t$ (incluindo $t$), $P$ detém massa $F_P(t)$ e $Q$ detém massa $F_Q(t)$, de modo que qualquer plano de transporte válido precisa mover pelo menos $|F_P(t) - F_Q(t)|$ de massa através de $t$. Além disso, uma parcela movida de $x$ até $y$ cruza todo $t$ situado entre $x$ e $y$, logo sua distância $|x - y|$ é igual ao comprimento do intervalo de pontos que ela cruza. Somando sobre todas as parcelas, o custo total de transporte é a integral em $t$ da massa total que cruza $t$.

<!--en:02e24dd9-->
**Proposição ($W_1$ na reta).** *Para distribuições $P$ e $Q$ em $\mathbb{R}$ com CDFs $F_P$, $F_Q$ e primeiros momentos finitos,*

<!--en:fbeadf87-->
*de modo que a dualidade de Kantorovich–Rubinstein vale na reta real.*

<!--en:e6036242-->
**Demonstração.** *Passo 1: todo plano custa pelo menos a área entre as CDFs.* Para $(X, Y) \sim \gamma$, escreva $|X - Y| = \int \mathbf{1}(t \textrm{ lies between } X \textrm{ and } Y)\, dt$. Como o integrando é não negativo, podemos trocar a ordem entre esperança e integração:

<!--en:7addd8a0-->
O passo-chave consiste em simplificar a diferença dentro da última integral. Somar e subtrair $\gamma(X \leq t, Y \leq t)$ fornece $\gamma(X \leq t < Y) - \gamma(Y \leq t < X) = \gamma(X \leq t) - \gamma(Y \leq t) = F_P(t) - F_Q(t)$, pois $\gamma$ tem marginais $P$ e $Q$. Assim, todo plano de transporte custa pelo menos $\int |F_P - F_Q|$.

<!--en:7ed0c138-->
*Passo 2: um plano atinge esse limite inferior.* Pareie os quantis diretamente: envie o décimo inferior de $P$ para o décimo inferior de $Q$, e assim por diante ao longo da reta. Formalmente, seja $U$ uniforme em $(0, 1)$ e defina $X = F_P^{-1}(U)$ e $Y = F_Q^{-1}(U)$, em que a função quantil $F^{-1}(\lambda) = \inf\{x : F(x) \geq \lambda\}$ para $\lambda \in (0, 1)$ satisfaz $F^{-1}(\lambda) \leq t$ se e somente se $\lambda \leq F(t)$. Isso define um acoplamento válido porque $\Pr(X \leq t) = \Pr(U \leq F_P(t)) = F_P(t)$, e analogamente para $Y$. Chamamo-lo de *plano monótono*, pois $X$ e $Y$ crescem juntos. Sob esse acoplamento, $\gamma(X \leq t < Y) = \Pr\big(F_Q(t) < U \leq F_P(t)\big)$ e $\gamma(Y \leq t < X) = \Pr\big(F_P(t) < U \leq F_Q(t)\big)$. Em cada $t$, pelo menos uma dessas duas probabilidades é zero, o que significa que o plano monótono jamais envia massa nos dois sentidos através de um mesmo ponto. A desigualdade do Passo 1 vale, portanto, com igualdade, de modo que o custo mínimo de transporte é igual à área entre as CDFs.

<!--en:3f1db409-->
*Passo 3: nenhuma função de teste 1-Lipschitz supera plano algum.* Esse argumento de *dualidade fraca* vale em qualquer dimensão. Para qualquer função 1-Lipschitz $g$ e qualquer acoplamento $\gamma$, temos $g(x) - g(y) \leq \|x - y\|$ pontualmente; tomar a esperança sob $\gamma$ fornece de imediato $\mathbb{E}_P[g] - \mathbb{E}_Q[g] \leq \mathbb{E}_\gamma\|x - y\|$ (compare com a dualidade fraca da :numref:`subsec_mdl-dual-problem`).

<!--en:6d8fa4e2-->
*Passo 4: uma função de teste 1-Lipschitz atinge a área.* Basta considerar funções da forma $g(x) = g(0) + \int_0^x g'(t)\, dt$ com $|g'| \leq 1$: toda $g$ desse tipo é 1-Lipschitz, e o Passo 3 já limita todas as demais. A constante $g(0)$ cancela-se em $\mathbb{E}_P[g] - \mathbb{E}_Q[g]$. Reescrevendo $\int_0^X g'(t)\,dt = \int_0^{\infty} g'(t)\, \mathbf{1}(X > t)\, dt - \int_{-\infty}^0 g'(t)\, \mathbf{1}(X \leq t)\, dt$ e trocando esperança e integração (justificado pelo teorema de Fubini da :numref:`sec_mdl-integral_calculus`, dados os primeiros momentos finitos), obtemos

<!--en:f843a4f9-->
Escolher $g'(t) = \textrm{sign}\big(F_Q(t) - F_P(t)\big)$ transforma o lado direito em $\int |F_P(t) - F_Q(t)|\, dt$. Combinando os quatro passos, o supremo sobre funções 1-Lipschitz é pelo menos a área (Passo 4) e no máximo o custo mínimo do plano (Passo 3), que é igual à área (Passos 1 e 2). $\blacksquare$

<!--en:482e27b2-->
Na reta real, portanto, $W_1$ é simplesmente a área entre as duas CDFs e, para duas amostras de mesmo tamanho, reduz-se à diferença absoluta média dos valores ordenados (Exercício :exref:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`a). É notável que um programa linear completo se simplifique de forma tão limpa. Verifiquemos essa simplificação no exemplo de seis pontos da :numref:`fig_mdl-ot-transport-plan`. Nos cinco intervalos entre átomos adjacentes, as diferenças entre as CDFs são $0.25$, $0.35$, $0.5$, $0.35$ e $0.25$, somando $1.7$, a área sombreada na figura. O código a seguir calcula $W_1$ de três maneiras: somando as cinco diferenças entre CDFs, resolvendo o programa linear de $36$ variáveis sobre matrizes de transporte $6 \times 6$ com somas de linhas $p$ e somas de colunas $q$, e construindo o plano monótono do Passo 2 (em que cada rota carrega a interseção dos intervalos de quantis correspondentes) e avaliando seu custo. Por fim, ele verifica se o programa linear retornou o plano monótono.

<!--en:3c91e9d7-->
Os três métodos concordam em $W_1 = 1.7$: somar cinco diferenças entre CDFs fornece exatamente a mesma resposta que resolver um programa linear de $36$ variáveis. A última linha, porém, reserva uma pequena surpresa: o programa linear não retornou o plano monótono. Em vez disso, encontrou um plano diferente com exatamente o mesmo custo, que tampouco move massa para a esquerda.

<!--en:cd005b0d-->
O plano ótimo de $W_1$ não é, portanto, único aqui, e o motivo é fácil de perceber. Como $F_P \geq F_Q$ em toda parte, nenhuma massa jamais precisa mover-se para a esquerda. Para *qualquer* plano que mova massa estritamente para a direita ($y \geq x$), temos $|x - y| = y - x$, de modo que seu custo total é igual à diferença entre as duas médias, $3.35 - 1.65 = 1.7$, independentemente de como as rotas se cruzem. O plano monótono desenhado na figura é simplesmente um entre muitos planos igualmente ótimos.

<!--en:8efc7206-->
Duas ferramentas que aparecem em outras partes do livro substituem a distância absoluta pelo seu quadrado: a distância de Fréchet inception para avaliar geradores de imagens (:numref:`sec_dcgan`) e o transporte ótimo em minilote no flow matching, que pareia ruído e dados minimizando a distância quadrática (:numref:`sec_mdl-flow-matching-transport`). A **distância de Wasserstein-2** toma a média da distância ao quadrado e extrai a raiz quadrada ao final: $W_2(P, Q) = \big(\inf_{\gamma} \mathbb{E}_\gamma \|x - y\|^2\big)^{1/2}$. Sob custo quadrático, cruzar duas faixas de transporte sempre custa estritamente mais do que descruzá-las, de modo que na reta o plano monótono torna-se o *único* ótimo (Exercício :exref:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`d). Entre duas gaussianas unidimensionais com médias $\mu_1, \mu_2$ e desvios padrão $\sigma_1, \sigma_2$, ela resulta de forma limpa em $W_2^2 = (\mu_1 - \mu_2)^2 + (\sigma_1 - \sigma_2)^2$ (Exercício :exref:`ex_mdl-test-functions-transport-w2-gaussians`a). A distância de Fréchet inception é a contrapartida multivariada dessa fórmula aplicada a gaussianas ajustadas a características de imagem, com matrizes de covariância no lugar das variâncias.

<!--en:9b825899-->
### Regularização Entrópica e Iterações de Sinkhorn

<!--en:d4fd933b-->
Esta subseção pode ser pulada em uma primeira leitura. Acima de uma dimensão, não existe em geral fórmula fechada via CDF, e o programa linear sobre $N$ pontos de cada lado possui $N^2$ variáveis. A maneira padrão de tornar o transporte ótimo rápido e diferenciável é a **regularização entrópica** :cite:`Cuturi.2013`: dada uma matriz de custos $\mathbf{C}$ e uma intensidade de regularização $\varepsilon > 0$, somamos $\varepsilon \sum_{ij} \gamma_{ij} (\log \gamma_{ij} - 1)$ ao custo de transporte $\sum_{ij} \gamma_{ij} C_{ij}$. Como qualquer plano válido satisfaz $\sum_{ij}\gamma_{ij} = 1$, esse termo extra é igual a $-\varepsilon$ vezes a entropia de $\gamma$ mais uma constante; ele desencoraja planos que concentram toda a sua massa em poucas rotas estreitas. A regularização entrópica foi o que transformou o transporte ótimo em uma função de perda prática para o aprendizado profundo, permitindo treinar modelos geradores diretamente sobre custos de transporte regularizados :cite:`Genevay.Peyre.Cuturi.2018`.

<!--en:f28246a0-->
Notavelmente, o problema regularizado resolve-se quase em forma fechada. Formando o lagrangiano (:numref:`subsec_mdl-dual-problem`) com um multiplicador $\xi_i$ para cada restrição de soma de linha $\sum_j \gamma_{ij} = p_i$ e um multiplicador $\zeta_j$ para cada restrição de soma de coluna $\sum_i \gamma_{ij} = q_j$, e igualando a zero a derivada em relação a $\gamma_{ij}$, obtemos $C_{ij} + \varepsilon \log \gamma_{ij} - \xi_i - \zeta_j = 0$, ou $\gamma_{ij} = e^{-(C_{ij} - \xi_i - \zeta_j)/\varepsilon}$. Cada rota carrega massa que decai exponencialmente conforme seu custo $C_{ij}$ excede $\xi_i + \zeta_j$, medido em unidades de $\varepsilon$. Em forma matricial,

<!--en:4fe4f3a8-->
em que $\mathbf{a} = e^{\boldsymbol{\xi}/\varepsilon}$ e $\mathbf{b} = e^{\boldsymbol{\zeta}/\varepsilon}$ são vetores positivos de escalonamento. O plano regularizado é simplesmente o *kernel de Gibbs* $\mathbf{K}$ (uma matriz de pesos positivos, sem relação com os kernels da MMD), reescalonado linha por linha e coluna por coluna. Restam apenas $\mathbf{a}$ e $\mathbf{b}$ por determinar, e cada conjunto de restrições marginais fixa um deles: com $\mathbf{b}$ fixo, definir $\mathbf{a} = \mathbf{p} / (\mathbf{K}\mathbf{b})$ (elemento a elemento) impõe as somas de linhas $\mathbf{p}$; com $\mathbf{a}$ fixo, definir $\mathbf{b} = \mathbf{q} / (\mathbf{K}^\top \mathbf{a})$ impõe as somas de colunas $\mathbf{q}$.

<!--en:9149ad5e-->
As **iterações de Sinkhorn** alternam essas duas atualizações, atualizando $\mathbf{b}$ e depois $\mathbf{a}$ até que ambas as marginais sejam satisfeitas. Após a atualização de $\mathbf{a}$, as somas das linhas são exatas, de modo que paramos assim que as somas das colunas coincidem com $\mathbf{q}$ dentro de $10^{-9}$. Cada passo exige apenas dois produtos matriz-vetor, tornando o algoritmo rápido em GPUs e trivial de diferenciar. A seguir reportamos o *custo entrópico*, isto é, o custo de transporte $\sum_{ij} (\gamma_\varepsilon)_{ij} C_{ij}$ do plano regularizado (sem a penalidade de entropia). Quando $\varepsilon \to 0$, esse custo aproxima-se do ótimo exato sem regularização, mas a convergência desacelera drasticamente :cite:`Peyre.Cuturi.2019` e os elementos de $\mathbf{K}$ podem sofrer underflow; implementações em produção trabalham, por isso, no espaço logarítmico sobre $\log \mathbf{a}$ e $\log \mathbf{b}$ (Exercício :exref:`ex_mdl-divergences-distances-sinkhorn-divergences`b).

<!--en:cbf52298-->
Para ver quão pequeno $\varepsilon$ precisa ser — e quão caro um $\varepsilon$ pequeno se torna —, aplicamos Sinkhorn ao exemplo de seis pontos com o custo quadrático $C_{ij} = (x_i - x_j)^2$, caso em que o plano monótono da :numref:`fig_mdl-ot-transport-plan` é o único ótimo e suas dez rotas ativas custam $W_2^2 = 3.5$. A célula a seguir verifica esse ótimo com um programa linear e executa Sinkhorn em três valores de $\varepsilon$, reportando o número de iterações, o custo entrópico e o número de rotas que carregam massa acima de $10^{-3}$.

<!--en:94d64b0f-->
O programa linear confirma $W_2^2 = 3.5$. Em $\varepsilon = 2$, o plano regularizado espalha a massa de cada origem por muitos destinos ($25$ das $36$ rotas carregam mais de $10^{-3}$), elevando o custo para $4.06$. Em $\varepsilon = 0.5$, o plano concentra-se em $14$ rotas ativas com custo $3.57$. Já em $\varepsilon = 0.1$, sobrevivem apenas as dez rotas do plano monótono, e o custo atinge $3.50002$, a menos de $2 \times 10^{-5}$ do ótimo exato. Nos mapas de calor, uma faixa borrada ganha nitidez até formar uma escada limpa. A escala natural para $\varepsilon$ é a diferença de custo entre rotas concorrentes, que é da ordem de $1$ nesta grade; fixar $\varepsilon$ em um décimo dessa escala recupera o ótimo com precisão.

<!--en:5fddf6d5-->
As contagens de iterações revelam o preço disso. Sinkhorn precisou de cerca de $50$ iterações em $\varepsilon = 2$ e cerca de $190$ em $\varepsilon = 0.5$, mas aproximadamente $150{,}000$ em $\varepsilon = 0.1$. Reduzir $\varepsilon$ por um fator de cinco aumentou o trabalho por um fator superior a $800$. As iterações de Sinkhorn só são rápidas quando podemos tolerar um plano de transporte borrado (o Exercício :exref:`ex_mdl-test-functions-transport-sinkhorn-iterations`b acompanha esse crescimento quantitativamente).

<!--en:29740e0e-->
## Kernels Fixos e Críticos Treinados

<!--en:e1d1b7f4-->
A MMD e $W_1$ dividem nossos dois requisitos exatamente ao meio. Um kernel fixo define uma classe de funções pequena e suave: a MMD reduz-se a três médias amostrais, e seu erro de estimação a partir de $N$ pontos decai como $O(N^{-1/2})$ em *qualquer* dimensão :cite:`Gretton.Borgwardt.Rasch.ea.2012`. Infelizmente, os kernels não escapam da maldição da dimensionalidade por essa via. A taxa de erro independe da dimensão, mas o tamanho do sinal não: com um kernel fixo, a MMD populacional entre duas distribuições dadas tipicamente encolhe conforme a dimensão cresce :cite:`Ramdas.Reddi.Poczos.ea.2015`, razão pela qual a distância kernel inception e as perdas MMD são calculadas sobre características aprendidas, e não sobre pixels brutos. Um kernel fixo também perde os dados de vista além de algumas escalas de comprimento. Em contrapartida, funções 1-Lipschitz fornecem um gradiente constante em qualquer separação, exatamente o que precisa um modelo distante de seus dados. Entretanto, mesmo sem poder saltar como indicadoras, a classe de todas as funções 1-Lipschitz ainda é imensa em altas dimensões: para duas amostras em dimensão $n > 2$, o erro empírico de $W_1$ decai apenas como $O(N^{-1/n})$ :cite:`Weed.Bach.2019`. Em $100$ dimensões, reduzir esse erro de estimação pela metade exigiria $2^{100}$ vezes mais dados. Ninguém estima $W_1$ diretamente a partir de amostras de alta dimensão dessa forma. Em vez disso, um crítico de WGAN busca sobre uma classe muito menor de redes neurais, enquanto iterações de Sinkhorn lidam com problemas discretos menores de pareamento.

<!--en:1ef58726-->
Tanto kernels quanto críticos adversariais começam sorteando amostras do modelo. Para alguns modelos geradores, a própria amostragem é o gargalo, e a :numref:`sec_mdl-scores` pergunta como podemos comparar duas distribuições sem sortear amostra alguma do modelo.

<!--en:30ac03ff-->
## Resumo

<!--en:60807c25-->
Caudas sobrepostas não salvam as f-divergências: quando duas gaussianas unitárias estão separadas por oito desvios padrão, tanto a divergência de Jensen–Shannon quanto a variação total têm inclinações próximas de $10^{-4}$. As métricas de probabilidade integral contornam razões de densidades comparando como $P$ e $Q$ tomam a média de uma classe de funções de teste, e a escolha da classe determina tanto a eficiência amostral quanto até onde a métrica consegue enxergar. Funções de teste lineares em características fixas produzem a MMD, a distância entre vetores de características médias: ela é avaliada em forma fechada como três médias de kernel sem crítico a treinar e estimada à taxa $O(N^{-1/2})$ independentemente da dimensão, embora a própria MMD tenda a encolher conforme a dimensão cresce e um kernel RBF fique cego além de algumas escalas de comprimento. Funções de inclinação no máximo um produzem $W_1$, o custo mínimo de massa vezes distância para transportar $P$ até $Q$, que mantém inclinação igual a um em toda separação e sustenta o crítico da Wasserstein GAN. Em uma dimensão, $W_1$ reduz-se à área entre as duas CDFs; em dimensões maiores, exige ou um crítico treinado ou, em pequenos problemas discretos, iterações de Sinkhorn com regularização entrópica.

<!--en:2294243a-->
## Exercícios

<!--en:f1169e0a-->
1. [code] **MMD em forma fechada.** Use a integral gaussiana da :eqref:`eq_mdl-rbf-gaussian-integral` para o kernel RBF com escala de comprimento $\ell$, com $P = \mathcal{N}(0, 1)$ e $Q = \mathcal{N}(d, 1)$.
    1. Mostre que $\textrm{MMD}^2 = \frac{2\ell}{\sqrt{\ell^2 + 2}}
       \big(1 - e^{-d^2/(2(\ell^2 + 2))}\big)$ e verifique que $\ell = 1$ reproduz a coluna $\textrm{MMD}^2$ da tabela de abertura. Qual escala de comprimento maximiza $\textrm{MMD}^2$ para pequenos deslocamentos $d$? O que acontece quando $\ell \to 0$ e quando $\ell \to \infty$?
    1. Avalie a inclinação em $d$ para $d = 8$ em $\ell = 1$, $4$ e $16$. O que esses três valores dizem sobre a escala de comprimento para um modelo que começa longe de seus dados?
   :exlabel:`ex_mdl-divergences-distances-q-mathcaln-delta`

<!--en:4ee24eea-->
1. [code] **Transporte unidimensional.** ● Na reta real, $W_1$ é a área entre as CDFs na :eqref:`eq_mdl-w1-cdf`.
    1. Para duas distribuições empíricas sobre amostras $x_1, \ldots, x_N$ e $y_1, \ldots, y_N$ de mesmo tamanho, use o plano monótono da demonstração para mostrar que $W_1 = \tfrac{1}{N} \sum_i |x_{(i)} - y_{(i)}|$, a diferença absoluta média dos valores ordenados. Confira isso contra o programa linear do exemplo de seis pontos em duas amostras aleatórias de tamanho $7$.
    1. Calcule a $W_1$ por amostras ordenadas entre `x_p` e `y_shift` e entre `x_p` e `y_same` do experimento da MMD. Em seguida, tome sua média sobre $20$ pares de amostras independentes de tamanho $N$ de $\mathcal{N}(0, 1)$, para $N \in \{10^2, 10^3, 10^4\}$, e encontre a taxa com que ela diminui. A estimativa nunca é negativa. Por que isso descarta a ausência de viés quando $P = Q$?
    1. Altere `q_w` para $(0.40, 0.05, 0.05, 0.10, 0.10, 0.30)$, de modo que as duas CDFs se cruzem, e execute novamente a célula que calcula $W_1$. Construa a função de teste $g$ com $g(0) = 0$ e inclinação $\textrm{sign}\big(F_Q(t) - F_P(t)\big)$ entre átomos vizinhos, como no Passo 4 da demonstração, e verifique que $\mathbb{E}_P[g] - \mathbb{E}_Q[g]$ é igual ao valor do PL. Para cada rota $(i, j)$ que carrega massa na solução `plan_lp` do PL, compare $g(x_i) - g(x_j)$ com $|x_i - x_j|$. Por que os dois valores devem coincidir em toda rota desse tipo para qualquer plano ótimo e qualquer função de teste ótima?
    1. *Unicidade sob o custo quadrático.* Suponha que um plano mova massa de $x$ para $y'$ e de $x'$ para $y$, com $x < x'$ e $y < y'$, de modo que as duas faixas se cruzem. Mostre que, sob o custo quadrático, enviar a mesma massa de $x$ para $y$ e de $x'$ para $y'$ economiza $2(x' - x)(y' - y)$ por unidade de massa, e deduza que o plano monótono é o único ótimo. Quanto essa mesma troca economiza sob o custo $|x - y|$ quando os quatro deslocamentos vão para a direita? Encontre duas faixas que se cruzem em `plan_lp`, o plano retornado pelo programa linear no exemplo de seis pontos, e confira sua resposta nelas.
   :exlabel:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`

<!--en:fbd0a3ed-->
1. **Críticos ótimos na reta.** O Passo 4 da demonstração da :eqref:`eq_mdl-w1-cdf` mostra que uma função de teste com inclinação $g'(t) = \textrm{sign}\big(F_Q(t) - F_P(t)\big)$ atinge $W_1$.
    1. Para $P = \mathcal{N}(0, 1)$ e $Q = \mathcal{N}(d, 1)$ com $d > 0$, mostre que $F_P > F_Q$ em toda parte, de modo que o Passo 4 retorna $g(x) = -x$, o crítico que o texto encontrou por inspeção.
    1. Para $P = \mathcal{N}(0, 1)$ e $Q = \mathcal{N}(0, 4)$, mostre que as duas CDFs se cruzam apenas em $0$, que $g(x) = -|x|$ é ótimo e que $W_1 = \sqrt{2/\pi} \approx 0.80$. (Para $X \sim \mathcal{N}(0, \sigma^2)$, $\mathbb{E}|X| = \sigma\sqrt{2/\pi}$.) O kernel linear reportou $0$ nesse par. Em que direção o crítico move as amostras de $Q$?
    1. Sejam $P = \tfrac12 \delta_0 + \tfrac12 \delta_3$ e $Q = \tfrac12 \delta_1 + \tfrac12 \delta_3$. Encontre $W_1(P, Q)$ e descreva todos os críticos ótimos da forma usada no Passo 4. Em seguida, mostre em geral que um crítico desse tipo é ótimo se e somente se $g'(t) = \textrm{sign}\big(F_Q(t) - F_P(t)\big)$ em quase todo $t$ com $F_P(t) \neq F_Q(t)$, os pontos que a massa precisa cruzar, enquanto sua inclinação no restante da reta é livre.
    1. Um crítico de WGAN costuma ser treinado com uma penalidade sobre $(|g'(x)| - 1)^2$ em pontos $x$ entre os dados e as amostras geradas :cite:`Gulrajani.Ahmed.Arjovsky.ea.2017`. Explique essa escolha a partir do item (c). Quais críticos são ótimos quando $P = Q$, e quais deles a penalidade prefere? A :numref:`sec_gan_convergence` mostra as consequências disso para o treinamento.
   :exlabel:`ex_mdl-test-functions-transport-optimal-critics`

<!--en:c17f05cf-->
1. [code] **$W_2$ entre gaussianas e a distância de Fréchet.** Na reta, o plano monótono $X = F_P^{-1}(U)$, $Y = F_Q^{-1}(U)$ é ótimo para o custo quadrático.
    1. Mostre que, para $P = \mathcal{N}(\mu_1, \sigma_1^2)$ e $Q = \mathcal{N}(\mu_2, \sigma_2^2)$, o plano monótono é $Y = \mu_2 + (\sigma_2/\sigma_1)(X - \mu_1)$, e deduza que $W_2^2(P, Q) = (\mu_1 - \mu_2)^2 + (\sigma_1 - \sigma_2)^2$. Com o mesmo plano, recupere $W_1 = |\mu_1 - \mu_2|$ para variâncias iguais, a coluna $W_1$ da tabela de abertura.
    1. Sejam ambos os desvios padrão iguais a $\sigma$ e as médias separadas por $d$. Então $W_2^2 = d^2$ para todo $\sigma$, ao passo que a divergência KL entre as duas gaussianas é $d^2/(2\sigma^2)$. O que as duas reportam quando $\sigma \to 0$, limite em que as gaussianas se tornam as massas pontuais da :numref:`tab_mdl-point-mass-table`?
    1. Em $\mathbb{R}^n$, a $W_2$ ao quadrado entre $\mathcal{N}(\boldsymbol{\mu}_1, \boldsymbol{\Sigma}_1)$ e $\mathcal{N}(\boldsymbol{\mu}_2, \boldsymbol{\Sigma}_2)$ é a *distância de Fréchet* ao quadrado $\|\boldsymbol{\mu}_1 - \boldsymbol{\mu}_2\|^2 + \textrm{tr}\big(\boldsymbol{\Sigma}_1 + \boldsymbol{\Sigma}_2 - 2\,(\boldsymbol{\Sigma}_1^{1/2} \boldsymbol{\Sigma}_2 \boldsymbol{\Sigma}_1^{1/2})^{1/2}\big)$ :cite:`Dowson.Landau.1982`. Verifique que ela se reduz ao item (a) para $n = 1$ e, para matrizes de covariância diagonais, à soma do item (a) sobre as coordenadas. Demonstre diretamente o caso diagonal: o custo quadrático é uma soma sobre as coordenadas, logo nenhum plano custa menos que a soma dos ótimos coordenada a coordenada, e os planos monótonos das coordenadas em conjunto a atingem.
    1. A distância de Fréchet inception ajusta uma gaussiana a cada uma de duas distribuições de características e reporta a distância de Fréchet ao quadrado entre os ajustes. Seja $P$ a mistura $0.7\,\mathcal{N}(-2, 0.6^2) + 0.3\,\mathcal{N}(2, 0.6^2)$ e $Q = \mathcal{N}(-0.8, 3.72)$, que possui a mesma média e a mesma variância. Qual é a distância de Fréchet entre os dois ajustes? Estime $W_2^2(P, Q)$ a partir de $10^5$ sorteios ordenados de cada uma (você deverá encontrar cerca de $0.63$). O que uma distância de Fréchet igual a zero certifica, e o que ela não certifica?
   :exlabel:`ex_mdl-test-functions-transport-w2-gaussians`

<!--en:f58c2eb6-->
1. [code] **Transporte entrópico e divergências de Sinkhorn.** ●● Regularize o PL de transporte do exemplo de seis pontos pela divergência em relação ao plano independente,

   $$
   \textrm{OT}_\varepsilon(P, Q) = \min_{\gamma}\, \sum_{i, j} \gamma_{ij} C_{ij}
   + \varepsilon\, D_{\textrm{KL}}\big(\gamma \,\|\, p\, q^\top\big),
   $$

   em que $\gamma$ percorre os planos com somas de linhas $p$ e somas de colunas $q$.
    1. Mostre que $D_{\textrm{KL}}(\gamma \,\|\, p\, q^\top) = -H(\gamma) + H(P) + H(Q)$ para todo plano desse tipo, em que $H$ denota a entropia, de modo que `sinkhorn` retorna o minimizador. Mostre que $\textrm{OT}_\varepsilon(P, Q) \to \sum_{i, j} p_i q_j C_{ij}$ quando $\varepsilon \to \infty$, e que $\textrm{OT}_\varepsilon(P, P) > 0$ para todo $\varepsilon > 0$ a menos que $P$ seja uma massa pontual. Com $C_{ij} = |x_i - x_j|$, mostre que as distribuições $P$ sobre os átomos que minimizam o limite $\sum_{i, j} p_i q_j C_{ij}$ concentram toda a sua massa em medianas de $Q$, correspondendo para `q_w` aos átomos $3$ e $4$. O que aprenderia um modelo treinado em $\textrm{OT}_\varepsilon$ com $\varepsilon$ grande?
    1. A divergência de Sinkhorn $S_\varepsilon(P, Q) = \textrm{OT}_\varepsilon(P, Q)
       - \tfrac{1}{2} \textrm{OT}_\varepsilon(P, P)
       - \tfrac{1}{2} \textrm{OT}_\varepsilon(Q, Q)$ remove esse viés :cite:`Genevay.Peyre.Cuturi.2018,Feydy.Sejourne.Vialard.ea.2019`. Calcule $S_\varepsilon(P, Q)$ para `p_w` e `q_w` com o custo absoluto `C` em $\varepsilon \in \{10^{-3}, 10^{-2}, \ldots, 10^3\}$. Em $\varepsilon = 10^{-3}$, os elementos de $\mathbf{K}$ sofrem underflow, portanto execute ali as atualizações de Sinkhorn sobre $\log \mathbf{a}$ e $\log \mathbf{b}$, com `scipy.special.logsumexp`. Verifique que $S_\varepsilon$ aproxima-se de $W_1$ quando $\varepsilon \to 0$ e de $\tfrac{1}{2} \mathcal{E}(P, Q)$ quando $\varepsilon \to \infty$, em que $\mathcal{E}(P, Q) = 2\mathbb{E}|X - Y| - \mathbb{E}|X - X'| - \mathbb{E}|Y - Y'|$ é a distância de energia :cite:`Szekely.Rizzo.2013`, isto é, a expressão da :eqref:`eq_mdl-mmd2` com $-|x - y|$ no lugar do kernel. Deduza o segundo limite a partir do item (a).
   :exlabel:`ex_mdl-divergences-distances-sinkhorn-divergences`

<!--en:5c27582e-->
1. [code] **Iterações de Sinkhorn para $\varepsilon$ pequeno.** ● Use `sinkhorn`, `p_w` e `q_w` do exemplo de seis pontos.
    1. *Parada antecipada.* Chame `sinkhorn` com o custo quadrático `C2` em $\varepsilon = 0.1$ e `max_iters=5000`, de modo que o laço termine antes que as somas das colunas tenham convergido. O custo retornado fica abaixo do ótimo $3.5$. Imprima as somas das colunas da matriz retornada menos `q_w`. Quais destinos recebem massa de menos, e por que isso reduz o custo? Por que nenhuma matriz com somas de linhas `p_w` e somas de colunas `q_w` pode custar menos que $3.5$?
    1. *O número de iterações.* Conte as iterações de que `sinkhorn` precisa com `C2` em $\varepsilon \in \{2, 1, 0.5, 0.3, 0.2, 0.15, 0.1\}$ e trace o gráfico do logaritmo dessa contagem contra $1/\varepsilon$. Que tipo de crescimento os pontos em $\varepsilon$ pequeno exibem, e qual contagem ele prevê para $\varepsilon = 0.05$?
    1. *Empates.* Sob o custo absoluto `C`, todo plano que move massa apenas para a direita é ótimo para `p_w` e `q_w`. Execute `sinkhorn` com `C` em $\varepsilon = 0.1$ e $0.02$. Quantas rotas carregam massa? Mostre que o plano limite tem a forma $\gamma_{ij} = a_i b_j$ para $j \geq i$ e $0$ caso contrário. Sobre os planos válidos, o regularizador vale $-\varepsilon$ vezes a entropia mais uma constante. Use isso para explicar por que o limite é o plano de maior entropia entre os planos ótimos.
   :exlabel:`ex_mdl-test-functions-transport-sinkhorn-iterations`

<!--en:2270e891-->
[Discussões](https://d2l.discourse.group/t/36895)

<!--en:be67b4bd-->
Funções de Teste e Transporte Ótimo<br>**métricas de probabilidade integral · MMD com kernel · funções testemunha · Wasserstein-1 · Kantorovich–Rubinstein · Sinkhorn**

<!--en:fca0bbb8-->
::: {.slide title="A Sobreposição de Caudas Salva Perdas por Razão de Densidades?"}

<!--en:ca82c91d-->
[Motivação: O Diagnóstico das Gaussianas Deslocadas]{.kicker}

<!--en:1e24d024-->
Compare gaussianas deslocadas sobrepostas $P = \mathcal{N}(0, 1)$ e $Q = \mathcal{N}(d, 1)$ separadas por $d = 8$ desvios padrão:

<!--en:15d54190-->
- **Caudas suaves não salvam JS, TV nem MMD local:** em $d = 8$, $\textrm{JS} \approx \log 2$ e $\textrm{TV} \approx 1$ já saturaram, derrubando $\partial\textrm{JS}/\partial d$, $\partial\textrm{TV}/\partial d$ e $\partial\textrm{MMD}^2/\partial d$ ($\ell = 1$) para $\sim 10^{-4}$.

<!--en:f37a2010-->
- **Wasserstein-1 ($W_1$) permanece firme:** mantém inclinação unitária $\partial W_1/\partial d = 1.00$ em qualquer distância $d$ sem precisar de uma densidade explícita do modelo $q(x)$.

<!--en:7cc6d33f-->
::: {.slide title="Avaliando Valores e Gradientes na Separação d"}

<!--en:decb28dc-->
[Cinco Comparações em Gaussianas Deslocadas]{.kicker}

<!--en:d095fa0e-->
Avaliar as cinco comparações e suas derivadas por diferenças centrais em $d$ revela quão rapidamente razões limitadas e kernels locais perdem de vista dados distantes:

<!--en:3fd810ca-->
::: {.slide title="Métricas de Probabilidade Integral: Uma Banca de Auditores"}

<!--en:f49c1bcf-->
[Unificando Comparações por Funções de Teste]{.kicker}

<!--en:54c2f5b1-->
Uma **métrica de probabilidade integral (IPM)** compara $P$ e $Q$ sobre uma classe simétrica $\mathcal{G}$ de funções de teste (“auditores”) $g$:

<!--en:8aa71ed8-->
- **Três escolhas de $\mathcal{G}$:** funções limitadas $|g| \le \tfrac12$ fornecem a **TV**; a bola unitária em RKHS $\|\mathbf{w}\|_2 \le 1$ fornece a **MMD** (forma fechada); funções 1-Lipschitz $\textrm{Lip}_1$ fornecem **Wasserstein $W_1$** (WGAN).

<!--en:fea7bb8d-->
::: {.slide title="Dois Requisitos Concorrentes Sobre a Classe de Teste G"}

<!--en:2fb74b4b-->
[Eficiência Amostral vs. Gradientes de Longo Alcance]{.kicker}

<!--en:4800670c-->
- **Falha 1 ($\mathcal{G}$ rica / pontiaguda demais):** para $|g(x)| \le \tfrac12$, duas amostras independentes de tamanho $N$ de $\mathcal{N}(0, 1)$ não compartilham pontos quase certamente, logo $g(x) = \mathbf{1}_{x \in \{X_i\}} - \tfrac12$ produz $\textrm{TV}(\hat{P}_N, \hat{Q}_N) = 1.00$ empírica mesmo quando $P = Q$.

<!--en:fc941298-->
- **Falha 2 ($\mathcal{G}$ limitada em altura):** qualquer classe com $|g(x)| \le M$ limita a diferença em $2M$, saturando com gradiente zero em modos distantes.

<!--en:e2ae02c7-->
- **Solução 1-Lipschitz:** inclinação limitada $|\nabla g| \le 1$ impede memorização amostral *e* cresce linearmente com a distância $d$.

<!--en:201f6d01-->
::: {.slide title="De Características Lineares e Quadráticas a Mapas de Médias"}

<!--en:311653e3-->
[Construindo a Discrepância Média Máxima]{.kicker}

<!--en:688c35cf-->
Com mapa de características $\boldsymbol{\varphi}(x)$ e embedding médio $\mathbf{m}_P = \mathbb{E}_{x \sim P}[\boldsymbol{\varphi}(x)]$, Cauchy–Schwarz resolve analiticamente o supremo sobre $\|\mathbf{w}\|_2 \le 1$:

<!--en:ad70793a-->
- **Riqueza de características:** a linear $\varphi(x) = x$ é cega à variância em $\mathcal{N}(0,1)$ vs. $\mathcal{N}(0,4)$, ao passo que $\boldsymbol{\varphi}(x) = (x, x^2)$ as separa ($\|\mathbf{m}_P - \mathbf{m}_Q\|_2 = 3$), e o kernel RBF característico incorpora todos os momentos $j = 0, \ldots, \infty$.

<!--en:8764f183-->
::: {.slide title="O Truque do Kernel Elimina o Supremo"}

<!--en:45044519-->
[Esperanças entre Pares em Forma Fechada]{.kicker}

<!--en:06acf4a4-->
Expandir $\|\mathbf{m}_P - \mathbf{m}_Q\|_2^2$ via $k(x, x') = \langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x') \rangle$ fornece três esperanças de kernel entre pares:

<!--en:51730f41-->
- **Sem crítico para treinar:** similaridades intragrupo menos duas vezes a similaridade entregrupos cancelam-se em $0$ sse $P = Q$ (para kernels característicos).

<!--en:f9e0cfdc-->
::: {.slide title="Kernels Característicos e MMD RBF em Forma Fechada"}

<!--en:f95f4d1b-->
[Espaços de Características de Dimensão Infinita]{.kicker}

<!--en:7fe823e5-->
Qualquer kernel polinomial finito (como $k(x, x') = xx' + x^2 x'^2$) é cego a momentos superiores. Escolher o **kernel RBF (gaussiano)** $k(x, x') = \exp\!\big(-\frac{\|x - x'\|^2}{2\ell^2}\big)$ com escala de comprimento $\ell > 0$ compara todos os momentos simultaneamente:

<!--en:4e145042-->
- **Expansão em infinitas características:** fatorar $e^{-(x-x')^2/(2\ell^2)} = e^{-x^2/(2\ell^2)}e^{-x'^2/(2\ell^2)}\sum_{j=0}^\infty \frac{(xx'/\ell^2)^j}{j!}$ revela um produto interno sobre infinitas características monomiais amortecidas $\varphi_j(x) = \frac{x^j}{\ell^j\sqrt{j!}}e^{-x^2/(2\ell^2)}$.

<!--en:8a11cc3e-->
- **Propriedade característica:** como essas características separam todas as distribuições, $\textrm{MMD}(P, Q) = 0 \iff P = Q$, tornando a RBF-MMD uma métrica verdadeira sobre distribuições de probabilidade (Gretton et al., 2012).

<!--en:a6da5bbc-->
- **Forma fechada em gaussianas ($\ell = 1$):** usando $\mathbb{E}[e^{-Z^2/(2\ell^2)}] = (1 + s^2/\ell^2)^{-1/2}e^{-\mu^2/(2(\ell^2+s^2))}$ para $Z \sim \mathcal{N}(\mu, s^2)$:
  - Em $\mathcal{N}(0, 1)$ vs. $\mathcal{N}(0, 4)$, $x - x' \sim \mathcal{N}(0, 2)$, $y - y' \sim \mathcal{N}(0, 8)$ e $x - y \sim \mathcal{N}(0, 5)$, fornecendo $\textrm{MMD}^2 = \frac{1}{\sqrt{3}} + \frac{1}{\sqrt{9}} - \frac{2}{\sqrt{6}} \approx 0.0942$.
  - Em gaussianas deslocadas $\mathcal{N}(0, 1)$ vs. $\mathcal{N}(d, 1)$, $\textrm{MMD}^2 = \frac{2}{\sqrt{3}}(1 - e^{-d^2/6})$, que satura para $d \gg \ell$.

<!--en:82330c4f-->
::: {.slide title="Estimação Não Viesada por Estatística U em Amostras"}

<!--en:4b32e6e7-->
[Teste de Duas Amostras Sem Crítico]{.kicker}

<!--en:55ce74ed-->
Dadas amostras finitas $\{x_i\}_{i=1}^n \sim P$ e $\{y_j\}_{j=1}^m \sim Q$, omitir os autopares diagonais ($i = j$, que enviesariam para cima as similaridades intra-amostra em $k(x_i, x_i)/n = 1/n$) produz um estimador não viesado por estatística U:

<!--en:4bf38f5e-->
::: {.slide title="A Função Testemunha e o Desaparecimento do Gradiente nas Caudas"}

<!--en:d7eb4770-->
[Por Que a MMD de Largura Fixa É Míope]{.kicker}

<!--en:6ce68d3e-->
Qual função de teste $g^\star \in \mathcal{G}$ atinge a diferença máxima em $\textrm{MMD}(P, Q)$?

<!--en:575e5de5-->
- **Função testemunha em forma fechada:** por Cauchy–Schwarz, $\mathbf{w}^\star \propto \mathbf{m}_P - \mathbf{m}_Q$, logo o auditor ótimo (a **testemunha**) é:
  $$g^\star(x) \propto \mathbb{E}_{X \sim P}[k(x, X)] - \mathbb{E}_{Y \sim Q}[k(x, Y)]$$

<!--en:2d769f81-->
- **Mudança de sinal:** positiva onde $P$ domina e negativa onde $Q$ domina (cruzando $0$ em $x = 0.25$ para $\mathcal{N}(0, 1)$ vs. $\mathcal{N}(0.5, 1)$).

<!--en:8f0d9442-->
- **Desaparecimento do gradiente nas caudas:** um gerador empurra amostras ladeira acima ao longo de $\nabla g^\star(y)$, mas além de algumas escalas de comprimento $\ell$ nas caudas, $g^\star(x)$ achata até $0$.

<!--en:7edcacb1-->
::: {.slide title="Transporte Ótimo e Distância de Wasserstein-1"}

<!--en:c4c11ecd-->
[Movendo Massa de Probabilidade]{.kicker}

<!--en:95ddc565-->
Para manter um gradiente constante em *qualquer* distância $d$, precisamos incorporar a distância de base $\|x - y\|$ do espaço. Um **plano de transporte** (ou *acoplamento*) $\gamma \in \Pi(P, Q)$ é uma distribuição conjunta sobre $(x, y)$ cujas marginais são $P$ e $Q$:

<!--en:87de636d-->
- **Significado físico (Monge, 1781):** $\gamma(x, y)$ especifica quanta terra se move da origem $x$ para a cava $y$; $W_1(P, Q)$ é o trabalho total mínimo de **massa $\times$ distância** necessário para remodelar $P$ em $Q$.

<!--en:ada6153d-->
- **Recuperação exata da distância em toda separação $d$:**
  - **Massas pontuais disjuntas ($\delta_0$ vs. $\delta_d$):** o único acoplamento concentra toda a massa em $(0, d)$, resultando em $W_1(\delta_0, \delta_d) = |d|$ com gradiente $\pm 1$.
  - **Gaussianas deslocadas ($\mathcal{N}(0, 1)$ vs. $\mathcal{N}(d, 1)$):** transladar $y = x + d$ custa $d$ e, pela desigualdade de Jensen, $\mathbb{E}_\gamma|x - y| \ge |\mathbb{E}_P[X] - \mathbb{E}_Q[Y]| = |d|$, logo $W_1 = |d|$ com inclinação constante $1$ para todo $d > 0$.

<!--en:f7f276e8-->
::: {.slide title="Visualizando Planos de Transporte e Áreas entre CDFs em 1D"}

<!--en:70c5b66c-->
[Geometria de Monge–Kantorovich]{.kicker}

<!--en:80e7dc69-->
Na reta real, remodelar uma distribuição concentrada à esquerda $P$ em uma distribuição concentrada à direita $Q$ sobre os átomos $\{0, 1, 2, 3, 4, 5\}$ move massa através de intervalos cujas diferenças verticais $|F_P(t) - F_Q(t)|$ somam $W_1 = 1.7$:

<!--en:b1d55e7c-->
::: {.slide title="Dualidade de Kantorovich–Rubinstein: Críticos 1-Lipschitz"}

<!--en:80bb47a7-->
[Do Programa Linear Primal à IPM Dual]{.kicker}

<!--en:dec3ead4-->
A dualidade forte de programação linear converte o ínfimo primal de transporte ótimo sobre acoplamentos $\gamma \in \Pi(P, Q)$ em um supremo dual de IPM sobre **críticos 1-Lipschitz**:

<!--en:eaabee37-->
- **Dualidade fraca em uma linha:** como $g(x) - g(y) \le \|x - y\|$ pontualmente para $\|g\|_{\textrm{Lip}} \le 1$, tomar $\mathbb{E}_\gamma$ fornece $\mathbb{E}_P[g] - \mathbb{E}_Q[g] \le \mathbb{E}_\gamma[\|x - y\|]$.

<!--en:1b677f5b-->
::: {.slide title="Transporte Ótimo Exato em 1D: Área Entre as CDFs"}

<!--en:cf399190-->
[Demonstração em Quatro Passos na Reta Real]{.kicker}

<!--en:905d3628-->
Em uma dimensão, tanto a dualidade de Kantorovich–Rubinstein quanto o transporte ótimo primal reduzem-se à área entre as funções de distribuição acumulada $F_P(t) = \Pr(X \le t)$ e $F_Q(t) = \Pr(Y \le t)$:

<!--en:097ceeb6-->
- **Passo 1 (limite inferior sobre qualquer plano):** escrever $|X - Y| = \int \mathbf{1}(t \text{ between } X \text{ and } Y)\,dt$ e tomar $\mathbb{E}_\gamma$ mostra que a massa líquida cruzando $t$ é pelo menos $|\gamma(X \le t < Y) - \gamma(Y \le t < X)| = |F_P(t) - F_Q(t)|$.

<!--en:82c6ada4-->
- **Passo 2 (acoplamento monótono por quantis atinge a área):** seja $U \sim \mathrm{Unif}(0, 1)$ e pareie os quantis $X = F_P^{-1}(U)$, $Y = F_Q^{-1}(U)$. Como $X$ e $Y$ nunca enviam massa em sentidos opostos através de nenhum $t$, seu custo vale $\int |F_P(t) - F_Q(t)|\,dt$.

<!--en:472e7d9a-->
- **Passos 3 e 4 (crítico dual 1-Lipschitz ótimo):** pelo teorema de Fubini, $\mathbb{E}_P[g] - \mathbb{E}_Q[g] = \int_{-\infty}^\infty g'(t)(F_Q(t) - F_P(t))\,dt$, que atinge $\int |F_P(t) - F_Q(t)|\,dt$ na inclinação $g'(t) = \textrm{sign}(F_Q(t) - F_P(t)) \in \{\pm 1\}$. $\blacksquare$

<!--en:fd129a4b-->
::: {.slide title="Verificando o Transporte 1D: Área da CDF vs. PL de 36 Variáveis"}

<!--en:e0b5c40b-->
[Exemplo Resolvido em Seis Pontos]{.kicker}

<!--en:63f816d6-->
No problema de referência de 6 pontos, somar as cinco diferenças entre CDFs ($0.25 + 0.35 + 0.50 + 0.35 + 0.25 = 1.7$), resolver o programa linear de 36 variáveis e avaliar o acoplamento monótono por quantis retornam todos $W_1 = 1.7000$:

<!--en:3d182dad-->
::: {.slide title="Custo Quadrático W₂ e Distância de Fréchet Inception"}

<!--en:75397cce-->
[Convexidade Estrita e Forma Fechada Gaussiana]{.kicker}

<!--en:3d3fb126-->
Substituir $|x - y|$ pela distância quadrática $\|x - y\|^2$ define **Wasserstein-2 ($W_2$)**:

<!--en:f60054eb-->
- **Descruzamento estrito em 1D:** para $x < x'$ e $y < y'$, descruzar economiza $2(x' - x)(y' - y) > 0$, tornando o acoplamento monótono por quantis estritamente único.

<!--en:61f99f2c-->
- **Distância de Fréchet inception (FID):** a $W_2^2$ gaussiana multivariada avalia geradores de imagens no espaço de características.

<!--en:d85e368b-->
::: {.slide title="Regularização Entrópica e o Kernel de Gibbs"}

<!--en:6a6e33c0-->
[Transporte Rápido e Diferenciável]{.kicker}

<!--en:e49297bd-->
Em dimensões $n \ge 2$, não existe fórmula 1D via CDF e resolver um programa linear de $N^2$ variáveis custa $\mathcal{O}(N^3 \log N)$. O **transporte ótimo entrópico** (Cuturi, 2013) adiciona uma penalidade de entropia de intensidade $\varepsilon > 0$ para incentivar planos suaves:

<!--en:e2711366-->
- **Solução lagrangiana por escalonamento diagonal:** introduzir multiplicadores $\xi_i$ para somas de linhas $\sum_j \gamma_{ij} = p_i$ e $\zeta_j$ para somas de colunas $\sum_i \gamma_{ij} = q_j$ e igualar $\frac{\partial \mathcal{L}}{\partial \gamma_{ij}} = C_{ij} + \varepsilon \log \gamma_{ij} - \xi_i - \zeta_j = 0$ fornece:
  $$\gamma_{ij} = e^{\xi_i/\varepsilon} e^{-C_{ij}/\varepsilon} e^{\zeta_j/\varepsilon} \iff \boldsymbol{\gamma}_\varepsilon = \textrm{diag}(\mathbf{a})\,\mathbf{K}\,\textrm{diag}(\mathbf{b}), \qquad K_{ij} = e^{-C_{ij}/\varepsilon}$$

<!--en:f571ab7c-->
- O acoplamento regularizado ótimo é simplesmente o **kernel de Gibbs** elemento a elemento $\mathbf{K} = e^{-\mathbf{C}/\varepsilon}$ reescalonado por vetores positivos de linhas e colunas $\mathbf{a}, \mathbf{b} > \mathbf{0}$.

<!--en:6c6b1d37-->
::: {.slide title="Escalonamento Matricial de Sinkhorn e a Contrapartida de ε"}

<!--en:598903a0-->
[Projeções Marginais Alternadas]{.kicker}

<!--en:4e8d1f1f-->
Para impor $\boldsymbol{\gamma}_\varepsilon^\top\mathbf{1} = \mathbf{q}$ e $\boldsymbol{\gamma}_\varepsilon\mathbf{1} = \mathbf{p}$ em $\boldsymbol{\gamma}_\varepsilon = \textrm{diag}(\mathbf{a})\mathbf{K}\textrm{diag}(\mathbf{b})$, o algoritmo de **Sinkhorn–Knopp** alterna duas divisões matriz-vetor $\mathcal{O}(N^2)$:

<!--en:f6de1946-->
- **Diferenciável em GPUs:** os gradientes retropropagam-se diretamente através dos passos desenrolados de Sinkhorn.

<!--en:069fc4fc-->
- **A contrapartida de $\varepsilon$:** um $\varepsilon$ grande converge rápido mas borra $\boldsymbol{\gamma}_\varepsilon$; um $\varepsilon \to 0$ pequeno recupera o PL exato, mas o número de passos cresce rapidamente (mais de $800\times$ de $\varepsilon = 0.5$ para $0.1$).

<!--en:a74f6faa-->
::: {.slide title="Convergência de Sinkhorn ao Longo de ε na Grade de 6 Pontos"}

<!--en:45dde93b-->
[Nitidez vs. Orçamento de Iterações]{.kicker}

<!--en:944cae14-->
Com custo quadrático $C_{ij} = (x_i - x_j)^2$ ($W_2^2 = 3.50000$ ao longo de $10$ rotas monótonas), reduzir $\varepsilon$ de $2.0$ para $0.1$ torna o mapa de calor nítido até a escada exata, ao custo de elevar as iterações de $50$ para $\sim 150{,}000$:

<!--en:71d18e80-->
::: {.slide title="Kernels Fixos vs. Críticos: Maldição da Dimensionalidade"}

<!--en:495176f8-->
[Contrapartidas Estatísticas e Computacionais]{.kicker}

<!--en:aa94fd64-->
- **MMD com kernel fixo:** estatística U $\mathcal{O}(N^2)$ em forma fechada com **erro amostral livre de dimensão $\mathcal{O}(N^{-1/2})$** em qualquer dimensão $n$, mas os gradientes nas caudas desaparecem para $d \gg \ell$.

<!--en:c345af60-->
- **Wasserstein-1 ($W_1$):** gradiente unitário em todas as distâncias $d$, mas a $W_1$ empírica entre amostras sofre a **maldição da dimensionalidade $\mathcal{O}(N^{-1/n})$** para $n > 2$ (exigindo restrição a um crítico neural na WGAN).

<!--en:4d28ff36-->
::: {.slide title="Teste de Conceitos: TV Empírica, W₁ em 1D e Críticos"}

<!--en:929b7671-->
[Teste de Conceitos]{.kicker}

<!--en:143d94c2-->
Teste sua compreensão sobre IPMs e transporte ótimo:

<!--en:3c981388-->
1. **Falha da variação total empírica:** você sorteia duas amostras independentes de $N = 1{,}000$ pontos cada de $\mathcal{N}(0, 1)$. Qual é a distância exata de variação total entre as duas distribuições empíricas $\hat{P}_N$ e $\hat{Q}_N$, e o que reporta em vez disso o estimador não viesado de RBF-$\textrm{MMD}^2$?

<!--en:e65f8acc-->
2. **Wasserstein 1D vs. TV sob reescalonamento:** para $P = (0.6, 0.3, 0.1)$ e $Q = (0.2, 0.5, 0.3)$ suportadas nos átomos $\{0, 1, 2\}$, calcule $\textrm{TV}(P, Q)$ e $W_1(P, Q)$. O que acontece com ambas as grandezas se os átomos forem esticados para $\{0, 2, 4\}$?

<!--en:e0d01c7c-->
3. **Crítico ótimo para mudança de variância:** para $P = \mathcal{N}(0, 1)$ e $Q = \mathcal{N}(0, 4)$, o acoplamento monótono em 1D leva $X \mapsto Y = 2X$. Use esse acoplamento para calcular $W_1(P, Q)$ e identifique o crítico 1-Lipschitz ótimo $g^\star(x)$.

<!--en:7d39c680-->
::: {.slide title="Teste de Conceitos: TV Empírica, W₁ em 1D e Críticos (cont.)"}

<!--en:929b7671-2-->
[Teste de Conceitos]{.kicker}

<!--en:557b98b6-->
**Respostas:**

<!--en:a4ccc99b-->
1. **TV empírica:** como sorteios contínuos compartilham zero pontos quase certamente, a indicadora da primeira amostra fornece $\textrm{TV}(\hat{P}_N, \hat{Q}_N) = 1.0$, enquanto a RBF-$\textrm{MMD}^2$ não viesada cancela o ruído de primeira ordem e reporta $\approx 0.000 \pm 0.002$.

<!--en:3b021fee-->
2. **$W_1$ em 1D sobre 3 átomos:** $\textrm{TV} = 0.4$. As CDFs são $F_P = (0.6, 0.9, 1.0)$ e $F_Q = (0.2, 0.7, 1.0)$, com diferenças $|F_P - F_Q| = (0.4, 0.2)$ em intervalos unitários, logo $W_1 = 0.4(1) + 0.2(1) = 0.6$. Esticar os átomos para $\{0, 2, 4\}$ dobra a largura dos intervalos ($\Delta x = 2$), dobrando $W_1 \to 1.2$ enquanto $\textrm{TV} = 0.4$ permanece invariante.

<!--en:5f61d7a1-->
3. **Mudança de variância gaussiana:** sob $Y = 2X$, $|X - Y| = |X|$, logo $W_1 = \mathbb{E}_{X \sim \mathcal{N}(0,1)}[|X|] = \sqrt{2/\pi} \approx 0.798$. Como $F_P(t) < F_Q(t)$ para $t < 0$ e $F_P(t) > F_Q(t)$ para $t > 0$, o crítico ótimo tem inclinação $g'(t) = -\textrm{sign}(t)$, resultando em $g^\star(x) = -|x|$ (puxando amostras espalhadas para dentro).

<!--en:156441ab-->
::: {.slide title="Resumo: Métricas de Probabilidade Integral e Transporte"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:94793579-->
| Método / distância | Definição matemática | Complexidade amostral / cálculo | Alcance geométrico e papel no aprendizado profundo |

<!--en:aa94c719-->
| **Molde de IPM** | $\sup_{g \in \mathcal{G}}(\mathbb{E}_P[g] - \mathbb{E}_Q[g])$ | Governada pela riqueza da classe auditora $\mathcal{G}$ | Unifica TV ($|g|\le 1/2$), MMD (bola em RKHS) e $W_1$ ($\textrm{Lip}_1$) |

<!--en:8360916c-->
| **MMD com kernel** | $\|\mathbf{m}_P - \mathbf{m}_Q\|_2 = (\mathbb{E}[k_{PP} + k_{QQ} - 2k_{PQ}])^{1/2}$ | $\mathcal{O}(N^{-1/2})$ em qualquer dimensão $n$; estatística U fechada | Característica para kernel RBF; ideal em testes de duas amostras, plana para $d \gg \ell$ |

<!--en:2c5aefee-->
| **Wasserstein-1 ($W_1$)** | $\inf_{\gamma \in \Pi(P,Q)} \mathbb{E}_\gamma\|x-y\| = \sup_{\|g\|_{\textrm{Lip}}\le 1}(\mathbb{E}_P g - \mathbb{E}_Q g)$ | 1D: $\int |F_P - F_Q|\,dt$; $n$-D: taxa empírica $\mathcal{O}(N^{-1/n})$ | Inclinação unitária constante em toda distância $d$; base da WGAN |

<!--en:1defb0bb-->
| **Wasserstein-2 ($W_2$)** | $(\inf_{\gamma \in \Pi(P,Q)} \mathbb{E}_\gamma\|x-y\|^2)^{1/2}$ | Plano monótono único em 1D; distância gaussiana de Fréchet fechada | Penaliza caminhos cruzados; fundamenta avaliação FID e OT em flow matching |

<!--en:f5f6e816-->
| **OT entrópico de Sinkhorn** | $\min_{\gamma \in \Pi(\mathbf{p},\mathbf{q})} \langle \boldsymbol{\gamma}, \mathbf{C} \rangle + \varepsilon \langle \boldsymbol{\gamma}, \log \boldsymbol{\gamma} - \mathbf{1} \rangle$ | $\boldsymbol{\gamma}_\varepsilon = \textrm{diag}(\mathbf{a})e^{-\mathbf{C}/\varepsilon}\textrm{diag}(\mathbf{b})$; $\mathcal{O}(N^2)$ por passo | Transporte rápido e diferenciável em GPU; troca borramento ($\varepsilon$) por iterações |

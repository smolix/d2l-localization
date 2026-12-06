<!--en:7902ddfd-->
# Leitura Complementar

<!--en:e3a1d72f-->
Sete seções nos levaram da trajetória de um único ponto a um fluxo que transforma ruído em dados, passando por muitas perguntas sem parar. Qual integral estocástica descreve o ruído em um sistema físico? O que acontece com o adjunto quando o próprio modelo é uma EDE? Cada item abaixo retoma uma dessas perguntas e indica onde está sua resposta.

<!--en:25736441-->
A prática dos modelos de difusão pertence ao :numref:`chap_diffusion` e à sua leitura complementar (:numref:`sec_diffusion-further-reading`), de modo que um método tratado lá recebe apenas uma referência. O que resta é matemática. Leríamos três itens primeiro: integradores exponenciais, uma das razões pelas quais um amostrador de difusão funciona com poucos passos; fluxos de gradiente de Wasserstein, que dizem em que funcional uma densidade em difusão desce; e pontes de Schrödinger, a contraparte estocástica de um pareamento ótimo. Os demais respondem a perguntas que você pode ou não ter. Quem parar na :numref:`sec_mdl-flow-matching-transport` não perde nada do que o restante do livro utiliza.

<!--en:86e5b87a-->
## Solucionadores

<!--en:96f8e5b4-->
### Integradores Exponenciais

<!--en:85c914c1-->
A EDO de fluxo de probabilidade do processo VP com escore aprendido (:numref:`sec_mdl-score-based-generative-modeling`), $\dot{\mathbf x}=-\tfrac12\beta\,\mathbf x-\tfrac12\beta\,\mathbf s_{\boldsymbol\theta}(\mathbf x,t)$, é semilinear: um termo linear conhecido em forma fechada somado a uma parte aprendida. Um passo de Runge–Kutta discretiza ambos, de modo que o termo linear contribui para o erro e, pelo limite de estabilidade da :numref:`sec_mdl-stiffness-implicit`, limita seu passo, por mais suave que seja a parte aprendida. Isso é um desperdício, já que o termo linear pode ser resolvido exatamente. Um integrador exponencial trata a parte aprendida como a entrada de uma equação linear forçada (:numref:`subsec_mdl-ode-driven-linear`): a fórmula de variação de constantes transporta o estado pelo termo linear de forma exata, e apenas a integral da parte aprendida é aproximada.

<!--en:a0ad20ba-->
Mantenha a parte aprendida fixa ao longo do passo e o resultado será a retenção de ordem zero daquela subseção, tendo a saída da rede como entrada. O passo seria exato se essa saída não variasse, e é de primeira ordem porque ela varia. O capítulo já deu esse passo uma vez sem usar o nome: dividir por $\sqrt{\bar\alpha_t}$ na :numref:`sec_mdl-ddim-guidance` removeu o termo linear, e o DDIM mantém a previsão de ruído fixa ao longo de um salto. O DDIM é o integrador exponencial de primeira ordem.

<!--en:6ddb12f6-->
Os amostradores dessa família diferem em qual saída mantêm fixa (o escore, a previsão de ruído ou a previsão do ponto limpo) e em qual relógio operam. Métodos de ordem superior substituem a constante por um polinômio que passa por várias previsões. :citet:`Hochbruck.Ostermann.2010` apresentam um panorama da teoria. Os amostradores de difusão construídos sobre ela incluem o DEIS :cite:`Zhang.Chen.2023` e o DPM-Solver :cite:`Lu.Zhou.Bao.ea.2022`. O segundo é o tema do Exercício :exref:`ex_samplers-dpm-solver` da :numref:`sec_diffusion-samplers`, e seus sucessores estão listados na :numref:`sec_diffusion-further-reading`. Para uma EDE, a mesma ideia fornece o passo exponencial de Euler–Maruyama do Exercício :exref:`ex_mdl-sdes-exact-vp-discretization` da :numref:`sec_mdl-sdes`.

<!--en:c8d19ae2-->
### Integração Geométrica e Leapfrog

<!--en:a097bea8-->
Em um oscilador sem atrito, o método de Euler explícito ganha energia a cada passo e o método de Euler implícito perde energia; em uma execução longa, o primeiro escapa para o infinito e o segundo para em repouso. Um método de ordem superior apenas adia esse comportamento. A *integração geométrica* pede outra coisa de um método: que preserve uma estrutura do fluxo exato, siga ele o fluxo de perto ou não. Um método *simplético*, como o Euler simplético ou o leapfrog, preserva área no plano de posição e momento, tal como o fluxo exato (com mais coordenadas, a área torna-se um volume).

<!--en:3c680ab6-->
A análise regressiva de erro mostra então que um método desse tipo segue, a menos de um erro exponencialmente pequeno em $1/h$, o fluxo exato de uma energia ligeiramente diferente. Seu erro na energia verdadeira permanece, portanto, limitado por tempos muito longos, em vez de crescer com o horizonte. O Exercício :exref:`ex_mdl-odes-solvers-symplectic-euler` da :numref:`sec_mdl-euler-runge-kutta` encontra essa energia modificada para o Euler simplético no oscilador: suas curvas de nível são elipses próximas aos círculos da energia verdadeira. A descida de gradiente admite a mesma análise com uma perda no lugar da energia, e o termo que ela acrescenta à perda é o regularizador implícito de gradiente de :citet:`Barrett.Dherin.2021` (Exercício :exref:`ex_mdl-odes-solvers-implicit-gradient-regularization` da mesma seção). :citet:`Hairer.Lubich.Wanner.2006` desenvolvem a teoria.

<!--en:88e5e63d-->
O leapfrog é também o integrador interno do Monte Carlo hamiltoniano :cite:`Duane.Kennedy.Pendleton.ea.1987,Neal.2011`. Esse amostrador propõe um movimento distante simulando uma partícula sem atrito cuja energia potencial é o negativo da log-densidade da distribuição-alvo, aceitando-o ou rejeitando-o pela regra de Metropolis (:numref:`sec_mdl-bayes-mcmc`). O movimento pode ser aceito porque o erro de energia do leapfrog permanece limitado. E, como um passo de leapfrog é reversível e preserva volume, a regra compara duas energias e dispensa qualquer jacobiana.

<!--en:77bb31eb-->
## Modelos em Tempo Contínuo

<!--en:1902d89b-->
### Fluxos com Determinantes Baratos

<!--en:0bb35516-->
Fluxos normalizadores discretos restringem cada camada para que o determinante de sua jacobiana seja barato de calcular, e a :numref:`sec_mdl-continuous-normalizing-flows` mencionou a restrição usual, uma jacobiana triangular, sem explicar como uma camada a obtém. Uma camada de acoplamento :cite:`dinh2014nice,dinh2017density` mantém metade das coordenadas inalterada e translada e reescalona a outra metade por funções da primeira. Sua jacobiana é triangular, e a camada é invertida por uma subtração e uma divisão. Como uma única camada altera apenas metade do estado, várias são empilhadas, e as duas metades trocam de papel de uma camada para a seguinte.

<!--en:dbec08fc-->
Uma rede residual invertível :cite:`Behrmann.Grathwohl.Chen.ea.2019` impõe outra restrição. Um bloco residual é um passo de Euler (:numref:`sec_mdl-neural-odes`), e um ramo cuja constante de Lipschitz seja menor que um torna esse passo invertível, assim como ocorre com o fluxo de um campo lipschitziano (:numref:`subsec_mdl-ode-flow-map`). A jacobiana mantém sua forma geral, e seu log-determinante é estimado pela série de potências do Exercício :exref:`ex_mdl-odes-solvers-residual-logdet` da :numref:`sec_mdl-neural-odes-cnf`. :citet:`Papamakarios.Nalisnick.Rezende.ea.2021` revisam essas famílias e o que cada uma cede em troca.

<!--en:7b17430b-->
### Solucionadores Reversíveis e Fluxos Regularizados

<!--en:c4a80ee0-->
O método adjunto da :numref:`sec_mdl-adjoint-method` economiza memória reconstruindo os estados diretos no caminho de volta, e um fluxo contrativo amplifica o erro de arredondamento dessa reconstrução. A reconstrução tem um segundo erro, que não depende de contração. Um passo reverso do solucionador é próximo da inversa de um passo direto, mas não é exatamente essa inversa. Os estados recuperados na volta não são, portanto, os mesmos da ida, e o gradiente obtido não é o da computação efetivamente executada. Um solucionador reversível é construído para que cada passo possa ser desfeito algebricamente, eliminando esse segundo erro. O arredondamento continua sendo amplificado, de modo que, para um campo rígido, o salvamento de pontos intermediários (checkpointing) permanece a escolha mais segura; :citet:`Kidger.2022` (cap. 5) compara as duas abordagens.

<!--en:6153f544-->
Um fluxo treinado por verossimilhança não tem motivo para ser barato de integrar: a verossimilhança depende de onde cada ponto termina, não do caminho que percorreu. :citet:`Finlay.Jacobsen.Nurbekyan.ea.2020` penalizam, por isso, a energia cinética $\int\mathbb{E}\|\mathbf f_{\boldsymbol\theta}\|^2\,dt$ durante o treinamento. Entre dois extremos fixos, a trajetória retilínea com velocidade escalar constante tem a menor energia cinética; logo, a penalidade endireita as trajetórias, e um solucionador percorre uma trajetória reta em poucos passos. O flow matching busca o mesmo objetivo por meio de seus alvos retilíneos de regressão e do pareamento entre ruído e dados (:numref:`sec_mdl-ot-connection`).

<!--en:b9a0c8c8-->
### Equações Diferenciais Latentes e Controladas

<!--en:2a366507-->
Os modelos deste capítulo mapeiam um estado inicial em um estado final. Uma série temporal, como o prontuário de um paciente, chega em instantes irregulares, e um modelo para ela deve incorporar cada observação à medida que surge. Uma EDO latente :cite:`Rubanova.Chen.Duvenaud.2019` realiza metade disso: codifica as observações em um único estado inicial e decodifica a trajetória em qualquer conjunto de instantes, de modo que uma observação recebida depois não pode alterar o curso.

<!--en:91cbfb6c-->
Uma equação diferencial controlada neural :cite:`Kidger.Morrill.Foster.ea.2020` permite que cada observação atue. Ela conduz o estado pela própria trajetória interpolada dos dados $\mathbf X_t$, $d\mathbf z=\mathbf f_{\boldsymbol\theta}(\mathbf z)\,d\mathbf X_t$, com $\mathbf f_{\boldsymbol\theta}$ matricial. A equação tem a forma de uma EDE com os dados no lugar da trajetória browniana, mas a trajetória interpolada é suave, de modo que a integral é a integral ordinária. Seu passo de Euler, $\mathbf z_{n+1}=\mathbf z_n+\mathbf f_{\boldsymbol\theta}(\mathbf z_n)(\mathbf X_{n+1}-\mathbf X_n)$, é uma rede recorrente que lê os incrementos dos dados.

<!--en:5a42a7b9-->
### Transformers como Partículas Interagentes

<!--en:80d6cc3a-->
Uma rede residual move um único estado por passos de Euler (:numref:`sec_mdl-neural-odes`). Um transformer move todos os tokens de uma sequência simultaneamente, e a atenção faz a velocidade de cada token depender de onde os outros estão. Os tokens são partículas que interagem. :citet:`Geshkovski.Letrouit.Polyanskiy.ea.2023` estudam esse sistema em um modelo idealizado, no qual a normalização por camada mantém cada token na esfera unitária, e mostram que os tokens se reúnem em agrupamentos à medida que a profundidade cresce. A única diferença em relação ao capítulo é que o campo depende da densidade que ele próprio move, de modo que a equação da continuidade deixa de ser linear na densidade.

<!--en:1842496b-->
## Ruído

<!--en:30de2a42-->
### Fluxos de Gradiente de Wasserstein

<!--en:e36d2003-->
Um ponto em um fluxo de gradiente desce sua perda (:numref:`sec_mdl-gd-as-solver`). A densidade de uma difusão também se move deterministicamente, segundo a equação de Fokker–Planck. Ela desce alguma grandeza? Sim, quando a deriva é um gradiente, $\mathbf f=-\nabla V$, e $g$ é constante. Nesse caso, a densidade desce a energia livre $\mathcal F(p)=\int Vp\,d\mathbf x+\tfrac{g^2}2\int p\log p\,d\mathbf x$. O primeiro termo é a energia potencial média, mínima quando toda a massa se concentra no fundo de $V$. O segundo é o negativo da entropia, mínimo quando a massa se espalha. A deriva favorece o primeiro e o ruído favorece o segundo, e os dois se equilibram na densidade estacionária, proporcional a $e^{-2V/g^2}$.

<!--en:ae635dea-->
A descida mais íngreme depende de como a distância é medida, e aqui a distância entre duas densidades precisa ser a distância de Wasserstein-2, que mede o custo de transportar uma na outra. O passo de Euler implícito da :numref:`sec_mdl-gd-as-solver` mostra onde a distância entra: para uma perda convexa, ele minimiza $\mathcal L(\mathbf x)+\tfrac1{2\eta}\|\mathbf x-\mathbf x_k\|^2$. O esquema JKO :cite:`Jordan.Kinderlehrer.Otto.1998` é exatamente esse passo com densidades no lugar de pontos e o custo de transporte no lugar da distância quadrática, $p_{k+1}=\arg\min_p\,\mathcal F(p)+\tfrac1{2\eta}W_2^2(p,p_k)$. Quando $\eta\to0$, seus passos convergem para a solução da equação de Fokker–Planck.

<!--en:b007d2c8-->
A dinâmica de Langevin é o caso essencial a guardar. Sua deriva é metade do escore de sua distribuição-alvo e seu ruído tem $g=1$ (:numref:`sec_mdl-langevin-sampling`). Escreva $p_\infty$ para o alvo, reservando $p$ para a densidade da nuvem. Então $V=-\tfrac12\log p_\infty$, e a energia livre é $\tfrac12D_{\textrm{KL}}(p\,\|\,p_\infty)$. Uma nuvem de partículas de Langevin executa descida de gradiente em sua divergência KL até o alvo, com distância medida por transporte. É por isso que o transporte, da equação da continuidade a Benamou–Brenier :cite:`Benamou.Brenier.2000`, reaparece continuamente ao longo do capítulo.

<!--en:00509409-->
### Ruído Físico e o Teorema de Wong–Zakai

<!--en:ce3236a7-->
A :numref:`sec_mdl-ito-integral` define a integral de Itô pela extremidade esquerda e observa que a regra do ponto médio, que define a integral de Stratonovich, preserva a regra da cadeia ordinária. Qual das duas descreve um sistema físico? O ruído em um sistema físico não é uma trajetória browniana: tem memória curta e trajetória suave, e para uma trajetória suave existe apenas uma integral, a ordinária. :citet:`Wong.Zakai.1965` demonstraram que, quando tais trajetórias se aproximam de uma trajetória browniana, as soluções das equações ordinárias convergem para a solução de Stratonovich. Em uma dimensão, a leitura de Stratonovich de $dX=f\,dt+g\,dW$ equivale à equação de Itô com deriva $f+\tfrac12g\,\partial_xg$.

<!--en:c76997b9-->
As duas leituras coincidem para o ruído aditivo dos modelos de difusão. Para ruído multiplicativo, elas diferem, e o teorema indica como escolher. Uma equação que idealiza ruído físico suave deve ser lida no sentido de Stratonovich. Um modelo construído em tempo discreto, cujo coeficiente não enxerga o incremento que multiplica, é lido no sentido de Itô, e um passo da descida de gradiente estocástica é desse tipo.

<!--en:5ec6a72e-->
### Descida de Gradiente Estocástica como uma EDE

<!--en:980ad8bf-->
A descida de gradiente é o Euler explícito aplicado ao fluxo de gradiente (:numref:`sec_mdl-gd-as-solver`). De qual equação contínua a descida de gradiente estocástica é a discretização? Um gradiente de minilote é o gradiente completo somado a ruído, com covariância $\boldsymbol\Sigma$ que diminui como $1/B$ com o tamanho do lote $B$. :citet:`Li.Tai.E.2017` propõem a EDE $d\boldsymbol\theta=-\nabla\mathcal L\,dt+\sqrt{\eta}\,\boldsymbol\Sigma^{1/2}d\mathbf W$. Tome um passo de Euler–Maruyama de tamanho $\eta$: ele multiplica o coeficiente de ruído por mais um fator $\sqrt\eta$, e o resultado é um passo da descida de gradiente estocástica com taxa de aprendizado $\eta$.

<!--en:8af7bb48-->
A taxa de aprendizado aparece, portanto, duas vezes: como o tamanho do passo e dentro do ruído. Quando $\boldsymbol\Sigma$ é o mesmo múltiplo $c\,\mathbf I$ da identidade em toda parte, a energia livre acima se aplica com $V=\mathcal L$ e $g^2=\eta c$, ponderando a entropia contra a perda. Nesse sentido, a taxa de aprendizado atua como uma temperatura. Em uma perda quadrática, os iterados se acomodam na gaussiana estacionária de um processo OU (:numref:`sec_mdl-ornstein-uhlenbeck`), cuja variância cresce com a razão $\eta/B$. :citet:`Mandt.Hoffman.Blei.2017` usam isso para executar a descida de gradiente estocástica como um amostrador aproximado da distribuição a posteriori. O modelo exige taxas de aprendizado pequenas e ruído de gradiente aproximadamente gaussiano, e ambas as hipóteses podem falhar na prática.

<!--en:a5f93a21-->
### EDEs Neurais

<!--en:e056f93e-->
O que acontece com o adjunto quando o modelo aprendido é ele próprio uma EDE, com deriva aprendida e amplitude de ruído aprendida $g$? Ele se torna uma EDE reversa conduzida pela mesma trajetória browniana, que precisa ser armazenada ou regenerada a partir de sua semente aleatória :cite:`Li.Wong.Chen.ea.2020`. A perda também muda. Como a saída de um modelo desse tipo é aleatória, não se pode comparar um único ponto final com um único alvo. O sinal de treinamento passa a ser uma divergência entre as leis de trajetórias inteiras, ou um discriminador que as compara :cite:`Kidger.2022`.

<!--en:b376600f-->
O teorema de Girsanov :cite:`Oksendal.2003` fornece essa divergência em forma fechada para dois processos com o mesmo $g$ e derivas $\mathbf f$ e $\mathbf f'$. A divergência KL entre suas leis de trajetórias é a divergência KL entre suas leis iniciais somada a $\tfrac12\int\mathbb{E}\|\mathbf f-\mathbf f'\|^2/g^2\,dt$, com a esperança tomada sobre as trajetórias do primeiro processo. A condição sobre $g$ não pode ser descartada: dois processos com valores distintos de $g$ podem ser distinguidos a partir de uma única trajetória, por sua variação quadrática (:numref:`sec_mdl-quadratic-variation`), e a divergência KL entre suas leis de trajetórias é infinita.

<!--en:68bbb405-->
As leis dos pontos finais não podem diferir mais do que as leis das trajetórias, pela desigualdade de processamento de dados da :numref:`subsec_mdl-f-div-data-processing`. Aplicada às derivas reversas exata e aprendida de um modelo de difusão, a fórmula de Girsanov fornece, portanto, o limite de verossimilhança que o Exercício :exref:`ex_mdl-score-matching-diffusion-flow-likelihood-bound` da :numref:`sec_mdl-score-matching-diffusion-flow` deduz sem leis de trajetórias.

<!--en:88b03294-->
## Geradores Aprendidos

<!--en:08b536d0-->
A maior parte do que segue este capítulo nessa direção é ensinada no :numref:`chap_diffusion`. Alvos de previsão, ponderações de perda e cronogramas estão na :numref:`sec_diffusion-design-space`, onde o logaritmo da razão sinal-ruído, $-2\log\bar\sigma_t$ na notação da :numref:`sec_mdl-ddim-guidance`, ordena as escolhas :cite:`Kingma.Salimans.Poole.ea.2021`. A geração em um ou poucos passos está na :numref:`sec_diffusion-few-step`. Quatro tópicos permanecem além de ambos os capítulos.

<!--en:941c0c9a-->
### Score Matching Fatiado

<!--en:b796e83f-->
A :numref:`sec_mdl-score-matching` deixou de lado o score matching implícito pelo custo de seu traço e mencionou uma saída que não seguiu: a estimativa de Hutchinson, um produto vetor–jacobiana por direção aleatória. Treinado com essa estimativa, o método chama-se score matching fatiado (sliced score matching) :cite:`Song.Garg.Shi.ea.2019`. Ele aprende o escore dos próprios dados, sem nível de ruído a escolher. Um modelo de difusão não tira proveito dessa vantagem: ele precisa dos escores dos dados ruidosos em todos os níveis, e o score matching por remoção de ruído entrega esses escores sem traço algum, razão pela qual se tornou o padrão.

<!--en:dd71487c-->
### Erro de Escore e Erro de Amostragem

<!--en:c5634f2d-->
Quase todos os amostradores do capítulo operaram com um escore exato, mas um escore treinado não é exato em parte alguma. Quão bom ele precisa ser? Bom em média, e nada além disso. :citet:`Chen.Chewi.Li.ea.2023` delimitam a variação total entre os dados e a saída da EDE reversa discretizada por uma soma de três termos, e o capítulo já encontrou cada um deles separadamente. A distância de $p_T$ até a gaussiana na qual o amostrador começa decai como $e^{-T}$, e o erro de discretização cresce com a dimensão e diminui com o passo; a :numref:`sec_mdl-time-reversal` mediu ambos. O terceiro termo é a raiz do erro quadrático médio do escore sob os dados ruidosos, exatamente o que uma perda de remoção de ruído mede acima de seu piso. O teorema afirma que nada mais entra, exigindo muito pouco: segundo momento finito dos dados e escores lipschitzianos das densidades ruidosas. Não se exige moda única, de modo que as duas modas que derrotaram a dinâmica de Langevin na :numref:`sec_mdl-langevin-sampling` estão cobertas.

<!--en:77190567-->
### Pontes de Schrödinger e Transporte Entrópico

<!--en:14cbdb7b-->
Em 1931, Schrödinger formulou uma pergunta sobre partículas. Uma nuvem que se difunde livremente é observada em uma forma agora e em outra forma, improvável, mais tarde: qual é a maneira mais provável pela qual ela chegou lá? Para uma grande nuvem de partículas independentes, a probabilidade de observar a nuvem seguir alguma outra lei de trajetórias cai exponencialmente, a uma taxa dada pela divergência KL dessa lei em relação à difusão livre. A resposta é, portanto, a lei de trajetórias mais próxima da difusão livre em divergência KL entre aquelas que têm as duas marginais dadas. Ela é chamada de *ponte de Schrödinger*.

<!--en:636411c2-->
Coloque a ponte ao lado do pareamento por minilotes da :numref:`sec_mdl-ot-connection`. Aquele pareamento é uma atribuição exata em cada lote, e o gerador que ele treina é uma EDO. A ponte pareia suas duas extremidades pelo plano do transporte ótimo regularizado por entropia, calculado pelas iterações de Sinkhorn da :numref:`subsec_mdl-sinkhorn` :cite:`Cuturi.2013,Peyre.Cuturi.2019`, e seu gerador é uma EDE. Quando o ruído da difusão livre diminui, o plano tende a um plano ótimo.

<!--en:309ef511-->
Comparada a um modelo de difusão, a ponte é o problema mais difícil. Um modelo de difusão fixa seu processo direto, aprende apenas o reverso e atinge sua distribuição a priori apenas aproximadamente. A ponte conecta duas leis dadas em tempo finito, de modo que ambas as direções precisam ser aprendidas. :citet:`DeBortoli.Thornton.Heng.ea.2021` ajustam difusões direta e reversa alternadamente, e a primeira rodada dessa alternância coincide com o treinamento de um modelo de difusão. :citet:`Albergo.Boffi.VandenEijnden.2023` chegam aos dois tipos de gerador, EDO e EDE, sem resolver um problema de ponte. Tome amostras $\mathbf x_0$ e $\mathbf x_1$ de quaisquer duas distribuições e uma gaussiana independente $\mathbf w$. A trajetória $a_t\mathbf x_0+b_t\mathbf x_1+c_t\mathbf w$, com $c_t$ nulo em ambas as extremidades, tem marginais que uma EDO ou uma família de EDEs pode gerar (Exercício :exref:`ex_mdl-score-matching-diffusion-flow-stochastic-interpolants` da :numref:`sec_mdl-flow-matching-transport`).

<!--en:ea666aec-->
### Acoplamentos Retilíneos e Acoplamentos Ótimos

<!--en:c1e1db73-->
Um pareamento deixado inalterado pelo reflow possui trajetórias retas que não se cruzam, mas em mais de uma dimensão ele não precisa ser ótimo. O exemplo da :numref:`sec_mdl-ot-connection` pareia cada ponto de uma nuvem gaussiana com sua rotação de um quarto de volta. Os segmentos nunca se cruzam e custam $4$ onde $W_2^2=0$. O que esse pareamento tem e um pareamento ótimo não tem é rotação. O campo de velocidades de um fluxo ótimo é um gradiente :cite:`Benamou.Brenier.2000`, e um campo que gira uma nuvem em torno da origem não é.

<!--en:9c6d535b-->
:citet:`Liu.2022` restringe, por isso, o campo de velocidades a um gradiente $\nabla\phi_t$ e argumenta que os pareamentos deixados inalterados por esse reflow restrito são os ótimos. A afirmação exige mais hipóteses do que assume. :citet:`Hertrich.Chambolle.Delon.2025` a demonstram quando a nuvem em trânsito cobre todo o espaço em todo instante e apresentam contraexemplos nos quais a nuvem consiste em partes separadas. Assim, a restrição não encerra a pergunta deixada pela :numref:`sec_mdl-ot-connection`: como encontrar um pareamento ótimo apenas por treinamento.

<!--en:77fc72da-->
## Recursos Gerais sobre Dinâmica e Fluxos Generativos

<!--en:d87a6a53-->
Um aviso antes de abrir as referências abaixo: as notas de aula e o curso do MIT, o guia de flow matching e os dois artigos de flow matching fazem o tempo correr do ruído em $0$ para os dados em $1$, ao passo que este capítulo faz o tempo correr no sentido oposto (:numref:`fig_mdl-dyn-time-conventions`).

<!--en:cd0bff15-->
**Livros e notas de aula**

<!--en:89d51682-->
- [Nonlinear Dynamics and Chaos — Steven Strogatz](https://www.stevenstrogatz.com/books/nonlinear-dynamics-and-chaos-with-applications-to-physics-biology-chemistry-and-engineering): uma introdução geométrica a fluxos, pontos fixos e sua estabilidade, cobrindo o material da :numref:`sec_mdl-odes-solvers`.

<!--en:a70411fb-->
- [On Neural Differential Equations — Patrick Kidger (2022)](https://arxiv.org/abs/2202.02435): tratamento em extensão de livro sobre EDOs neurais e equações diferenciais controladas e estocásticas, com o aparato adjunto da :numref:`sec_mdl-neural-odes-cnf` exposto por completo e orientações para escolher entre os solucionadores da :numref:`sec_mdl-euler-runge-kutta`.

<!--en:5157c74d-->
- [Applied Stochastic Differential Equations — Särkkä & Solin](https://users.aalto.fi/~asolin/sde-book/sde-book.pdf): exposição voltada a aplicações sobre cálculo de Itô, EDEs e equação de Fokker–Planck para a :numref:`sec_mdl-sdes` e para a :numref:`sec_mdl-fokker-planck-probability-flow`; os autores disponibilizam o PDF completo.

<!--en:bdd1055b-->
- [Stochastic Differential Equations: An Introduction with Applications — Bernt Øksendal](https://link.springer.com/book/10.1007/978-3-642-14394-6): referência rigorosa sobre movimento browniano, integral de Itô e teoria de existência, na base da :numref:`sec_mdl-sdes`.

<!--en:cc2b7925-->
- [Numerical Solution of Stochastic Differential Equations — Kloeden & Platen](https://link.springer.com/book/10.1007/978-3-662-12616-5): referência clássica sobre os esquemas de Euler–Maruyama, Milstein e ordens superiores, bem como suas ordens forte e fraca, para a parte de simulação da :numref:`sec_mdl-sdes`.

<!--en:21d945a4-->
- [An Introduction to Flow Matching and Diffusion Models (MIT 6.S184 lecture notes) — Holderrieth & Erives](https://diffusion.csail.mit.edu/docs/lecture-notes.pdf): notas autocontidas que deduzem modelos de difusão e flow matching a partir de EDEs e da equação da continuidade, complementares à :numref:`sec_mdl-score-matching-diffusion-flow` e à :numref:`sec_mdl-flow-matching-transport`.

<!--en:e59c5bd6-->
**Cursos e tutoriais**

<!--en:296e4fea-->
- [MIT 6.S184: Generative AI with Stochastic Differential Equations](https://diffusion.csail.mit.edu/): aulas, slides e laboratórios que constroem um modelo de difusão a partir dos primeiros princípios, seguindo o percurso da :numref:`sec_mdl-fokker-planck-probability-flow` até a :numref:`sec_mdl-flow-matching-transport`; sob licença aberta.

<!--en:d927865f-->
- [Understanding Diffusion Models: A Unified Perspective — Calvin Luo (2022)](https://arxiv.org/abs/2208.11970): deduz lado a lado as visões variacional e baseada em escore da difusão, para a :numref:`sec_mdl-score-matching-diffusion-flow`.

<!--en:594ec7b6-->
- [Flow Matching Guide and Code — Lipman et al. (2024)](https://arxiv.org/abs/2412.06264): referência detalhada sobre flow matching para a :numref:`sec_mdl-flow-matching-transport`, acompanhada da biblioteca PyTorch [`facebookresearch/flow_matching`](https://github.com/facebookresearch/flow_matching).

<!--en:d63f4e40-->
**Artigos fundamentais**

<!--en:c066a683-->
- [Neural Ordinary Differential Equations — Chen et al. (NeurIPS 2018)](https://arxiv.org/abs/1806.07366): parametriza a dinâmica de uma rede como uma EDO e a treina pelo método adjunto, como na :numref:`sec_mdl-neural-odes-cnf`.

<!--en:813c7ef8-->
- [Generative Modeling by Estimating Gradients of the Data Distribution — Song & Ermon (NeurIPS 2019)](https://arxiv.org/abs/1907.05600): geração baseada em escore com score matching por remoção de ruído e amostragem de Langevin recozida, para a :numref:`sec_mdl-score-matching-diffusion-flow`.

<!--en:2265ceb8-->
- [Denoising Diffusion Probabilistic Models — Ho, Jain & Abbeel (NeurIPS 2020)](https://arxiv.org/abs/2006.11239): a formulação em tempo discreto do DDPM que a :numref:`sec_mdl-score-matching-diffusion-flow` interpreta como uma EDE discretizada.

<!--en:cdc87fc5-->
- [Score-Based Generative Modeling through SDEs — Song et al. (ICLR 2021)](https://arxiv.org/abs/2011.13456): unifica score matching e difusão como EDEs direta e reversa e introduz a EDO de fluxo de probabilidade da :numref:`sec_mdl-fokker-planck-probability-flow`.

<!--en:30f50e8f-->
- [Denoising Diffusion Implicit Models — Song, Meng & Ermon (ICLR 2021)](https://arxiv.org/abs/2010.02502): o amostrador determinístico da :numref:`sec_mdl-score-matching-diffusion-flow`, que reutiliza um DDPM treinado com menos passos.

<!--en:4f139db9-->
- [Flow Matching for Generative Modeling — Lipman et al. (ICLR 2023)](https://arxiv.org/abs/2210.02747): treinamento livre de simulação de fluxos contínuos por regressão de campos vetoriais condicionais, o método da :numref:`sec_mdl-flow-matching-transport`.

<!--en:b2ee27b6-->
- [Flow Straight and Fast: Rectified Flow — Liu, Gong & Liu (ICLR 2023)](https://arxiv.org/abs/2209.03003): trajetórias retilíneas de interpolação e reflow para amostragem em poucos passos, para a :numref:`sec_mdl-flow-matching-transport`.

<!--en:959bee44-->
**Blogs e explicações visuais**

<!--en:47132f47-->
- [Generative Modeling by Estimating Gradients of the Data Distribution — Yang Song](https://yang-song.net/blog/2021/score/): roteiro do próprio autor conectando score matching, dinâmica de Langevin e a visão por EDEs da :numref:`sec_mdl-score-matching-diffusion-flow`, com figuras.

<!--en:15e13d3e-->
- [What are Diffusion Models? — Lilian Weng](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/): panorama de difusão do DDPM às EDEs de escore e à orientação, atualizado até 2024, para a :numref:`sec_mdl-score-matching-diffusion-flow`.

<!--en:de445ead-->
- [Perspectives on Diffusion — Sander Dieleman](https://sander.ai/2023/07/20/perspectives.html): mostra como um modelo de difusão é ao mesmo tempo um removedor de ruído, um estimador de escore, um solucionador de EDE reversa e um fluxo, compondo o dicionário da :numref:`sec_mdl-score-velocity-dictionary`.

<!--en:b5b5d4a7-->
- [The Annotated Diffusion Model — Hugging Face](https://huggingface.co/blog/annotated-diffusion): implementação linha a linha do DDPM em PyTorch que conecta a matemática da :numref:`sec_mdl-score-matching-diffusion-flow` a código executável.

<!--en:48a210aa-->
[Discussões](https://d2l.discourse.group/t/36870)

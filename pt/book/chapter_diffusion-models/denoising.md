<!--en:a8bb76ca-->
# Remoção de Ruído e o Escore

<!--en:75d7c82e-->
Uma rede treinada por erro quadrático aprende a esperança condicional de seu alvo dada sua entrada (:numref:`sec_gan_beyond`). Quando corrompemos um ponto limpo dos dados $\mathbf{x}_0 \sim p$ com ruído gaussiano isotrópico $\sigma \boldsymbol\epsilon$ para formar $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma \boldsymbol\epsilon$, o removedor de ruído ótimo em mínimos quadrados é, portanto, a média a posteriori $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$. Pela *fórmula de Tweedie* :cite:`Robbins.1956,Miyasawa.1961,Efron.2011`, essa média a posteriori é diretamente determinada pelo gradiente da log-densidade dos dados ruidosos, $\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$, conhecido como a função *escore*. Além disso, :citet:`Vincent.2011` mostrou que ajustar uma rede por regressão ao escore do kernel gaussiano de perturbação recupera $\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$ sem exigir acesso à densidade de dados subjacente $p$.

<!--en:15fee751-->
Aprender o escore em vez da própria densidade contorna a constante de normalização intratável exigida pelos modelos baseados em energia, ao mesmo tempo que fornece o campo vetorial necessário para gerar amostras via MCMC baseado em gradiente, como a dinâmica de Langevin. Nesta seção, introduzimos primeiro uma mistura gaussiana bidimensional na qual a densidade, o escore e a média a posteriori são exatos em todo nível de ruído. Usamos esse problema de referência para verificar a fórmula de Tweedie, examinar por que um modelo de escore treinado em um único nível de ruído $\sigma$ não consegue resolver simultaneamente a estrutura local das modas e os pesos globais das modas e, por fim, aplicar a remoção de ruído em nível único a imagens do Fashion-MNIST.

<!--en:5a419206-->
## O Exemplo Recorrente

<!--en:d04fb858-->
Queremos uma distribuição na qual toda quantidade do capítulo seja exata em qualquer nível de ruído, de modo que cada campo aprendido e cada amostrador possam ser confrontados com o valor verdadeiro. Uma mistura de gaussianas no plano cumpre esse papel. A nossa possui três componentes com médias $(-2.5, -1.5)$, $(2.5, -1.5)$ e $(0, 2.5)$, pesos de mistura $\pi_k = 0.5, 0.3, 0.2$ e um desvio padrão comum $s = 0.5$ por coordenada. As modas estão bem afastadas em comparação com sua largura, de modo que a densidade apresenta vales profundos entre elas, e os pesos desiguais oferecem algo concreto para um amostrador errar.

<!--en:372928da-->
O *escore* de uma densidade $p$ é o gradiente de seu logaritmo, $\nabla \log p(\mathbf{x})$, um campo vetorial que aponta na direção em que a densidade cresce mais rapidamente. Para a mistura $p(\mathbf{x}) = \sum_k \pi_k\, \mathcal{N}(\mathbf{x}; \boldsymbol\mu_k, s^2\mathbf{I})$, ele assume a forma

<!--en:f139bcdd-->
Cada componente puxa o ponto em direção à sua própria média, e esses puxões são ponderados pelas *responsabilidades* $r_k(\mathbf{x})$, as probabilidades a posteriori de que $\mathbf{x}$ tenha sido sorteado da componente $k$ (:numref:`fig_diffusion-score-field`). Os pesos $\pi_k$ entram apenas por meio das responsabilidades. Perto de uma moda, uma das responsabilidades fica próxima de um quaisquer que sejam os pesos, de modo que os pesos só alteram o escore nos vales, onde há poucos pontos. A observação parece inofensiva, mas decidirá o que um modelo de escore consegue aprender.

<!--en:5cf19119-->
![O escore é o gradiente da log-densidade. Esquerda: uma densidade bimodal em uma dimensão (topo) e seu escore (base), nulo em ambas as modas e no vale entre elas. Direita: o exemplo recorrente, com sua densidade em curvas de nível sombreadas e seu campo de escore como setas apontando para as modas (comprimentos das setas cortados).](../img/mdl-diffusion-score-field.svg)

<!--en:2642f573-->
O ruído mantém uma mistura de gaussianas como uma mistura de gaussianas. Somar ruído gaussiano de desvio padrão $\sigma$ a um sorteio acrescenta $\sigma^2$ à variância de cada componente, de modo que $s^2$ passa a $s^2 + \sigma^2$, e a densidade, o escore e a média a posteriori têm formas fechadas em todo nível de ruído. A classe abaixo avalia os três; seu argumento `alpha`, um fator de escala sobre o ponto limpo, permanece igual a um até a próxima seção.

<!--en:deb00be0-->
Ao longo de todo o capítulo, os amostradores nessa mistura são avaliados pelos mesmos critérios: a log-verossimilhança negativa média de seus pontos sob a densidade verdadeira e três números calculados por `summary`. Os *pesos das modas* contam cada ponto na média mais próxima. Os *desgarrados* (strays) são a fração de pontos a uma distância maior que $3s = 1.5$ de todas as médias. A *dispersão* é a distância quadrática média dos pontos restantes até sua média mais próxima; como ela ignora os desgarrados, nunca pode ultrapassar $(3s)^2 = 2.25$, e um amostrador largo demais manifesta-se principalmente como excesso de desgarrados.

<!--en:9a67eaa1-->
Para comparar nuvens de pontos 2D visualmente ao lado desses resumos numéricos,
`scatter_panels` traça um ou mais conjuntos de amostras lado a lado em eixos compartilhados
(sobrepondo opcionalmente um conjunto de dados de referência `data` em cinza-claro):

<!--en:b01a27a7-->
O que um amostrador perfeito deve imprimir? Os pesos $0.5$, $0.3$ e $0.2$, a menos do ruído amostral. Em duas dimensões, a distância quadrática de um sorteio gaussiano até sua média segue uma distribuição exponencial de média $2s^2 = 0.5$, de modo que uma fração $e^{-(3s)^2/(2s^2)} = e^{-4.5} \approx 1\%$ dos pontos fica desgarrada, e a dispersão dos demais fica um pouco abaixo de $0.5$. Verificamos isso em 2000 sorteios, que formam o conjunto de treinamento dos experimentos bidimensionais desta seção.

<!--en:866ab11a-->
Os sorteios imprimem exatamente o que previmos. Esses são os valores que todo amostrador nessa mistura procura atingir. A log-verossimilhança negativa merece uma ressalva. Cerca de $2.5$ nats por ponto é a entropia da mistura: nenhum modelo de densidade pontua dados novos abaixo disso em média, e os pontos de um amostrador correto pontuam cerca desse valor sob $p$. Para um amostrador, trata-se de um alvo, e não de um limite a superar: pontos aglomerados nas modas pontuam menos, e pontos nos vales pontuam mais.

<!--en:7c167b7d-->
## O Removedor de Ruído Ótimo

<!--en:97ee1d18-->
A regressão apresentada na abertura tem dois alvos naturais: o ponto limpo e um vetor que aponta para ele. A identidade que conecta seus minimizadores é o resultado mais importante desta seção.

<!--en:c64fb05a-->
### Ruído e o Alvo da Regressão

<!--en:8ceacdf9-->
Escolha um nível de ruído $\sigma > 0$, sorteie um ponto limpo $\mathbf{x}_0 \sim p$ e ruído gaussiano padrão $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, e forme o ponto ruidoso $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma \boldsymbol\epsilon$. Sua densidade $p_\sigma$ é a densidade dos dados borrada por uma gaussiana de largura $\sigma$, positiva e suave em toda parte mesmo quando $p$ não o é. Um removedor de ruído $D$ é treinado para minimizar $\mathbb{E}\|D(\tilde{\mathbf{x}}) - \mathbf{x}_0\|^2$. O erro quadrático é minimizado pela média condicional do alvo dada a entrada, fato lembrado no início desta seção (:numref:`sec_gan_beyond`), de modo que o removedor de ruído ótimo é a *média a posteriori* $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$: a média dos pontos limpos que poderiam ter gerado $\tilde{\mathbf{x}}$, cada um ponderado pela verossimilhança de tê-lo produzido.

<!--en:27ec3d73-->
A mesma regressão pode mirar um alvo diferente. Dado o ponto limpo, o ponto ruidoso é gaussiano em torno dele, e o escore dessa densidade condicional é

<!--en:01bd9008-->
um vetor que aponta do ponto ruidoso de volta ao ponto limpo. O *denoising score matching* ajusta um campo vetorial $\mathbf{s}_{\boldsymbol\theta}$ a esse alvo por regressão :cite:`Vincent.2011`:

<!--en:d6e52403-->
O minimizador é novamente uma média condicional, agora do escore condicional, e o teorema de Vincent o identifica: *o escore dos dados ruidosos é a média a posteriori do escore condicional*,

<!--en:55cd4860-->
A demonstração ocupa duas linhas da regra de Bayes. A densidade ruidosa é a densidade limpa borrada pelo ruído, $p_\sigma(\tilde{\mathbf{x}}) = \int p(\mathbf{x}_0)\, p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0)\, d\mathbf{x}_0$. Diferencie sob o sinal de integral, escreva o gradiente do kernel como o produto do kernel pelo gradiente de seu logaritmo e divida por $p_\sigma(\tilde{\mathbf{x}})$:

<!--en:88f14be5-->
A fração é a regra de Bayes para a distribuição a posteriori $p(\mathbf{x}_0 \mid \tilde{\mathbf{x}})$, de modo que o lado direito é a média a posteriori do escore condicional, que é a :eqref:`eq_diffusion-posterior-mean-score`. Nada nessas duas linhas usou o fato de o ruído ser gaussiano; as condições sob as quais o gradiente pode passar para dentro da integral encontram-se na :numref:`sec_mdl-denoising-score-matching`.

<!--en:f74c7fc4-->
A regressão sobre alvos por par ajusta, portanto, o escore de $p_\sigma$, que nunca chegamos a escrever explicitamente. É por essa razão que este capítulo consegue treinar geradores por regressão: não sabemos avaliar o escore dos dados, mas sabemos avaliar o escore do ruído que nós mesmos adicionamos.

<!--en:bc53a216-->
### A Fórmula de Tweedie

<!--en:40d693bf-->
As duas regressões, sobre o ponto limpo e sobre $-\boldsymbol\epsilon/\sigma$, têm alvos relacionados pela transformação $\mathbf{x}_0 \mapsto (\mathbf{x}_0 - \tilde{\mathbf{x}})/\sigma^2$, que é afim uma vez fixado $\tilde{\mathbf{x}}$; por isso, seus minimizadores — duas médias condicionais — relacionam-se pela mesma transformação. Isolando a média a posteriori, obtemos a *fórmula de Tweedie* :cite:`Efron.2011`,

<!--en:701440a2-->
O melhor removedor de ruído dá um passo de tamanho $\sigma^2$ na direção do escore da densidade ruidosa (:numref:`fig_mdl-dyn-tweedie`). Um removedor de ruído, um escore e um preditor de ruído são, portanto, três maneiras de escrever uma mesma média a posteriori:

<!--en:8f3284ac-->
Uma rede treinada para prever qualquer um dos três fornece imediatamente os outros dois.

<!--en:5bfb0b69-->
O caso mais simples mostra o que esse passo faz. Sejam os dados gaussianos, $\mathcal{N}(\boldsymbol\mu, v\mathbf{I})$. Então $p_\sigma = \mathcal{N}(\boldsymbol\mu, (v + \sigma^2)\mathbf{I})$ tem escore $-(\tilde{\mathbf{x}} - \boldsymbol\mu)/(v + \sigma^2)$, e a fórmula de Tweedie produz

<!--en:b9a9329e-->
O removedor de ruído encolhe o deslocamento ruidoso em relação à média pelo fator $v/(v + \sigma^2)$, e a variância a posteriori por coordenada vale $v\sigma^2/(v + \sigma^2)$. Com $v = s^2 = 0.25$ e $\sigma = 0.3$, o fator é $0.74$, e o erro quadrático por coordenada cai de $\sigma^2 = 0.09$ para $0.066$. Longe dos vales, a média a posteriori do exemplo recorrente reduz-se a esse encolhimento em direção à média mais próxima, de modo que, somando as duas coordenadas de um ponto, a remoção de ruído deve baixar o erro quadrático de $0.18$ para cerca de $0.13$.

<!--en:c2060065-->
### Um Escore Treinado

<!--en:9935cb26-->
Um escore aprendido alcança esse melhor removedor de ruído? Para descobrir, precisamos de uma rede, e o capítulo utiliza um único MLP pequeno em todos os seus experimentos bidimensionais. Além do ponto, ele lê senos e cossenos do nível de ruído (e, da próxima seção em diante, de um instante $t \in [0, 1]$ ao longo de um caminho dos dados ao ruído). Aqui o nível é fixo e essas características não fazem nada. A partir da próxima seção, uma mesma rede atende a todos os níveis e precisa distinguir níveis próximos, razão pela qual as frequências vão de 1 a 64 radianos por unidade de $t$, fazendo as características mais rápidas completarem cerca de dez períodos em $[0, 1]$. As codificações posicionais da :numref:`sec_positional-information`, concebidas para posições inteiras de tokens na casa dos milhares, seriam quase constantes ou lineares nesse intervalo. Os geradores de poucos passos da :numref:`sec_diffusion-few-step` voltam a reduzir essas frequências, por um motivo explicado lá.

<!--en:9ffdeccd-->
Um único laço de treinamento atende ao capítulo inteiro: o Adam aplicado a um novo minilote com ruído novo a cada passo. Ele também mantém uma média móvel exponencial (EMA) dos pesos, que passa a importar a partir da :numref:`sec_diffusion-images`; sua docstring descreve as demais opções.

<!--en:cc58a369-->
Para a mistura, uma rede com duas camadas ocultas de 128 unidades minimiza a :eqref:`eq_diffusion-dsm` por 2000 passos, cada um sobre 256 dos 2000 pontos de treinamento com ruído novo, e guardamos o escore treinado como função apenas do ponto.

<!--en:e4b2a173-->
Em $\sigma = 0.3$, adicionamos ruído a 20 000 novos pontos e comparamos três estimativas do ponto limpo: o próprio ponto ruidoso, a média a posteriori exata e o passo de Tweedie usando o escore treinado.

<!--en:42e51d7d-->
A média a posteriori exata reduz o erro quadrático de $0.18$ para cerca de $0.13$, como previu o caso gaussiano, e o passo de Tweedie com o escore treinado fica a cerca de um por cento desse valor. Após 2000 passos sobre 2000 pontos, a rede é um removedor de ruído quase ótimo e, portanto, um escore utilizável.

<!--en:65c52458-->
Como escore, porém, ela é um pouco menos precisa do que parece. O escore entra no removedor de ruído multiplicado por $\sigma^2 = 0.09$ e, em esperança, o erro excedente do passo de Tweedie sobre a média a posteriori vale exatamente $\sigma^4$ vezes o erro quadrático médio do escore; o termo cruzado se anula porque o erro da média a posteriori tem média zero dado $\tilde{\mathbf{x}}$. A diferença de cerca de $0.001$ corresponde, assim, a um erro de escore $\tfrac12\mathbb{E}\|\hat{\mathbf{s}} - \nabla \log p_\sigma\|^2$ em torno de $0.06$. Um removedor de ruído pode parecer quase perfeito enquanto seu escore apresenta desvio visível — e é o escore que um amostrador segue.

<!--en:24331c68-->
### Escores e Constantes de Normalização

<!--en:931ccc28-->
Por que aprender um escore em vez de uma densidade? Uma rede com saída escalar $E_{\boldsymbol\theta}$, chamada *energia*, define uma densidade por meio de um *modelo baseado em energia*,

<!--en:91603da5-->
A constante de normalização é o que dá sentido ao aprendizado: como a massa total é fixa, elevar a densidade nos pontos de treinamento a reduz nos demais lugares. Infelizmente, $Z_{\boldsymbol\theta}$ é uma integral sobre todo o espaço de entrada que muda a cada atualização, e o gradiente da log-verossimilhança contém $\nabla_{\boldsymbol\theta} \log Z_{\boldsymbol\theta} = -\mathbb{E}_{p_{\boldsymbol\theta}}[\nabla_{\boldsymbol\theta} E_{\boldsymbol\theta}]$, uma esperança que precisa ser estimada amostrando do próprio modelo, na prática com uma cadeia de Markov. O escore não enxerga $Z_{\boldsymbol\theta}$ de modo algum, pois $Z_{\boldsymbol\theta}$ independe de $\mathbf{x}$: $\nabla_{\mathbf{x}} \log p_{\boldsymbol\theta} = -\nabla_{\mathbf{x}} E_{\boldsymbol\theta}$.

<!--en:ea31d3ae-->
Um campo $\mathbf{s}$ é comparado aos dados pela *divergência de Fisher*, a distância quadrática média entre os dois campos onde os dados se encontram:

<!--en:5f365f80-->
Ela contém o escore desconhecido dos dados, que a *identidade de Hyvärinen* :cite:`Hyvarinen.2005` elimina por integração por partes: a menos de uma constante, $D_{\mathrm{F}}$ iguala $\mathbb{E}_{p}[\tfrac12\|\mathbf{s}\|^2 + \nabla \cdot \mathbf{s}]$, uma média sobre os dados sem constante de normalização e sem cadeia de Markov (:numref:`sec_mdl-score-matching`). Seu segundo termo, $\nabla \cdot \mathbf{s}$, o traço da matriz jacobiana de $\mathbf{s}$, custa uma passagem reversa por dimensão de entrada, proibitivo para imagens. A remoção de ruído elimina também esse custo: pelo teorema de Vincent, a :eqref:`eq_diffusion-dsm` iguala a divergência de Fisher até $p_\sigma$ a menos de uma constante.

<!--en:1dbdba49-->
## Limites de um Único Nível de Ruído

<!--en:9f81cb71-->
Um removedor de ruído treinado em um único nível de ruído fornece o escore de uma única distribuição borrada, $p_\sigma$. Para amostrar de $p$, queremos o escore de $p$, de modo que a primeira pergunta é qual $\sigma$ escolher.

<!--en:4c99c160-->
### Escolhendo o Nível de Ruído

<!--en:883be293-->
Um nível de ruído pequeno traz dois problemas. O primeiro é estatístico. Para dados com densidade suave, como no exemplo recorrente, o alvo $-\boldsymbol\epsilon/\sigma$ cresce como $1/\sigma$ enquanto o escore para o qual sua média converge permanece limitado; assim, para $\sigma$ pequeno, o alvo é quase puro ruído e a rede o ajusta mal. Mesmo o escore exato deixa na perda a variância do alvo em torno de sua média condicional e, em $d$ dimensões, esse piso cresce como $d/\sigma^2$ conforme $\sigma$ diminui (:numref:`sec_mdl-denoising-score-matching`). Uma perda de remoção de ruído que estabiliza bem acima de zero não é, portanto, sinal de uma rede ruim.

<!--en:2db2f752-->
O segundo problema importa sobretudo para imagens, que se acredita concentrarem-se perto de um conjunto de baixa dimensão dentro do espaço de pixels :cite:`Bengio.Courville.Vincent.2013`. Tomemos o caso extremo de dados sobre uma reta no plano. O ruído engrossa a reta em uma faixa transversal ao longo da qual $p_\sigma$ é uma gaussiana de variância $\sigma^2$, de modo que o escore transversal à faixa vale $-\tilde{x}_2/\sigma^2$ à distância $\tilde{x}_2$ da reta (Exercício :exref:`ex_denoising-data-on-a-line`). Sua inclinação, $-1/\sigma^2$, cresce sem limite quando $\sigma \to 0$. Na direção transversal à faixa, o alvo $-\epsilon_2/\sigma$ coincide exatamente com esse escore, logo o problema ali não é ruído: a rede precisa representar um campo que vira um penhasco ao atravessar o conjunto de dados, enquanto ao longo dele os alvos são quase puro ruído.

<!--en:1b0d2c5e-->
Um nível de ruído grande tem o problema oposto. A regressão é bem condicionada, mas sua resposta é o escore de $p_\sigma$, e não o de $p$. Para uma única componente gaussiana $\mathcal{N}(\boldsymbol\mu, s^2\mathbf{I})$ em $d$ dimensões, os dois escores são $-(\mathbf{x} - \boldsymbol\mu)/(s^2 + \sigma^2)$ e $-(\mathbf{x} - \boldsymbol\mu)/s^2$, e tirar a média da norma quadrática de sua diferença sob $p$ fornece o viés

<!--en:fddbf6a0-->
O viés cresce inicialmente como $\sigma^4$. Para $s = 0.5$ e $d = 2$, ele vale $0.0004$ em $\sigma = 0.05$, $0.28$ em $\sigma = 0.3$ e $2.6$ em $\sigma = 1$, e a mistura bem separada apresenta quase os mesmos valores. Dividido pelo tamanho do escore limpo, $\tfrac12 \mathbb{E}_p\|\nabla \log p\|^2 = d/(2s^2)$, ele se reduz a $(\sigma^2/(s^2 + \sigma^2))^2$, que depende apenas de $\sigma/s$. O escore suavizado permanece a menos de $10\%$ do escore limpo, em termos de raiz do erro quadrático médio, enquanto $\sigma < s/3 \approx 0.17$, razão pela qual devemos esperar que o viés comece a pesar perto desse valor.

<!--en:17233bb2-->
Entre os dois problemas deve haver um nível ótimo. Treinamos uma rede em cada um de sete níveis de $0.05$ a $1$, com duas sementes, e estimamos a divergência de Fisher da :eqref:`eq_diffusion-esm` de cada rede até o escore limpo em 20 000 pontos de teste, ao lado do viés do escore suavizado exato.

<!--en:1bb1199e-->
O erro aprendido desenha um U. À direita, acompanha a curva do viés com diferença de cerca de $0.1$ a partir de $\sigma = 0.5$: as redes ajustam bem seus alvos borrados, mas os alvos estão errados. À esquerda, volta a subir embora o viés desapareça, porque os alvos são majoritariamente ruído, e a segunda semente altera alguns erros nessa região pela metade ou mais. O melhor nível fica entre $\sigma = 0.1$ e $0.2$, de um quinto a dois quintos da largura das componentes e próximo de $s/3$ da regra do viés, com erro em torno de $0.15$ a $0.25$. Essa é a regra para um nível único: meça $\sigma$ em unidades da escala dos dados e escolha-o tão pequeno quanto a rede ainda consiga ajustar.

<!--en:787bf668-->
### Cegueira aos Pesos das Modas

<!--en:da5fd3bc-->
Um erro de $0.2$ na divergência de Fisher parece pequeno, mas pequeno em comparação com o quê? Compare o exemplo recorrente com sua cópia de pesos iguais. Um modelo com esses pesos errados perde $0.07$ nats de verossimilhança por ponto, sua divergência de Kullback–Leibler. Seu escore, porém, difere do verdadeiro apenas por meio das responsabilidades na :eqref:`eq_diffusion-mixture-score`, que só diferem nos vales, onde $p$ é quase nula; por isso, a divergência de Fisher — uma média sob $p$ — mal enxerga a diferença.

<!--en:2e897aa0-->
Calculamos ambas as divergências por quadratura em uma grade de $721 \times 721$ em vez de por amostragem, já que o integrando de Fisher concentra-se nos vales, onde caem poucos sorteios de Monte Carlo, e em seguida repetimos a comparação com ambas as misturas borradas pelo mesmo ruído.

<!--en:2c45aac2-->
Entre as misturas limpas, a divergência de Fisher fica em torno de $10^{-5}$, quatro ordens de grandeza abaixo dos erros das redes treinadas — nenhum dos quais caiu abaixo de $0.1$ —, enquanto a divergência KL vale $0.07$ nats. Um modelo de escore treinado perto dos dados limpos não consegue, portanto, aprender os pesos: um campo com os pesos errados ajusta-se tão bem quanto um com os pesos certos (:numref:`sec_mdl-fisher-divergence`; Exercício :exref:`ex_mdl-divergences-distances-score-blindness` da :numref:`sec_mdl-scores`). Um escore pode ser excelente perto dos dados e ainda assim não saber nada sobre a frequência de cada moda.

<!--en:70fc4225-->
O ruído torna os pesos visíveis. À medida que $\sigma$ cresce, as componentes se espalham pelos vales (:numref:`fig_diffusion-noise-ladder`), as responsabilidades passam a diferir onde $p_\sigma$ tem massa e a divergência de Fisher sobe para cerca de $10^{-3}$ em $\sigma = 0.5$ e $10^{-2}$ em $\sigma = 1$, enquanto a divergência KL mal se altera. Mesmo em $\sigma = 1$, essa divergência de Fisher ainda é mais de dez vezes menor que qualquer erro da varredura, de modo que o ruído por si só não torna os pesos fáceis de aprender. O que ele muda primeiro é permitir que as cadeias atravessem os vales.

<!--en:2e457a0d-->
![O exemplo recorrente borrado por ruído gaussiano de desvio padrão crescente $\sigma$; as cruzes marcam as médias das componentes. Conforme $\sigma$ cresce, os vales entre as modas são preenchidos, até que em $\sigma = 2$ resta uma única elevação larga.](../img/mdl-diffusion-noise-ladder.svg)

<!--en:55a61c67-->
### Amostrando com um Escore

<!--en:e7291aa6-->
Um escore basta para gerar amostras, e a maneira mais simples de fazê-lo tem mais de um século. Paul Langevin escreveu uma equação desse tipo em 1908 para uma partícula em um fluido, empurrada por uma força e chutada aleatoriamente pelas moléculas ao seu redor. Na forma discreta, a *dinâmica de Langevin* parte de qualquer ponto e repete

<!--en:f0f7975e-->
com um tamanho de passo pequeno $h$. A deriva desloca o ponto na direção de subida da log-densidade, e o ruído impede que ele colapse sobre uma moda. No limite de tempo contínuo, $p$ é a distribuição estacionária sempre que $\mathbf{s} = \nabla \log p$ (:numref:`sec_mdl-langevin-sampling`), e uma cadeia executada por tempo suficiente esquece seu ponto de partida. A atualização discreta apresenta um ligeiro desvio: para uma gaussiana de variância $v$, sua variância estacionária é $v/(1 - h/(4v))$, um excesso de cinco por cento para nossas componentes em $h = 0.05$. Nada na atualização faz referência a uma densidade, de modo que qualquer campo vetorial pode conduzi-la, inclusive um campo treinado que não seja o gradiente de função alguma.

<!--en:e6993ce0-->
Iniciamos 2000 cadeias a partir de $\mathcal{N}(\mathbf{0}, 9\mathbf{I})$, de modo que cada moda receba cerca de um terço delas, e executamos 2000 passos com $h = 0.05$ usando cinco campos: o escore exato de $p$; os escores exatos de $p_\sigma$ em $\sigma = 1$ e em $\sigma = 0.3$, impressos como `p_1` e `p_0.3`; e as duas redes da varredura treinadas em $\sigma = 0.3$, usadas como se fossem o escore de $p$. O campo exato em $0.3$ é aquele que as redes foram treinadas para imitar, revelando qual parte do comportamento delas decorre do nível de ruído e qual parte vem das próprias redes.

<!--en:3b3a0aa3-->
Com o escore exato de $p$, as cadeias deveriam terminar com os pesos $0.5$, $0.3$ e $0.2$? Deveriam, se 2000 passos forem suficientes para uma cadeia esquecer seu início. As cadeias em $\sigma = 1$ devem amostrar $p_\sigma$, cujas componentes têm variância $s^2 + \sigma^2 = 1.25$ por coordenada, cinco vezes a de $p$. O cálculo feito para o amostrador perfeito, substituindo $2s^2$ por $2 \cdot 1.25$, prevê $e^{-2.25/2.5} \approx 41\%$ de desgarrados e uma dispersão próxima de $1$, apenas cerca do dobro da dos dados.

<!--en:c8a5226a-->
O escore exato de $p$ leva toda cadeia para dentro de uma moda com a dispersão local correta, mas os pesos das modas permanecem em seus valores iniciais ($\approx 1/3$ cada). Como os vales entre as modas ficam 10 a 12 nats acima das modas em $-\log p$, o tempo esperado de escape de Kramers é da ordem de $10^6$ passos em $h = 0.05$ (Exercício :exref:`ex_denoising-escaping-mode`); 2000 passos não conseguem misturar entre modas. Em contrapartida, em $\sigma = 1$ o ruído preenche os vales, permitindo que as cadeias se misturem e recuperem os pesos verdadeiros ($0.5, 0.3, 0.2$), mas elas amostram a distribuição larga $p_1$ (com variância por componente $s^2 + \sigma^2 = 1.25$, produzindo $\approx 41\%$ de desgarrados e dispersão próxima de $1$).

<!--en:da97d00d-->
As redes treinadas em $\sigma = 0.3$ aproximam o escore de $p_{0.3}$ (variância por componente $0.34$, $\approx 4\%$ de desgarrados e dispersão $\approx 0.6$). Embora o escore exato de $p_{0.3}$ mal se misture através de suas barreiras de 7 a 9 nats em 2000 passos (deslocando a moda mais pesada em no máximo $0.03$), as redes aprendidas transferem mais massa entre modas porque seus erros de aproximação nos vales esparsos em dados criam canais artificiais de deriva.

<!--en:f7f7c739-->
Assim, um único nível de ruído enfrenta uma contrapartida fundamental: um $\sigma$ pequeno preserva modas nítidas, mas aprisiona as cadeias e deixa a divergência de Fisher cega aos pesos das modas, ao passo que um $\sigma$ grande mistura rapidamente entre as modas, mas amostra uma densidade fortemente suavizada. A :numref:`sec_diffusion-gaussian-paths` resolve esse impasse fazendo recozimento através de todos os níveis de ruído, do mais grosseiro ao mais fino.

<!--en:8b205eab-->
## Removendo Ruído de Imagens

<!--en:204e861a-->
Algo disso sobrevive fora do plano? Nada na perda de remoção de ruído depende da dimensão dos dados, de modo que ela se aplica a imagens sem qualquer alteração. O que perdemos é o padrão exato de comparação: a média a posteriori de imagens não pode ser calculada, por isso comparamos a rede com o melhor removedor de ruído que sabemos calcular, um removedor linear. Usamos o Fashion-MNIST (:numref:`sec_fashion_mnist`) com valores de pixels reescalonados para $[-1, 1]$, carregados e exibidos por duas pequenas funções auxiliares, e ruído de desvio padrão $\sigma = 0.5$. A rede é composta por quatro convoluções $3 \times 3$ com 32 canais e ativações SiLU, treinada pelo mesmo laço da rede de escore por 600 passos com minilotes de 128 imagens e ruído novo a cada passo. Treinamo-la duas vezes, a partir de duas sementes, para que todo resultado venha acompanhado de uma segunda execução. Ela prevê o ruído $\boldsymbol\epsilon$, de modo que, pela :eqref:`eq_diffusion-three-predictions`, sua saída dividida por $-\sigma$ é um escore das imagens ruidosas em $784$ dimensões, obtido sem jamais escrever uma densidade, e $\tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon}$ é a imagem sem ruído.

<!--en:e276f188-->
Com essas funções auxiliares prontas, carregamos as imagens em $[-1, 1]$ do Fashion-MNIST, definimos
o objetivo de previsão de ruído `noise_loss` em $\sigma = 0.5$ e treinamos duas
sementes do removedor de ruído convolucional de quatro camadas por 600 passos com
`d2l.train_regression`:

<!--en:54cf8736-->
A perda, o erro quadrático do ruído previsto por pixel, estabiliza perto de $0.12$ em ambas as sementes, bem acima de zero. Multiplicada por $\sigma^2 = 0.25$, ela fornece o erro quadrático da imagem após a remoção de ruído, cerca de $0.03$ por pixel; o teste a seguir confirma esse valor em imagens que a rede nunca viu.

<!--en:5d429226-->
Passemos agora à referência, o melhor removedor de ruído *linear*. Se as imagens fossem gaussianas com média $\boldsymbol\mu$ e covariância $\boldsymbol\Sigma$, a fórmula de Tweedie daria o encolhimento do caso gaussiano visto acima, ao longo de cada autovetor de $\boldsymbol\Sigma$ com seu próprio fator $\lambda/(\lambda + \sigma^2)$:

<!--en:c8bc8e0b-->
Esse *filtro de Wiener* preserva as direções nas quais as imagens variam mais que o ruído e suprime as demais; ele é o melhor removedor de ruído afim para qualquer distribuição com essa média e essa covariância (Exercício :exref:`ex_denoising-linear-denoiser`). Estimamos $\boldsymbol\mu$ e $\boldsymbol\Sigma$ a partir das 60 000 imagens de treinamento e comparamos o erro quadrático por pixel da entrada ruidosa, do filtro de Wiener e de ambas as redes em 1000 imagens de teste; ao lado de cada média, a célula imprime seu erro padrão entre as imagens. As linhas da figura exibem as imagens limpas, suas versões ruidosas, a saída do filtro e a saída da primeira rede.

<!--en:2296cf05-->
A entrada ruidosa apresenta um erro quadrático por pixel de $\sigma^2 = 0.25$, o filtro linear ótimo (de Wiener) atinge $\approx 0.045$ e ambas as redes convolucionais de quatro camadas chegam a $\approx 0.031$ (erro $30\%$ menor, separados por mais de 20 erros padrão). Enquanto o filtro de Wiener encolhe toda imagem em direção a um único subespaço linear global, deixando bordas borradas e granulação no fundo, a rede convolucional projeta pontos ruidosos em direção à variedade não linear das imagens de vestuário (compare com o Exercício :exref:`ex_denoising-data-on-a-line`). Como a média a posteriori tira a média sobre todas as imagens limpas compatíveis com $\tilde{\mathbf{x}}$, contudo, texturas finas de alta frequência destruídas pelo ruído ainda são substituídas por uma média suave. Transformar um removedor de ruído em um gerador que preserve a nitidez exige integrar através de múltiplos níveis de ruído (:numref:`sec_diffusion-gaussian-paths` e :numref:`sec_diffusion-integration`).

<!--en:30ac03ff-->
## Resumo

<!--en:bc779829-->
Minimizar o erro quadrático de remoção de ruído $\mathbb{E}\|D(\tilde{\mathbf{x}}) - \mathbf{x}_0\|^2$ para $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$ recupera a média a posteriori $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$. Pelo teorema de Vincent e pela fórmula de Tweedie, $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2 \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$, de modo que prever o ponto limpo $\hat{\mathbf{x}}_0$, o ruído $\hat{\boldsymbol\epsilon}$ e o escore $\hat{\mathbf{s}} = -\hat{\boldsymbol\epsilon}/\sigma$ são reparametrizações afins de uma mesma esperança condicional. Aprender o escore evita tanto a constante de normalização intratável $Z_{\boldsymbol\theta}$ dos modelos baseados em energia quanto o traço da matriz jacobiana $\nabla \cdot \mathbf{s}$ do score matching explícito. Um único nível de ruído $\sigma$, porém, enfrenta uma contrapartida aguda: um $\sigma$ pequeno produz alvos de alta variância, gradientes íngremes perto de variedades de dados de baixa dimensão, cegueira da divergência de Fisher aos pesos das modas e cadeias de Langevin que não se misturam, ao passo que um $\sigma$ grande mistura rapidamente e recupera os pesos das modas, mas amostra apenas a densidade fortemente suavizada $p_\sigma$.

<!--en:2294243a-->
## Exercícios

<!--en:1ad13b34-->
1. **Aprendizado sem normalização.** Considere o modelo unidimensional
   $\tilde{p}(x) = \exp(-E(x))$ com $E(x) = (x - \mu)^2 / (2 \tau^2)$,
   ajustado a dados $x_1, \ldots, x_n$ que assumem pelo menos dois valores distintos.
    1. Maximize $\sum_i \log \tilde{p}(x_i)$ em relação a $\mu$ e $\tau$ sem
       normalizar. Como $\tilde{p}$ se comporta longe dos dados conforme o
       objetivo se aproxima de seu supremo?
    1. Repita com o modelo normalizado $\tilde{p} / Z$. Qual termo do
       objetivo impede a falha do primeiro item, e qual é o maximizador?
    1. Uma rede de energia geralmente termina em uma camada linear com um viés de
       saída $c$. Mostre que a densidade normalizada da :eqref:`eq_diffusion-ebm` não
       depende de $c$. O que a subida de gradiente apenas sobre
       $-\sum_i E_{\boldsymbol{\theta}}(\mathbf{x}_i)$ faz com $c$?
   :exlabel:`ex_denoising-learning-without-normalization`

<!--en:6e8f9333-->
1. [code] **Estimando a constante de normalização.** Uma maneira direta de calcular a
   constante de normalização $Z = \int e^{-E(\mathbf{x})}\, d\mathbf{x}$ de uma energia
   é a amostragem por importância (:numref:`sec_mdl-bayes-importance`): sorteie
   $\mathbf{x}_1, \ldots, \mathbf{x}_n$ de uma distribuição proposta $q$ e tire a média dos
   pesos $w_i = e^{-E(\mathbf{x}_i)} / q(\mathbf{x}_i)$, cuja esperança é
   $Z$. Tome $E(\mathbf{x}) = \|\mathbf{x} - \mathbf{m}\|^2 / 2$, de modo que
   o alvo seja $\mathcal{N}(\mathbf{m}, \mathbf{I})$ a menos de normalização,
   e a proposta $q = \mathcal{N}(\mathbf{0}, \mathbf{I})$.
    1. Deduza
       $w / Z = \exp(\mathbf{m}^\top \mathbf{x} - \|\mathbf{m}\|^2 / 2)$ e
       mostre, usando a função geradora de momentos de uma gaussiana, que
       $\mathbb{E}_q[w / Z] = 1$ e
       $\mathbb{E}_q[(w / Z)^2] = \exp(\|\mathbf{m}\|^2)$. Conclua que o
       erro padrão relativo da estimativa com $n$ amostras é
       $\sqrt{(e^{\|\mathbf{m}\|^2} - 1) / n}$. Quantas amostras produzem um
       erro relativo de $0.1$ quando $\|\mathbf{m}\|^2 = 20$?
    1. Seja $\mathbf{m}$ o vetor de uns em $d$ dimensões, de modo que a
       proposta esteja deslocada por apenas um desvio padrão em cada coordenada.
       Com $n = 10^5$, estime $Z$ para $d \in \{2, 4, 8, 16, 32\}$, reporte
       a razão entre a estimativa e o valor verdadeiro $Z = (2\pi)^{d/2}$, bem como o
       *tamanho efetivo da amostra* $(\sum_i w_i)^2 / \sum_i w_i^2$, e compare
       ambos com as previsões do primeiro item (o tamanho efetivo da amostra
       deve ficar próximo de $n\, e^{-\|\mathbf{m}\|^2}$). Por que ele supera sua previsão assim que
       $d$ fica grande, e o que isso implica para seu uso como diagnóstico?
    1. Uma imagem tem centenas de milhares de coordenadas. O que seus
       resultados dizem sobre estimar a constante de normalização de um modelo baseado em energia
       para imagens, e sobre treiná-lo por máxima verossimilhança?
   :exlabel:`ex_denoising-log-normal-weight`

<!--en:da1e0253-->
1. **Dados sobre uma reta.** Suponha que os dados estejam sobre o primeiro eixo coordenado de
   $\mathbb{R}^2$, $\mathbf{x}_0 = (u, 0)$ com $u \sim q$ para uma densidade positiva e
   suave $q$ em $\mathbb{R}$, de modo que $p$ não tenha densidade em $\mathbb{R}^2$.
    1. Mostre que
       $p_\sigma(\tilde{\mathbf{x}}) = q_\sigma(\tilde{x}_1)\, \mathcal{N}(\tilde{x}_2;\, 0, \sigma^2)$,
       em que $q_\sigma$ é $q$ borrada por $\mathcal{N}(0, \sigma^2)$, e
       escreva o escore $\nabla \log p_\sigma$.
    1. Mostre que a segunda componente do escore tem quadrado médio
       $1 / \sigma^2$ sob $p_\sigma$ e inclinação $-1 / \sigma^2$ em
       $\tilde{x}_2$. O que acontece com ambos quando $\sigma \to 0$, e o que
       isso significa para uma rede que precisa representar o escore em um nível de
       ruído pequeno?
    1. Aplique a fórmula de Tweedie da :eqref:`eq_diffusion-tweedie`. O que o
       removedor de ruído ótimo faz com cada coordenada de $\tilde{\mathbf{x}}$, e
       que operação geométrica ele realiza?
    1. Suponha agora que os dados estejam sobre um subespaço linear de dimensão $k$ de
       $\mathbb{R}^d$. Calcule o quadrado médio da componente do
       escore ortogonal ao subespaço.
   :exlabel:`ex_denoising-data-on-a-line`

<!--en:4a6fae78-->
1. **Dados de dois pontos e o piso da perda.** Seja
   $p = \tfrac12 \delta_{-1} + \tfrac12 \delta_{+1}$ em uma dimensão,
   corrompida com ruído de nível $\sigma$.
    1. Calcule a média a posteriori $\mathbb{E}[x_0 \mid \tilde{x}]$ pela regra de
       Bayes e mostre que ela é igual a
       $\tilde{x} + \sigma^2 \frac{d}{d\tilde{x}} \log p_\sigma(\tilde{x})$,
       como exige a fórmula de Tweedie da :eqref:`eq_diffusion-tweedie`.
    1. O que o removedor de ruído ótimo retorna para $\tilde{x} = 0$? Por que
       essa é a melhor resposta sob erro quadrático mesmo não sendo um
       valor limpo possível?
    1. Escreva o mínimo da :eqref:`eq_diffusion-dsm` como
       $\frac{1}{2 \sigma^4}\, \mathbb{E}\big[\operatorname{tr} \textrm{Cov}(\mathbf{x}_0 \mid \tilde{\mathbf{x}})\big]$
       e mostre que ele é estritamente positivo para toda distribuição de dados que não esteja
       concentrada em um único ponto.
    1. Para os dados de dois pontos, escreva o mínimo como uma integral
       unidimensional em $\tilde{x}$ e avalie-o por quadratura para
       $\sigma \in \{0.25, 0.5, 1, 2\}$. Multiplique cada valor por $2\sigma^2$ para
       expressá-lo nas unidades da perda de previsão de ruído. Explique por que esse
       piso reescalonado se anula quando $\sigma \to 0$, e por que também se anula quando
       $\sigma \to \infty$.
   :exlabel:`ex_denoising-regression-identity`

<!--en:440462d9-->
1. [code] **O melhor removedor de ruído linear.**
    1. Mostre que o filtro de Wiener da :eqref:`eq_diffusion-wiener` minimiza
       $\mathbb{E}\|D(\tilde{\mathbf{x}}) - \mathbf{x}_0\|^2$ entre todas as transformações
       afins $D$ para toda distribuição de dados com média $\boldsymbol{\mu}$ e
       covariância $\boldsymbol{\Sigma}$, e que seu erro quadrático por pixel
       é $\frac{1}{d} \sum_i \sigma^2 \lambda_i / (\lambda_i + \sigma^2)$,
       em que $\lambda_1, \ldots, \lambda_d$ são os autovalores de
       $\boldsymbol{\Sigma}$.
    1. Calcule essa previsão em $\sigma = 0.5$ a partir de `Sigma` e compare-a
       com o erro impresso de `x_lin`.
    1. Conte os autovalores de `Sigma` acima de $\sigma^2$ para
       $\sigma \in \{0.25, 0.5, 1\}$ e trace alguns dos autovetores correspondentes
       como imagens. O que o filtro preserva em cada nível de ruído?
   :exlabel:`ex_denoising-linear-denoiser`

<!--en:10b2f440-->
1. [code] **Escapando de uma moda.** ● Modele o vale entre as duas modas inferiores
   do exemplo recorrente em uma dimensão pela mistura igual de
   $\mathcal{N}(-2.5, 0.25)$ e $\mathcal{N}(2.5, 0.25)$, com potencial
   $U = -\log p$, poços em $a = \pm 2.5$ e a barreira em $b = 0$. Quando
   a altura da barreira $\Delta U = U(b) - U(a)$ é grande em comparação com um,
   a fórmula de Kramers :cite:`Kramers.1940` fornece o tempo esperado para que a
   difusão $dX = -\tfrac12 U'(X)\, dt + dW$, o limite em tempo contínuo da
   :eqref:`eq_diffusion-langevin`, passe de um poço ao outro:

   $$
   \tau \approx \frac{4 \pi}{\sqrt{U''(a)\, |U''(b)|}}\, e^{\Delta U}.
   $$

    1. Calcule $\Delta U$, $U''(a)$ e $U''(b)$, e converta $\tau$ em um
       número de passos de Langevin para $h = 0.05$.
    1. A moda 3 do exemplo recorrente fica a cerca de $4.7$ de distância da moda 1 (e da
       moda 2), mais perto do que a distância $5$ entre as duas modas inferiores. Avalie $U = -\log p$ do exemplo recorrente ao longo do
       segmento entre as duas médias, leia a altura da barreira e
       estime o tempo de travessia da mesma maneira. Quantas das 2000 cadeias
       devem cruzar da moda 1 para a moda 3 em 2000 passos?
    1. Repita o primeiro item para $p_\sigma$ em $\sigma = 0.3$ e
       $\sigma = 1$, tratando o resultado como uma ordem de grandeza onde
       $\Delta U$ é pequeno, e use-o para explicar os pesos das cadeias em
       $\sigma = 1$. Quantas das 2000 cadeias devem cruzar em 2000
       passos para $\sigma = 0.3$, e a linha impressa de `p_0.3` concorda com isso?
       As redes treinadas em $\sigma = 0.3$ deslocam pelo menos o dobro de
       massa. O que isso revela sobre o campo aprendido entre as modas?
   :exlabel:`ex_denoising-escaping-mode`

<!--en:772a15d3-->
[Discussões](https://d2l.discourse.group/t/36818)

<!--en:71093565-->
Remoção de Ruído e a Função Escore<br>**média a posteriori · denoising score matching · fórmula de Tweedie · cegueira da divergência de Fisher · dinâmica de Langevin**

<!--en:3ef19b18-->
::: {.slide title="Por Que a Remoção de Ruído Abre Caminho para a Modelagem Generativa"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:1120a81f-->
Remover ruído gaussiano $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$ por mínimos quadrados ensina à rede a geometria local dos dados:

<!--en:e12220ce-->
- **Projeção sobre variedade não linear:** no nível de ruído $\sigma = 0.5$ ($\textrm{MSE} = 0.25$ por pixel), uma CNN de 4 camadas reduz o erro de teste no Fashion-MNIST para **$0.031$** — superando o filtro linear ótimo de Wiener $784 \times 784$ ($0.045$) em $30\%$.

<!--en:78c0e6f9-->
- **Remoção de ruído $\iff$ estimação de escore:** pela fórmula de Tweedie, o removedor de ruído ótimo em mínimos quadrados $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ é igual a $\tilde{\mathbf{x}} + \sigma^2\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$: sua correção sobre $\tilde{\mathbf{x}}$ vale $\sigma^2$ vezes o escore.

<!--en:351dd1ce-->
- **A questão do nível único:** se um removedor de ruído aprende implicitamente o campo vetorial de escore $\nabla \log p_\sigma$, é possível gerar novas imagens seguindo esse campo na direção de subida a partir de ruído?

<!--en:e6bc2db5-->
::: {.slide title="O Campo Vetorial de Escore Aponta para Cima na Log-Densidade"}

<!--en:6f665dee-->
[Benchmark Recorrente: Mistura Gaussiana 2D]{.kicker}

<!--en:e9f668a6-->
Para testar removedores de ruído e amostradores aprendidos contra um ground truth exato, usa-se uma mistura gaussiana de três modas em $\mathbb{R}^2$ com médias $(-2.5, -1.5)$, $(2.5, -1.5)$, $(0, 2.5)$, pesos $\pi_k = (0.5, 0.3, 0.2)$ e largura $s = 0.5$:

<!--en:3dd2d4c6-->
- **Campo de escore exato:** o escore $\nabla_{\mathbf{x}} \log p(\mathbf{x})$ pondera a atração restauradora de cada moda por sua responsabilidade a posteriori $r_k(\mathbf{x}) = \pi_k \mathcal{N}(\mathbf{x}; \boldsymbol\mu_k, s^2\mathbf{I}) / p(\mathbf{x})$:
  $$\nabla_{\mathbf{x}} \log p(\mathbf{x}) = \sum_{k=1}^3 r_k(\mathbf{x})\,\frac{\boldsymbol\mu_k - \mathbf{x}}{s^2}$$

<!--en:286adea1-->
- **Convolução gaussiana em forma fechada:** somar ruído isotrópico $\sigma\boldsymbol\epsilon$ simplesmente infla a variância de cada componente de $s^2$ para $s^2 + \sigma^2$.

<!--en:ed58121c-->
- **Onde vivem os pesos das modas:** perto da moda $k$, $r_k(\mathbf{x}) \approx 1$ independentemente de $\pi_k$; os pesos da mistura alteram o escore *apenas* nos vales de baixa densidade entre as modas.

<!--en:e9608744-->
::: {.slide title="Critérios Quantitativos na Mistura de Três Modas" layout="tight"}

<!--en:56ead355-->
[Avaliando Amostradores 2D]{.kicker}

<!--en:1fa2f4e7-->
- **Pesos das modas (`weights`):** fração de pontos atribuída a cada moda pela média mais próxima; um amostrador calibrado recupera $[0.500, 0.300, 0.200]$ dentro do erro binomial ($\pm 0.011$).

<!--en:c632a9b6-->
- **Fração de desgarrados (`stray`):** pontos a mais de $3s = 1.5$ de todo centro de moda; em uma gaussiana 2D, a distância radial ao quadrado é exponencial com cauda $e^{-4.5} \approx 1.1\%$.

<!--en:c42a7a46-->
- **Dispersão intramoda (`spread`):** distância quadrática média dos pontos não desgarrados até sua média mais próxima ($\approx 2s^2 = 0.50$, limitada a $2.25$).

<!--en:fac4bb31-->
- **Log-verossimilhança negativa (`NLL`):** a entropia verdadeira da mistura é $\approx 2.47$ nats/ponto (um alvo a igualar, já que colapsar sobre os centros das modas reduz artificialmente a NLL).

<!--en:7c8fa86d-->
Todo experimento 2D deste capítulo avalia os conjuntos de pontos gerados contra quatro referências exatas em $2{,}000$ sorteios:

<!--en:728256bb-->
::: {.slide title="A Remoção de Ruído por Mínimos Quadrados Aprende a Média a Posteriori"}

<!--en:45f2af35-->
[Remoção Ótima de Ruído]{.kicker}

<!--en:037f21fa-->
- **Decomposição ortogonal:** condicionando em $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$, o termo cruzado se anula pela lei das esperanças iteradas.

<!--en:398c6b50-->
- **Removedor de ruído ótimo de Bayes:** ponto a ponto em $\tilde{\mathbf{x}}$, o erro quadrático é minimizado de forma única pela **média a posteriori** $D^\star(\tilde{\mathbf{x}}) = \mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$.

<!--en:44a0d5b6-->
::: {.slide title="Denoising Score Matching: A Identidade de Vincent"}

<!--en:6424cbc4-->
[Dos Escores Condicionais aos Marginais]{.kicker}

<!--en:17998d6f-->
- **Escore condicional conhecido:** para $p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0) = \mathcal{N}(\mathbf{x}_0, \sigma^2\mathbf{I})$, o escore condicional é $\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0) = (\mathbf{x}_0 - \tilde{\mathbf{x}})/\sigma^2 = -\boldsymbol\epsilon/\sigma$.

<!--en:43f62f46-->
- **Teorema de Vincent (2011):** diferenciar $p_\sigma(\tilde{\mathbf{x}}) = \int p(\mathbf{x}_0)p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0)\,d\mathbf{x}_0$ mostra que $\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}}) = \mathbb{E}[-\boldsymbol\epsilon/\sigma \mid \tilde{\mathbf{x}}]$, logo fazer regressão sobre $-\boldsymbol\epsilon/\sigma$ ajusta exatamente $\nabla\log p_\sigma$.

<!--en:ea77baab-->
::: {.slide title="A Fórmula de Tweedie e o Dicionário de Previsões"}

<!--en:1f70213d-->
[Equivalência entre Removedor de Ruído, Escore e Ruído]{.kicker}

<!--en:2bbae4ac-->
Como o escore condicional $(\mathbf{x}_0 - \tilde{\mathbf{x}})/\sigma^2$ é uma função afim de $\mathbf{x}_0$ para $\tilde{\mathbf{x}}$ fixo, tomar esperanças condicionais produz a **fórmula de Tweedie**:

<!--en:6be1e3a0-->
- **Interpretação geométrica:** o removedor de ruído ótimo dá um passo determinístico de tamanho $\sigma^2$ na direção de subida do escore da densidade borrada $p_\sigma$.

<!--en:03869b06-->
- **Três parametrizações equivalentes:** qualquer preditor treinado determina imediatamente os outros dois:
  $$\hat{\mathbf{x}}_0(\tilde{\mathbf{x}}) = \tilde{\mathbf{x}} + \sigma^2 \hat{\mathbf{s}}(\tilde{\mathbf{x}}) = \tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon}(\tilde{\mathbf{x}})$$

<!--en:ee2459a9-->
::: {.slide title="Exemplo Resolvido: Encolhimento Analítico em Gaussianas"}

<!--en:a112197e-->
[Fórmula de Tweedie em Forma Fechada]{.kicker}

<!--en:c3812658-->
- **Encolhimento de James–Stein / Wiener:** para $\mathbf{x}_0 \sim \mathcal{N}(\boldsymbol\mu, v\mathbf{I})$, o passo de Tweedie encolhe os desvios ruidosos em direção ao centro da moda $\boldsymbol\mu$ pela razão variância do sinal sobre variância total $v/(v + \sigma^2)$.

<!--en:fc440a5e-->
- **Teste quantitativo ($v = s^2 = 0.25, \sigma = 0.3$):** o fator de encolhimento é $0.25/0.34 = \mathbf{0.735}$, reduzindo o MSE do ponto 2D em $27\%$, de $2\sigma^2 = 0.180$ para $0.132$.

<!--en:f2561cf5-->
::: {.slide title="Verificando o Passo de Tweedie com um MLP de Escore Treinado"}

<!--en:63718f6d-->
[Verificação Empírica]{.kicker}

<!--en:336b9541-->
Treina-se um MLP de 2 camadas (`TimeMLP(128, 2)`) em $J_{\mathrm{DSM}}$ com $\sigma = 0.3$ por $2{,}000$ passos do Adam e avalia-se a fórmula de Tweedie em $20{,}000$ novos sorteios de teste:

<!--en:ab343583-->
**Amplificação oculta dos erros de escore:** o MSE excedente de remoção de ruído sobre a média a posteriori exata vale $\mathbb{E}\|\sigma^2(\hat{\mathbf{s}} - \nabla \log p_\sigma)\|^2 = \sigma^4\,\mathbb{E}\|\hat{\mathbf{s}} - \nabla \log p_\sigma\|^2$. Como $\sigma^4 = 0.0081$, uma diferença minúscula de $0.001$ na remoção de ruído mascara um **erro de escore de Fisher de $0.06$**.

<!--en:a5894893-->
::: {.slide title="Por Que Aprender um Escore em Vez de uma Densidade de Energia?"}

<!--en:14024a29-->
[Contornando a Função de Partição]{.kicker}

<!--en:e8c1f945-->
Um modelo baseado em energia (EBM) define uma densidade $p_{\boldsymbol\theta}(\mathbf{x}) = \exp(-E_{\boldsymbol\theta}(\mathbf{x})) / Z_{\boldsymbol\theta}$ usando uma rede escalar $E_{\boldsymbol\theta}(\mathbf{x})$:

<!--en:9488f6b3-->
- **Constante de normalização intratável $Z_{\boldsymbol\theta}$:** garantir que a massa total de probabilidade seja igual a $1$ exige integrar sobre todo o $\mathbb{R}^d$:
  $$Z_{\boldsymbol\theta} = \int \exp(-E_{\boldsymbol\theta}(\mathbf{x}))\,d\mathbf{x}$$

<!--en:6e5b0f41-->
- **Gradientes custosos da verossimilhança:** maximizar $\log p_{\boldsymbol\theta}(\mathbf{x})$ exige $\nabla_{\boldsymbol\theta} \log Z_{\boldsymbol\theta} = -\mathbb{E}_{p_{\boldsymbol\theta}}[\nabla_{\boldsymbol\theta} E_{\boldsymbol\theta}]$, o que demanda amostragem MCMC cara dentro de cada passo de gradiente.

<!--en:0617697d-->
- **Invariância do escore:** diferenciar $\log p_{\boldsymbol\theta}(\mathbf{x})$ em relação a $\mathbf{x}$ elimina $\log Z_{\boldsymbol\theta}$ por completo: $\nabla_{\mathbf{x}} \log p_{\boldsymbol\theta}(\mathbf{x}) = -\nabla_{\mathbf{x}} E_{\boldsymbol\theta}(\mathbf{x})$.

<!--en:0eefbf5a-->
::: {.slide title="Comparação entre Três Objetivos de Score Matching"}

<!--en:38e40ada-->
[Da Divergência de Fisher à Remoção de Ruído]{.kicker}

<!--en:7f0c7fa7-->
- **Divergência de Fisher exata $D_{\mathrm{F}}(p, \mathbf{s}_{\boldsymbol\theta}) = \frac{1}{2}\mathbb{E}_p[\|\mathbf{s}_{\boldsymbol\theta} - \nabla\log p\|^2]$:** objetivo ideal, mas intratável porque o escore verdadeiro dos dados $\nabla\log p(\mathbf{x})$ é desconhecido.

<!--en:2cc56934-->
- **Score matching explícito (Hyvärinen, 2005):** elimina $\nabla\log p$ via integração por partes, mas a divergência jacobiana $\nabla \cdot \mathbf{s}_{\boldsymbol\theta}$ exige $O(d)$ passagens reversas.

<!--en:8c9e7cba-->
- **Denoising score matching (Vincent, 2011):** regressão rápida de ruído em $O(1)$ em qualquer dimensão $d$, trocando o traço jacobiano por um viés controlável de suavização na escala $\sigma$.

<!--en:ce3974ee-->
::: {.slide title="O Dilema de um Único Nível de Ruído: Variância vs. Viés"}

<!--en:2f10aa11-->
[Contrapartida Estatística em σ]{.kicker}

<!--en:d3c3c6ee-->
- **$\sigma$ pequeno (variância explosiva do alvo):** o alvo condicional $-\boldsymbol\epsilon/\sigma$ tem variância $d/\sigma^2 \to \infty$ quando $\sigma \to 0$, inflando a variância do estimador e aprisionando cadeias em modas locais.

<!--en:2adad3df-->
- **$\sigma$ grande (viés de suavização):** a regressão é bem condicionada, mas $\nabla\log p_\sigma$ subestima o escore limpo nítido $\nabla\log p$ (o viés sobe de $0.0004$ em $\sigma = 0.05$ para $2.6$ em $\sigma = 1.0$).

<!--en:2d197043-->
::: {.slide title="Gradientes Patológicos Perto de Variedades de Baixa Dimensão"}

<!--en:fa49430c-->
[Colapso Geométrico em σ Pequeno]{.kicker}

<!--en:d6ef6ace-->
- **Espessamento gaussiano anisotrópico:** para dados suportados sobre a reta 1D $x_2 = 0$ dentro de $\mathbb{R}^2$, o escore tangencial $\partial_{\tilde{x}_1}\log q_\sigma$ é $O(1)$, enquanto o escore normal vale $-\tilde{x}_2/\sigma^2$.

<!--en:6b2f9ba6-->
- **Risco de penhasco na variedade:** quando $\sigma \to 0$, a rede precisa ajustar um penhasco normal infinitamente íngreme (inclinação $-1/\sigma^2$) ao mesmo tempo que elimina por média ruído $O(1/\sigma)$ tangencial à variedade.

<!--en:3d178259-->
::: {.slide title="A Curva em U do Erro de Estimação do Escore em σ" layout="tight"}

<!--en:9c65169a-->
[Varredura Empírica de Viés–Variância]{.kicker}

<!--en:a7878d09-->
Treinar modelos `TimeMLP` ao longo de sete níveis de ruído $\sigma \in [0.05, 1.0]$ e avaliar sua divergência de Fisher contra o escore limpo $\nabla \log p$ revela uma curva clássica em U:

<!--en:8d45cc92-->
- **Regime dominado por viés ($\sigma \ge 0.5$):** ambas as sementes de treinamento ficam a cerca de $0.1$ da curva analítica do viés de suavização — a rede aprende $\nabla \log p_\sigma$ com precisão, mas $p_\sigma \neq p$.

<!--en:c4305295-->
- **Regime dominado por variância ($\sigma < 0.1$):** o viés de suavização desaparece, mas o ruído $1/\sigma$ no alvo faz o erro de teste voltar a subir acentuadamente e variar muito entre sementes.

<!--en:faa58119-->
- **Ponto ótimo de nível único:** o erro é minimizado perto de $\sigma \approx s/3 \in [0.1, 0.2]$ (em torno de $0.15$–$0.25$).

<!--en:060fd76a-->
::: {.slide title="Por Que a Divergência de Fisher É Cega aos Pesos das Modas"}

<!--en:6c3b1909-->
[Limite Estrutural de Escores Locais]{.kicker}

<!--en:9e937740-->
Compare a mistura verdadeira $\pi = (0.5, 0.3, 0.2)$ com uma mistura de pesos iguais $\pi_{\textrm{eq}} = (1/3, 1/3, 1/3)$ por quadratura numérica 2D em uma grade $721 \times 721$:

<!--en:7cee7047-->
- **Quatro ordens de grandeza abaixo do erro da rede:** em $\sigma = 0$, a divergência KL vale $0.069$ nats, mas a divergência de Fisher é de apenas **$1.5 \times 10^{-5}$** (contra $\ge 0.15$ do melhor MLP treinado).

<!--en:d594db06-->
- **Motivo:** dentro de cada moda $k$, $\nabla \log p(\mathbf{x}) \approx (\boldsymbol\mu_k - \mathbf{x})/s^2$ independe de $\pi_k$; os escores só diferem nos vales vazios onde $p(\mathbf{x}) \approx 0$.

<!--en:3bd2d2ca-->
::: {.slide title="Dinâmica de Langevin: Amostrando Apenas com um Campo de Escore"}

<!--en:bf0c0444-->
[MCMC Baseado em Escore]{.kicker}

<!--en:8a10a542-->
- **Garantia estacionária vs. inflação do passo:** quando $h \to 0$ com $\mathbf{s} = \nabla\log p$, a deriva de subida equilibra o ruído browniano para manter $p(\mathbf{x})$ invariante (enquanto um $h$ finito infla a variância para $v/(1 - h/4v)$).

<!--en:9f75ce68-->
- **Gargalo da barreira de Kramers:** atravessar um vale de $\Delta U \approx 10\text{--}12$ nats entre modas exige tempo esperado $\tau \propto e^{\Delta U} \approx 10^6$ passos.

<!--en:58752f33-->
::: {.slide title="Cadeias de Langevin em Campos de Escore Exatos vs. Aprendidos"}

<!--en:044dfbc9-->
[Teste Empírico de Mistura]{.kicker}

<!--en:d876b96e-->
Iniciando $2{,}000$ cadeias a partir de $\mathcal{N}(\mathbf{0}, 9\mathbf{I})$ ($\approx 1/3$ por moda), executam-se $2{,}000$ passos de Langevin ($h = 0.05$) sobre cinco campos de escore:

<!--en:1e99b2d4-->
::: {.slide title="Diagnosticando a Falha da Amostragem em Nível Único"}

<!--en:2767482d-->
[Mistura vs. Nitidez]{.kicker}

<!--en:75dc3015-->
- **Escore limpo exato ($\nabla\log p$):** produz modas nítidas ($\text{spread} \approx 0.50, \text{strays} = 1\text{--}2\%$), mas os vales de $10\text{--}12$ nats aprisionam as cadeias em suas proporções iniciais de cerca de um terço cada.

<!--en:c5a1b13a-->
- **Escore borrado largo ($\nabla\log p_{1.0}$):** preenche os vales para recuperar pesos próximos dos verdadeiros $[0.5, 0.3, 0.2]$, mas dobra a dispersão intramoda para $\approx 0.97$ ($\text{strays} = 41\text{--}42\%$).

<!--en:bb254374-->
- **Escores treinados do MLP ($\sigma = 0.3$):** ainda bloqueados por barreiras de $7\text{--}9$ nats; a deriva entre modas provém presumivelmente de erros de aproximação nos vales vazios.

<!--en:88f5b598-->
::: {.slide title="Remoção de Ruído em Alta Dimensão: CNNs vs. Wiener"}

<!--en:3f92be53-->
[Escalando para Imagens de Vestuário em 784 Dimensões]{.kicker}

<!--en:ebefc0d0-->
- **Subespaço linear vs. variedade curva ($\sigma = 0.5$ no Fashion-MNIST):** o filtro de Wiener ótimo $784 \times 784$ encolhe cada componente de PCA por $\lambda_i/(\lambda_i + \sigma^2)$ ($\textrm{MSE} = 0.045$), enquanto a CNN de 4 camadas projeta sobre a variedade não linear de vestuário ($\textrm{MSE} \approx 0.031$, inferior por mais de 20 erros padrão).

<!--en:eaa50c97-->
- **Por que remover ruído em um passo não é gerar:** sob ruído elevado, $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ tira a média entre peças de roupa compatíveis, produzindo um borrão.

<!--en:44a7f100-->
::: {.slide title="Teste de Conceitos: Fórmula de Tweedie e Escalas de Ruído"}

<!--en:929b7671-->
[Teste de Conceitos]{.kicker}

<!--en:8e1c2299-->
Teste sua intuição em três cálculos fundamentais de score matching:

<!--en:0768e674-->
1. **Convertendo ruído em escore e ponto limpo:** no nível de ruído $\sigma = 0.5$, uma rede preditora de ruído produz $\hat{\boldsymbol\epsilon} = (0.6, -0.3)$ para a entrada ruidosa $\tilde{\mathbf{x}} = (1.0, 1.0)$. Quais são o escore implícito $\hat{\mathbf{s}}(\tilde{\mathbf{x}})$ e a estimativa sem ruído de Tweedie $\hat{\mathbf{x}}_0(\tilde{\mathbf{x}})$?

<!--en:0fa7d9f6-->
2. **Calculando o viés de suavização:** para uma componente gaussiana 2D de largura $s = 0.5$ ($d = 2$), qual é o viés de Fisher analítico $\frac{1}{2}\mathbb{E}_p\|\nabla \log p_\sigma - \nabla \log p\|^2$ em $\sigma = 0.5$, e de que limite ele se aproxima quando $\sigma \to \infty$?

<!--en:2c1fc5a8-->
3. **Contrapartida do nível único:** por que nenhum nível único de ruído $\sigma$ consegue produzir simultaneamente pesos globais exatos das modas e amostras locais nítidas sob dinâmica de Langevin?

<!--en:557b98b6-->
**Respostas:**

<!--en:df93b0f2-->
1. **Escore:** $\hat{\mathbf{s}} = -\hat{\boldsymbol\epsilon}/\sigma = \mathbf{(-1.2, 0.6)}$. **Ponto sem ruído:** $\hat{\mathbf{x}}_0 = \tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon} = \tilde{\mathbf{x}} + \sigma^2\hat{\mathbf{s}} = (1, 1) - (0.3, -0.15) = \mathbf{(0.7, 1.15)}$.

<!--en:4e961506-->
2. **Viés em $\sigma = s = 0.5$:** $\frac{d\sigma^4}{2s^2(s^2+\sigma^2)^2} = \frac{2(0.0625)}{2(0.25)(0.5)^2} = \mathbf{1.0}$. Quando $\sigma \to \infty$, $\nabla \log p_\sigma \to \mathbf{0}$, de modo que o viés satura na norma completa do escore limpo $d/(2s^2) = \mathbf{4.0}$.

<!--en:2dd8e481-->
3. Para $\sigma$ pequeno, os vales de baixa densidade isolam as modas ($D_{\mathrm{F}}$ é cega aos pesos e o escape de Kramers leva $\sim 10^6$ passos); para $\sigma$ grande, os vales são preenchidos e as cadeias se misturam, mas as amostras estacionárias seguem a densidade larga $p_\sigma$.

<!--en:017ce887-->
::: {.slide title="Resumo: Remoção de Ruído, Escores e Limites de Nível Único"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:09fa3c65-->
| Conceito / ferramenta | Forma matemática | Comportamento / complexidade | Papel na difusão generativa |

<!--en:70b09eb8-->
| **Removedor de ruído ótimo em MSE** | $D^\star(\tilde{\mathbf{x}}) = \mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ | Média a posteriori sobre pontos limpos | Substitui o jogo adversário por regressão direta |

<!--en:d2f73785-->
| **Denoising score matching** | $\frac{1}{2}\mathbb{E}\big[\|\mathbf{s}_{\boldsymbol\theta}(\mathbf{x}_0 + \sigma\boldsymbol\epsilon) + \boldsymbol\epsilon/\sigma\|^2\big]$ | Passagem reversa $O(1)$; sem $Z_{\boldsymbol\theta}$ nem traço jacobiano | Ajusta o escore marginal borrado $\nabla \log p_\sigma(\tilde{\mathbf{x}})$ |

<!--en:259e8aa8-->
| **Fórmula de Tweedie** | $\hat{\mathbf{x}}_0 = \tilde{\mathbf{x}} + \sigma^2\hat{\mathbf{s}} = \tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon}$ | Transformação afim ligando $\hat{\mathbf{x}}_0$, $\hat{\mathbf{s}}$ e $\hat{\boldsymbol\epsilon}$ | Unifica preditores de remoção de ruído, ruído e escore |

<!--en:d309a924-->
| **Regime de $\sigma$ pequeno** | Alvo $-\boldsymbol\epsilon/\sigma$, inclinação normal $-1/\sigma^2$ | Piso de perda $\propto d/\sigma^2$; tempo de Kramers $\propto e^{\Delta U}$ | Modas locais nítidas, mas cadeias presas e sem pesos globais |

<!--en:96111313-->
| **Regime de $\sigma$ grande** | Densidade borrada $p_\sigma = p * \mathcal{N}(\mathbf{0}, \sigma^2\mathbf{I})$ | Viés do escore $\propto \sigma^4$; variância da moda $s^2 + \sigma^2$ | Mistura global rápida entre modas, mas amostras muito borradas |

<!--en:17cab15e-->
| **Próximo (caminhos na §{sec_diffusion-gaussian-paths})** | $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$ ($t \in [0, 1]$) | Faz recozimento do ruído puro ($t=1$) aos dados ($t=0$) | Combina mistura em escala grossa com nitidez em escala fina |

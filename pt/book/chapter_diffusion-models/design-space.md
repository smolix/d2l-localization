<!--en:846cfc4f-->
# Verossimilhança, Ponderação e o Espaço de Projeto

<!--en:1251f191-->
Nas seções anteriores, treinamos modelos de difusão e de flow matching por erro quadrático não ponderado em alvos de ruído ou de velocidade e os avaliamos por suas amostras. Diferentemente dos modelos adversários do :numref:`chap_gans`, os modelos de difusão também atribuem densidades de probabilidade aos pontos de dados: :citet:`sohl2015deep` e :citet:`ho2020denoising` mostraram que a cadeia de Markov reversa define um modelo de variáveis latentes cujo limite inferior da evidência (ELBO) se decompõe em uma soma ponderada de regressões de previsão de ruído através dos níveis de ruído, enquanto a EDO de fluxo de probabilidade define uma log-verossimilhança exata por meio da fórmula instantânea de mudança de variáveis :cite:`song2021score`.

<!--en:f1341191-->
Além disso, :citet:`Kingma.Salimans.Poole.ea.2021` e :citet:`Kingma.Gao.2023` mostraram que, quando escrita em termos do logaritmo da razão sinal-ruído $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$, toda função objetivo padrão de difusão e de flow matching se reduz à mesma integral do erro de previsão de ruído ponderado por uma função $w(\lambda)$. Ao lado dessa ponderação da perda, :citet:`Karras.Aittala.Aila.ea.2022` (EDM) identificaram o pré-condicionamento de entrada/saída e a distribuição dos níveis de ruído de treinamento como eixos de projeto independentes. Nesta seção, deduzimos o ELBO discreto e contínuo, comparamos verossimilhanças exatas de fluxo e limites na mistura de três modas, unificamos objetivos publicados por suas ponderações implícitas de log-SNR $w(\lambda)$ e executamos uma ablação controlada de um fator por vez no Fashion-MNIST.

<!--en:f4fd67ad-->
## O Limite de Verossimilhança

<!--en:a0d2ecd0-->
Escrevamos primeiro a cadeia da :numref:`sec_diffusion-gaussian-paths` como um modelo gerador e limitemos sua verossimilhança; a regressão de ruído surgirá então por si só.

<!--en:d5fa52ba-->
### A Cadeia como um Modelo de Variáveis Latentes

<!--en:ed2f0518-->
O passo $k$ da cadeia direta contrai o ponto corrente e adiciona ruído, $\mathbf{x}_k = \sqrt{1 - \beta_k}\, \mathbf{x}_{k-1} + \sqrt{\beta_k}\, \boldsymbol\epsilon_k$, e os passos se compõem em um único sorteio gaussiano, $\mathbf{x}_k = \alpha_k \mathbf{x}_0 + \sigma_k \boldsymbol\epsilon$ com $\alpha_k^2 = \prod_{j \le k}(1 - \beta_j)$ e $\sigma_k^2 = 1 - \alpha_k^2$: o caminho VP nos instantes $t_k = k/T$. Escrevemos $q$ para as distribuições dessa cadeia direta. O modelo gerador a percorre de trás para frente por meio de passos gaussianos aprendidos,

<!--en:6ea44d1c-->
com $p(\mathbf{x}_T) = \mathcal{N}(\mathbf{0}, \mathbf{I})$, uma média $\boldsymbol\mu_{\boldsymbol\theta}$ calculada por uma rede e variâncias fixas $\nu_k$ ($\sigma_k$ continua sendo a escala de ruído do caminho).

<!--en:dfe8309f-->
A densidade de $\mathbf{x}_0$ é essa distribuição conjunta integrada sobre as variáveis latentes $\mathbf{x}_{1:T}$, uma integral sobre $T$ cópias do espaço de dados que não conseguimos calcular. Qualquer distribuição $q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)$ sobre as variáveis latentes a transforma em uma esperança, $p_{\boldsymbol\theta}(\mathbf{x}_0) = \mathbb{E}_{q}\big[p_{\boldsymbol\theta}(\mathbf{x}_{0:T}) / q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)\big]$, e, como o logaritmo é côncavo, o logaritmo de uma média é pelo menos a média dos logaritmos (desigualdade de Jensen). Para a log-verossimilhança negativa, isso fornece um limite superior,

<!--en:c5e598b9-->
Esse é o *limite inferior da evidência* (ELBO) da inferência variacional (:numref:`sec_mdl-latent-em-elbo`) com o sinal trocado. Na maioria dos modelos de variáveis latentes, $q$ precisa ser aprendida para se aproximar da verdadeira distribuição a posteriori; aqui a cadeia direta a fornece, e nada sobre ela é aprendido. A folga na desigualdade é $D_{\textrm{KL}}\big(q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) \,\|\, p_{\boldsymbol\theta}(\mathbf{x}_{1:T} \mid \mathbf{x}_0)\big)$, de modo que o limite é justo quando a cadeia reversa aprendida, dado $\mathbf{x}_0$, refaz o percurso da cadeia direta. Tomando a média sobre os dados, o limite é pelo menos a entropia cruzada $\mathbb{E}_{p}[-\log p_{\boldsymbol\theta}(\mathbf{x}_0)] = H(p) + D_{\textrm{KL}}(p \,\|\, p_{\boldsymbol\theta})$, de sorte que um modelo que descarta uma moda paga por isso em cada ponto dessa moda.

<!--en:db15ae47-->
Para comparar as duas cadeias, substituímos suas fatorações — o produto acima para $p_{\boldsymbol\theta}$ e $q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) = \prod_k q(\mathbf{x}_k \mid \mathbf{x}_{k-1})$ —, o que divide o limite em um termo por passo:

<!--en:3e30ae1d-->
O $k$-ésimo termo ainda não pode ser lido como uma divergência, pois o passo aprendido vai de $\mathbf{x}_k$ para $\mathbf{x}_{k-1}$ e o passo direto vai no sentido oposto. A regra de Bayes inverte o passo direto. Pela propriedade de Markov, ele não se altera quando também condicionamos em $\mathbf{x}_0$, e então

<!--en:9e32b743-->
Substituindo para $k \ge 2$, as razões de marginais se cancelam telescopicamente, $\prod_{k=2}^{T} q(\mathbf{x}_{k-1} \mid \mathbf{x}_0) / q(\mathbf{x}_k \mid \mathbf{x}_0) = q(\mathbf{x}_1 \mid \mathbf{x}_0) / q(\mathbf{x}_T \mid \mathbf{x}_0)$, e o numerador cancela o passo direto restante em $k = 1$. Cada logaritmo remanescente é, em esperança, uma divergência:

<!--en:f21b9390-->
O *termo a priori* $L_T$ verifica se a cadeia termina na gaussiana da qual o amostrador parte, os *termos de remoção de ruído* $L_{k-1}$ comparam cada passo aprendido com a *distribuição a posteriori direta*, a reversão do passo $k$ para um ponto limpo conhecido, e o *termo de reconstrução* $L_0$ avalia o último passo. Condicionar em $\mathbf{x}_0$ torna a distribuição a posteriori direta calculável: como produto de duas gaussianas em $\mathbf{x}_{k-1}$ — o passo direto e $q(\mathbf{x}_{k-1} \mid \mathbf{x}_0)$ —, ela é gaussiana (o Exercício :exref:`ex_design-space-forward-posterior` completa o quadrado),

<!--en:8a58f511-->
A média é uma média ponderada de onde o ponto limpo e o ponto ruidoso colocam $\mathbf{x}_{k-1}$, e a variância fica abaixo de $\beta_k$ do passo direto: conhecer ambas as extremidades fixa o meio.

<!--en:c88c9d42-->
Os termos a priori e de remoção de ruído comparam gaussianas, de modo que uma única fórmula os avalia. Para gaussianas isotrópicas em $d$ dimensões,

<!--en:22acdd36-->
um caso especial da fórmula da :numref:`subsec_gan_fit`. A primeira parte penaliza uma variância errada, e a segunda, uma média errada, medida em unidades da segunda variância.

<!--en:583b8091-->
Qual é o tamanho de cada termo? O menor caso pode ser resolvido à mão. Considere uma coordenada, dados amostrados de $\mathcal{N}(0, 1)$, uma cadeia de $T = 2$ passos com $\beta_1 = \beta_2 = \tfrac12$, de modo que $\alpha_1^2 = \tfrac12$ e $\alpha_2^2 = \tfrac14$, e as melhores médias aprendidas possíveis. O termo a priori compara o final da cadeia $\mathcal{N}(\alpha_2 x_0, \tfrac34)$ com $\mathcal{N}(0, 1)$ e vale $x_0^2/8 + 0.019$, ou $0.144$ em média: dois passos grandes deixam boa parte de $x_0$ para trás. A distribuição a posteriori direta do segundo passo tem média $\tfrac{\sqrt 2}{3}(x_0 + x_2)$ e variância $\tilde\beta_2 = \tfrac13$, e o melhor passo aprendido substitui $x_0$ nessa média por sua melhor estimativa a partir de $x_2$, que ainda tem incerteza dada por uma variância de $\tfrac34$. Com $\nu_k = \beta_k$, a própria variância do passo direto, o limite esperado é

<!--en:38306be6-->
a verdadeira log-verossimilhança negativa de $\mathcal{N}(0, 1)$: para dados gaussianos e essas variâncias, dois passos já tornam o limite exato. O termo de reconstrução é o mais fácil de verificar. Dado $x_1$, o ponto limpo ainda é incerto com variância $\tfrac12$, que é justamente $\nu_1$, de modo que $L_0 = \tfrac12 \log(2\pi \cdot \tfrac12) + \tfrac12 = 1.072$. Com $\nu_2 = \tilde\beta_2$ em vez disso, $L_1$ sobe para $0.25$ e o limite para $1.466$. Vale lembrar o motivo. A distribuição a posteriori direta conhece $x_0$, portanto sua variância é pequena; o passo aprendido a partir de $x_2$ não o conhece, e sua variância precisa incluir também essa incerteza. Em $T = 1000$, o termo a priori é quase zero, cada passo é pequeno e os termos de remoção de ruído carregam o sinal de treinamento.

<!--en:a64206d7-->
### Do Limite à Regressão Ponderada

<!--en:6fe9c849-->
Cada termo de remoção de ruído compara duas gaussianas cujas variâncias não dependem da rede, de modo que, pela :eqref:`eq_diffusion-gauss-kl`, apenas a distância entre as médias envolve $\boldsymbol\theta$:

<!--en:f9421773-->
em que a constante se anula para $\nu_k = \tilde\beta_k$: cada passo pede à rede a média da distribuição a posteriori direta.

<!--en:87610964-->
A rede não precisa produzir essa média diretamente. Substituindo $\mathbf{x}_0 = (\mathbf{x}_k - \sigma_k \boldsymbol\epsilon)/\alpha_k$ na :eqref:`eq_diffusion-posterior` e usando $\sigma_k^2 = \beta_k + (1 - \beta_k)\sigma_{k-1}^2$, os coeficientes de $\mathbf{x}_k$ se combinam em $1/\sqrt{1 - \beta_k}$ e a média se torna

<!--en:09f5e99e-->
Tudo aqui, exceto $\boldsymbol\epsilon$, é conhecido por uma rede que recebe $\mathbf{x}_k$ e $k$, então deixamos que ela preveja o ruído e forme sua média da mesma maneira,

<!--en:f6c18877-->
e a diferença entre as duas médias é um múltiplo do erro de ruído:

<!--en:773c3093-->
Cada termo do limite é a regressão de ruído da :numref:`sec_diffusion-gaussian-paths` em um nível, com um peso que, para $\nu_k = \tilde\beta_k$, é igual a $\beta_k / (2(1 - \beta_k)\sigma_{k-1}^2)$. Ao longo do passo $k$, a razão sinal-ruído $\alpha_k^2/\sigma_k^2$ cai pelo fator $\sigma_k^2 / ((1 - \beta_k)\sigma_{k-1}^2) = 1 + \beta_k/((1 - \beta_k)\sigma_{k-1}^2)$, de modo que, com $\lambda_k = \log(\alpha_k^2/\sigma_k^2)$, o peso é

<!--en:72a3a39d-->
O limite cobra de cada passo o quanto ele reduz a log-SNR. A célula exibe ambos os pesos ao longo da nossa cadeia VP ($T = 1000$), ao lado de metade do passo de log-SNR.

<!--en:70dfbb6d-->
Onde os passos são pequenos, o peso para $\nu_k = \tilde\beta_k$ é igual à metade do passo de log-SNR, e o peso para $\nu_k = \beta_k$ difere dele apenas no início. Ambos são maiores nos primeiros passos, onde a log-SNR cai mais rápido: o dobro dos meios-passos exibidos resulta em $0.78$ em $k = 2$ e $0.157$ em $k = 10$. Nenhuma grade de passos de tempo iguais escapa disso. Mesmo um $\beta$ constante reduz a log-SNR em pelo menos $\log(k/(k-1))$ no passo $k$, o que vale $\log 2 \approx 0.69$ em $k = 2$ e $\log(10/9) \approx 0.105$ em $k = 10$; nosso $\beta$ cresce ao longo da cadeia, e nossos primeiros passos caem ainda mais. Após as primeiras dezenas de passos, ambos os pesos permanecem próximos de $0.01$ ou abaixo disso. A perda simples da :numref:`sec_diffusion-gaussian-paths`,

<!--en:886be93e-->
com $k$ uniforme em $\{1, \ldots, T\}$, define todos os pesos como 1 e, assim, negligencia os passos menos ruidosos em relação ao limite. :citet:`ho2020denoising` constataram que ela, ainda assim, produz amostras melhores. Esses passos guardam os detalhes mais finos de uma imagem (:numref:`subsec_diffusion-design-space-scales`), que uma verossimilhança contabiliza integralmente e um observador mal percebe.

<!--en:e9ed5cb8-->
À medida que os passos diminuem, a soma ponderada se transforma em uma integral sobre a log-SNR,

<!--en:e2b46504-->
em que $\mathbf{x}_\lambda$ é o ponto do caminho com log-SNR $\lambda$ :cite:`Kingma.Salimans.Poole.ea.2021`, indo de $\lambda_{\max}$ no menor nível de ruído até $\lambda_{\min}$ no final do caminho. Em palavras, o limite é o erro de ruído integrado sobre a log-SNR com peso um, somado aos dois termos de extremidade. A passagem ao limite requer passos pequenos em $\lambda$, algo que falta à grade da cadeia na extremidade dos dados: do primeiro para o segundo passo, a log-SNR cai mais que $\log 2$, qualquer que seja $T$. Ali, o limite da cadeia é frouxo (Exercício :exref:`ex_design-space-weights-of-the-bound`).

<!--en:12482cc8-->
### Um Número para a Mistura

<!--en:63ba440e-->
Dois números medem a verossimilhança de uma rede treinada. O limite :eqref:`eq_diffusion-elbo-continuous` pertence ao processo reverso estocástico. A EDO de fluxo de probabilidade da :numref:`sec_diffusion-integration` é um mapeamento determinístico do ruído para os dados, e sua densidade decorre de uma mudança de variáveis. Para o campo exato, os dois coincidem; para uma rede treinada, não precisam coincidir. Treinamos um preditor de ruído no caminho VP com a receita da mistura da :numref:`sec_diffusion-gaussian-paths` por $20{,}000$ passos.

<!--en:225f161a-->
Ao longo de uma trajetória de $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$, a log-densidade varia à taxa $-\nabla \cdot \mathbf{u}_t$: onde o fluxo afasta os pontos uns dos outros, a densidade diminui. Essa é a mudança instantânea de variáveis da :numref:`sec_mdl-continuous-normalizing-flows`. Integrando de um ponto de dados em um instante pequeno $t_{\min}$ até $t = 1$, onde a densidade é uma gaussiana padrão, obtemos

<!--en:d39b2bd2-->
`pf_nll` integra conjuntamente o ponto e sua divergência acumulada ao longo de 100 passos que se concentram próximos aos dados, onde o campo varia mais rápido. Ela utiliza o método clássico de Runge–Kutta de quarta ordem (:numref:`sec_mdl-euler-runge-kutta`), um parente do método de Heun da :numref:`sec_diffusion-samplers` que avalia o campo quatro vezes por passo. A velocidade vem da previsão de ruído por meio das conversões da :numref:`sec_diffusion-gaussian-paths`. A divergência é o traço da jacobiana $2 \times 2$, uma derivada em modo direto por coordenada; em $d$ dimensões, isso exige $d$ derivadas por avaliação, razão pela qual uma imagem precisa de uma estimativa mais barata (Exercício :exref:`ex_design-space-hutchinson`). Começamos em $t_{\min} = 0.001$, onde o ruído é cerca de $1\%$ do sinal, e tomamos a previsão exata de ruído da mistura como referência.

<!--en:3835c530-->
Sorteamos agora 20 000 pontos de teste de `mix` e executamos `pf_nll` nos primeiros 4000 tanto com o preditor exato de ruído `eps_exact` quanto com a rede treinada `ema`, comparando suas log-verossimilhanças negativas de fluxo de probabilidade com o valor verdadeiro `-mix.log_prob(test)`:

<!--en:735e69e5-->
O fluxo do campo exato reproduz os verdadeiros 2.5 nats por ponto até cerca de quatro casas decimais, o que valida o integrador. A log-verossimilhança negativa da rede treinada fica a poucos milésimos de nat desse valor, uma diferença pareada com erro padrão de cerca de um milésimo. A rede aprendeu a densidade, e não apenas como amostrar dela.

<!--en:57f2db83-->
O limite precisa de seus dois termos de extremidade. O termo a priori é cerca de $\tfrac12 \alpha_1^2 \|\mathbf{x}_0\|^2 \approx 2 \cdot 10^{-4}$ nats. O último passo produz uma gaussiana em torno de $\hat{\mathbf{x}}_0$ com a variância $e^{-\lambda_{\max}} = \sigma^2/\alpha^2$ do menor nível de ruído e, como $\mathbf{x}_0 - \hat{\mathbf{x}}_0 = (\sigma/\alpha)(\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon)$,

<!--en:6354cc87-->
Podemos prever essa divisão antes de a célula exibi-la. Em duas dimensões, em um nível de ruído de $0.01$, a primeira parte vale cerca de $-7.3$ nats, o log-normalizador de uma gaussiana muito estreita. A segunda vale cerca de $1$, metade do erro quadrático esperado de uma rede incapaz de distinguir um ruído tão pequeno da própria variação dos dados, de modo que $L_0 \approx -6.3$. Se o limite total está próximo de 2.5 nats, a integral sozinha deve valer cerca de $2.5 + 6.3 \approx 8.8$ nats. Nenhuma das partes isoladamente é uma verossimilhança; apenas a soma limita uma.

<!--en:647d8fe1-->
`bound` estima a integral por Monte Carlo, com $\lambda$ uniforme e estratificado. Determinar o limite com precisão de $0.01$ nat exige alguns milhões de avaliações da rede. A diferença entre dois preditores exige muito menos avaliações quando ambos veem os mesmos pontos, níveis e ruídos, porque a maior parte do ruído de Monte Carlo é comum a ambos e se cancela (:numref:`subsec_mdl-paired-comparisons`); por isso, `bound` avalia uma lista de preditores sobre sorteios compartilhados.

<!--en:872fd08e-->
A célula confirma a previsão: uma integral de cerca de 8.75 nats e termos de extremidade de cerca de $-6.3$. Para o campo exato, a diferença entre o limite e a verdadeira log-verossimilhança negativa, pareada ponto a ponto sobre todos os 20 000 pontos de teste, é zero dentro de seu erro padrão de $0.015$; portanto, com o melhor preditor possível, o limite contínuo não apresenta folga nessa precisão. O limite da rede fica cerca de meio centésimo de nat acima do limite do campo exato, uma diferença pareada resolvida até meio milésimo. Ambas as medidas concordam: na mistura, essa rede está a meio centésimo de nat da máxima verossimilhança.

<!--en:54f9595e-->
### A Perda Simples contra o Limite

<!--en:2d5f8698-->
Esse resultado ainda não responde à pergunta inicial. Com capacidade de sobra, toda ponderação que cobre todos os níveis tem o mesmo minimizador — a previsão exata do ruído —, de modo que qualquer uma delas chegaria tão perto quanto. A ponderação só pode importar quando a rede é pequena demais para ser exata em toda parte; nesse caso, ela decide para onde vai o erro. Treinamos, portanto, preditores de ruído com duas ponderações, a perda simples e a do próprio limite ($\lambda$ uniforme, que `bound_loss` sorteia por meio de `time_at`), com largura total e com 32 unidades ocultas, a partir de duas sementes cada. Cada um dos oito modelos recebe 10 000 passos, metade do orçamento do modelo acima, para manter o experimento viável. Antes de ler o resultado, podemos antecipá-lo. Com largura total, as duas ponderações devem praticamente coincidir. Com 32 unidades, o modelo ponderado pelo limite deve ter o menor limite, já que foi treinado para isso. A perda simples gasta bem menos sorteios em pontos quase limpos e mais nos níveis ruidosos, pelos quais toda amostra e toda trajetória de fluxo passam, de modo que pode se sair melhor nesses critérios.

<!--en:fcf88413-->
Cada modelo é avaliado de três maneiras: pelo limite e pela verossimilhança de fluxo, cada um medido como diferença pareada em relação ao campo exato nos pontos de teste, e por suas amostras, geradas com a cadeia ancestral a partir de ruído compartilhado e avaliadas sob a densidade verdadeira. Para as amostras, reportamos sua log-verossimilhança negativa média sob a densidade verdadeira e a fração de pontos desgarrados, situados a mais de três desvios padrão de todas as modas; os próprios dados registram cerca de 2.47 nats e 1%.

<!--en:928b5178-->
Com largura total, a ponderação pouco importa. Todos os quatro modelos ficam a menos de dois centésimos de nat do campo exato em ambas as medidas, e suas amostras são indistinguíveis, com frações de pontos desgarrados próximas às dos dados. Ainda assim, cada ponderação já leva ligeira vantagem em sua própria medida: de um a cinco milésimos de nat no limite e de meio centésimo a um centésimo no fluxo. Com 32 unidades, a diferença cresce e alcança as amostras. O modelo ponderado pelo limite obtém o menor limite, por um a dois centésimos de nat. A perda simples, embora não seja um limite da verossimilhança, produz melhor verossimilhança de fluxo — com log-verossimilhança negativa menor em um a dois centésimos — e amostras melhores: log-verossimilhança negativa das amostras menor em dois a seis centésimos e menos pontos desgarrados, cerca de 1.5 a 1.8% contra 2.0 a 2.3%. Nessa mistura, treinar diretamente no limite não deu à rede pequena sua melhor verossimilhança. A razão provável é exatamente a que antecipamos, onde caem os sorteios: $\lambda$ uniforme em $[-10.05, 9.12]$ coloca cerca de $7/19$, mais de um terço, dos sorteios do limite acima de $\lambda = 2$, onde o ponto está quase limpo, enquanto $t$ uniforme em nosso caminho VP coloca cerca de um décimo ali.

<!--en:b7e9512b-->
Assim, a resposta à pergunta inicial é não, com uma ressalva. A perda simples não é o limite de verossimilhança, mas sim o integrando do limite sob outro peso. Com capacidade de sobra, o peso altera qualquer uma das verossimilhanças em no máximo cerca de um centésimo de nat; com pouca capacidade, ele decide entre um limite melhor de um lado e uma verossimilhança de fluxo e amostras melhores do outro.

<!--en:b77ff78d-->
## Objetivos como Ponderações

<!--en:9e8895f3-->
O limite atribui peso igual a cada unidade de log-SNR, a perda simples a cada passo da cadeia, e o flow matching regride uma velocidade em outro caminho. Em uma variável comum, trata-se de um único objetivo com três ponderações.

<!--en:16a96aed-->
### A Forma em Log-SNR

<!--en:bb35f8a3-->
Cada uma de nossas perdas sorteia um instante $t$, forma $\mathbf{x}_t$ e calcula o erro quadrático de um alvo. Com $\mathbf{x}_t$ fixo, todo alvo é afim na previsão de ruído, com inclinação escalar que depende apenas de $t$, de modo que cada erro quadrático é $c(t)\, \|\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon\|^2$ para um fator $c(t)$ determinado pelo alvo e pelo caminho. Mudando a variável de $t$ para $\lambda$, obtemos a forma de :citet:`Kingma.Gao.2023`,

<!--en:73d84973-->
em que $p(t)$ é a densidade dos instantes de treinamento. Uma perda fica, assim, completamente descrita por uma única função: o quanto ela penaliza o erro de ruído em cada log-SNR. O limite :eqref:`eq_diffusion-elbo-continuous` corresponde à ponderação $w \equiv 1$.

<!--en:448409c4-->
A esperança dentro da integral não depende do caminho: na mesma $\lambda$, dois caminhos contêm o mesmo ponto ruidoso a menos de escala (:numref:`sec_diffusion-gaussian-paths`), de modo que a rede enfrenta o mesmo problema de previsão. Um cronograma entra em $\mathcal{L}_w$ apenas por meio da ponderação e das extremidades $\lambda_{\min}$ e $\lambda_{\max}$; para o limite, cronogramas com as mesmas extremidades produzem a mesma perda :cite:`Kingma.Salimans.Poole.ea.2021`.

<!--en:ada8b379-->
Como menor exemplo explícito, considere a perda de ruído com $t$ uniforme no caminho linear, $c = p = 1$. Nesse caso, $\sigma_t/\alpha_t = t/(1 - t) = e^{-\lambda/2}$, logo $t = 1/(1 + e^{\lambda/2})$ e $|dt/d\lambda| = \tfrac18 \operatorname{sech}^2(\lambda/4)$. A ponderação $w(\lambda) = \tfrac14 \operatorname{sech}^2(\lambda/4)$ é um pico suave centrado em $\lambda = 0$, onde sinal e ruído têm igual intensidade, decaindo como $e^{-|\lambda|/2}$ para ambos os lados.

<!--en:d1c27fb2-->
### Ponderações de Objetivos Publicados

<!--en:fc11ddbc-->
Os demais objetivos exigem duas conversões. No caminho VP, o alvo $\mathbf{v}$ de :citet:`Salimans.Ho.2022` satisfaz $\hat{\mathbf{v}} - \mathbf{v} = (\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon)/\alpha_t$, de modo que $c = 1/\alpha_t^2 = 1 + e^{-\lambda}$. A velocidade no caminho linear satisfaz a mesma relação, e ali $1/\alpha_t = 1 + e^{-\lambda/2}$. Com $t$ uniforme, isso fornece as ponderações a seguir, cada uma a menos de um fator constante (o Exercício :exref:`ex_design-space-implied-weighting` as deduz). A linha do EDM, que sorteia seus próprios níveis, utiliza a escala dos dados $\sigma_{\mathrm{data}}$, definida junto com o EDM mais adiante.

<!--en:da256756-->
| objetivo | caminho e níveis de ruído | $w(\lambda)$ |

<!--en:c3891fb2-->
| limite (ELBO) | qualquer caminho | $1$ |

<!--en:b4980c9a-->
| ruído, DDPM | VP, $\beta$ linear, $t$ uniforme | $\lvert dt/d\lambda\rvert$ |

<!--en:578f4130-->
| ruído | linear, $t$ uniforme | $\operatorname{sech}^2(\lambda/4)$, um pico em $\lambda = 0$ |

<!--en:710fa150-->
| ruído | cosseno, $t$ uniforme | $\operatorname{sech}(\lambda/2)$ |

<!--en:6028811a-->
| $\mathbf{v}$ | cosseno, $t$ uniforme | $e^{-\lambda/2}$ |

<!--en:878d5ddc-->
| velocidade (flow matching) | linear, $t$ uniforme | $e^{-\lambda/2}$ |

<!--en:8974faf6-->
| EDM | $\log(\sigma_t/\alpha_t) \sim \mathcal{N}(-1.2, 1.2^2)$ | $\mathcal{N}(\lambda; 2.4, 2.4^2)\,(e^{-\lambda} + \sigma_{\mathrm{data}}^2)$ |

<!--en:fec6f9e5-->
Álgebra desse tipo é fácil de errar por um fator, então deixemos o computador verificar duas linhas e o pico da ponderação do DDPM. `weighting` calcula $w(\lambda)$ para $t$ uniforme sem nenhuma álgebra: o fator $c(t)$ é o quadrado da inclinação de um alvo em relação ao ruído previsto, que `x0_eps` e `target` fornecem em um $\mathbf{x}_t$ fixo, e $d\lambda/dt$ vem por diferenciação em modo direto, como em `rates`.

<!--en:6469e729-->
A ponderação de velocidade coincide com $e^{-\lambda/2}$ em todos os dígitos exibidos, e a ponderação de $\mathbf{v}$ é a mesma curva multiplicada por $0.64$ de $\lambda = -8$ até $4$. A constante, $0.642$ na extremidade ruidosa, vale $2 \cdot 1.008/\pi$. Nosso caminho cosseno é o de :citet:`Nichol.Dhariwal.2021`, $\alpha_t \propto \cos\big(\tfrac{\pi}{2}(t + 0.008)/1.008\big)$, com um pequeno deslocamento de $0.008$ e reescalonado para começar em um, de modo que seu ângulo avança um pouco mais devagar que o de $\cos\frac{\pi t}{2}$. O deslocamento só importa onde o ponto está quase limpo, e ali a razão cai, para $0.62$ em $\lambda = 6$ e $0.53$ em $\lambda = 8$. A menos de uma constante e dessa extremidade limpa, portanto, a previsão de $\mathbf{v}$ no caminho cosseno e o flow matching no caminho linear são o mesmo objetivo :cite:`Gao.Hoogeboom.Heek.ea.2024`. A perda de ruído no caminho VP atinge o pico em $\lambda = -0.9$, ligeiramente para o lado ruidoso do ponto em que sinal e ruído se igualam. Os modelos de velocidade e de ruído da :numref:`sec_diffusion-gaussian-paths` diferem em sua ponderação, não no que aprendem (:numref:`fig_diffusion-weightings`).

<!--en:dd2a113f-->
![Objetivos de difusão como ponderações do erro de ruído sobre o logaritmo da razão sinal-ruído $\lambda$. (a) $w(\lambda)$ em escala logarítmica: o limite é plano, a perda de ruído no caminho VP com $\beta$ linear atinge o pico perto de $\lambda \approx -1$, a previsão de $\mathbf{v}$ e o flow matching compartilham a curva $e^{-\lambda/2}$, e a ponderação do EDM (com $\sigma_{\mathrm{data}} = 0.5$ do artigo) forma um pico suave. (b) A densidade de $\lambda$ sob $t$ uniforme nos três caminhos e sob os instantes logit-normais de :citet:`Esser.Kulal.Blattmann.ea.2024` no caminho linear.](../img/mdl-diffusion-weightings.svg)

<!--en:846b6517-->
Quais dessas ponderações são limites de verossimilhança? Surpreendentemente, mais de uma. Uma ponderação que vale um abaixo de certo nível $\mu$ e zero acima dele é o limite :eqref:`eq_diffusion-elbo-continuous` para dados corrompidos com ruído até a log-SNR $\mu$: tais dados iniciam o caminho em $\mu$, de modo que apenas os níveis abaixo de $\mu$ permanecem em seu limite. Uma ponderação que decresce monotonicamente em $\lambda$ é uma mistura positiva de tais degraus. Uma $\mathcal{L}_w$ desse tipo é, portanto, o limite para dados aumentados com ruído gaussiano de nível aleatório :cite:`Kingma.Gao.2023`. Para $w = e^{-\lambda/2}$, a densidade de mistura, $-w'(\mu) = \tfrac12 e^{-\mu/2}$, cresce em direção a valores baixos de log-SNR, de modo que a previsão de $\mathbf{v}$ e o flow matching correspondem ao treinamento por verossimilhança de dados ruidosos em um nível aleatório, majoritariamente intenso. Eles treinam a estrutura global que sobrevive a ruído intenso e dão pouco peso aos detalhes mais finos, que dominam a verossimilhança. Tanto a perda de ruído do DDPM quanto a ponderação do EDM apresentam um pico e não são limites desse tipo.

<!--en:08a7608c-->
### A Distribuição de Tempo como Amostragem por Importância

<!--en:30949ba4-->
Os instantes de treinamento entram na :eqref:`eq_diffusion-weighted-loss` apenas por meio do produto $w(\lambda) = 2c\, p\, |dt/d\lambda|$. Em princípio, a densidade dos instantes de treinamento e a ponderação são escolhas separadas: para $\lambda$ amostrada de qualquer densidade $p(\lambda)$ que cubra o intervalo,

<!--en:d596c229-->
que é a identidade de amostragem por importância da :numref:`sec_mdl-bayes-importance`, de modo que $p(\lambda)$ altera apenas a variância da estimativa. Ainda assim, a escolha importa. Usar $t$ uniforme no caminho VP com $\beta$ linear gasta quase metade dos sorteios abaixo de $\lambda = -3$ (painel (b) da :numref:`fig_diffusion-weightings`), onde o integrando do limite é pequeno: ali, $\mathbf{x}_t$ é quase o próprio ruído, e prever o ruído a partir dele é fácil. :citet:`Nichol.Dhariwal.2021` passaram ao caminho cosseno por essa razão. Para estimar o próprio limite, eles também sortearam seus passos por importância (Exercício :exref:`ex_design-space-weights-of-the-bound`).

<!--en:f4a1e89d-->
Na prática, ninguém divide por $p(\lambda)$, de modo que uma distribuição de tempo é uma ponderação disfarçada. Uma escolha comum é a *logit-normal* de :citet:`Esser.Kulal.Blattmann.ea.2024`, $t = 1/(1 + e^{-(m + s n)})$ com $n \sim \mathcal{N}(0, 1)$: o centro $m$ desloca os instantes ao longo do caminho, a dispersão $s$ define quão concentrados eles ficam e $m = 0$ os concentra em torno de $t = \tfrac12$. Usada sem divisão em $m = 0$, ela multiplica a ponderação da perda por um pico suave em torno do meio do caminho.

<!--en:d6330026-->
## O Espaço de Projeto

<!--en:a22fd4be-->
Um artigo sobre difusão fixa um caminho, um alvo, uma ponderação, os níveis de treinamento, uma rede e um amostrador. :citet:`Karras.Aittala.Aila.ea.2022` separaram essas escolhas e mostraram que a maioria delas pode ser feita de forma independente, o que nos permite compará-las uma de cada vez.

<!--en:4347bbe1-->
Uma dessas escolhas, o alvo, parece ter desaparecido na parte anterior, em que todo alvo se transformou em uma ponderação do mesmo erro de ruído. A perspectiva da ponderação diz por qual função uma perda é minimizada. Ela nada diz sobre quão difícil é para uma rede finita produzir essa função, nem sobre o quanto um erro cresce quando uma saída é convertida em outra. Duas perdas com a mesma ponderação podem, portanto, treinar redes diferentes (a última parte do Exercício :exref:`ex_design-space-implied-weighting` investiga essa diferença), e o que se pede que a rede produza continua importando.

<!--en:9e162eeb-->
### A Tabela do EDM

<!--en:0417e37d-->
Nas colunas de Karras et al., que chamam seu próprio método de EDM, três modelos da :numref:`tab_diffusion_models` e o próprio EDM são descritos da seguinte forma:

<!--en:6f21075b-->
| método | treinamento: caminho, níveis, ponderação | saída da rede | amostrador |

<!--en:fae3b5a9-->
| DDPM | VP, $\beta$ linear, $t$ uniforme, perda simples | ruído | cadeia ancestral, 1000 passos |

<!--en:94398cef-->
| NCSN | $\mathbf{x}_0 + \sigma\boldsymbol\epsilon$, escada geométrica de $\sigma$, peso $\sigma^2$ | escore | dinâmica de Langevin recozida |

<!--en:f2a6dd45-->
| flow matching | linear, $t$ uniforme | velocidade | Euler ou um solucionador adaptativo de EDO |

<!--en:f6561eeb-->
| EDM | $\log \bar\sigma \sim \mathcal{N}(-1.2, 1.2^2)$, peso $1/c_{\mathrm{out}}^2$ | imagem limpa pré-condicionada | Heun na grade com $\rho = 7$ |

<!--en:b9134297-->
O NCSN :cite:`song2019generative` (:numref:`sec_mdl-score-based-generative-modeling`) nunca reescalona os dados ($\alpha = 1$), a perspectiva de *explosão de variância* (variance-exploding). O EDM trabalha nessas coordenadas em qualquer caminho, $\bar{\mathbf{x}} = \mathbf{x}/\alpha$ com nível de ruído $\bar\sigma = \sigma/\alpha$, tal como `ode_sample` faz.

<!--en:6837bc90-->
A nova coluna do EDM é essa parametrização: o que a rede produz e como sua entrada e sua saída são escalonadas. Duas considerações a determinam. A primeira é a escala. A rede $F$ compartilha seus pesos entre os níveis de ruído, de modo que deve receber entradas e produzir saídas de variância unitária em cada nível. Para dados com média zero e desvio padrão $\sigma_{\mathrm{data}}$, o removedor de ruído é

<!--en:18a3f227-->
e ele é treinado em $\|D - \mathbf{x}_0\|^2$ com peso $1/c_{\mathrm{out}}^2$, o que também fornece a $F$ um alvo de variância unitária (o Exercício :exref:`ex_design-space-edm-preconditioning` deduz os coeficientes). Sob baixo ruído, o removedor de ruído repassa sua entrada diretamente ($c_{\mathrm{skip}} \to 1$, $c_{\mathrm{out}} \to 0$) e $F$ apenas a corrige; sob alto ruído, a saída é a estimativa de $F$ escalonada para os dados ($c_{\mathrm{skip}} \to 0$, $c_{\mathrm{out}} \to \sigma_{\mathrm{data}}$). Para dados não centralizados, a dedução permanece válida usando a raiz do valor quadrático médio no lugar de $\sigma_{\mathrm{data}}$, pois toda variância nela passa a ser um segundo momento em torno de zero. Karras et al. utilizam $\sigma_{\mathrm{data}} = 0.5$ para suas imagens naturais; mediremos esse valor em nossos próprios dados mais adiante.

<!--en:57e688b3-->
O argumento de escala também mostra o que dá errado com um preditor puro de ruído. Ele converte sua saída em uma imagem limpa dividindo pelo coeficiente de sinal, $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$, e no caminho VP temos $\alpha_1 \approx 0.007$, de modo que perto do ruído puro a divisão amplifica o erro de ruído em cerca de 150 vezes. A perda de ruído, quase satisfeita ali simplesmente copiando a entrada, não tem incentivo para reduzir seu erro abaixo de uma parte em 150, precisão exigida pela divisão. O EDM nunca divide por um número pequeno.

<!--en:7e510ca4-->
A segunda consideração é o que uma rede finita consegue representar. Uma imagem situa-se próxima a um conjunto de dimensão muito menor que sua contagem de pixels, enquanto o ruído preenche todas as dimensões. Sob alto ruído, onde a rede precisa produzir uma imagem inteira a partir de pouco sinal, a imagem limpa é a saída mais fácil, e ali $c_{\mathrm{skip}} \to 0$ e $F$ prevê uma imagem limpa escalonada; sob baixo ruído, $F$ prevê um múltiplo do ruído, uma pequena correção à sua entrada. :citet:`Li.He.2026` levam esse argumento ao limite: transformers operando sobre patches grandes de pixels falham ao prever o ruído ou a velocidade, mas funcionam ao prever a imagem limpa.

<!--en:95b3ab72-->
`EDM` encapsula uma rede $F(\mathbf{x}, t)$ com esse pré-condicionamento nas coordenadas de um caminho ($c_{\mathrm{in}} \bar{\mathbf{x}} = \mathbf{x}/n$ com $n^2 = \sigma^2 + \alpha^2 \sigma_{\mathrm{data}}^2$, finito mesmo em $\alpha = 0$) e prevê a imagem limpa; `edm_loss` sorteia os níveis log-normais e aplica o peso. Karras et al. também fornecem à rede o nível de ruído na forma $\tfrac14 \log \bar\sigma$. Nosso `EDM` passa o instante $t$ do caminho, como todos os demais modelos deste capítulo, de modo que as comparações abaixo alteram apenas a saída.

<!--en:57930892-->
### Níveis de Ruído e Escalas de Imagem

<!--en:ca5a8afc-->
O que um nível de ruído remove de uma imagem? Sob uma transformada de Fourier bidimensional ortonormal, um ruído branco de desvio padrão $\sigma$ tem potência $\sigma^2$ em todas as frequências, ao passo que imagens concentram sua potência nas baixas frequências; uma frequência fica oculta assim que a potência do ruído supera a da imagem. A célula traça a potência das imagens de teste, calculada em média sobre anéis de raio $r$ ciclos por imagem, contra três níveis de ruído.

<!--en:c802195a-->
A potência da imagem cai três ordens de grandeza entre um e quatorze ciclos por imagem. O ruído em $\sigma = 0.1$ permanece abaixo dela em toda parte, $\sigma = 0.3$ oculta os anéis a partir de cerca de 9 ciclos por imagem e $\sigma = 1$ a partir de cerca de 4. Adicionar ruído atua, portanto, como um filtro passa-baixas cuja frequência de corte diminui à medida que $\sigma$ cresce, e a amostragem procede do global ao fino: os passos de alto ruído decidem a silhueta de uma peça de roupa, e os últimos passos, sua textura :cite:`Dieleman.2024`.

<!--en:6a735f81-->
Essa mesma perspectiva explica por que um cronograma depende da resolução. Em $56 \times 56$ com o mesmo ruído por pixel, tirar a média de cada bloco $2 \times 2$ recupera a imagem $28 \times 28$, enquanto a média dos quatro valores de ruído tem variância $\sigma^2/4$: para a estrutura global, a razão sinal-ruído quadruplicou, e um cronograma ajustado em uma resolução torna-se fácil demais em uma resolução maior. :citet:`Hoogeboom.Heek.Salimans.2023` deslocam $\lambda_t$ para baixo pelo logaritmo da razão entre as contagens de pixels (Exercício :exref:`ex_design-space-resolution-schedule`, :numref:`fig_diffusion-schedules`).

<!--en:d362d8b2-->
![Cronogramas de ruído no relógio de log-SNR: $\lambda_t$ em função de $t$ para os caminhos VP com $\beta$ linear, cosseno e linear, além do caminho cosseno deslocado para quatro vezes o comprimento lateral ($\lambda_t - \log 16$). O caminho VP termina em $\lambda \approx -10$, e os demais em $-\infty$. A faixa destaca a log-SNR na qual o ruído oculta a imagem acima de 6 ciclos por imagem no Fashion-MNIST.](../img/mdl-diffusion-schedules.svg)

<!--en:34ace9e9-->
A média por blocos também amplifica qualquer sinal que o final de um cronograma deixe escapar. Nosso caminho VP termina em $\lambda \approx -10$, onde a média de todos os 784 pixels tem razão sinal-ruído de no máximo $784\, e^{-10} \approx 0.04$, pequena demais para ser aproveitada. O cronograma do Stable Diffusion parava em uma log-SNR de cerca de $-5$ sobre variáveis latentes de $64 \times 64$ valores por canal, onde a média de um canal atinge $4096\, e^{-5} \approx 28$. O modelo aprendeu a depender do brilho remanescente e, como seu amostrador parte de ruído com média zero, não conseguia gerar imagens muito claras nem muito escuras :cite:`Lin.Liu.Li.ea.2024`.

<!--en:54be2b45-->
### Comparações de Um Fator por Vez

<!--en:7bc87fae-->
Podemos agora testar as escolhas em imagens, uma de cada vez. A base é a receita da :numref:`sec_diffusion-images`, a velocidade no caminho linear com $t$ uniforme, e cada uma das demais linhas altera um único elemento:

<!--en:5021597c-->
| linha | o que muda em relação à base |

<!--en:3f5d6a23-->
| `t logit-normal` | instantes logit-normais com $m = 0$, $s = 1$, escolha de :citet:`Esser.Kulal.Blattmann.ea.2024` |

<!--en:b7266e7d-->
| `t logit-normal, m = -0.5` | o mesmo, centrado em $t \approx 0.38$, mais perto dos dados |

<!--en:84eb6986-->
| `cosine path, v` | $\mathbf{v}$ no caminho cosseno, equivalente ao objetivo da base segundo a tabela de ponderações |

<!--en:4d3eb97f-->
| `t at EDM's levels` | níveis de ruído log-normais do EDM, servindo de controle para a próxima linha |

<!--en:2f9bbdbc-->
| `EDM, clean image` | imagem limpa pré-condicionada do EDM, com seus níveis e peso |

<!--en:e48d361a-->
Cada modelo é uma `d2l.UNet` incondicional de 64 canais, treinada por 5000 atualizações — um terço do orçamento da :numref:`sec_diffusion-images` — a partir de duas sementes; a base, o controle e o EDM, cuja comparação é a mais sutil de interpretar, recebem quatro sementes. Todos são amostrados a partir das mesmas 5000 imagens de ruído pelo método de Heun e avaliados pela distância de Fréchet (FD) contra 5000 imagens de teste. O amostrador levanta uma questão de justiça. O artigo original do EDM amostra em sua grade com $\rho = 7$, mas para um modelo treinado com instantes uniformes a :numref:`sec_diffusion-samplers` mostrou que essa grade não supera a grade linear nesse orçamento. Ela ainda pode favorecer um modelo treinado nos níveis do EDM, o que a linha de controle nos permite verificar. Uma comparação em apenas uma grade poderia, portanto, favorecer uma receita, de modo que cada modelo é amostrado em ambas: a grade do EDM (49 avaliações) e a grade linear (48). A célula mede primeiro os pixels, para obter $\sigma_{\mathrm{data}}$ do EDM, e o piso da :numref:`subsec_diffusion-fd-reference`, a FD entre dois conjuntos de imagens reais.

<!--en:ad2a398a-->
O Fashion-MNIST é composto majoritariamente por fundo preto: os pixels têm média de $-0.43$ e raiz do valor quadrático médio de $0.83$, bem acima de $0.5$ do artigo, e a célula passa o valor medido para `EDM`. Dois conjuntos de 5000 imagens reais pontuam pouco abaixo de $0.2$ um contra o outro.

<!--en:558a9e89-->
`logit_normal_loss` é `regression_loss` com instantes logit-normais no lugar de instantes uniformes. No caminho linear, $\bar\sigma = t/(1 - t)$, logo $\log \bar\sigma = m + s n$: com $m = -1.2$ e $s = 1.2$, o modelo de velocidade treina nos níveis log-normais do EDM, e a linha com esse nome difere da linha do EDM apenas na parametrização e no peso. Trata-se também de uma distribuição logit-normal centrada ainda mais perto dos dados que a linha com $m = -0.5$, em $t \approx 0.23$.

<!--en:000ebe4f-->
O laço treina cada receita, amostra todos os modelos em ambas as grades a partir do mesmo ruído e exibe, para cada linha e grade, a FD média entre as sementes seguida da FD de cada semente entre parênteses. Um resultado pode ser previsto antes da execução: a perda em $\mathbf{v}$ no caminho cosseno é o objetivo da base em outras coordenadas, portanto não deve se sair pior.

<!--en:ec06881c-->
Em 5000 atualizações (um quarto do orçamento de 20 000 passos que usaremos para difusão latente na :numref:`sec_diffusion-latent`), esta tabela mede a qualidade das amostras no início do treinamento em múltiplas sementes sobre duas grades de amostragem:

<!--en:f77f3b0c-->
1. **Sensibilidade à grade de amostragem:** todo modelo de velocidade treinado no caminho linear (incluindo o controle treinado nos níveis de ruído do EDM) alcança uma FD $0.3$–$1.3$ menor na grade linear do que na grade do EDM, ao passo que o modelo EDM pré-condicionado é insensível à escolha da grade. Treinar nos níveis do EDM, por si só, não torna sua grade a melhor opção.

<!--en:3b9a57ca-->
2. **Distribuição dos níveis de ruído de treinamento:** centralizar os instantes de treinamento logit-normais em $m = 0$ ($t = 0.5$) degrada a FD em $1.1$–$1.3$ na grade do EDM ($0.5$–$0.75$ na grade linear) em relação a $t$ uniforme. Deslocar o centro da logit-normal em direção aos dados ($m = -0.5$, $t \approx 0.38$) ou usar os níveis do EDM ($m = -1.2$, $t \approx 0.23$) elimina esse déficit.

<!--en:d393d409-->
3. **Alvo e pré-condicionamento:** na grade linear, a receita base de velocidade, a previsão de $\mathbf{v}$ no caminho cosseno e o EDM atingem faixas sobrepostas de FD entre as sementes.

<!--en:720c53b4-->
As amostras da primeira semente na grade do EDM, uma linha por receita na ordem da tabela, geradas a partir das mesmas dez imagens de ruído:

<!--en:3dfb4f58-->
Na maioria das colunas, todas as seis receitas geram a mesma peça de roupa a partir do mesmo ruído, diferindo apenas nos detalhes; somente em poucas colunas a peça muda de categoria. As receitas aprendem praticamente o mesmo mapeamento de ruído para imagem, como se espera de uma mesma média a posteriori sob diferentes ponderações.

<!--en:380c91a7-->
A perda de teste por nível localiza o déficit do modelo logit-normal centralizado. A célula avalia esse modelo e a base em níveis individuais de ruído, sobre as mesmas 2000 imagens de teste e o mesmo ruído.

<!--en:a380813f-->
Em $t = \tfrac12$, onde cai a maior parte de seus instantes de treinamento, o modelo logit-normal é ligeiramente melhor que a base (perda de 127 contra 131); em $t = 0.01$, é muito pior (cerca de 670 a 700 contra 420 a 440). Ele sorteia menos de um instante de treinamento em três mil abaixo de $t = 0.03$, onde instantes uniformes sorteiam três em cem, e os últimos passos de todo amostrador usam esses níveis para definir os detalhes finos. Esser et al. escolheram esse centro para as variáveis latentes de imagens muito maiores; pelo argumento de escala acima, uma imagem $28 \times 28$ define sua estrutura sob menos ruído, e a linha deslocada move os níveis de treinamento para lá.

<!--en:87a4e31b-->
### Escolhendo uma Receita

<!--en:00eb6a2c-->
Para um novo modelo, três regras de projeto emergem de nossa análise:

<!--en:4754eb46-->
1. **Escolha um alvo bem condicionado em um caminho que atinja ruído puro ($\alpha_1 = 0$):** a previsão de velocidade no caminho linear, a previsão de $\mathbf{v}$ no caminho cosseno e o pré-condicionamento do EDM permanecem bem escalonados em ambas as extremidades de $[0, 1]$, ao passo que a previsão pura de ruído divide por $\alpha_t \to 0$ ao reconstruir $\hat{\mathbf{x}}_0$ sob alto ruído.

<!--en:60be8586-->
2. **Posicione os níveis de treinamento onde a estrutura espacial se forma:** para imagens $28 \times 28$, $t$ uniforme ou uma logit-normal deslocada para baixo ruído ($m < 0$) supera uma logit-normal centrada em $t = 0.5$; à medida que a resolução da imagem aumenta por um fator $r$, desloque a log-SNR para baixo em $\log r^2$ (:numref:`subsec_diffusion-design-space-scales`).

<!--en:c79081ca-->
3. **Escolha a ponderação da perda visando às amostras, não ao limite:** a ponderação $w(\lambda) \equiv 1$ treina o limite de verossimilhança e dedica grande parte do esforço aos detalhes finos de baixo ruído. Ponderações que atenuam alta log-SNR, como $w(\lambda) = e^{-\lambda/2}$ (flow matching e previsão de $\mathbf{v}$), são as que têm produzido boas amostras de imagens na prática :cite:`Kingma.Gao.2023`. Em nossa mistura, a ponderação do limite nem sequer deu à rede pequena sua melhor verossimilhança de fluxo.

<!--en:4b2b8d49-->
O padrão deste capítulo — regressão de velocidade no caminho linear com $t$ uniforme, integrada na grade linear — satisfaz esses critérios sem hiperparâmetros extras. Na :numref:`sec_diffusion-latent`, examinamos como evitar gastar avaliações da rede em detalhes de pixels de alta frequência movendo a difusão para um espaço latente aprendido.

<!--en:30ac03ff-->
## Resumo

<!--en:711539b9-->
Inverter a cadeia direta de adição de ruído define um modelo de variáveis latentes cuja log-verossimilhança negativa é limitada pelo ELBO, uma soma de erros de previsão de ruído ponderados por metade da queda de log-SNR por passo $\tfrac12(\lambda_{k-1} - \lambda_k)$, com limite de tempo contínuo $\frac12 \int \mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}\|^2\, d\lambda$. De forma mais geral, toda função objetivo padrão de difusão e de flow matching pode ser escrita em coordenadas de log-SNR como $\mathcal{L}_w = \frac12 \int w(\lambda)\, \mathbb{E}\|\hat{\boldsymbol\epsilon}_{\boldsymbol\theta} - \boldsymbol\epsilon\|^2\, d\lambda$, em que ponderações monotonicamente decrescentes $w(\lambda)$ correspondem a limites de verossimilhança sobre dados aumentados com ruído; em particular, o flow matching no caminho linear e a previsão de $\mathbf{v}$ no caminho cosseno compartilham $w(\lambda) \propto e^{-\lambda/2}$. Na mistura de três modas, uma rede treinada acompanha a log-verossimilhança negativa do oráculo exato dentro de $0.005$ nat tanto sob o ELBO contínuo quanto sob a fórmula de mudança de variáveis da EDO de fluxo de probabilidade, enquanto sob capacidade restrita $w(\lambda) \equiv 1$ produz um ELBO mais justo ao passo que a regressão de ruído não ponderada produz melhores verossimilhanças de fluxo e menos amostras desgarradas. Por fim, o pré-condicionamento do EDM escalona entradas da rede, conexões de atalho e alvos para variância unitária em todos os níveis de ruído e, como o ruído branco atua como um filtro passa-baixas em imagens naturais, aumentar a resolução da imagem por um fator $r$ requer deslocar o cronograma de log-SNR para baixo em $2 \log r$.

<!--en:2294243a-->
## Exercícios

<!--en:ea86337d-->
1. [code] **Os pesos do limite.** ● Seja $\omega_k$ o peso na :eqref:`eq_diffusion-lt-eps`.
    1. Calcule $\omega_k$ para $\nu_k = \beta_k$ e para $\nu_k = \tilde\beta_k$ em cada passo $k = 2, \ldots, 1000$ da cadeia VP e trace ambos em um eixo logarítmico. Que fração de $\sum_k \omega_k$ está concentrada nos passos $k \le 20$ em cada escolha? Que fração a perda simples coloca ali?
    1. Avalie o limite da cadeia :eqref:`eq_diffusion-elbo-terms` na mistura com o preditor exato de ruído, $\nu_k = \tilde\beta_k$, e o termo de reconstrução do texto no nível de ruído do passo 1. Compare-o com a verdadeira log-verossimilhança negativa e com o limite contínuo do texto. Pelo exemplo de dois passos do texto, quais passos você esperaria que contribuíssem com a maior parte do excesso, e por quê?
    1. Uma estimativa por minilote do limite da cadeia sorteia $k$ uniformemente. :citet:`Nichol.Dhariwal.2021`, em vez disso, sorteiam $k$ com probabilidade $p_k$ proporcional à raiz do valor quadrático médio do valor por amostra de $L_{k-1}$ e dividem o termo sorteado por $p_k$. Por que isso reduz a variância da estimativa? Quais passos tal amostrador sortearia com maior frequência na mistura?
   :exlabel:`ex_design-space-weights-of-the-bound`

<!--en:2c7944c6-->
1. **A ponderação implícita.** Use a :eqref:`eq_diffusion-weighted-loss`.
    1. Mostre que a perda de velocidade no caminho linear com $t$ uniforme tem $w(\lambda) \propto e^{-\lambda/2}$, e que a perda em $\mathbf{v}$ no caminho cosseno $\alpha_t = \cos\frac{\pi t}{2}$, $\sigma_t = \sin\frac{\pi t}{2}$ tem a mesma ponderação.
    1. Mostre que a perda de ruído no caminho cosseno com $t$ uniforme tem $w(\lambda) \propto \operatorname{sech}(\lambda/2)$, e calcule $w$ para a perda de ruído e para a perda em $\mathbf{v}$ no caminho VP com $\beta$ linear `vp`.
    1. Quais dessas ponderações são monótonas em $\lambda$? Quais níveis de ruído a perda de ruído no caminho VP subpondera em relação à perda em $\mathbf{v}$ no mesmo caminho, e por qual fator em seu último passo?
    1. (Código.) Pela primeira parte, a perda em $\mathbf{v}$ no caminho cosseno e a perda de velocidade no caminho linear são um único objetivo; contudo, a comparação do texto treina duas redes diferentes com elas. Avalie os dois modelos da primeira semente da comparação em níveis individuais de ruído, como faz a última célula da comparação, após converter ambas as saídas em previsões de ruído na mesma $\lambda$ com `make_pred`. Em quais níveis eles diferem? Os dois caminhos alimentam a rede com o mesmo ponto em escalas diferentes: qual escala a entrada de cada caminho tem em $t = 1/2$, e como essa diferença pode explicar o que você observa?
   :exlabel:`ex_design-space-implied-weighting`

<!--en:4a91eff7-->
1. [code] **Verossimilhanças em muitas dimensões.** ● Em $d$ dimensões, a divergência exata em `pf_nll` exige $d$ derivadas em modo direto por avaliação. Substitua-a pela estimativa de traço de Hutchinson $\mathbf{r}^\top (\partial \mathbf{u}/\partial \mathbf{x})\, \mathbf{r}$ da :numref:`sec_mdl-neural-odes-cnf` com um vetor de Rademacher $\mathbf{r}$ por passo, o que exige apenas uma derivada :cite:`Grathwohl.Chen.Bettencourt.ea.2018`.
    1. Mostre que a estimativa resultante de $\log p$ é não viesada. A variância de uma sonda é deduzida na primeira parte do Exercício :exref:`ex_mdl-odes-solvers-hutchinson-variance` da :numref:`sec_mdl-neural-odes-cnf`; meça o desvio padrão da estimativa por ponto na mistura e compare-o com a diferença de poucos milésimos de nat entre a rede treinada e o campo exato. Quantas sondas por passo, ou quantos pontos, são necessários para resolver essa diferença?
    1. Aplique a estimativa ao modelo base da comparação (a velocidade no caminho linear) em 100 imagens de teste, após somar ruído uniforme com a largura de um nível de cinza, $2/255$, a cada pixel. Reporte o resultado em bits por dimensão, $\big(-\log p(\mathbf{x})/d + \log 127.5\big)/\log 2$, que contabiliza os bits por pixel da imagem de 8 bits. Uma densidade uniforme sobre os 256 níveis de cinza pontua exatamente 8 bits; um modelo funcional pontua bem menos, alguns bits ou menos, e um valor próximo ou acima de 8 geralmente indica um $\log 127.5$ ausente ou um erro de sinal. O que 15 000 atualizações mudariam?
   :exlabel:`ex_design-space-hutchinson`

<!--en:063a1299-->
1. **Resolução e o cronograma.** Escreva $\mathrm{SNR}_t = \alpha_t^2/\sigma_t^2$ para dados com variância unitária por pixel.
    1. Mostre que multiplicar os dados por uma constante $\kappa$ multiplica a razão entre a variância do sinal e a do ruído em $\mathbf{x}_t$ por $\kappa^2$ em todo $t$.
    1. Aumente a amostragem de cada imagem para $28 r \times 28 r$ pixels repetindo cada pixel em um bloco $r \times r$, e adicione ruído à imagem ampliada com o mesmo cronograma. Mostre que tirar a média da imagem ruidosa sobre os blocos produz a imagem original com razão $r^2\, \mathrm{SNR}_t$.
    1. Para $r = 32$, uma imagem $896 \times 896$, calcule $r^2\, \mathrm{SNR}_1$ para `vp` e encontre o instante do caminho $28 \times 28$ que possui a mesma razão. O que esse resultado implica para um modelo $896 \times 896$ treinado com esse cronograma cujo amostrador parte de ruído puro?
    1. Qual deslocamento de $\lambda_t$ faz com que a imagem grande tirada em média por blocos percorra as mesmas razões que o modelo $28 \times 28$? Compare-o com o deslocamento de :citet:`Hoogeboom.Heek.Salimans.2023`.
    1. (Código.) Aumente a resolução do Fashion-MNIST para $56 \times 56$ repetindo pixels e treine nele a receita base da comparação duas vezes — uma no caminho linear e outra com $\lambda_t$ deslocada de $-\log 4$ — a partir de duas sementes cada. O deslocamento ajuda mais do que a dispersão entre sementes, como a quarta parte leva a esperar?
   :exlabel:`ex_design-space-resolution-schedule`

<!--en:23666b3c-->
1. **A distribuição a posteriori direta.** Deduza a :eqref:`eq_diffusion-posterior`.
    1. Escreva

       $$q(\mathbf{x}_{k-1} \mid \mathbf{x}_k, \mathbf{x}_0) \propto q(\mathbf{x}_k \mid \mathbf{x}_{k-1})\, q(\mathbf{x}_{k-1} \mid \mathbf{x}_0)$$

       como o produto de duas gaussianas em $\mathbf{x}_{k-1}$, some suas precisões e combine suas médias proporcionalmente à precisão.
    1. Mostre que $\tilde\beta_k \le \beta_k$, com igualdade somente se $\sigma_{k-1}^2 = 1$. Em que parte da cadeia $\tilde\beta_k$ é muito menor que $\beta_k$?
    1. No exemplo de dois passos do texto, suponha que os dados sejam $\mathcal{N}(0, a^2)$. Mostre que a variância $\nu_2$ que minimiza o limite é $\mathrm{Var}(x_1 \mid x_2)$, e que ela se iguala a $\tilde\beta_2$ quando $a \to 0$ e a $\beta_2$ em $a = 1$, as duas escolhas de :citet:`ho2020denoising`.
   :exlabel:`ex_design-space-forward-posterior`

<!--en:fbc3f79d-->
1. **Pré-condicionamento do EDM.** ● Suponha que $\mathbf{x}_0$ tenha média zero e variância por coordenada $\sigma_{\mathrm{data}}^2$, independente do ruído.
    1. Escolha $c_{\mathrm{in}}$ de modo que a entrada $c_{\mathrm{in}}(\mathbf{x}_0 + \bar\sigma\boldsymbol\epsilon)$ de $F$ tenha variância unitária. Escrevendo o alvo de treinamento de $F$ como $(\mathbf{x}_0 - c_{\mathrm{skip}}\, \bar{\mathbf{x}})/c_{\mathrm{out}}$, escolha $c_{\mathrm{skip}}$ para minimizar sua variância e, em seguida, $c_{\mathrm{out}}$ para tornar essa variância igual a um. Confira o resultado com a :eqref:`eq_diffusion-edm-precond`. Repita com segundos momentos no lugar das variâncias para dados cuja média não seja zero e mostre que $\sigma_{\mathrm{data}}$ se torna a raiz do valor quadrático médio.
    1. Mostre que a perda $\|D - \mathbf{x}_0\|^2 / c_{\mathrm{out}}^2$ é igual a $\|F - \textrm{target}\|^2$ e que, escrita como perda de ruído, ela corresponde ao erro de ruído multiplicado por $(e^{-\lambda} + \sigma_{\mathrm{data}}^2)/\sigma_{\mathrm{data}}^2$.
    1. Com $\log \bar\sigma \sim \mathcal{N}(-1.2, 1.2^2)$, mostre que a ponderação do EDM é $w(\lambda) \propto \mathcal{N}(\lambda; 2.4, 2.4^2)\, (e^{-\lambda} + \sigma_{\mathrm{data}}^2)$. Onde fica seu pico? :citet:`Kingma.Gao.2023` a tornam monótona mantendo-a em seu valor de pico para todo $\lambda$ abaixo do pico. Pelo teorema do texto, no que essa modificação transforma o objetivo do EDM?
   :exlabel:`ex_design-space-edm-preconditioning`

<!--en:c9739d21-->
[Discussões](https://d2l.discourse.group/t/36891)

<!--en:0d841739-->
Verossimilhança, Ponderação e o Espaço de Projeto de Difusão<br>**limite variacional (ELBO) · ponderações de log-SNR w(λ) · verossimilhança da EDO de fluxo de probabilidade · pré-condicionamento EDM · escalonamento de resolução**

<!--en:4281c7c2-->
::: {.slide title="Como a Regressão de Ruído se Relaciona com a Máxima Verossimilhança?"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:a61dd408-->
- **1. Limite variacional (ELBO):** sohl-Dickstein et al. (2015) e Ho et al. (2020) mostraram que a cadeia reversa é um modelo de variáveis latentes cuja NLL é limitada por erros ponderados de previsão de ruído.

<!--en:c4e1be51-->
- **2. Verossimilhança da EDO de fluxo de probabilidade:** song et al. (2021) integraram $-\nabla \cdot \mathbf{u}_t(\mathbf{x}_t)$ ao longo da trajetória determinística da EDO para obter a log-densidade exata $\log p_{\boldsymbol\theta}(\mathbf{x}_0)$.

<!--en:092fc48b-->
- **3. Ponderação de log-SNR $w(\lambda)$:** kingma e Gao (2023) provaram que toda função objetivo de difusão e de fluxo se reduz a $\frac{1}{2}\int w(\lambda)\,\mathbb{E}\|\hat{\boldsymbol\epsilon}_{\boldsymbol\theta} - \boldsymbol\epsilon\|^2\,d\lambda$.

<!--en:c410087f-->
::: {.slide title="A Cadeia Reversa como um Modelo de Variáveis Latentes (ELBO)"}

<!--en:37bbea7c-->
[Limite Superior Variacional para a Log-Verossimilhança Negativa]{.kicker}

<!--en:309c4dd4-->
- **Folga exata de Jensen:** a folga do limite é $D_{\textrm{KL}}\big(q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) \,\|\, p_{\boldsymbol\theta}(\mathbf{x}_{1:T} \mid \mathbf{x}_0)\big)$, anulando-se quando a cadeia reversa coincide com a verdadeira distribuição a posteriori reversa no tempo.

<!--en:a95eaeed-->
- **Penalidade por queda de modas:** em média sobre $p(\mathbf{x}_0)$, $\mathbb{E}_p[L(\mathbf{x}_0)] \ge H(p) + D_{\textrm{KL}}(p \,\|\, p_{\boldsymbol\theta})$, impondo uma forte penalidade a qualquer moda descartada.

<!--en:7e0bcafe-->
::: {.slide title="Decompondo Telescopicamente o ELBO em Divergências KL por Passo"}

<!--en:f7e11043-->
[Termos a Priori, de Remoção de Ruído e de Reconstrução]{.kicker}

<!--en:2fc0c7b3-->
- **Cancelamento telescópico de Bayes:** reescrever $q(\mathbf{x}_k \mid \mathbf{x}_{k-1}, \mathbf{x}_0)$ via regra de Bayes cancela as marginais intermediárias para $k = 2, \ldots, T$.

<!--en:2f71a1eb-->
- **Posteriori gaussiana tratável:** condicionar em ambas as extremidades $(\mathbf{x}_0, \mathbf{x}_k)$ torna $q(\mathbf{x}_{k-1} \mid \mathbf{x}_k, \mathbf{x}_0) = \mathcal{N}(\tilde{\boldsymbol\mu}_k, \tilde\beta_k\mathbf{I})$ uma gaussiana exata com $\tilde\beta_k = \beta_k\sigma_{k-1}^2/\sigma_k^2 < \beta_k$.

<!--en:1a7300f4-->
::: {.slide title="Exemplo Resolvido: ELBO Exato de Dois Passos em Dados N(0, 1)"}

<!--en:348c8689-->
[Verificando Cada Termo à Mão]{.kicker}

<!--en:83f3a18f-->
Considere dados normais padrão $1\text{D}$ $x_0 \sim \mathcal{N}(0, 1)$, uma cadeia de $T = 2$ com $\beta_1 = \beta_2 = \frac{1}{2}$ ($\alpha_1^2 = \frac{1}{2}, \alpha_2^2 = \frac{1}{4}$), preditores ótimos de média a posteriori e variância reversa $\nu_k = \beta_k$:

<!--en:003b251a-->
- **Exatidão em dois passos:** mesmo com passos gigantes $\beta_k = 0.5$, a soma iguala a entropia diferencial exata $\frac{1}{2}\log(2\pi e) \approx 1.419$ nats de $\mathcal{N}(0, 1)$.

<!--en:1442141e-->
- **Por que $\nu_2 = \beta_2 = \frac{1}{2}$ supera $\nu_2 = \tilde\beta_2 = \frac{1}{3}$ aqui:** a distribuição a posteriori direta $q(x_1 \mid x_2, x_0)$ conhece $x_0$ (portanto sua variância condicional é $\tilde\beta_2 = \frac{1}{3}$), ao passo que o passo reverso $p_{\boldsymbol\theta}(x_1 \mid x_2)$ *não* conhece $x_0$ — definir $\nu_2 = \tilde\beta_2$ subestima a verdadeira variância reversa e infla o limite para $1.466$ nats.

<!--en:58db2a50-->
::: {.slide title="Da Divergência KL Gaussiana à Regressão Ponderada por Log-SNR"}

<!--en:30ed93cd-->
[Deduzindo a Integral do ELBO em Tempo Contínuo]{.kicker}

<!--en:16fe3620-->
- **O peso do ELBO é metade da queda de log-SNR:** para $\nu_k = \tilde\beta_k$, o peso da divergência KL gaussiana de cada passo se simplifica para $\frac{1}{2}(e^{\lambda_{k-1} - \lambda_k} - 1) \approx \frac{1}{2}(\lambda_{k-1} - \lambda_k)$.

<!--en:aceb3a82-->
- **Limite de tempo contínuo ($T \to \infty$, Kingma et al., 2021):** a soma de Riemann sobre $\Delta\lambda_k$ converge para uma integral invariante ao cronograma com ponderação constante $w(\lambda) \equiv 1$.

<!--en:141494df-->
::: {.slide title="Inspecionando os Pesos do ELBO Discreto ao Longo da Cadeia VP"}

<!--en:40785f49-->
[Por Que o DDPM Descartou os Pesos Variacionais]{.kicker}

<!--en:f730876f-->
Avaliar os pesos discretos do ELBO $\omega_k$ para $\nu_k = \beta_k$ e $\nu_k = \tilde\beta_k$ ao lado de $\frac{1}{2}(\lambda_{k-1} - \lambda_k)$ na cadeia VP de $T = 1{,}000$ revela uma forte assimetria em direção a $k \to 0$:

<!--en:03fe670d-->
- **Pico intenso de peso perto dos dados limpos ($k \le 10$):** como $\sigma_k^2$ começa perto de zero, a log-SNR cai $\approx 0.78$ em $k = 2$ e $\approx 0.16$ em $k = 10$, contra cerca de $0.01$–$0.02$ para $k \ge 100$.

<!--en:a030dcb4-->
- **Por que $L_{\textrm{simple}}$ define todos os pesos como $1$:** o ELBO verdadeiro concentra cerca de um quinto de seu peso nos primeiros 20 de 1000 passos ($k \le 20$), cerca de dez vezes a fração atribuída pela ponderação uniforme, e esses passos correspondem a perturbações imperceptíveis de baixo ruído nos pixels; a ponderação uniforme dos passos concentra capacidade nos níveis intermediários de ruído, onde se forma a estrutura global da imagem.

<!--en:6a08f491-->
::: {.slide title="Verossimilhança Exata de Fluxo vs. ELBO Contínuo"}

<!--en:4dcc0c27-->
[Medindo a Densidade Aprendida contra o Valor Real de 2.47 Nats]{.kicker}

<!--en:11f9d680-->
Ao longo de qualquer trajetória da EDO de fluxo de probabilidade $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$, a log-densidade evolui segundo a fórmula instantânea de mudança de variáveis $d\log p_t(\mathbf{x}_t)/dt = -\nabla \cdot \mathbf{u}_t(\mathbf{x}_t)$:

<!--en:c6e4ee17-->
**A menos de $0.005$ nat da máxima verossimilhança:** integrar `pf_nll` via RK4 de 100 passos e estimar o ELBO contínuo estratificado `bound` confirmam que o MLP treinado acompanha o campo analítico exato da mistura dentro de **$0.002$–$0.005$ nats**.

<!--en:7bfce0e4-->
::: {.slide title="Gargalo de Capacidade: Ponderação ELBO vs. Perda Simples"}

<!--en:5809455f-->
[Quando a Ponderação da Perda Importa?]{.kicker}

<!--en:7c226828-->
Com capacidade abundante (`width = 256`), qualquer ponderação positiva atinge o oráculo exato. Quando a capacidade é restrita (`width = 32`), a ponderação decide onde o erro de aproximação se concentra:

<!--en:eeed3623-->
- **Em `width = 32`, cada ponderação vence em seu próprio objetivo:** $\lambda$ uniforme (`bound`) alcança um ELBO menor em $0.01$–$0.02$ nats porque aloca $>35\%$ dos sorteios de treinamento em $\lambda > 2$ (dados quase limpos).

<!--en:f59480e4-->
- **A perda simples vence na verossimilhança de fluxo e nas amostras:** $t$ uniforme (`simple`) aloca $90\%$ dos sorteios no regime ruidoso de transporte ($\lambda < 2$), produzindo melhores verossimilhanças exatas da EDO (`flow - exact`) e menos amostras desgarradas ($1.6\%$ vs. $2.2\%$).

<!--en:5a8d2c84-->
::: {.slide title="Unificando Todos os Objetivos via Ponderação de Log-SNR w(λ)"}

<!--en:1ce34103-->
[A Forma Integral Canônica (Kingma e Gao, 2023)]{.kicker}

<!--en:8b74b111-->
- **ELBO contínuo ($w(\lambda) = 1$):** constante em todas as escalas; treina o limite de verossimilhança nos dados limpos.

<!--en:153bde80-->
- **Flow matching e previsão de $\mathbf{v}$ em cosseno ($w(\lambda) = e^{-\lambda/2}$):** monotonicamente decrescente; equivale a um ELBO em dados aumentados com ruído.

<!--en:e22abeaf-->
- **DDPM simples, ruído linear e EDM:** curvas em forma de sino focadas na estrutura perceptiva de SNR intermediária (não são limites de verossimilhança).

<!--en:cbff5474-->
::: {.slide title="Verificando a Identidade entre Flow Matching e Previsão de v"}

<!--en:ab304e64-->
[Verificação de w(λ) por Diferenciação Automática]{.kicker}

<!--en:7aeff404-->
Calcular $w(\lambda) = 2\,c(t)\,|dt/d\lambda|$ numericamente via diferenciação automática em modo direto confirma que a regressão de velocidade no caminho linear e a previsão de $\mathbf{v}$ no caminho cosseno compartilham exatamente a mesma ponderação $e^{-\lambda/2}$:

<!--en:53294845-->
::: {.slide title="Por Que Ponderações Monótonas São Limites de Verossimilhança"}

<!--en:207e7df2-->
[Interpretação de Dados Aumentados com Ruído e Amostragem de Tempo]{.kicker}

<!--en:676be692-->
- **Base de funções degrau:** uma ponderação em degrau $w_\mu(\lambda) = \mathbf{1}\{\lambda \le \mu\}$ é o ELBO contínuo exato para dados pré-corrompidos até o nível de log-SNR $\mu$.

<!--en:848fb639-->
- **$w(\lambda)$ monotonicamente decrescente = mistura de limites (Kingma e Gao, 2023):** qualquer $w'(\lambda) \le 0$ se decompõe como $\int w_\mu(\lambda)\,(-w'(\mu))\,d\mu$ — uma média de ELBOs sobre dados aumentados com ruído.

<!--en:5db3897b-->
- **Amostragem de tempo $p(t)$ como multiplicador:** sortear $\operatorname{logit}(t) \sim \mathcal{N}(m, s^2)$ multiplica $w(\lambda)$ por uma curva em sino em $\lambda$ centrada em $\lambda = -2m$ (no caminho linear, $\lambda = -2\operatorname{logit} t$).

<!--en:363d7217-->
::: {.slide title="O Espaço de Projeto do EDM e o Pré-Condicionamento da Rede"}

<!--en:f0925f8f-->
[Entradas, Conexões de Atalho e Alvos com Variância Unitária]{.kicker}

<!--en:33213342-->
- **Normalização exata para variância unitária (Karras et al., 2022):** com $n = \sqrt{\bar\sigma^2 + \sigma_{\mathrm{data}}^2}$, definir $c_{\mathrm{in}} = 1/n$, $c_{\mathrm{skip}} = \sigma_{\mathrm{data}}^2/n^2$ e $c_{\mathrm{out}} = \bar\sigma\sigma_{\mathrm{data}}/n$ normaliza tanto as entradas da rede quanto os alvos de treinamento para variância unitária em todo $\bar\sigma \in [0.002, 80]$.

<!--en:b8dce2d1-->
- **Interpolação adaptativa do alvo:** desloca suavemente $F_{\boldsymbol\theta}$ da previsão dos dados limpos $\mathbf{x}_0/\sigma_{\mathrm{data}}$ sob ruído alto para $-\boldsymbol\epsilon$ sob ruído baixo.

<!--en:854aede5-->
::: {.slide title="Implementando o Pré-Condicionamento EDM e a Perda Log-Normal"}

<!--en:2b9c6183-->
[Encapsulando Qualquer Caminho em Coordenadas de Variância Unitária]{.kicker}

<!--en:457d9dc1-->
Em coordenadas do caminho $\mathbf{x} = \alpha\mathbf{x}_0 + \sigma\boldsymbol\epsilon$, o denominador normalizador $n = \sqrt{\sigma^2 + (\alpha\sigma_{\mathrm{data}})^2}$ permanece estritamente positivo mesmo quando $\alpha_1 = 0$:

<!--en:4914589b-->
::: {.slide title="Implementando o Pré-Condicionamento EDM e a Perda Log-Normal (cont.)"}

<!--en:2b9c6183-2-->
[Encapsulando Qualquer Caminho em Coordenadas de Variância Unitária]{.kicker}

<!--en:c0bc0f44-->
`edm_loss` sorteia níveis de ruído log-normais $\bar\sigma$ e pondera cada erro quadrático por $1/c_{\mathrm{out}}^2$:

<!--en:10fe255f-->
::: {.slide title="Por Que o Ruído Branco Atua como um Filtro Passa-Baixas Espacial" layout="tight"}

<!--en:3d6f8902-->
[Espectro de Potência de Fourier de Imagens Naturais]{.kicker}

<!--en:b01a6590-->
Sob uma transformada de Fourier 2D ortonormal (`fft2`), o ruído gaussiano isotrópico $\sigma\boldsymbol\epsilon$ tem potência esperada constante $\sigma^2$ em todas as frequências espaciais $k$, ao passo que imagens naturais e de vestuário seguem um decaimento acentuado em lei de potência:

<!--en:c71aef0c-->
- **Decaimento espectral de três ordens de grandeza:** de $k = 1$ a $14$ ciclos por imagem no Fashion-MNIST, a potência do sinal cai $1{,}000\times$.

<!--en:fb35c2a7-->
- **Corte de SNR dependente da frequência:**
  - Em $\sigma = 1.0$, o ruído encobre todas as frequências $k \ge 4$ ciclos/imagem (restando apenas a silhueta global).
  - Em $\sigma = 0.3$, as frequências $k \ge 9$ ciclos/imagem ficam ocultas.
  - Em $\sigma = 0.1$, o sinal domina em todos os $14$ anéis de frequência.

<!--en:3cfe02bc-->
::: {.slide title="Escalonamento de Resolução e Vazamento no Final do Cronograma"}

<!--en:ed51feab-->
[Deslocando a Log-SNR em 2 log r em Resoluções Maiores]{.kicker}

<!--en:a53030b6-->
Como pixels vizinhos são fortemente correlacionados, aumentar a resolução da imagem de $H \times W$ para $(rH) \times (rW)$ altera fundamentalmente a SNR efetiva da estrutura espacial global:

<!--en:d9fba5dd-->
- **Ganho de SNR por média em blocos ($r^2\times$):** tirar a média de um bloco de $r \times r$ pixels preserva o sinal global enquanto divide a variância do ruído independente por pixel por $r^2$ — deslocando a log-SNR global para cima em $+2\log r$.

<!--en:ef44c4c5-->
- **Deslocamento do cronograma com a resolução (Hoogeboom et al., 2023):** para manter a estrutura global se formando no mesmo instante $t$, desloque o cronograma para baixo segundo $\lambda_t^{(r)} = \lambda_t^{(1)} - 2\log r$ (p. ex., $-\log 16 \approx -2.77$ para $4\times$ o comprimento lateral).

<!--en:8f952d7a-->
- **Vazamento de brilho na extremidade (Lin et al., 2024):** encerrar um cronograma em $\lambda_1 = -5$ em uma grade $64 \times 64$ deixa uma $\mathrm{SNR} = 4096\,e^{-5} \approx 28$ na média do canal, impedindo partidas de ruído com média zero de gerar imagens muito escuras ou muito claras.

<!--en:9f4ddae2-->
::: {.slide title="Ablação Controlada de Um Fator no Fashion-MNIST"}

<!--en:f0fca970-->
[Testando Distribuições de Tempo, Alvos e Grades]{.kicker}

<!--en:cf2c37dc-->
Partindo da receita base (velocidade no caminho linear, $t \sim U(0, 1)$, U-Net de 64 canais, $5{,}000$ atualizações), varia-se um eixo de projeto por linha ao longo de 2–4 sementes de treinamento e avalia-se a FD com Heun em 5000 amostras tanto na grade do EDM ($\rho = 7$) quanto na grade linear:

<!--en:380353a1-->
::: {.slide title="Diagnosticando a Escassez de Baixo Ruído na Logit-Normal"}

<!--en:eff9785e-->
[Por Que Instantes Logit-Normais Centralizados Prejudicam Peças 28×28]{.kicker}

<!--en:63d18fa7-->
Por que centralizar os instantes de treinamento logit-normais em $m = 0$ ($t = 0.5$) degradou a FD em $+0.5$ a $+1.3$, enquanto deslocar o centro para $m = -0.5$ ($t \approx 0.38$) ou $m = -1.2$ do EDM ($t \approx 0.23$) restaurou a qualidade máxima?

<!--en:72f1b51a-->
- **Escassez no regime de detalhes finos ($t \le 0.03$):** uma logit-normal padrão ($m = 0, s = 1$) aloca $< 1/3000$ de seus sorteios de treinamento abaixo de $t = 0.03$ (contra $3\%$ para $t$ uniforme), inflando a perda de velocidade de teste em $t = 0.01$ de **$430$ para $690$**.

<!--en:9bc31ffb-->
- **Dependência da resolução:** modelos latentes grandes de $512^2$ precisam de $m = 0$ porque a alta resolução eleva a SNR global; imagens pequenas de $28 \times 28$ formam sua estrutura sob menor ruído ($m < 0$).

<!--en:2d7a029d-->
::: {.slide title="Escolhendo uma Receita de Difusão: Três Regras de Projeto"}

<!--en:3feb0d15-->
[Sintetizando os Resultados Empíricos e Teóricos]{.kicker}

<!--en:f0b78cbc-->
Ao configurar uma receita de difusão ou de flow matching em um novo domínio ou resolução, três regras governam o espaço de projeto:

<!--en:4a5788e4-->
1. **Escolha um alvo bem condicionado em um caminho que atinja ruído puro ($\alpha_1 = 0$):** a previsão de velocidade no caminho linear, a previsão de $\mathbf{v}$ no caminho cosseno e o pré-condicionamento do EDM permanecem bem escalonados em ambas as extremidades de $[0, 1]$, evitando tanto a explosão por divisão quando $\alpha_1 \to 0$ quanto o vazamento de brilho ($\lambda_1 > -\infty$).

<!--en:eec46856-->
2. **Posicione os níveis de ruído de treinamento onde a estrutura espacial se forma:** imagens pequenas de $28 \times 28$ exigem $t$ uniforme ou uma logit-normal deslocada para baixo ruído ($m < 0$); quando a resolução lateral escala por $r$, desloque o cronograma de log-SNR para baixo em $2\log r$.

<!--en:53295774-->
3. **Escolha a ponderação da perda $w(\lambda)$ visando às amostras, não ao limite:** $w(\lambda) \equiv 1$ constante (`bound`) treina o limite de verossimilhança; ponderações que atenuam alta log-SNR, como $w(\lambda) = e^{-\lambda/2}$ (flow matching ou previsão de $\mathbf{v}$), são as que produzem boas amostras na prática (Kingma e Gao, 2023). Na mistura, a ponderação do limite nem sequer deu à rede pequena sua melhor verossimilhança de fluxo.

<!--en:6cb6e02d-->
::: {.slide title="Teste de Conceitos: Termos do ELBO, Ponderações e Resolução"}

<!--en:929b7671-->
[Teste de Conceitos]{.kicker}

<!--en:d4ef7bc2-->
Teste seu domínio sobre o limite de verossimilhança e o espaço de projeto em difusão:

<!--en:235bd789-->
1. **Por que $L_0$ pode ser negativo no espaço contínuo:** para dados 2D ($d = 2$) com razão mínima de ruído $e^{-\lambda_{\max}} = \sigma_{\min}^2/\alpha_{\min}^2 = 10^{-4}$, onde o erro irredutível de ruído é $\mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}\|^2 \approx 2$, qual é o valor do termo de reconstrução $L_0 = \frac{d}{2}\log(2\pi e^{-\lambda_{\max}}) + \frac{1}{2}\mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}\|^2$?

<!--en:dae5616d-->
2. **Identificando limites válidos de verossimilhança:** no caminho linear com $t \sim U(0, 1)$, a perda de ruído tem $w(\lambda) \propto \operatorname{sech}^2(\lambda/4)$, enquanto a perda de velocidade tem $w(\lambda) \propto e^{-\lambda/2}$. Qual delas é um limite válido de verossimilhança em dados aumentados com ruído, e por quê?

<!--en:557b98b6-->
**Respostas:**

<!--en:f58a381b-->
1. $L_0 = \log(2\pi \times 10^{-4}) + \frac{1}{2}(2) \approx -7.37 + 1.00 = \mathbf{-6.37\text{ nats}}$ (um termo de log-densidade diferencial). Somado à integral medida de log-SNR ($\approx +8.75$ nats; no valor efetivo da célula $e^{-\lambda_{\max}} \approx 1.1 \times 10^{-4}$, os termos de extremidade valem $\approx -6.3$ nats), o limite total é $\approx \mathbf{+2.47\text{ nats}}$.

<!--en:cf754d6a-->
2. **A perda de velocidade ($w(\lambda) \propto e^{-\lambda/2}$):** como $e^{-\lambda/2}$ é **monotonicamente decrescente** em $\lambda$, ela é uma mistura positiva de ELBOs em função degrau sobre dados aumentados com ruído; já $\operatorname{sech}^2(\lambda/4)$ tem um pico em $\lambda = 0$.

<!--en:bddada72-->
::: {.slide title="Teste de Conceitos: Termos do ELBO, Ponderações e Resolução (cont.)"}

<!--en:929b7671-2-->
[Teste de Conceitos]{.kicker}

<!--en:052be68a-->
3. **Deslocando cronogramas entre resoluções:** se um cronograma de log-SNR $\lambda_t$ foi ajustado para imagens $28 \times 28$, em quantas unidades de log-SNR $\lambda_t$ deve ser deslocado para imagens $56 \times 56$ e para imagens $112 \times 112$?

<!--en:23db34b8-->
**Resposta:**

<!--en:d4c14d15-->
3. Desloque para baixo em $\log(r^2) = 2\log r$: para $56 \times 56$ ($r = 2$), desloque em **$-\log 4 \approx -1.39$**; para $112 \times 112$ ($r = 4$), desloque em **$-\log 16 \approx -2.77$**.

<!--en:47e475e6-->
::: {.slide title="Resumo: Verossimilhança, Ponderação e Espaço de Projeto"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:62f50a9a-->
| Eixo de projeto | Formulação matemática | Resultado teórico / empírico central | Regra prática de projeto |

<!--en:b8b5e132-->
| **ELBO discreto e contínuo** | $\frac{1}{2}\int_{\lambda_{\min}}^{\lambda_{\max}} \mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}\|^2\,d\lambda + L_T + L_0$ | Peso por passo é $\frac{1}{2}(\lambda_{k-1} - \lambda_k)$; $w(\lambda) \equiv 1$ | Justo dentro de $0.005$ nat da NLL exata na mistura 2D |

<!--en:2d53b279-->
| **NLL da EDO de fluxo de probabilidade** | $\log p_1(\mathbf{x}_1) + \int_{t_{\min}}^1 \nabla \cdot \mathbf{u}_t(\mathbf{x}_t)\,dt$ | Log-densidade exata via traço da jacobiana ($\text{RK4}$) | Use o estimador de traço de Hutchinson $\mathbf{r}^\top(\nabla\mathbf{u}_t)\mathbf{r}$ em alta $d$ |

<!--en:51878abe-->
| **Ponderação canônica $w(\lambda)$** | $w(\lambda) = 2\,c(t)\,p(t)\,|dt/d\lambda|$ | Flow matching e $\mathbf{v}$ em cosseno compartilham $w(\lambda) \propto e^{-\lambda/2}$ | $w(\lambda)$ monotonicamente decrescente favorece a FD perceptiva das amostras |

<!--en:77c44d3d-->
| **Pré-condicionamento EDM** | $c_{\mathrm{skip}}\bar{\mathbf{x}} + c_{\mathrm{out}}F_{\boldsymbol\theta}(c_{\mathrm{in}}\bar{\mathbf{x}}; \bar\sigma)$ | Normaliza a variância de entrada e do alvo para $1$ em todo $\bar\sigma$ | Meça o RMS do conjunto de dados $\sigma_{\mathrm{data}}$ ($0.83$ no Fashion-MNIST) |

<!--en:4771741c-->
| **Deslocamento do cronograma por resolução** | $\lambda_t^{(r)} = \lambda_t^{(1)} - 2\log r$ | O pooling $r \times r$ eleva a SNR global em $r^2$ | Desloque os níveis de ruído de treinamento para cima conforme a resolução cresce |

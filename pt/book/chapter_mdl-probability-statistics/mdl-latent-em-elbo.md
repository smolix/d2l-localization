<!--en:99d95690-->
# Variáveis Latentes, EM e o ELBO

<!--en:de44f430-->
Toda verossimilhança que encontramos na :numref:`sec_mdl-maximum_likelihood` era um produto limpo de fatores, um por observação, de modo que aplicar logaritmos a transformava em uma soma que podíamos diferenciar termo a termo. Essa conveniência repousava sobre uma suposição silenciosa: a de que conseguimos observar tudo o que o modelo gera.

<!--en:86822ac4-->
Na prática, frequentemente perdemos uma parte crucial dos dados. Imagine coletar $500$ medições extraídas de duas populações distintas, $300$ de uma e $200$ da outra, apenas para descobrir que ninguém registrou qual população produziu qual medição. Se esses rótulos tivessem sobrevivido, ajustar o modelo levaria uma linha por população: uma fração de mistura, uma média e uma variância. Sem eles, a probabilidade de cada medição torna-se uma soma sobre as duas populações das quais ela pode ter vindo. Infelizmente, o logaritmo de uma soma não se separa; cada parâmetro acaba emaranhado em todos os termos, e igualar o gradiente a zero deixa equações sem solução em forma fechada. O mesmo obstáculo surge sempre que um modelo explica observações por meio de uma estrutura oculta: o grupo de um cliente, o tópico de um documento ou o código aleatório que um gerador transforma em imagem. Tais grandezas não observadas são chamadas de *variáveis latentes*.

<!--en:55750c2b-->
A ideia central desta seção é simples e surpreendentemente eficaz: estimar o que não podemos ver usando probabilidades em vez de rótulos rígidos e, em seguida, ajustar o modelo como se esses palpites suaves fossem dados reais. O que faz essa ideia funcionar é que nosso palpite nem precisa estar certo. Para *qualquer* palpite probabilístico, a função objetivo simples resultante fica abaixo da log-verossimilhança verdadeira, e toca a log-verossimilhança precisamente quando o palpite coincide com a distribuição a posteriori sobre os rótulos ocultos. Esse limite inferior é o resultado fundamental a guardar. O algoritmo de esperança–maximização o escala diretamente, enquanto a inferência variacional e os autoencoders variacionais o escalam aproximadamente sempre que a distribuição a posteriori exata está fora de alcance.

<!--en:ba5cfc29-->
Desenvolveremos essa única ideia do início ao fim: primeiro formulando os modelos de mistura, depois deduzindo o limite inferior e medindo sua lacuna, e por fim executando o algoritmo resultante em nossos $500$ pontos, uma vez a partir de um ponto inicial em que ele recupera ambas as populações e outra a partir de um início simétrico em que ele fica preso.

<!--en:7861a543-->
## Modelos de Mistura

<!--en:430bb585-->
Vamos traduzir esse quebra-cabeça de rótulos faltantes em símbolos. Um modelo probabilístico com uma variável latente $z$ especifica uma distribuição conjunta sobre as grandezas ocultas e observadas,

<!--en:0ea4afaa-->
da qual observamos apenas $x$. Para calcular a verossimilhança do que realmente vimos, precisamos somar sobre todos os valores possíveis da variável oculta (ou integrá-los quando $z$ é contínua), obtendo a verossimilhança *marginal*:

<!--en:5bae3ffe-->
Em palavras, a probabilidade que o modelo atribui a $x$ soma todas as maneiras pelas quais o modelo poderia ter gerado $x$, um termo para cada valor da variável oculta.

<!--en:394f126e-->
O exemplo canônico é o **modelo de mistura gaussiana** (GMM). Aqui, a variável latente $z \in \{1,\ldots,K\}$ seleciona o componente $k$ com probabilidade de mistura $\pi_k$, e a observação é então amostrada da gaussiana desse componente, $x \mid z{=}k \sim \mathcal{N}(\mu_k, \sigma_k^2)$. Reunindo as $n$ observações, a log-verossimilhança negativa (NLL) é

<!--en:53ef384b-->
Toda a dificuldade vem da soma situada *dentro* do logaritmo. O logaritmo para na mistura e nunca alcança as densidades gaussianas individuais, onde de outra forma cancelaria a exponencial e deixaria uma forma quadrática simples. Compare isso com o problema de *dados completos*: se um oráculo nos entregasse cada rótulo $z_i$, a verossimilhança se separaria de forma limpa por componente, e a máxima verossimilhança se reduziria a estimadores que já conhecemos. Cada peso de mistura $\pi_k$ seria simplesmente a fração de pontos pertencentes ao componente $k$, exatamente como o estimador do viés da moeda $\hat\theta = n_H/n$ na :numref:`sec_mdl-maximum_likelihood`, enquanto $\mu_k$ e $\sigma_k^2$ seriam a média e a variância amostrais usuais desses pontos. Como o problema só é difícil quando os rótulos estão ausentes, uma estratégia natural se sugere: estimar os rótulos faltantes como probabilidades e depois resolver o problema fácil de dados completos.

<!--en:b828adc4-->
Como se parece um tal palpite probabilístico para um único ponto? Considere uma observação em $x = 0.5$ sob dois componentes de mesmo peso, $\mathcal{N}(-1, 1)$ e $\mathcal{N}(1, 1)$. Suas densidades em $x = 0.5$ são proporcionais a $e^{-(1.5)^2/2} = e^{-1.125}$ e $e^{-(0.5)^2/2} = e^{-0.125}$, de modo que a regra de Bayes atribui ao componente da esquerda a probabilidade a posteriori

<!--en:8a5b272b-->
Em vez de forçar uma escolha rígida, a regra de Bayes divide o ponto em $27\%$ para $73\%$ entre os dois componentes. Mova a observação bem para a direita, digamos para $x = 3$, e a distribuição a posteriori passa a ter $99.8\%$ de certeza de que ela pertence ao componente da direita; coloque-a no ponto médio $x = 0$, e a divisão é exatamente $50\%$–$50\%$. O palpite suave é confiante onde os dados são claros e apropriadamente indeciso onde os componentes se sobrepõem (:numref:`fig_mdl-prob-soft-resp`).

<!--en:2570b233-->
![Atribuição suave como razão entre alturas de densidade, para dois componentes de pesos iguais $\mathcal{N}(-1,1)$ e $\mathcal{N}(1,1)$. (a) Em $x=0.5$, as densidades têm alturas $h_1$ e $h_2$, e o componente da esquerda recebe a parcela $r_1=h_1/(h_1+h_2)=0.27$. (b) As duas probabilidades a posteriori $r_1(x)$ e $r_2(x)$: divisão igual em $x=0$, $0.27$ contra $0.73$ em $x=0.5$, e $0.998$ para o componente da direita em $x=3$.](../img/mdl-prob-soft-resp.svg)

<!--en:fad3c258-->
## O Limite Inferior da Evidência

<!--en:8d71fdf4-->
Para transformar essa estratégia intuitiva em um algoritmo com garantia matemática, construímos um limite inferior para a log-verossimilhança no qual o logaritmo volta para dentro da soma. Seja $q(z)$ *qualquer* distribuição de probabilidade sobre a variável latente, representando nosso palpite suave. Multiplicamos e dividimos por $q(z)$ dentro da verossimilhança marginal e aplicamos a desigualdade de Jensen: como o logaritmo é côncavo, $\log \mathbb{E}[\cdot] \ge \mathbb{E}[\log(\cdot)]$ (:numref:`subsec_mdl-jensen`). Isso produz

<!--en:15a82d7d-->
Aqui as somas percorrem todos os $z$ tais que $q(z) > 0$. Se por acaso $q$ atribuir probabilidade zero a algum $z$ em que a distribuição conjunta seja positiva, a primeira igualdade simplesmente se torna $\ge$, de modo que o limite continua valendo. Observe que a marginal $p(x\mid\boldsymbol{\theta})$ desempenha, para a variável latente $z$, o mesmo papel que a evidência $P(X)$ (o denominador da regra de Bayes na :numref:`subsec_mdl-map`) desempenha para os parâmetros do modelo: é a probabilidade dos dados observados após somar sobre tudo o que não foi observado. Por essa razão, ela também é chamada de *evidência*, e o lado direito $\mathcal{L}(q, \boldsymbol{\theta})$ é chamado de **limite inferior da evidência** (**ELBO**). Separar o logaritmo da razão decompõe o ELBO em duas partes transparentes:

<!--en:b7a8d92b-->
O primeiro termo é a log-verossimilhança esperada de *dados completos*, nossa função objetivo simples ponderada pelo palpite suave $q$. O segundo termo é a entropia do palpite, que não depende de $\boldsymbol{\theta}$. Melhor ainda, podemos medir a lacuna exata entre o ELBO e a log-verossimilhança verdadeira: trata-se de uma divergência KL, e tanto o EM quanto a inferência variacional repousam sobre essa única identidade.

<!--en:6d599390-->
**Proposição (a lacuna do ELBO é uma divergência KL).** *Para todo $\boldsymbol{\theta}$ e toda distribuição $q$ que não coloque massa fora do suporte da distribuição a posteriori $p(z\mid x,\boldsymbol{\theta})$,*

<!--en:1b8e7035-->
*Logo $\mathcal{L}(q,\boldsymbol{\theta}) \le \log p(x\mid\boldsymbol{\theta})$, com igualdade se e somente se $q$ for igual à distribuição a posteriori $p(z\mid x,\boldsymbol{\theta})$.*

<!--en:d52523c1-->
**Demonstração.** Substitua a regra de Bayes, $p(z\mid x,\boldsymbol{\theta}) = p(x,z\mid\boldsymbol{\theta})/p(x\mid\boldsymbol{\theta})$, diretamente na definição da divergência KL:

<!--en:42c05bfb-->
em que $\log p(x\mid\boldsymbol{\theta})$ sai diretamente da esperança porque não depende de $z$. Rearranjar os termos fornece a :eqref:`eq_mdl-elbo-gap`. Pela desigualdade de Gibbs (:numref:`subsec_mdl-max-entropy-derivation`), a divergência KL é sempre não negativa e se anula se e somente se seus dois argumentos coincidem. $\blacksquare$

<!--en:f9d09604-->
Vamos verificar essa identidade em nosso exemplo concreto $x = 0.5$ da subseção anterior. Ali, a log-evidência verdadeira é $\log p(x) = -1.42$. Se usarmos o palpite indeciso $q = (\tfrac{1}{2}, \tfrac{1}{2})$, o ELBO vale $-1.54$, e os $0.12$ nats faltantes são exatamente a divergência KL de $(\tfrac{1}{2}, \tfrac{1}{2})$ para a distribuição a posteriori $(0.27, 0.73)$. Em outras palavras, o limite fica aquém da log-evidência pela discrepância entre nosso palpite e a distribuição a posteriori verdadeira, e por nada mais. A :numref:`fig_mdl-prob-elbo` ilustra como esse limite inferior se comporta conforme $\boldsymbol{\theta}$ varia.

<!--en:2d31f30c-->
![A evidência e seu limite inferior. Para um palpite fixo $q$, o ELBO $\mathcal{L}(q,\theta)$ fica abaixo da evidência $\log p(x\mid\theta)$ em todo $\theta$, e a lacuna vertical entre as curvas é a divergência KL de $q$ para a distribuição a posteriori $p(z\mid x,\theta)$. No EM, o passo E define $q$ como a distribuição a posteriori na iteração atual $\theta^{(t)}$, fechando a lacuna de modo que o limite toque a evidência ali; o passo M então sobe pelo limite até seu pico $\theta^{(t+1)}$. Como o limite toca a evidência em $\theta^{(t)}$ e nunca ultrapassa a curva superior, garante-se que a evidência em $\theta^{(t+1)}$ seja pelo menos tão alta quanto em $\theta^{(t)}$.](../img/mdl-prob-elbo.svg)

<!--en:c259d428-->
## Esperança–Maximização

<!--en:896b4d10-->
A identidade do ELBO transforma nosso difícil problema de otimização em **subida de coordenadas** sobre $\mathcal{L}(q, \boldsymbol{\theta})$: maximize em relação a um argumento mantendo o outro fixo, troque os papéis e repita. Dado um conjunto de dados $X = \{x_1,\ldots,x_n\}$ de observações independentes, o limite aplica-se a cada observação separadamente e soma-se ao longo do conjunto de dados, com um palpite $q_i$ por ponto de dados. O algoritmo de **esperança–maximização** (EM) alterna entre essas duas coordenadas :cite:`Dempster.Laird.Rubin.1977`:

<!--en:787bd987-->
* **Passo E.** Mantenha $\boldsymbol{\theta}^{(t)}$ fixo e maximize sobre os palpites $q_i$. Pela condição de igualdade na :eqref:`eq_mdl-elbo-gap`, a escolha ótima para cada ponto é sua distribuição a posteriori exata, $q_i^{(t)}(z) = p(z \mid x_i, \boldsymbol{\theta}^{(t)})$. Isso zera todas as lacunas KL e torna o limite *justo* nos parâmetros atuais: $\sum_i \mathcal{L}(q_i^{(t)}, \boldsymbol{\theta}^{(t)}) = \log P(X\mid\boldsymbol{\theta}^{(t)})$.

<!--en:00938340-->
* **Passo M.** Mantenha os palpites $q_i^{(t)}$ fixos e maximize sobre os parâmetros $\boldsymbol{\theta}$:

  $$
  \boldsymbol{\theta}^{(t+1)} = \mathop{\mathrm{argmax}}_{\boldsymbol{\theta}} \sum_i \mathbb{E}_{q_i^{(t)}}\big[\log p(x_i, z\mid\boldsymbol{\theta})\big],
  $$

  em que os termos de entropia $H(q_i^{(t)})$ desaparecem porque não dependem de $\boldsymbol{\theta}$. Estamos de volta à função objetivo fácil de dados completos, com probabilidades suaves no lugar dos rótulos faltantes do oráculo.

<!--en:090700c3-->
Por que podemos confiar nesse procedimento alternado? Porque a geometria na :numref:`fig_mdl-prob-elbo` garante que cada passo individual melhora (ou, no pior caso, preserva) a log-verossimilhança verdadeira.

<!--en:8be9f0e1-->
**Proposição (o EM nunca diminui a verossimilhança).** *Toda iteração do EM satisfaz $\log P(X\mid\boldsymbol{\theta}^{(t+1)}) \ge \log P(X\mid\boldsymbol{\theta}^{(t)})$.*

<!--en:84ab2315-->
**Demonstração.** Encadeie três fatos de uma linha:

<!--en:2c65b5d8-->
A primeira desigualdade é o limite ELBO :eqref:`eq_mdl-elbo` avaliado nos novos parâmetros, a segunda vale porque o passo M maximiza o limite sobre $\boldsymbol{\theta}$, e a igualdade final é a exatidão assegurada pelo passo E. $\blacksquare$

<!--en:96bcb481-->
Para nosso modelo de mistura gaussiana, ambos os passos saem em forma fechada. O passo E calcula as **responsabilidades**, as probabilidades a posteriori de que o ponto $i$ tenha sido gerado pelo componente $k$, exatamente como fizemos à mão para $x = 0.5$:

<!--en:b89ce092-->
O passo M então reajusta cada componente usando contagem e média ponderadas pelas responsabilidades. Escrevendo $n_k = \sum_i r_{ik}$ para o número efetivo de pontos atribuídos ao componente $k$, obtemos

<!--en:5823e2ee-->
Observe quão familiares são essas fórmulas: são os estimadores usuais de dados completos (fração de mistura, média amostral e variância amostral), apenas suavizados. Em vez de dar um único voto rígido para um só componente, cada ponto de dados divide seu voto entre os componentes de acordo com suas responsabilidades. De fato, se forçarmos todos os componentes a compartilhar uma única variância fixa $\sigma^2$ e fizermos $\sigma^2 \to 0$, as responsabilidades endurecem em atribuições $0/1$ para a média mais próxima, e o EM reduz-se diretamente ao algoritmo K-means.

<!--en:49ccbd05-->
O algoritmo inteiro ocupa apenas uma dúzia de linhas de código. Vamos gerar $300$ pontos de $\mathcal{N}(-2, 0.8^2)$ e $200$ de $\mathcal{N}(1.5, 0.6^2)$ e escrever uma função curta `em` para uma mistura unidimensional de $K$ gaussianas que registre a log-verossimilhança a cada passo ao lado dos parâmetros finais ajustados.

<!--en:5829deca-->
Nossa proposição garante que a log-verossimilhança nunca diminuirá, mas nada diz sobre a velocidade com que o EM sobe. Vamos testá-lo a partir de um palpite inicial bastante ruim, dois componentes de variância unitária fortemente sobrepostos centrados em $\pm 0.5$, executar $30$ iterações e inspecionar os seis primeiros valores da log-verossimilhança ao lado do passo final.

<!--en:65eaf735-->
A log-verossimilhança sobe cerca de $400$ nats, passando de aproximadamente $-1{,}280$ para aproximadamente $-860$ (ambos os números variam em algumas dezenas de nats conforme a amostra aleatória). Notavelmente, quase todo o ganho ocorre de imediato: após apenas seis passos, a log-verossimilhança já está a cerca de um nat de seu valor final, e os pesos, médias e escalas recuperados ficam a cerca de $0.2$ dos verdadeiros parâmetros geradores $(0.6, 0.4)$, $(-2, 1.5)$ e $(0.8, 0.6)$.

<!--en:1e99e125-->
Apesar dessa convergência limpa, o EM apresenta quatro limitações que vale a pena conhecer. A primeira é inofensiva: permutar os rótulos dos $K$ componentes produz $K!$ cópias idênticas de cada máximo. Essa *troca de rótulos* é a mesma não identificabilidade que encontramos ao permutar as unidades ocultas de uma rede neural, e não torna nenhuma solução pior do que outra.

<!--en:6b398a63-->
A segunda limitação é mais relevante: o EM para no primeiro ponto estacionário que atinge, seja esse ponto um máximo global ou não. Uma inicialização simétrica ilustra isso de forma nítida. Antes de executar a próxima célula, faça uma pausa e preveja o que o EM fará se ambos os componentes começarem exatamente com a mesma média e a mesma escala.

<!--en:9f455298-->
Os dois componentes nunca se separam. Como começam idênticos, recebem responsabilidades idênticas em cada ponto de dados, de modo que o passo M os mantém presos um ao outro. O EM estaciona no ajuste de uma única gaussiana, apenas a média e o desvio padrão globais do conjunto de dados inteiro, mais de $100$ nats abaixo da solução de dois grupos. Todo ponto fixo do EM é um ponto estacionário da verossimilhança, não necessariamente um máximo, razão pela qual na prática reinicia-se o EM a partir de várias inicializações aleatórias. A inicialização aleatória quebra exatamente essa mesma simetria entre unidades ocultas em uma camada de rede neural (:numref:`sec_numerical_stability`): unidades que começam iguais recebem gradientes iguais e permanecem iguais para sempre.

<!--en:9f7906c0-->
A terceira limitação é uma peculiaridade das misturas contínuas: a própria verossimilhança é ilimitada. Coloque o segundo componente diretamente sobre o primeiro ponto de dados, $\mu_2 = x_1$, com peso $\pi_2 = 1/n$ e desvio padrão $\epsilon$. Sua densidade em $x_1$ é $\tfrac{1}{n}(2\pi)^{-1/2}\epsilon^{-1}$, enquanto o primeiro componente continua cobrindo os $n - 1$ pontos restantes, fornecendo

<!--en:a851b98a-->
em que a constante reúne a contribuição dos outros $n - 1$ pontos. Quando $\epsilon \to 0$, a log-verossimilhança negativa despenca para $-\infty$: a “solução” global de máxima verossimilhança é simplesmente um pico infinitamente estreito empoleirado sobre um único ponto de dados (:numref:`fig_mdl-prob-gmm-spikes`). Impor um piso inferior às variâncias, ou colocar uma distribuição a priori sobre elas, elimina esses picos degenerados. Uma vez que o conjunto de parâmetros pelo menos tão bons quanto o ponto inicial seja compacto, todo ponto limite do EM tem garantia de ser um ponto estacionário do problema regularizado :cite:`Wu.1983`.

<!--en:3f1be359-->
![O máximo degenerado da verossimilhança de uma mistura gaussiana. O primeiro componente (azul) cobre $n-1$ dos pontos de dados (pontos). O segundo (laranja) fica sobre o ponto restante, $\mu_2=x_1$, com desvio padrão $\sigma_2=\epsilon$. Conforme $\epsilon$ encolhe de $0.3$ para $0.1$ e para $0.03$, sua densidade em $x_1$ cresce como $1/\epsilon$, e a verossimilhança cresce com ela sem limite.](../img/mdl-prob-gmm-spikes.svg)

<!--en:ec44357c-->
A quarta limitação é o que nos leva além do próprio EM. Nossa demonstração de monotonicidade dependeu de substituir a distribuição a posteriori *exata* no passo E; sempre que precisamos nos contentar com um passo E aproximado, essa garantia desaparece. Um *autoencoder variacional* :cite:`Kingma.Welling.2014`, por exemplo, mantém exatamente a mesma função objetivo ELBO, mas substitui a distribuição a posteriori exata por ponto por uma rede neural codificadora $q_{\boldsymbol{\phi}}(z\mid x)$ treinada conjuntamente com o decodificador, pois um gerador profundo não linear não possui distribuição a posteriori em forma fechada. Em vez de passos exatos do EM, ele sobe o ELBO usando gradientes estocásticos.

<!--en:8e333f01-->
Aqui o limite supera o algoritmo que o introduziu. Nada no ELBO exige que a variável oculta $z$ seja um rótulo de grupo: se colocarmos os próprios parâmetros do modelo no lugar de $z$, a distribuição a posteriori pedida pelo passo E passa a ser a distribuição a posteriori sobre os parâmetros, exatamente o objeto que nos faltava ao final da :numref:`sec_mdl-maximum_likelihood`. Essa distribuição a posteriori tampouco costuma estar disponível em forma fechada, de modo que a :numref:`sec_mdl-bayesian-computation` se volta para os métodos práticos que usamos para aproximá-la e amostrar dela.

<!--en:30ac03ff-->
## Resumo

<!--en:eeae3131-->
Quando um modelo inclui variáveis ocultas, sua verossimilhança marginal prende uma soma dentro de um logaritmo, transformando o que teria sido uma simples contagem e média em um problema de otimização sem forma fechada. Introduzir um palpite probabilístico $q$ sobre as variáveis ocultas restaura a função objetivo fácil de dados completos na forma de um limite inferior: o ELBO fica abaixo da log-evidência exatamente pela divergência KL de $q$ para a distribuição a posteriori latente verdadeira. O EM alterna entre fechar essa lacuna (o passo E) e maximizar o limite resultante sobre os parâmetros (o passo M). Embora cada iteração tenha garantia de nunca diminuir a verossimilhança, o EM pode parar em pontos estacionários não ótimos, requer um piso de variância ou uma distribuição a priori para evitar picos degenerados em misturas contínuas e precisa de uma distribuição a posteriori exata para manter sua garantia de monotonicidade.

<!--en:2294243a-->
## Exercícios

<!--en:567c5f51-->
1. [code] **Velocidade do EM e informação faltante.** ● Considere a mistura $p(x\mid\pi)=\pi f_0(x)+(1-\pi)f_1(x)$ com componentes conhecidos $f_0=\mathcal N(\cdot\,;0,1)$ e $f_1=\mathcal N(\cdot\,;\Delta,1)$, na qual apenas o peso de mistura $\pi$ é desconhecido.
    1. Mostre que o EM atualiza o peso por $\pi^{(t+1)}=M(\pi^{(t)})$ com $M(\pi)=\tfrac1n\sum_i r_i(\pi)$ e responsabilidades $r_i(\pi)=\pi f_0(x_i)/p(x_i\mid\pi)$.
    1. Perto de um ponto fixo $\hat\pi=M(\hat\pi)$, cada iteração multiplica o erro por aproximadamente $M'(\hat\pi)$. Defina a informação observada $I_{\textrm{obs}}=-\frac{d^2}{d\pi^2}\sum_i\log p(x_i\mid\pi)$ em $\hat\pi$ e a informação de dados completos $I_{\textrm{com}}=n/(\hat\pi(1-\hat\pi))$ que os rótulos carregariam se fossem observados (compare com a :numref:`sec_mdl-maximum_likelihood`). Mostre que

       $$M'(\hat\pi)=1-\frac{I_{\textrm{obs}}}{I_{\textrm{com}}}.$$

       Expresse ambos os lados em termos das responsabilidades e use $\sum_i r_i(\hat\pi)=n\hat\pi$. :citet:`Dempster.Laird.Rubin.1977` demonstram a forma geral desse resultado: a taxa de convergência do EM é governada pela fração de informação oculta pelas variáveis latentes.
    1. Sorteie $n=10{,}000$ pontos com $\pi=0.3$ para cada $\Delta\in\{0.5,1,2,4\}$, execute o EM a partir de $\pi^{(0)}=0.5$ e compare a razão medida entre erros sucessivos com a previsão do item (b). Tomando $\hat\pi$ de uma execução longa, de quantas iterações cada $\Delta$ precisa para reduzir o erro abaixo de $10^{-6}$?
    1. O que a razão $I_{\textrm{obs}}/I_{\textrm{com}}$ implica sobre o erro padrão de $\hat\pi$, em comparação com um conjunto de dados do mesmo tamanho cujos rótulos foram observados?
   :exlabel:`ex_mdl-maximum-likelihood-em-missing-information`

<!--en:6e7f89ec-->
1. **O limite à mão.** Tome a única observação $x=0.5$ e os dois componentes igualmente ponderados $\mathcal N(-1,1)$ e $\mathcal N(1,1)$ do texto.
    1. Calcule $\log p(x)$, juntamente com o ELBO :eqref:`eq_mdl-elbo` para o palpite uniforme $q=(\tfrac12,\tfrac12)$ e para a distribuição a posteriori $q=(0.27,0.73)$, verificando os valores citados no texto.
    1. Verifique a :eqref:`eq_mdl-elbo-gap` para o palpite uniforme calculando diretamente a divergência KL.
    1. Um palpite rígido concentra toda a massa de $q$ no componente da direita. Calcule seu ELBO e sua lacuna. Um algoritmo que alterna palpites rígidos com passos M ainda nunca diminui o ELBO; por que sua log-verossimilhança deixa de ter garantia de aumentar?
   :exlabel:`ex_mdl-latent-elbo-by-hand`

<!--en:141dc39e-->
1. **K-means como limite.** Suponha que todos os $K$ componentes de uma mistura gaussiana compartilhem pesos iguais e uma única variância fixa $\sigma^2$, de modo que apenas as médias sejam ajustadas.
    1. Escreva as responsabilidades $r_{ik}$ como um softmax de $-(x_i-\mu_k)^2/(2\sigma^2)$ sobre $k$. Qual grandeza desempenha o papel da temperatura? Mostre que, quando $\sigma^2\to0$, a responsabilidade da média mais próxima tende a $1$ sempre que essa média mais próxima for única.
    1. Mostre que o passo M :eqref:`eq_mdl-gmm-mstep` então define cada média como a média dos pontos a ela atribuídos, e que os dois passos juntos nunca aumentam $\sum_i (x_i-\mu_{z_i})^2$, em que $z_i$ é o componente atribuído ao ponto $i$.
    1. No início simétrico discutido no texto, ambas as médias começam no mesmo ponto. O que o K-means faz a partir de tal início, e o que isso implica sobre como uma implementação deve desempatar?
   :exlabel:`ex_mdl-latent-kmeans-limit`

<!--en:3bdcae96-->
[Discussões](https://d2l.discourse.group/t/36881)

<!--en:188cac3e-->
Modelos de Variáveis Latentes, EM e o ELBO<br>**modelos de mistura · log-verossimilhança marginal · responsabilidades suaves · limite inferior da evidência · subida de coordenadas · armadilhas**

<!--en:e2108015-->
::: {.slide title="500 Pontos de Duas Populações, Rótulos Perdidos"}

<!--en:25d9aa8a-->
[Motivação e Problema Central]{.kicker}

<!--en:947d039a-->
- **Com rótulos observados (dados completos):** ajustar $K$ populações gaussianas usa frações, médias e variâncias amostrais por grupo em forma fechada.

<!--en:c2a79c8f-->
- **Sem rótulos (variáveis latentes):** a probabilidade de cada observação soma sobre as populações ocultas, prendendo uma soma dentro do logaritmo da verossimilhança.

<!--en:3063ee5a-->
- **Estratégia unificadora:** substituir rótulos faltantes por probabilidades a posteriori suaves $q(z)$ e maximizar o **Limite Inferior da Evidência (ELBO)**.

<!--en:1a8aa33b-->
::: {.slide title="Verossimilhanças Conjunta e Marginal com Variáveis Latentes"}

<!--en:2eaee2f0-->
[Estrutura Generativa]{.kicker}

<!--en:0aea5f6e-->
- **História generativa ($z \to x$):** primeiro amostre a causa oculta $z \sim p(z \mid \boldsymbol{\theta})$, depois gere a observação $x \sim p(x \mid z, \boldsymbol{\theta})$.

<!--en:b1c517f4-->
- **Verossimilhança marginal (evidência):** como apenas $x$ é observado, $p(x \mid \boldsymbol{\theta})$ soma ou integra sobre todos os estados latentes $z$ possíveis.

<!--en:9a9fb89b-->
::: {.slide title="Oráculo de Dados Completos vs. NLL de Mistura Observada"}

<!--en:34af3598-->
[Modelos de Mistura Gaussiana]{.kicker}

<!--en:e7920b93-->
- **Oráculo de dados completos ($z_i$ conhecido):** o logaritmo incide diretamente sobre $\mathcal{N}(x_i; \mu_{z_i}, \sigma_{z_i}^2)$, desacoplando-se em $K$ formas quadráticas em forma fechada.

<!--en:631cc901-->
- **Mistura observada ($z_i$ oculto):** a soma $\sum_{k=1}^K$ fica *dentro* de $\log(\cdot)$, acoplando todos os $3K$ parâmetros em cada ponto de dados.

<!--en:3165b219-->
::: {.slide title="Palpites Probabilísticos Suaves via Regra de Bayes"}

<!--en:900d509d-->
[Responsabilidades a Posteriori]{.kicker}

<!--en:c9e33f82-->
- **Responsabilidade fracionária:** sob $0.5\,\mathcal{N}(-1, 1) + 0.5\,\mathcal{N}(1, 1)$, a regra de Bayes atribui $x = 0.5$ de forma suave ($27\%$ ao componente $1$, $73\%$ ao componente $2$).

<!--en:1cb2d43c-->
- **Incerteza suave:** as responsabilidades se dividem em $50/50$ em $x = 0$ e se concentram em $0.2\% / 99.8\%$ em $x = 3$.

<!--en:99d26885-->
::: {.slide title="Deduzindo o Limite Inferior da Evidência (ELBO)"}

<!--en:19a1ff5f-->
[Desigualdade de Jensen]{.kicker}

<!--en:2183e6e3-->
- **Empurrando $\log$ para dentro da soma:** para *qualquer* distribuição $q(z)$ sobre estados latentes, a concavidade de $\log$ ($\log \mathbb{E}_q[Y] \ge \mathbb{E}_q[\log Y]$) fornece um limite inferior global.

<!--en:2c20e460-->
- **Log-densidade conjunta tratável:** dentro de $\mathcal{L}(q, \boldsymbol{\theta})$, o logaritmo atua diretamente sobre o produto de dados completos $p(x, z \mid \boldsymbol{\theta})$.

<!--en:e76ab7cd-->
::: {.slide title="Anatomia do ELBO: Energia Mais Entropia"}

<!--en:dd6762a2-->
[Decompondo o Limite Inferior]{.kicker}

<!--en:e2820c9c-->
- **Log-verossimilhança esperada de dados completos ($\mathbb{E}_q[\log p(x, z \mid \boldsymbol{\theta})]$):** a função objetivo tratável do oráculo ponderada pelas probabilidades suaves $q(z)$.

<!--en:0c723a23-->
- **Bônus de entropia de Shannon ($H(q) = -\sum_z q(z)\log q(z)$):** recompensa palpites espalhados $q(z)$ e desaparece ao otimizar sobre $\boldsymbol{\theta}$.

<!--en:53a4db3c-->
::: {.slide title="A Decomposição Fundamental ELBO–KL"}

<!--en:521417a9-->
[Identidade Exata da Lacuna]{.kicker}

<!--en:ffc068f0-->
- **Identidade exata para a lacuna:** substituir $p(x, z \mid \boldsymbol{\theta}) = p(z \mid x, \boldsymbol{\theta})\,p(x \mid \boldsymbol{\theta})$ em $\mathcal{L}(q, \boldsymbol{\theta})$ demonstra:
  $$\log p(x \mid \boldsymbol{\theta}) = \mathcal{L}(q, \boldsymbol{\theta}) + D_{\mathrm{KL}}\bigl(q(z) \,\|\, p(z \mid x, \boldsymbol{\theta})\bigr)$$

<!--en:341d5d53-->
- **Não negatividade e exatidão:** como $D_{\mathrm{KL}} \ge 0$, vale $\mathcal{L}(q, \boldsymbol{\theta}) \le \log p(x \mid \boldsymbol{\theta})$ em toda parte, com igualdade ($\mathcal{L} = \log p$) se e somente se $q(z) = p(z \mid x, \boldsymbol{\theta})$.

<!--en:2981fb5f-->
- **Tangência geométrica:** definir $q$ como a distribuição a posteriori em $\boldsymbol{\theta}^{(t)}$ faz a curva do limite inferior tocar tangencialmente a curva da log-verossimilhança verdadeira em $\boldsymbol{\theta}^{(t)}$.

<!--en:6076c2e7-->
::: {.slide title="Exemplo Resolvido: Medindo a Lacuna do ELBO à Mão"}

<!--en:32af94d5-->
[Verificação Numérica em x = 0.5]{.kicker}

<!--en:056db6a5-->
- **Identidade exata em $x = 0.5$ ($\log p(x) = -1.42$):** para todo palpite $q(z)$, vale $\mathcal{L}(q) + D_{\mathrm{KL}}(q \,\|\, p(z \mid x)) = -1.42$ nats.

<!--en:fb7e4fa2-->
- **Distribuição a posteriori exata $q = (0.27, 0.73)$:** atinge $\mathcal{L} = -1.42$ com lacuna KL zero.

<!--en:9dc1a733-->
- **Por que a atribuição rígida $(0, 1)$ perde mais que o dobro da uniforme $(0.5, 0.5)$:** definir $q = (0, 1)$ abre mão do bônus de entropia ($H(q) = 0$), incorrendo em uma lacuna KL de $0.31$ nat contra $0.12$ nat para $(0.5, 0.5)$.

<!--en:47d3322a-->
::: {.slide title="Esperança–Maximização como Subida de Coordenadas"}

<!--en:2c8c2152-->
[O Algoritmo EM]{.kicker}

<!--en:d3c9beb3-->
- **Passo E (esperança):** fixe $\boldsymbol{\theta}^{(t)}$ e defina cada $q_i^{(t)}(z) = p(z \mid x_i, \boldsymbol{\theta}^{(t)})$, reduzindo a lacuna KL a zero para que o ELBO toque $\log P(X \mid \boldsymbol{\theta}^{(t)})$.

<!--en:568ce410-->
- **Passo M (maximização):** fixe as responsabilidades $q_i^{(t)}$ e maximize a log-verossimilhança esperada de dados completos sobre $\boldsymbol{\theta}$:
  $$\boldsymbol{\theta}^{(t+1)} = \mathop{\mathrm{argmax}}_{\boldsymbol{\theta}} \sum_{i=1}^n \mathbb{E}_{q_i^{(t)}(z)}\bigl[\log p(x_i, z \mid \boldsymbol{\theta})\bigr]$$

<!--en:e866e8ac-->
::: {.slide title="Teorema: O EM Melhora Monotonicamente a Verossimilhança"}

<!--en:bdad95e5-->
[Garantia de Convergência]{.kicker}

<!--en:0e2652b2-->
Por que um passo do EM nunca pode diminuir a log-verossimilhança verdadeira dos dados observados $\log P(X \mid \boldsymbol{\theta})$? Encadear três relações prova a monotonicidade em uma linha:

<!--en:18313e36-->
1. **Limite inferior global ($\ge$):** o ELBO é um limite inferior válido para $\log P(X \mid \boldsymbol{\theta})$ nos novos parâmetros $\boldsymbol{\theta}^{(t+1)}$ para qualquer $q_i^{(t)}$.

<!--en:ffae6963-->
2. **Otimização do passo M ($\ge$):** escolher $\boldsymbol{\theta}^{(t+1)}$ para maximizar o limite garante $\sum_i \mathcal{L}(q_i^{(t)}, \boldsymbol{\theta}^{(t+1)}) \ge \sum_i \mathcal{L}(q_i^{(t)}, \boldsymbol{\theta}^{(t)})$.

<!--en:8c05bab0-->
3. **Exatidão do passo E ($=$):** como $q_i^{(t)}$ foi definido como a distribuição a posteriori exata em $\boldsymbol{\theta}^{(t)}$, a lacuna KL em $\boldsymbol{\theta}^{(t)}$ é zero.

<!--en:d015de11-->
**Por que distribuições a posteriori exatas importam:** se um algoritmo substitui o passo E por atribuições rígidas $0/1$, ele ainda sobe monotonicamente o ELBO, mas, como o terceiro passo deixa de ser uma igualdade, a log-verossimilhança verdadeira $\log P(X \mid \boldsymbol{\theta})$ já não tem garantia de aumentar.

<!--en:b74b414b-->
::: {.slide title="Atualizações em Forma Fechada do EM para Misturas Gaussianas"}

<!--en:2def85f6-->
[Contagem e Média Suaves]{.kicker}

<!--en:5df931b0-->
Aplicar o passo E e o passo M a um modelo de mistura gaussiana de $K$ componentes produz estatísticas amostrais simples ponderadas pelas responsabilidades:

<!--en:1bc5666c-->
- **Passo E (responsabilidades a posteriori $r_{ik} = q_i(z=k)$):**
  $$r_{ik} = \frac{\pi_k\,\mathcal{N}(x_i;\, \mu_k, \sigma_k^2)}{\sum_{j=1}^K \pi_j\,\mathcal{N}(x_i;\, \mu_j, \sigma_j^2)}$$

<!--en:5e80c9b4-->
- **Passo M (contagens, médias e variâncias ponderadas com $n_k = \sum_{i=1}^n r_{ik}$):**
  $$\pi_k \leftarrow \frac{n_k}{n}, \qquad \mu_k \leftarrow \frac{1}{n_k}\sum_{i=1}^n r_{ik}\,x_i, \qquad \sigma_k^2 \leftarrow \frac{1}{n_k}\sum_{i=1}^n r_{ik}(x_i - \mu_k)^2$$

<!--en:6cbd0af5-->
- **K-means como limite de variância zero:** quando $\pi_k = 1/K$ e todos os componentes compartilham uma variância fixa $\sigma^2 \to 0$, as responsabilidades softmax $r_{ik} \propto \exp\bigl(-(x_i-\mu_k)^2/(2\sigma^2)\bigr)$ endurecem em indicadores $0/1$ para o centroide mais próximo.

<!--en:c412c457-->
::: {.slide title="Implementando o EM de Mistura Gaussiana 1D em NumPy"}

<!--en:a4fbb6b9-->
[Implementação em Código]{.kicker}

<!--en:d39d141d-->
Em NumPy vetorizado, o laço inteiro do EM para $n = 500$ observações de $0.6\,\mathcal{N}(-2.0, 0.8^2) + 0.4\,\mathcal{N}(1.5, 0.6^2)$ leva uma dúzia de linhas:

<!--en:8ec3411d-->
::: {.slide title="Implementando o EM de Mistura Gaussiana 1D em NumPy (cont.)"}

<!--en:a4fbb6b9-2-->
[Implementação em Código]{.kicker}

<!--en:045782e9-->
Aplicar broadcasting a `x[:, None]` de forma `(n, 1)` contra os arrays de parâmetros de forma `(K,)` avalia a matriz de densidade conjunta `joint` de forma `(n, K)` em um único passo; normalizar ao longo das linhas fornece `r` (passo E), e somar ao longo das colunas fornece `n_k` (passo M).

<!--en:50ac8a6a-->
::: {.slide title="Convergência Rápida a Partir de uma Inicialização Assimétrica"}

<!--en:cebd2814-->
[Trajetória Empírica]{.kicker}

<!--en:da7d1025-->
Partindo de dois componentes de variância unitária fortemente sobrepostos centrados em $\mu = (-0.5, 0.5)$ com pesos iguais $\pi = (0.5, 0.5)$, executamos $30$ iterações do EM:

<!--en:7db0e148-->
- **Subida monótona:** a log-verossimilhança sobe cerca de $400$ nats (de $\approx -1{,}280$ para $\approx -860$), com quase todo o ganho alcançado nos primeiros $6$ passos.

<!--en:2d60c465-->
- **A informação faltante governa a velocidade:** perto de um ponto fixo, a taxa de convergência linear do EM é igual a $1 - I_{\mathrm{obs}}/I_{\mathrm{com}}$ — a fração da informação de Fisher oculta pelos rótulos faltantes. Grupos bem separados ($I_{\mathrm{obs}} \approx I_{\mathrm{com}}$) convergem em poucos passos.

<!--en:6eea4939-->
::: {.slide title="Armadilha 1: Troca de Rótulos e Armadilhas de Simetria"}

<!--en:be1900bb-->
[Não Identificabilidade e Pontos de Sela]{.kicker}

<!--en:0e9c1716-->
Permutar os $K$ índices dos componentes produz $K!$ máximos globais idênticos (*troca de rótulos*). Muito mais perigoso é inicializar dois componentes de forma idêntica em $\mu = (0, 0)$ e $\sigma = (1, 1)$:

<!--en:1037ad2c-->
- **Responsabilidades travadas:** como ambos os componentes começam idênticos, eles recebem responsabilidades idênticas $r_{i1} = r_{i2} = 0.5$ em cada observação $x_i$, de modo que o passo M os atualiza exatamente para a mesma média e o mesmo desvio padrão globais para sempre.

<!--en:f5a5af4d-->
- **Ponto estacionário, não máximo:** o EM fica preso em um ponto de sela de gaussiana única mais de $100$ nats abaixo do ajuste de dois grupos — exatamente a mesma armadilha de simetria que ocorre quando unidades ocultas em uma camada de rede neural são inicializadas com pesos idênticos.

<!--en:7f65d636-->
::: {.slide title="Armadilha 2: Verossimilhança Ilimitada e Picos de Variância"}

<!--en:31bbd596-->
[Máximos Globais Degenerados]{.kicker}

<!--en:4726169b-->
- **Mecanismo de um pico de variância:** centrar o componente $2$ em um único ponto ($\mu_2 = x_1$) e encolher $\sigma_2 = \epsilon \to 0$ leva sua densidade $\frac{1}{\sqrt{2\pi}\epsilon} \to \infty$ (exatamente como a NLL da regressão heterocedástica quando $\hat{y}_i = y_i$ e $\hat{\sigma}_i \to 0$).

<!--en:759883df-->
- **Correção prática:** imponha um piso de variância $\sigma_k^2 \ge \sigma_{\min}^2 > 0$ ou coloque uma distribuição a priori gama-inversa sobre $\sigma_k^2$.

<!--en:73785b50-->
::: {.slide title="Do EM Exato aos Autoencoders Variacionais (VAEs)"}

<!--en:b96fafd7-->
[Inferência Variacional Amortizada]{.kicker}

<!--en:5fbc5ccd-->
- **Distribuição a posteriori profunda intratável:** quando códigos latentes contínuos $z \in \mathbb{R}^d$ passam por um decodificador profundo não linear $p_{\boldsymbol{\theta}}(x \mid z)$, a distribuição a posteriori exata $p(z \mid x, \boldsymbol{\theta})$ não tem forma fechada.

<!--en:194cc345-->
- **Codificador amortizado $q_{\boldsymbol{\phi}}(z \mid x)$:** uma rede neural prevê $(\boldsymbol{\mu}_{\boldsymbol{\phi}}(x), \log\boldsymbol{\sigma}_{\boldsymbol{\phi}}(x))$ diretamente a partir de $x$.

<!--en:e75730f9-->
- **SGD conjunto sobre o ELBO:** reparametrizar $z = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}$ treina $(\boldsymbol{\theta}, \boldsymbol{\phi})$ conjuntamente por retropropagação através de $\sum_i \mathcal{L}(q_{\boldsymbol{\phi}}(\cdot \mid x_i), \boldsymbol{\theta})$.

<!--en:5357bf55-->
::: {.slide title="Unificando EM, VAEs e Inferência Variacional Bayesiana"}

<!--en:c7a2ac3a-->
[Três Instâncias de um Mesmo Limite]{.kicker}

<!--en:39d253d9-->
A decomposição $\log \text{Evidence} = \mathrm{ELBO}(q) + D_{\mathrm{KL}}(q \,\|\, \text{Posterior})$ unifica três grandes algoritmos do aprendizado estatístico e da modelagem generativa profunda:

<!--en:045f7bb5-->
| Método | Variável não observada | Distribuição variacional $q$ | Como o $\mathrm{ELBO}$ é maximizado | A lacuna KL fecha em $0$? |

<!--en:6d6f8fe1-->
| **Algoritmo EM** | Grupo discreto por exemplo $z_i \in \{1,\dots,K\}$ | Distribuição tabular exata $q_i(z_i)$ por ponto | Subida de coordenadas (passos E e M em forma fechada) | **Sim** ($q_i = p(z_i \mid x_i, \boldsymbol{\theta}^{(t)})$ após cada passo E) |

<!--en:edbf40ca-->
| **Autoencoder variacional** | Código contínuo por exemplo $\mathbf{z}_i \in \mathbb{R}^d$ | Rede codificadora amortizada $q_{\boldsymbol{\phi}}(\mathbf{z}_i \mid \mathbf{x}_i)$ | SGD conjunto sobre $(\boldsymbol{\theta}, \boldsymbol{\phi})$ via reparametrização | **Não** (limitada pela capacidade da família codificadora) |

<!--en:b2661f87-->
| **Inferência variacional bayesiana (§{sec_mdl-bayesian-computation})** | Parâmetros globais do modelo $\boldsymbol{\theta} \in \mathbb{R}^p$ | Família paramétrica $q_{\boldsymbol{\psi}}(\boldsymbol{\theta})$ (p. ex., gaussiana) | Subida de gradiente em $\mathcal{L}(\boldsymbol{\psi})$ sobre $\boldsymbol{\psi}$ variacional | **Não** (minimiza a KL reversa $D_{\mathrm{KL}}(q_{\boldsymbol{\psi}} \,\|\, p(\boldsymbol{\theta}\mid\mathcal{D}))$) |

<!--en:8830c36d-->
::: {.slide title="Teste de Conceitos: Variáveis Latentes, EM e o ELBO"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:7b469893-->
1. **Bônus de entropia no ELBO:** em $x = 0.5$, onde a distribuição a posteriori verdadeira é $(0.27, 0.73)$, por que um palpite rígido $q = (0, 1)$ tem uma lacuna no ELBO maior ($0.31$ nat) do que um palpite indeciso $50/50$ ($0.12$ nat)?

<!--en:e71a0fb5-->
2. **Limite de temperatura do EM em GMM:** se todos os $K$ componentes gaussianos têm pesos de mistura iguais $\pi_k = 1/K$ e uma variância fixa compartilhada $\sigma^2$, o que acontece com as responsabilidades $r_{ik}$ do passo E e as médias $\mu_k$ do passo M quando $\sigma^2 \to 0$?

<!--en:f99b0e5b-->
3. **Por que o EM rígido pode diminuir a verossimilhança:** se um algoritmo substitui o passo E por atribuições rígidas $q_i(z) = \mathbf{1}\{z = k^*(x_i)\}$, ele ainda aumenta monotonicamente o ELBO. Por que a log-verossimilhança verdadeira $\log P(X \mid \boldsymbol{\theta})$ pode diminuir?

<!--en:557b98b6-->
**Respostas:**

<!--en:ea5990ad-->
1. O palpite rígido coloca massa zero no componente $1$ ($H(q) = 0$) e incorre em $D_{\mathrm{KL}} = 1 \cdot \log\frac{1}{0.73} = 0.31$ nat, enquanto o palpite $50/50$ retém $H(q) = \log 2 = 0.69$ nat de entropia e fica mais próximo em divergência KL de $(0.27, 0.73)$.

<!--en:68a459a1-->
2. As responsabilidades $r_{ik} = \frac{\exp(-(x_i-\mu_k)^2/(2\sigma^2))}{\sum_j \exp(-(x_i-\mu_j)^2/(2\sigma^2))}$ formam um softmax com temperatura $2\sigma^2$; quando $\sigma^2 \to 0$, $r_{ik} \to 1$ para o centroide mais próximo $\mu_k$, reduzindo o EM diretamente ao **K-means**.

<!--en:3b9017a6-->
3. Como uma distribuição rígida $q_i$ nunca coincide com a distribuição a posteriori suave $p(z \mid x_i, \boldsymbol{\theta}^{(t)})$, a lacuna KL $D_{\mathrm{KL}}(q_i \,\|\, p) > 0$ não se anula em $\boldsymbol{\theta}^{(t)}$, quebrando a igualdade de tangência $\mathcal{L}(q^{(t)}, \boldsymbol{\theta}^{(t)}) = \log P(X \mid \boldsymbol{\theta}^{(t)})$.

<!--en:082acb9f-->
::: {.slide title="Resumo: Variáveis Latentes, EM e o ELBO"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:f932efc8-->
| Conceito | Forma matemática | Papel estatístico e no aprendizado profundo |

<!--en:be05e650-->
| **Log-verossimilhança marginal** | $\log p(x \mid \boldsymbol{\theta}) = \log \sum_z p(z \mid \boldsymbol{\theta})\,p(x \mid z, \boldsymbol{\theta})$ | Soma dentro de $\log$ acopla todos os parâmetros e impede MLE em forma fechada |

<!--en:fbed4be2-->
| **Limite inferior da evidência** | $\mathcal{L}(q, \boldsymbol{\theta}) = \mathbb{E}_q[\log p(x, z \mid \boldsymbol{\theta})] + H(q)$ | Move $\log$ de volta para a densidade conjunta via desigualdade de Jensen |

<!--en:db6f7504-->
| **Identidade exata da lacuna KL** | $\log p(x \mid \boldsymbol{\theta}) = \mathcal{L}(q, \boldsymbol{\theta}) + D_{\mathrm{KL}}\bigl(q(z) \,\|\, p(z \mid x, \boldsymbol{\theta})\bigr)$ | Mostra $\mathcal{L} \le \log p$ em toda parte, com igualdade se e só se $q$ for a distribuição a posteriori verdadeira |

<!--en:9be3cd47-->
| **Subida de coordenadas do EM** | Passo E: $q_i^{(t)} = p(z \mid x_i, \boldsymbol{\theta}^{(t)})$; Passo M: $\operatorname{argmax}_{\boldsymbol{\theta}} \sum_i \mathcal{L}$ | Aumenta monotonicamente $\log P(X \mid \boldsymbol{\theta})$ a cada iteração |

<!--en:863db697-->
| **Contagem suave em GMM** | $r_{ik} \propto \pi_k \mathcal{N}(x_i; \mu_k, \sigma_k^2)$; $\mu_k = \frac{1}{n_k}\sum_i r_{ik}x_i$ | Suaviza estimadores do oráculo; reduz-se ao K-means quando $\sigma^2 \to 0$ compartilhada |

<!--en:c0ba73e2-->
| **Armadilhas do EM** | Armadilha de simetria ($\mu_1 = \mu_2$) e picos de variância ($\sigma_k \to 0$) | Exige reinícios aleatórios e pisos ou distribuições a priori sobre $\sigma_k^2$ |
